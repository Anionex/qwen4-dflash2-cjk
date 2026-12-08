"""Paired selector-only DFlash2 CE runs on the same frozen candidate cache."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors import safe_open
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.losses.position_weights import dpace_weights
from specforge.optimizer import BF16Optimizer

import train
from common import LOCK
from convert import ROOT, sha
from train_data import assert_disjoint, cpu_batch, index_records, to_device
from train_schedule import digest, schedule, summarize


MASKS = ("covered", "reachable")
PARAMETERS = ("predecessor_codebook", "successor_codebook", "hidden_projection.weight")


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "init", "train", "val", "bindings", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=("B", "C"), default="C", help="Short or mixed-context schedule")
    p.add_argument("--masks", nargs="+", choices=MASKS, default=list(MASKS))
    p.add_argument("--anchor-budget", type=int, default=38400)
    p.add_argument("--anchor-prefix", type=int, default=argparse.SUPPRESS)
    p.add_argument("--anchors", type=int, default=48)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--save-every", type=int, default=50, help="Rolling selector checkpoint interval")
    p.add_argument("--stop-after", type=int, help="Pause each arm after this many updates")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--backend", choices=("sdpa", "eager"), default="sdpa")
    a = p.parse_args(argv)
    if min(a.anchors, a.batch, a.chunk, a.save_every, a.anchor_budget, getattr(a, "anchor_prefix", 1)) < 1:
        p.error("all counts must be positive")
    a.steps = math.ceil(a.anchor_budget / (a.anchors * a.batch))
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must be in [1, steps]")
    if len(set(a.masks)) != len(a.masks):
        p.error("duplicate mask")
    if not (0 < a.lr < math.inf and 0 < a.clip < math.inf and 0 <= a.warmup < 1):
        p.error("invalid optimizer settings")
    return a


def read(path):
    return json.loads(path.read_bytes())


def source(a, hashes):
    """Keep the pinned root and the direct serving checkpoint as separate identities."""
    def config(path):
        obj = read(path / "config.json")
        if obj.get("quantization_config") is None:
            obj.pop("quantization_config", None)
        return obj

    if hashes["base"] != train.EXPECTED or config(a.init) != config(a.base):
        raise ValueError("unexpected base weights or serving config")
    root = LOCK["incoai"]["files"]["model.safetensors"]["sha256"]
    hashes["init"] = root
    if hashes["source"] == root:
        return dict(kind="incoai", step=0)
    step = a.init.parent
    run_path, audit_path = step.parent / "run.json", step / "roundtrip.json"
    run, audit = read(run_path), read(audit_path)
    n = int(step.name.removeprefix("step-"))
    if (step.name != f"step-{n:06d}" or not 1 <= n <= run["options"]["steps"]
            or run["options"]["arm"] != "C" or not audit["bitwise_equal"]
            or audit["config_differences"] or audit["export_sha256"] != hashes["source"]
            or any(run["sha256"][k] != hashes[k] for k in ("base", "bindings", "config", "init"))):
        raise ValueError("unverified C initialization")
    hashes.update(source_run=sha(run_path), source_roundtrip=sha(audit_path))
    return dict(kind="C", step=n)


def timer(device):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
    before = time.monotonic()

    def stop():
        metrics = {}
        if device == "cuda":
            end.record()
            end.synchronize()
            metrics.update(cuda_event_seconds=start.elapsed_time(end) / 1000,
                           peak_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
        return dict(seconds=time.monotonic() - before, **metrics)
    return stop


@torch.no_grad()
def features(model, batch, anchors):
    """One sequence, multiple independent blocks. Omit slot 0, the known anchor."""
    config = model.config.draft
    spec = config.spec_config
    blocks = prepare_blocks(config, dict(batch, anchors=anchors[None],
                                         anchor_keep=torch.ones_like(anchors[None], dtype=torch.bool)))
    out = model(blocks.input_ids, batch["hidden_states"], blocks.layer_inputs, output_logits=False)
    hidden = out.hidden_states.reshape(len(anchors), spec.protocol.num_model_slots, -1)[:, 1:]
    labels = blocks.labels[0, :, 1:]
    valid = blocks.weights[0, :, 1:].bool()
    logits = model.compute_logits(hidden)
    unary, ids = logits.topk(spec.selector_top_k, dim=-1)
    prob = logits.float().softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
    credit = dpace_weights(prob, valid.float(), alpha=0.5) * valid
    target = ids == labels[..., None]
    return dict(hidden=hidden, ids=ids, unary=unary, pred=blocks.predecessors[0, :, 1:],
                valid=valid, target=target.long().argmax(-1).masked_fill(~target.any(-1), -1),
                credit=credit)


@torch.no_grad()
def build_cache(a, model, plan, rows):
    stop = timer(a.device)
    unique = defaultdict(set)
    for update in plan:
        for r in update:
            unique[r["id"]].update(r["anchors"])
    count = sum(map(len, unique.values()))
    cache, lookup = {}, {}
    for i, (key, positions) in enumerate(unique.items(), 1):
        batch = to_device(cpu_batch([rows[key]]), a.device)
        positions = sorted(positions)
        start = len(lookup)
        lookup.update(((key, p), start + j) for j, p in enumerate(positions))
        for chunk in torch.tensor(positions, device=a.device).split(a.chunk):
            part = features(model, batch, chunk)
            for name, value in part.items():
                if name not in cache:
                    cache[name] = value.new_empty((count, *value.shape[1:]))
                cache[name][start:start + len(chunk)].copy_(value)
            start += len(chunk)
        del batch
        if i % 50 == 0:
            train.log(a.out, event="cache_progress", rows=i, unique_anchors=start)
    if (not cache["valid"][:, 0].all() or not torch.isfinite(cache["credit"]).all()
            or not torch.isfinite(cache["unary"]).all()):
        raise ValueError("invalid frozen features or empty anchor")
    # A resumed job must reproduce even the frozen top-k order, logits and BF16 features.
    h = hashlib.sha256()
    for name, value in sorted(cache.items()):
        h.update(name.encode())
        for piece in value.split(1024):
            h.update(piece.cpu().view(torch.uint8).numpy())
    passes = {key: math.ceil(len(positions) / a.chunk) for key, positions in unique.items()}
    metrics = dict(unique_samples=len(unique), unique_anchors=count,
                   unique_input_tokens=sum(rows[k].length for k in unique),
                   backbone_calls=sum(passes.values()),
                   backbone_input_tokens=sum(rows[k].length * passes[k] for k in unique),
                   unique_slots=int(cache["valid"].sum()),
                   unique_covered=int(((cache["target"] >= 0) & cache["valid"]).sum()),
                   cache_bytes=sum(t.numel() * t.element_size() for t in cache.values()),
                   sha256=h.hexdigest(), **stop())
    return cache, lookup, metrics


def selector_loss(selector, batch, scale, mask):
    """Recompute reach from the current selector. Include a covered first miss."""
    scores = selector.score_candidates(candidate_ids=batch["ids"], unary_logits=batch["unary"],
                                       hidden_states=batch["hidden"], predecessor_ids=batch["pred"])
    target, valid = batch["target"], batch["valid"]
    with torch.no_grad():
        covered = valid & (target >= 0)
        hit = covered & (scores.argmax(-1) == target)
        prefix = hit.long().cumprod(-1).bool()
        reached = F.pad(prefix[:, :-1], (1, 0), value=True) & valid
        active = covered & reached if mask == "reachable" else covered
        stats = dict(prediction_slots=valid, covered=covered, reached=reached, active=active,
                     ranking_misses=reached & covered & ~hit, coverage_misses=reached & ~covered,
                     accepted=prefix)
    ce = F.cross_entropy(scores.float().flatten(0, 1), target.clamp_min(0).flatten(),
                         reduction="none").view_as(target)
    # Keep the same per-visit and per-anchor denominator in both masks.
    weight = batch["credit"] * scale[:, None] * active
    return (ce * weight).sum(), stats, weight.sum()


def update_once(a, selector, opt, cache, lookup, update, mask):
    stop = timer(a.device)
    ids = [lookup[r["id"], p] for r in update for p in r["anchors"]]
    idx = torch.tensor(ids, device=a.device)
    scale = torch.tensor([1 / len(r["anchors"]) for r in update for _ in r["anchors"]],
                         device=a.device) / len(update)
    batch = {k: t.index_select(0, idx) for k, t in cache.items()}
    loss, stats, mass = selector_loss(selector, batch, scale, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite selector loss")
    loss.backward()
    lr = opt.get_learning_rate()
    norm = float(opt.step(loss_denominator=loss.new_tensor(len(update))))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite selector gradient")
    counts = torch.stack([v.sum(0) for v in stats.values()]).tolist()
    per_anchor = torch.stack([v.sum(-1) for v in stats.values()], dim=-1)
    parts = per_anchor.split([len(r["anchors"]) for r in update])
    per_visit = torch.stack([v.sum(0) for v in parts]).tolist()
    by_slot = dict(zip(stats, counts))
    totals = {name: sum(v) for name, v in by_slot.items()}
    if totals["prediction_slots"] != sum(r["prediction_slots"] for r in update):
        raise RuntimeError("cached slot count disagrees with schedule")
    return dict(loss=float(loss.detach()), lr=lr, grad_norm=norm, anchors=len(ids), by_slot=by_slot,
                by_visit=[dict(zip(stats, x)) for x in per_visit],
                active_weight=float(mass), sampled_prefix_proxy=1 + totals["accepted"] / len(ids),
                visits=len(update), input_tokens=sum(r["input_tokens"] for r in update),
                assistant_tokens=sum(r["supervised_tokens"] for r in update), **totals, **stop())


def changed_keys(source_dir, export_dir):
    """Compare the actual serving tensors, including every frozen layer."""
    with safe_open(source_dir/"model.safetensors", framework="pt") as old, \
            safe_open(export_dir/"model.safetensors", framework="pt") as new:
        if set(old.keys()) != set(new.keys()):
            raise ValueError("changed export schema")
        changed = [k for k in old.keys() if not torch.equal(old.get_tensor(k).view(torch.int16),
                                                            new.get_tensor(k).view(torch.int16))]
    if not changed or set(changed) - {"candidate_selector." + k for k in PARAMETERS}:
        raise ValueError(f"expected changes only to selector tensors, got {changed}")
    return changed


def run_mask(a, mask, identity, model, initial, plan, val, cache, lookup):
    a = argparse.Namespace(**{**vars(a), "out": a.out / mask})
    identity = {**identity, "options": {**identity["options"], "mask": mask}}
    a.out.mkdir(exist_ok=True)
    if (a.out / "run.json").exists() and read(a.out / "run.json") != identity:
        raise ValueError("changed selector run identity")
    train.dump(a.out / "run.json", identity)
    selector = model.candidate_selector
    selector.load_state_dict(initial, strict=True)
    selector.requires_grad_(True)
    torch.manual_seed(a.seed)
    opt = BF16Optimizer(selector, lr=a.lr, total_steps=a.steps, warmup_ratio=a.warmup,
                        max_grad_norm=a.clip, weight_decay=0.0)
    start, totals = (train.recover(a.out, identity, selector, opt) if (a.out / "last.pt").exists()
                     else (0, Counter()))
    last = a.stop_after or a.steps
    if start > last:
        raise ValueError("checkpoint past requested stop")
    train.log(a.out, event="start", mask=mask, start=start, stop=last,
              trainable=sum(p.numel() for p in opt.model_params), cache_sha256=identity["cache_sha256"])
    for step in range(start + 1, last + 1):
        update = plan[step-1]
        measured = update_once(a, selector, opt, cache, lookup, update, mask)
        for row, counts in zip(update, measured.pop("by_visit"), strict=True):
            b, lang = row["bucket"], row["lang"]
            for group in (b, lang, b + "/" + lang):
                for name, n in counts.items():
                    totals[group + "|" + name] += n
        for key in ("anchors", "input_tokens", "assistant_tokens", "visits", "active_weight",
                    "seconds", "cuda_event_seconds", *measured["by_slot"]):
            totals[key] += measured.get(key, 0)
        for key in ("peak_bytes", "peak_reserved_bytes"):
            totals[key] = max(totals[key], measured.get(key, 0))
        train.log(a.out, event="train", mask=mask, step=step, **measured)
        if step % a.save_every == 0 or step == last:
            train.snapshot(a.out, step, identity, selector, opt, totals)
    groups = summarize(plan[:last])
    if any(totals[k] != groups["all"][k] for k in ("anchors", "prediction_slots", "visits", "input_tokens")):
        raise RuntimeError("actual and scheduled counts disagree")
    for key in list(totals):
        if "|" in key:
            group, name = key.split("|", 1)
            groups[group][name] = totals.pop(key)
    for name in ("covered", "reached", "active", "ranking_misses", "coverage_misses", "accepted"):
        groups["all"][name] = totals[name]
    for counts in groups.values():
        expected = (counts["covered"] if mask == "covered" else
                    counts["accepted"] + counts["ranking_misses"])
        if (counts["active"] != expected or counts["reached"] !=
                counts["accepted"] + counts["ranking_misses"] + counts["coverage_misses"]):
            raise RuntimeError("inconsistent selector accounting")
    audit = dict(complete=last == a.steps, step=last, totals=dict(totals), groups=groups,
                 schedule_sha256=identity["schedule_sha256"], cache_sha256=identity["cache_sha256"])
    if last == a.steps:
        stop = timer(a.device)
        check = train.save_candidate(a, last, model, val, identity["initial_tensor_sha256"])
        target = a.out / f"step-{last:06d}"
        changed = changed_keys(a.init, target/"serving")
        audit["export"] = dict(changed=changed, sha256=check["export_sha256"],
                               validation_sha256=sha(target/"validation.json"), **stop())
    train.dump(a.out/"audit.json", audit)
    train.log(a.out, event="finished", mask=mask, step=last, complete=audit["complete"], totals=totals)


def run(a):
    if a.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 required")
    torch.manual_seed(a.seed)
    config = train.draft_config()
    records, val = [index_records(path, config) for path in (a.train, a.val)]
    assert_disjoint(records, val)
    plan = schedule(records, a, config)
    hashes = {k: sha(v) for k, v in dict(base=a.base/"model.safetensors", source=a.init/"model.safetensors",
              source_config=a.init/"config.json", config=ROOT/"configs/draft.yaml", bindings=a.bindings,
              train=a.train, val=a.val, implementation=Path(__file__)).items()}
    origin = source(a, hashes)
    options = {k: v for k, v in vars(a).items() if not isinstance(v, Path) and k not in ("resume", "stop_after")}
    options.update(weighting="dpace", alpha=0.5, selector_objective="ce", selector_only=True)
    identity = dict(options=options, sha256=hashes, source=origin, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
                    schedule_sha256=digest(plan), train_rows=len(records), val_rows=len(val),
                    validation_sha256=digest([(r.id, r.ids_hash, r.supervised, r.lang, r.scenario) for r in val]))
    if a.resume:
        if read(a.out/"run.json") != identity or digest(read(a.out/"schedule.json")) != identity["schedule_sha256"]:
            raise ValueError("changed inputs or schedule on resume")
    else:
        a.out.mkdir(exist_ok=True, parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError("nonempty output, use --resume or a fresh directory")
        train.dump(a.out/"schedule.json", plan)
        train.dump(a.out/"run.json", identity)
    model = train.materialize(a.init, a.bindings, a.backend, a.device).eval().requires_grad_(False)
    initial = {k: t.detach().clone() for k, t in model.candidate_selector.state_dict().items()}
    if set(initial) != set(PARAMETERS):
        raise ValueError("unexpected selector schema")
    identity["initial_tensor_sha256"] = train.fingerprint(model)
    train.dump(a.out/"alignment.json", train.alignment_probe(model, records[0], a.device))
    cache, lookup, metrics = build_cache(a, model, plan, {r.id: r for r in records})
    if (a.out/"cache.json").exists() and read(a.out/"cache.json")["sha256"] != metrics["sha256"]:
        raise ValueError("changed frozen cache on resume")
    train.dump(a.out/"cache.json", metrics)
    train.log(a.out, event="cache", **metrics)
    identity["cache_sha256"] = metrics["sha256"]
    for mask in a.masks:
        run_mask(a, mask, identity, model, initial, plan, val, cache, lookup)


if __name__ == "__main__":
    run(args_for())
