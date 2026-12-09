"""Single-GPU DFlash2 fine-tuning on frozen, token-aligned SpecForge features."""
import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.export.to_sglang import export_to_sglang
from specforge.optimizer import BF16Optimizer

from common import LOCK
from convert import EXPECTED, ROOT, draft_config, from_serving, sha, verify
from train_data import LANGS, assert_disjoint, cpu_batch, holdout_records, index_records, parse_mix, to_device
from train_schedule import batches, digest, schedule, summarize
from validation import validate


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "bindings", "out", "train", "val", "init"):
        p.add_argument("--" + name, type=Path, required=name in ("base", "bindings", "out"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Exactly 16 training rows, 10 updates")
    mode.add_argument("--evaluate", action="store_true", help="Replay --val on --init or --base only")
    mode.add_argument("--arm", choices=("A", "B", "C"),
                      help="A original short, B IncoAI short, C IncoAI mixed context")
    mode.add_argument("--profile-32k", action="store_true",
                      help="One long training example for 1-2 optimizer updates, no candidate")
    p.add_argument("--resume", action="store_true", help="Restore this run's rolling last.pt")
    p.add_argument("--defer-validation", action="store_true", default=argparse.SUPPRESS,
                   help="Check --val as a holdout ledger only. Replay exported weights separately.")
    p.add_argument("--steps", type=int, help="Defaults to 500 outside controlled arms and profiles")
    p.add_argument("--anchor-budget", type=int, help="Exact effective training anchors for a controlled arm")
    p.add_argument("--stop-after", type=int, help="Save and exit early, keeping the original schedule")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-padded-tokens", type=int, default=32768,
                   help="Max padded tokens per microbatch, with at least one untruncated row")
    p.add_argument("--anchors", type=int, default=48, help="Sampled blocks per example")
    p.add_argument("--anchor-prefix", type=int, default=argparse.SUPPRESS, metavar="N",
                   help="Cycle through the first N eligible assistant anchors without replacement. "
                        "Keep the entire sequence and all successor labels.")
    p.add_argument("--chunk", type=int, default=64, help="Projection and replay blocks per chunk")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--selector", type=float, default=1.0, help="Covered-candidate CE coefficient")
    p.add_argument("--contiguous-anchors", action="store_true", default=argparse.SUPPRESS,
                   help="Draw a contiguous window of eligible anchor positions per visited response")
    p.add_argument("--verify-cost-weight", type=float, default=argparse.SUPPRESS,
                   help="Add expected verification calls per token across a contiguous response window")
    p.add_argument("--prefix-objective", type=float, default=argparse.SUPPRESS, metavar="WEIGHT",
                   help="Add a differentiable selector prefix loss, T=0.5 with double credit on "
                        "the first two draft positions. Default 0 leaves the original recipe intact.")
    p.add_argument("--objective", choices=("ce", "kl"), default=argparse.SUPPRESS,
                   help="Token loss, default ce. kl requires verified teacher head states.")
    p.add_argument("--selector-objective", choices=("ce", "kl"), default=argparse.SUPPRESS,
                   help="Loss within the covered candidate set. kl uses the teacher restricted to that set.")
    p.add_argument("--teacher-temperature", type=float, default=argparse.SUPPRESS,
                   help="Divide only the frozen teacher scores by this value before KL, default 1.")
    p.add_argument("--weighting", choices=("dpace", "uniform"), default="dpace")
    p.add_argument("--mix", type=parse_mix,
                   help="Supervised token weights zh,ja,ko,en,code. Applied within each context bucket for arm C.")
    p.add_argument("--checkpoint-loss", action="store_true", help="Recompute projections in backward")
    p.add_argument("--backend", choices=("sdpa", "eager", "flex_attention"), default="sdpa")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args(argv)
    if hasattr(a, "verify_cost_weight"):
        if (not math.isfinite(a.verify_cost_weight) or a.verify_cost_weight <= 0
                or not hasattr(a, "contiguous_anchors") or a.selector <= 0
                or hasattr(a, "prefix_objective") or a.chunk < a.batch * a.anchors):
            p.error("verify cost requires a positive coefficient, contiguous anchors, an active "
                    "selector and one loss chunk covering all windows; disable the prefix loss")
    if hasattr(a, "contiguous_anchors") and (a.evaluate or hasattr(a, "anchor_prefix")):
        p.error("contiguous anchors require training without --anchor-prefix")
    if hasattr(a, "prefix_objective"):
        if not math.isfinite(a.prefix_objective) or a.prefix_objective < 0:
            p.error("--prefix-objective needs a finite nonnegative weight")
        if a.prefix_objective == 0:
            del a.prefix_objective
        elif a.evaluate or a.selector <= 0:
            p.error("--prefix-objective requires training with an active selector")
    if hasattr(a, "defer_validation") and (not a.arm or not a.val):
        p.error("--defer-validation requires a controlled training arm and --val index")
    if hasattr(a, "teacher_temperature") and (not needs_teacher(a) or a.evaluate
            or not math.isfinite(a.teacher_temperature) or a.teacher_temperature <= 0):
        p.error("--teacher-temperature needs a KL training term and a finite positive value")
    if min(a.batch, a.anchors, a.chunk, a.save_every, a.max_padded_tokens) < 1:
        p.error("counts must be positive")
    if hasattr(a, "anchor_prefix") and (a.anchor_prefix < 1 or a.evaluate):
        p.error("--anchor-prefix requires training and a positive count")
    if a.arm:
        if not a.anchor_budget or a.anchor_budget < 1 or a.steps is not None:
            p.error("controlled arms take --anchor-budget instead of --steps")
        if a.mix and a.arm != "C":
            p.error("the initialization comparison fixes language weights for A and B")
        if (a.arm == "A") == bool(a.init):
            p.error("A uses --base directly, B/C require --init with the locked IncoAI draft")
        a.steps = math.ceil(a.anchor_budget / (a.anchors * a.batch))
    elif a.anchor_budget is not None:
        p.error("--anchor-budget needs --arm A, B or C")
    if a.profile_32k:
        a.steps = 2 if a.steps is None else a.steps
        a.batch, a.warmup = 1, 0.0
        if a.steps not in (1, 2) or a.val or a.resume or a.stop_after or a.mix:
            p.error("profile takes 1 or 2 steps, a single --train row and no validation or resume")
    if a.steps is None:
        a.steps = 500
    if a.smoke:
        a.steps, a.save_every = 10, 5
        if a.mix or a.batch * a.steps < 16:
            p.error("smoke needs at least 16 visits and no resampling")
    if a.evaluate:
        if not a.val or a.train or a.resume:
            p.error("evaluation takes --val and no --train or --resume")
    elif not a.train or (not a.smoke and not a.profile_32k and not a.val):
        p.error("training requires --train and, outside smoke, --val")
    if a.steps < 1:
        p.error("counts must be positive")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must be in [1,steps]")
    if not (0 < a.lr and 0 <= a.warmup < 1 and 0 < a.clip and 0 <= a.selector
            and all(map(math.isfinite, (a.lr, a.clip, a.selector)))):
        p.error("invalid optimizer or loss hyperparameters")
    return a


def dump(path, obj):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def log(out, **row):
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    with (out / "progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def materialize(path, bindings, backend, device):
    model = from_serving(path, backend=backend)
    # The two bound tables are deliberately absent from the draft's state_dict.
    for name in model.config.draft.target_bindings:
        getattr(model, name).to_empty(device=device)
    model.to(device=device)
    with safe_open(bindings, framework="pt", device="cpu") as f:
        for name in model.config.draft.target_bindings:
            table = getattr(model, name)
            source = f.get_tensor(name)
            if source.dtype != torch.bfloat16 or table.weight.requires_grad:
                raise ValueError(f"expected frozen BF16 {name}")
            table.load_target_weight(source)
            table.bound_weight()
    return model


@torch.no_grad()
def alignment_probe(model, row, device):
    """A change at A or later must never alter the draft block anchored at A."""
    batch = to_device(cpu_batch([row]), device)
    anchor = row.length - row.supervised
    if not 0 < anchor < row.length - 1:
        raise ValueError("probe needs a nonempty prompt and at least two response tokens")
    config = model.config.draft
    width = config.spec_config.protocol.num_model_slots
    batch["anchors"] = torch.tensor([[anchor]], device=device)
    batch["anchor_keep"] = torch.ones((1, 1), device=device, dtype=torch.bool)
    blocks = prepare_blocks(config, batch)
    ids = batch["input_ids"]
    visible = min(width, row.supervised)
    if not (torch.equal(blocks.input_ids[:, :1], ids[:, anchor:anchor+1])
            and (blocks.input_ids[:, 1:] == config.spec_config.target_features.mask_token_id).all()
            and torch.equal(blocks.labels[0, 0, :visible], ids[0, anchor:anchor+visible])
            and torch.equal(blocks.predecessors[0, 0, 1:visible], ids[0, anchor:anchor+visible-1])
            and not blocks.weights[0, 0, 0] and blocks.weights.sum() == visible - 1):
        raise RuntimeError("SpecForge block alignment mismatch")

    def forward(features):
        return model(blocks.input_ids, features, blocks.layer_inputs, output_logits=False).hidden_states

    previous = model.training
    model.eval()
    features = batch["hidden_states"]
    before = forward(features)
    changed = features.clone()
    changed[:, anchor:] = 1.25
    after = forward(changed)
    without_prefix = forward(torch.zeros_like(features))
    model.train(previous)
    if not torch.equal(before, after) or not torch.isfinite(before).all():
        raise RuntimeError("non-finite block output or future target states changed the draft")
    if torch.equal(before, without_prefix):
        raise RuntimeError("draft ignored all available prefix states")
    return dict(id=row.id, anchor=anchor, visible_context_end_exclusive=anchor,
                target_layer_ids=list(config.spec_config.target_features.target_layer_ids),
                slots=width, supervised_slots=visible-1, future_max_abs_diff=0.0,
                prefix_max_abs_diff=(before.float() - without_prefix.float()).abs().max().item())


def needs_teacher(a):
    return "kl" in (getattr(a, "objective", "ce"), getattr(a, "selector_objective", "ce"))


class TemperatureHead(torch.nn.Module):
    """Transform the target distribution after native projection, leaving draft scores unchanged."""
    def __init__(self, head, temperature):
        super().__init__()
        self.head = head
        self.temperature = temperature

    @property
    def weight(self):
        return self.head.weight

    def forward(self, hidden):
        return self.head(hidden) / self.temperature


def runtime_for(model, a):
    objective = getattr(a, "objective", "ce")
    selector = {"kind": getattr(a, "selector_objective", "ce"), "coefficient": a.selector}
    head = model.lm_head if needs_teacher(a) else None
    if head is not None and getattr(a, "teacher_temperature", 1.) != 1.:
        head = TemperatureHead(head, a.teacher_temperature)
    runtime = build_objective_model(
        model, name="dflash2", options={"num_anchors": a.anchors},
        target_head=head,
        loss={"terms": {"token": {"kind": objective}, "selector": selector},
              "execution": {"chunk_size": a.chunk, "checkpoint": a.checkpoint_loss}},
        weighting={"kind": a.weighting}, attention_backend=a.backend,
        anchor_sampling="host", anchor_seed=a.seed,
    )
    if hasattr(a, "prefix_objective"):
        from prefix_objective import PrefixObjective
        runtime.objective = PrefixObjective(runtime.objective, a.prefix_objective)
    if hasattr(a, "verify_cost_weight"):
        from verify_cost import VerificationObjective
        runtime.objective = VerificationObjective(runtime.objective, a.verify_cost_weight)
    return runtime


def snapshot(out, step, identity, model, opt, totals):
    """Atomic, rolling recovery state includes FP32 masters, scheduler and RNG."""
    state = dict(step=step, identity=identity, model=model.state_dict(), optimizer=opt.state_dict(),
                 totals=dict(totals), cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None)
    path = out/"last.pt.tmp"
    torch.save(state, path)
    os.replace(path, out/"last.pt")


def recover(out, identity, model, opt):
    state = torch.load(out/"last.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["identity"] != identity:
        raise ValueError("checkpoint identity mismatch")
    model.load_state_dict(state["model"], strict=True)
    # SpecForge's optimizer restore logs via dist.get_rank(), even for one GPU.
    # A local HashStore avoids network rendezvous or port conflicts.
    local = not dist.is_initialized()
    if local:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        opt.load_state_dict(state["optimizer"])
    finally:
        if local:
            dist.destroy_process_group()
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], Counter(state["totals"])


def save_candidate(a, step, model, val, initial):
    target = a.out / f"step-{step:06d}"
    trained = fingerprint(model)
    if trained == initial:
        raise RuntimeError("no change in trained BF16 weights")
    # A completed checkpoint can outlive an interrupted recovery-state write.
    if target.exists():
        audit = verify(a.base/"config.json", target/"serving", model)
        if val and not (target/"validation.json").is_file():
            raise ValueError(f"incomplete candidate: {target}")
        return audit
    with tempfile.TemporaryDirectory(dir=a.out, prefix=".export-") as tmp:
        stage = Path(tmp)/"candidate"
        stage.mkdir()
        model.save_pretrained(Path(tmp)/"canonical")
        export_to_sglang(Path(tmp)/"canonical", stage/"serving")
        audit = verify(a.base/"config.json", stage/"serving", model)
        audit.update(initial_tensor_sha256=initial, trained_tensor_sha256=trained)
        dump(stage/"roundtrip.json", audit)
        if val:
            scores = validate(model, val, a.device, a.chunk)
            dump(stage/"validation.json", scores)
            log(a.out, event="validation", step=step, **scores["pooled"],
                by_lang={k: v["walk_proxy"] for k, v in scores["groups"].items() if k in LANGS},
                by_context={k: v["walk_proxy"] for k, v in scores["groups"].items()
                            if k.startswith("context:") or k.startswith("zh/context:")})
        os.replace(stage, target)
    return audit


def fingerprint(model):
    """Hash live trainable storage without relying on safetensors header order."""
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def update_once(a, runtime, opt, step, update, records):
    """Pool SpecForge's raw loss numerators and divide by the joint denominator."""
    gpu = a.device == "cuda"
    timers = []
    numerator = denominator = accepted = chains = 0
    prefix_metrics = {}
    parts = list(batches(update, a))
    padded = 0
    now = time.monotonic()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    for part in parts:
        batch = cpu_batch([records[r["id"]] for r in part])
        padded += batch["input_ids"].numel()
        width = max(len(r["anchors"]) for r in part)
        positions = torch.zeros((len(part), width), dtype=torch.long)
        keep = torch.zeros_like(positions, dtype=torch.bool)
        for i, visit in enumerate(part):
            n = len(visit["anchors"])
            positions[i, :n] = torch.tensor(visit["anchors"])
            keep[i, :n] = True
        batch.update(anchors=positions, anchor_keep=keep)
        if gpu:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            timers.append((start, end))
            start.record()
        batch = to_device(batch, a.device)
        result = runtime(batch, step=step-1, total_steps=a.steps, collect_detailed_metrics=False)
        if result.terms:
            raise RuntimeError("expected DFlash2 shared token reduction")
        result.numerator.backward()
        numerator += result.numerator.detach()
        denominator += result.denominator.detach()
        hits, active = result.ratios["accepted_draft_tokens"]
        accepted += hits.detach()
        chains += active.detach()
        if hasattr(a, "prefix_objective"):
            for key in ("prefix_loss", "prefix_hit_1", "prefix_hit_2"):
                pair = torch.stack(result.ratios[key]).detach()
                prefix_metrics[key] = prefix_metrics.get(key, 0) + pair
        if hasattr(a, "verify_cost_weight"):
            pair = torch.stack(result.ratios["window_cost"]).detach()
            prefix_metrics["window_cost"] = prefix_metrics.get("window_cost", 0) + pair
        del result, batch
        if gpu:
            end.record()
    expected = sum(len(r["anchors"]) for r in update)
    if int(chains) != expected:
        raise RuntimeError(f"step {step}: expected {expected} eligible chains, got {int(chains)}")
    loss = numerator / denominator
    if not torch.isfinite(loss):
        raise FloatingPointError(f"nonfinite loss at step {step}")
    if gpu:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timers.append((start, end))
        start.record()
    torch._foreach_mul_([p.grad for p in opt.model_params if p.grad is not None],
                        denominator.reciprocal())
    lr = opt.get_learning_rate()
    norm = float(opt.step(loss_denominator=denominator))
    if gpu:
        end.record()
        torch.cuda.synchronize()
    if not 0 < norm < math.inf:
        raise FloatingPointError(f"invalid gradient at step {step}")
    extra = {}
    if prefix_metrics:
        for name, (total, count) in zip(prefix_metrics, torch.stack(list(prefix_metrics.values())).tolist()):
            extra[name] = total / count if count else None
            if name != "prefix_loss":
                extra[name + "_counts"] = [int(total), int(count)]
    return dict(**extra, loss=float(loss), lr=lr, grad_norm=norm, sampled_prefix_proxy=1 + float(accepted / chains),
                anchors=int(chains), microbatches=len(parts), padded_tokens=padded,
                input_tokens=sum(r["input_tokens"] for r in update),
                prompt_tokens=sum(r["prompt_tokens"] for r in update),
                prediction_slots=sum(r["prediction_slots"] for r in update),
                assistant_tokens=sum(r["supervised_tokens"] for r in update),
                seconds=time.monotonic() - now,
                cuda_event_seconds=sum(s.elapsed_time(e) for s, e in timers) / 1000 if gpu else None,
                peak_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None)


def run(a, *, schedule_fn=schedule):
    if a.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 is required for production training")
    torch.manual_seed(a.seed)
    config = draft_config()
    bindings_sha = sha(a.bindings)
    train = (index_records(a.train, config, soft=needs_teacher(a),
                           bindings_sha256=bindings_sha) if a.train else [])
    deferred = getattr(a, "defer_validation", False)
    holdout = (holdout_records(a.val) if deferred else index_records(a.val, config)) if a.val else []
    assert_disjoint(train, holdout)
    val = [] if deferred else holdout
    if a.smoke and len(train) != 16:
        raise ValueError("--smoke requires exactly 16 distinct records")
    if a.profile_32k and (len(train) != 1 or not 16384 < train[0].length <= 32768):
        raise ValueError("--profile-32k needs one full example with 16385..32768 actual tokens")
    if sha(a.base/"model.safetensors") != EXPECTED:
        raise ValueError("base draft is not the pinned RadixArk artifact")
    if a.arm in ("B", "C") or (a.profile_32k and a.init):
        if (sha(a.init/"model.safetensors") != LOCK["incoai"]["files"]["model.safetensors"]["sha256"]
                or json.loads((a.init/"config.json").read_text()) != json.loads((a.base/"config.json").read_text())):
            raise ValueError("expected the pinned IncoAI initialization with the same serving config")
    plan = schedule_fn(train, a, config) if train else []
    options = {k: v for k, v in vars(a).items()
               if k not in ("stop_after", "resume", "train", "val", "init", "out", "bindings", "base")}
    files = {"base": a.base/"model.safetensors", "config": ROOT/"configs/draft.yaml",
             "train": a.train, "val": a.val,
             "init": a.init/"model.safetensors" if a.init else None}
    if hasattr(a, "prefix_objective"):
        files["prefix_objective"] = ROOT / "scripts/prefix_objective.py"
    if hasattr(a, "contiguous_anchors"):
        files["verify_cost"] = ROOT / "scripts/verify_cost.py"
        files["schedule"] = ROOT / "scripts/train_schedule.py"
    identity = dict(options=options, sha256={"bindings": bindings_sha,
                    **{k: sha(v) for k,v in files.items() if v is not None}},
                    torch=str(torch.__version__), train_rows=len(train), val_rows=len(val),
                    schedule_sha256=digest(plan),
                    control_sha256=digest({k:v for k,v in options.items() if k != "arm"}),
                    validation_sha256=digest([(r.id, r.ids_hash, r.supervised, r.lang, r.scenario) for r in holdout]))
    if deferred:
        identity["deferred_validation_rows"] = len(holdout)
    if a.resume:
        if (json.loads((a.out/"run.json").read_text()) != identity
                or digest(json.loads((a.out/"schedule.json").read_text())) != identity["schedule_sha256"]):
            raise ValueError("refusing resume with changed inputs or training settings")
    else:
        a.out.mkdir(exist_ok=True, parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError(f"nonempty output: {a.out} (use --resume or a fresh directory)")
        dump(a.out/"run.json", identity)
        if plan:
            dump(a.out/"schedule.json", plan)
            dump(a.out/"planned.json", summarize(plan))
    model = materialize(a.init or a.base, a.bindings, a.backend, a.device)
    probe = alignment_probe(model, (train or val)[0], a.device)
    dump(a.out/"alignment.json", probe)
    log(a.out, event="alignment", **probe)
    if a.evaluate:
        scores = validate(model, val, a.device, a.chunk)
        dump(a.out/"validation.json", scores)
        log(a.out, event="validation", step=0, **scores["pooled"])
        return

    before = fingerprint(model)
    runtime = runtime_for(model, a)
    runtime.train()
    opt = BF16Optimizer(runtime, lr=a.lr, total_steps=a.steps, warmup_ratio=a.warmup,
                        max_grad_norm=a.clip, weight_decay=0.0)
    start, totals = recover(a.out, identity, model, opt) if a.resume else (0, Counter())
    if a.smoke and not a.resume:
        dump(a.out/"before.json", validate(model, train[:1], a.device, a.chunk))
    stop = a.stop_after or a.steps
    if stop < start:
        raise ValueError("checkpoint is past requested stopping step")
    records = {r.id:r for r in train}
    profile_steps = []
    log(a.out, event="start", start=start, stop=stop, trainable=sum(p.numel() for p in opt.model_params),
        device=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        arm=a.arm, anchor_budget=a.anchor_budget, schedule_sha256=identity["schedule_sha256"])
    t0 = time.monotonic()
    for step in range(start + 1, stop + 1):
        update = plan[step-1]
        measured = update_once(a, runtime, opt, step, update, records)
        for r in update:
            totals[r["lang"]] += r["supervised_tokens"]
        for key in ("anchors", "input_tokens", "assistant_tokens", "prediction_slots", "seconds",
                    "cuda_event_seconds", "padded_tokens"):
            totals[key] += measured[key] or 0
        for key in ("peak_bytes", "peak_reserved_bytes"):
            totals[key] = max(totals[key], measured[key] or 0)
        log(a.out, event="train", step=step, **measured, examples=[r["id"] for r in update],
            supervised_tokens={k:totals[k] for k in LANGS}, cumulative_anchors=totals["anchors"],
            source_tok_s=measured["assistant_tokens"]/measured["seconds"])
        if a.profile_32k:
            profile_steps.append(measured)
            continue
        if step % a.save_every == 0 or step == stop:
            snapshot(a.out, step, identity, model, opt, totals)
            log(a.out, event="saved", step=step, kernels=runtime.kernel_record())
            audit = save_candidate(a, step, model, val, before)
            log(a.out, event="export", step=step, **audit)
    if a.profile_32k:
        after = fingerprint(model)
        dump(a.out/"profile.json", dict(candidate=False, id=train[0].id, input_tokens=train[0].length,
                                       optimizer_steps=stop, before_sha256=before, after_sha256=after,
                                       updated=after != before, measurements=profile_steps))
        if before == after:
            raise RuntimeError("profile did not update any BF16 weights")
    if start and start == stop and not (a.out / f"step-{start:06d}").exists():
        log(a.out, event="export", step=start, **save_candidate(a, start, model, val, before))
    if a.smoke and stop == 10:
        # Exercise the reloaded serving weights, including the two target bindings.
        original = validate(model, train[:1], a.device, a.chunk)
        restored = materialize(a.out/"step-000010"/"serving", a.bindings, a.backend, a.device)
        reloaded = validate(restored, train[:1], a.device, a.chunk)
        if reloaded != original:
            raise RuntimeError("reloaded model disagrees on the smoke replay")
        dump(a.out/"reloaded.json", reloaded)
    actual = summarize(plan[:stop])
    if (actual["all"]["anchors"] != totals["anchors"] or
            (a.arm and stop == a.steps and totals["anchors"] != a.anchor_budget)):
        raise RuntimeError("actual and planned anchor counts disagree")
    dump(a.out/"audit.json", dict(complete=stop == a.steps, step=stop, totals=dict(totals),
                                  groups=actual, schedule_sha256=identity["schedule_sha256"]))
    if hasattr(a, "anchor_prefix"):
        from train_prefix import audit_run
        dump(a.out/"prefix-coverage.json", audit_run(a.out))
    log(a.out, event="finished", step=stop, complete=stop == a.steps, elapsed=time.monotonic()-t0,
        supervised_tokens={k: totals[k] for k in LANGS}, totals=dict(totals))


if __name__ == "__main__":
    run(args_for())
