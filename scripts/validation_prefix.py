r"""Replay cached validation streams for several DFlash2 drafts in one process.

    python scripts/validation_prefix.py --out work/prefix --val work/pilot/indices/val.jsonl \
        --bindings work/bindings.safetensors --draft incoai=models/incoai \
        --draft C=work/pilot/runs/C/step-000050/serving --caps 96 128 192
    python scripts/validation_prefix.py --report-only --out work/prefix --caps 64 128

One trace per draft records three 7-bit match masks per anchor, in hexadecimal.
The low bit is proposal 1. Masks correspond to selector, unary top-1 and top-k
coverage, respectively. Recomputing any shorter horizon needs only these traces.
These are fixed-stream greedy proxies. They do not reproduce online teacher
logits, changes to the generated continuation, stochastic sampling or timings.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from common import LOCK, ROOT, atomic_json, read_rows
from continuation_audit import nonsealed
from rank_validation import WEIGHTS
from train_groups import bucket

SLOTS = 7
VECTORS = ("reached", "first_failure", "coverage_miss", "ranking_miss",
           "selector_recovered", "selector_lost_top1")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evaluate_trace(row, cap):
    """The first token is visible at prefill. A final target bonus needs no new verify."""
    tokens = min(row["tokens"], cap)
    trace = bytes.fromhex(row["masks"])
    if tokens < 2 or len(trace) != 3 * (row["tokens"] - 1):
        raise ValueError("expected one mask triple per eligible anchor")
    result = dict(id=row["id"], lang=row["lang"], scenario=row["scenario"], tokens=tokens,
                  bucket=bucket(row["prompt_tokens"] + tokens))
    result.update({k: [0] * SLOTS for k in VECTORS})
    # Replay each path independently. A changed proposal can shift later anchors.
    for which, key in enumerate(("verifies", "unary_verifies", "topk_verifies")):
        pos = checks = 0
        while pos < tokens - 1:
            checks += 1
            bits = trace[3*pos + which]
            hits = 0
            for slot in range(min(SLOTS, tokens-1-pos)):
                flag = 1 << slot
                if which == 0:
                    result["reached"][slot] += 1
                    unary = trace[3*pos + 1] & flag
                    if bits & flag:
                        result["selector_recovered"][slot] += int(not unary)
                    else:
                        result["first_failure"][slot] += 1
                        miss = "ranking_miss" if trace[3*pos + 2] & flag else "coverage_miss"
                        result[miss][slot] += 1
                        result["selector_lost_top1"][slot] += int(bool(unary))
                if not bits & flag:
                    break
                hits += 1
            pos += 1 + hits
        result[key] = checks
        if which == 0:
            # Reproduce the historical SpecForge walk, which also visits a
            # terminal anchor when a bonus landed exactly on the last token.
            result["walk_steps"] = checks + int(pos == tokens - 1)
    return result


def summary(rows):
    totals = {k: sum(row[k] for row in rows) for k in
              ("tokens", "verifies", "unary_verifies", "topk_verifies", "walk_steps")}
    for k in VECTORS:
        totals[k] = list(map(sum, zip(*(r[k] for r in rows), strict=True)))
    n = totals["tokens"]
    return dict(totals, prompts=len(rows), al_proxy=n/totals["verifies"],
                decode_only_proxy=(n-len(rows))/totals["verifies"],
                unary_al_proxy=n/totals["unary_verifies"], topk_al_proxy=n/totals["topk_verifies"],
                walk_proxy=n/totals["walk_steps"])


def paired(rows, ref, draws):
    """Prompt-paired bootstrap within language, retaining the original language weights."""
    strata = defaultdict(list)
    for row, base in zip(rows, ref, strict=True):
        if any(row[k] != base[k] for k in ("id", "lang", "scenario", "tokens", "bucket")):
            raise ValueError("unpaired validation traces")
        strata[row["lang"]].append((base["verifies"], row["verifies"]))
    rng = random.Random(42)
    denom = sum(WEIGHTS[k] for k in strata)

    def ratio(resample):
        value = 0.
        for lang, items in strata.items():
            samples = rng.choices(items, k=len(items)) if resample else items
            a, b = map(sum, zip(*samples))
            value += WEIGHTS[lang] * math.log(a/b)
        return math.exp(value/denom)

    scores = sorted(ratio(True) for _ in range(draws))
    return dict(weighted_ratio=ratio(False), languages=sorted(strata),
                paired_95_interval=[scores[int(q*(draws-1))] for q in (.025, .975)])


def report(traces, caps, reference, draws, wanted=None):
    if reference not in traces:
        raise ValueError("unknown reference")
    common = traces[reference]["shared"]
    for label, data in traces.items():
        if data["shared"] != common or data["rows_sha256"] != digest(data["rows"]):
            raise ValueError(f"different settings or damaged trace for {label}")
        if not data["rows"] or len({r["id"] for r in data["rows"]}) != len(data["rows"]):
            raise ValueError("empty or duplicate validation IDs")
    selected = {k: [r for r in t["rows"] if wanted is None or r["id"] in wanted]
                for k, t in traces.items()}
    ids = [r["id"] for r in selected[reference]]
    if not ids or (wanted is not None and set(ids) != wanted):
        raise ValueError("empty or unknown validation ID subset")
    result = dict(split="validation", reference=reference, shared=common,
                  selected_ids_sha256=digest(ids), selected_rows=len(ids),
                  method="Fixed teacher stream. AL proxy counts visible tokens including prefill "
                         "per simulated verify. walk_proxy keeps the historical terminal-anchor rule. "
                         "topk_al_proxy greedily advances while the label is in the candidate set. "
                         "Slot counters use only reached positions on the selector walk.",
                  interval="Paired prompt bootstrap within language, seed 42, no selection correction.",
                  weights=WEIGHTS, draws=draws, drafts={k: v["draft"] for k, v in traces.items()}, caps={})
    for cap in caps:
        scores = {k: [evaluate_trace(row, cap) for row in rows] for k, rows in selected.items()}
        result["caps"][str(cap)] = group = {}
        for label, rows in scores.items():
            cells = defaultdict(list)
            for r in rows:
                lang, ctx = r["lang"], r["bucket"]
                keys = ["all", lang, "context:"+ctx, lang+"/context:"+ctx]
                if ctx != "le4096":
                    keys.extend(("context:long", lang+"/context:long"))
                for key in keys:
                    cells[key].append(r)
            group[label] = dict(groups={k: summary(rs) for k, rs in cells.items()},
                                **paired(rows, scores[reference], draws))
    return result


def trace_row(model, row, batch, chunk):
    """Use the same full padded-free sequence, chunking and selector as validation.replay."""
    import torch
    from specforge.algorithms.objectives.inputs import prepare_blocks

    config = model.config.draft
    spec = config.spec_config
    width = spec.protocol.num_model_slots
    if width != SLOTS + 1:
        raise ValueError("expected the eight-slot DFlash2 protocol")
    first = row.length - row.supervised
    device = batch["input_ids"].device
    flags = (1 << torch.arange(SLOTS, device=device)).view(1, SLOTS, 1)
    masks, finite = [], []
    for anchors in torch.arange(first, row.length-1, device=device).split(chunk):
        local = dict(batch, anchors=anchors[None],
                     anchor_keep=torch.ones_like(anchors[None], dtype=torch.bool))
        blocks = prepare_blocks(config, local)
        out = model(blocks.input_ids, batch["hidden_states"], blocks.layer_inputs, output_logits=False)
        hidden = out.hidden_states.reshape(len(anchors), width, -1)[:, 1:]
        values, ids = model.compute_logits(hidden).topk(spec.selector_top_k, dim=-1)
        finite.append(torch.isfinite(values).all())
        selected = model.candidate_selector.greedy_path(
            candidate_ids=ids, unary_logits=values, hidden_states=hidden,
            anchor_token_ids=blocks.input_ids.view(-1, width)[:, 0])
        labels, keep = blocks.labels[0, :, 1:], blocks.weights[0, :, 1:].bool()
        hits = torch.stack((selected == labels, ids[..., 0] == labels,
                            (ids == labels[..., None]).any(-1)), dim=-1)
        masks.append(((hits & keep[..., None]) * flags).sum(1).to(torch.uint8))
    if not torch.stack(finite).all():
        raise RuntimeError(f"nonfinite draft scores for {row.id}")
    return dict(id=row.id, lang=row.lang, scenario=row.scenario, prompt_tokens=first,
                tokens=row.supervised, masks=torch.cat(masks).cpu().numpy().tobytes().hex())


def capture(a):
    import torch
    from convert import draft_config, from_serving, sha
    from fetch import valid
    from train import materialize
    from train_data import cpu_batch, index_records, to_device

    index = nonsealed(a.val)
    for entry in read_rows(index):
        nonsealed(index.parent / entry["path"])
    records = index_records(index, draft_config())
    if a.ids is not None:
        records = [r for r in records if r.id in a.ids]
        if not records or len(records) != len(a.ids):
            raise ValueError("empty or unknown validation ID subset")
    if not valid(a.base/"config.json", LOCK["original"]["files"]["config.json"]):
        raise ValueError("expected the pinned original serving config")
    config = json.loads((a.base/"config.json").read_text())
    config.setdefault("quantization_config", None)
    shared = dict(schema=1, chunk=a.chunk, backend="sdpa", torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
                  script_sha256=sha(Path(__file__)), index_sha256=sha(index),
                  validation_sha256=digest([(r.id, r.ids_hash, r.supervised, r.lang, r.scenario)
                                            for r in records]),
                  bindings_sha256=sha(a.bindings), draft_schema_sha256=sha(ROOT/"configs/draft.yaml"))
    pending, traces = {}, {}
    for item in a.draft:
        name, sep, source = item.partition("=")
        if (not sep or not source or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", name)
                or name in pending or name in traces):
            raise ValueError(f"invalid or duplicate draft label {name!r}")
        folder = Path(source)
        actual = json.loads((folder/"config.json").read_text())
        actual.setdefault("quantization_config", None)
        if actual != config:
            raise ValueError(f"unsupported draft config for {name}")
        identity = dict(weights_sha256=sha(folder/"model.safetensors"), config_sha256=sha(folder/"config.json"))
        if name in LOCK and identity["weights_sha256"] != LOCK[name]["files"].get("model.safetensors", {}).get("sha256"):
            raise ValueError(f"mismatched locked draft {name}")
        path = a.out / f"{name}.trace.json"
        if path.exists():
            data = json.loads(path.read_text())
            if data["shared"] != shared or data["draft"] != identity or digest(data["rows"]) != data["rows_sha256"]:
                raise ValueError(f"stale or damaged trace for {name}")
            traces[name] = data
        else:
            pending[name] = folder, identity, path

    model, cache = None, {}
    budget = a.cache_mib << 20
    with torch.no_grad():
        for name, (folder, identity, path) in pending.items():
            start = time.monotonic()
            if model is None:
                model = materialize(folder, a.bindings, "sdpa", a.device).eval()
                if a.device == "cuda":
                    budget = min(budget, torch.cuda.mem_get_info()[0] // 2)
            else:
                # The two bound teacher tables are excluded from state_dict.
                model.load_state_dict(from_serving(folder, backend="sdpa").state_dict(), strict=True)
            rows = []
            for r in records:
                batch = cache.get(r.id)
                if batch is None:
                    batch = to_device(cpu_batch([r]), a.device)
                    size = sum(t.numel()*t.element_size() for t in batch.values())
                    if size <= budget:
                        cache[r.id] = batch
                        budget -= size
                rows.append(trace_row(model, r, batch, a.chunk))
            traces[name] = dict(shared=shared, draft=identity, rows=rows, rows_sha256=digest(rows))
            atomic_json(path, traces[name])
            print(f"{name}  {len(rows)} rows  {len(cache)} cached  {time.monotonic()-start:.2f}s", flush=True)
    return traces


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val", type=Path)
    p.add_argument("--bindings", type=Path)
    p.add_argument("--base", type=Path, default=Path("models/original"))
    p.add_argument("--draft", action="append", metavar="NAME=DIR")
    p.add_argument("--reference", help="Defaults to incoai when present, otherwise the first label sorted by name")
    p.add_argument("--caps", type=int, nargs="+", default=[96, 128, 192])
    p.add_argument("--ids", help="Comma-separated validation IDs or @file, also usable on saved traces")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--cache-mib", type=int, default=8192, help="Resident validation feature budget, 0 streams")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--report-only", action="store_true", help="Read existing traces on CPU with no PyTorch import")
    a = p.parse_args(argv)
    if min(a.caps) < 2 or a.chunk < 1 or a.cache_mib < 0 or a.draws < 100:
        p.error("caps >=2, chunk >=1, nonnegative cache and draws >=100 required")
    if a.ids is not None:
        values = (nonsealed(Path(a.ids[1:])).read_text().splitlines()
                  if a.ids.startswith("@") else a.ids.split(","))
        a.ids = {s.strip() for s in values if s.strip()}
        if not a.ids:
            p.error("empty ID subset")
    if a.report_only:
        if a.draft or a.val or a.bindings:
            p.error("--report-only reads all traces from --out and takes no capture inputs")
        traces = {f.name.removesuffix(".trace.json"): json.loads(f.read_text())
                  for f in sorted(a.out.glob("*.trace.json"))}
        if not traces:
            p.error("no saved validation traces")
    else:
        if not (a.val and a.bindings and a.draft):
            p.error("capture needs --val, --bindings and one or more --draft NAME=DIR")
        a.out.mkdir(parents=True, exist_ok=True)
        traces = capture(a)
    ref = a.reference or ("incoai" if "incoai" in traces else min(traces))
    result = report(traces, a.caps, ref, a.draws, a.ids)
    suffix = "-" + result["selected_ids_sha256"][:12] if a.ids is not None else ""
    path = a.out / ("report-" + "-".join(map(str, a.caps)) + suffix + ".json")
    atomic_json(path, result)
    print(path)
    print("cap draft   weighted  paired95              all      zh    unary   top-k  old-walk")
    for cap, scores in result["caps"].items():
        for name, entry in sorted(scores.items(), key=lambda item: -item[1]["weighted_ratio"]):
            g = entry["groups"]["all"]
            zh = entry["groups"].get("zh", {}).get("al_proxy", float("nan"))
            lo, hi = entry["paired_95_interval"]
            print(f"{cap} {name:<10} {entry['weighted_ratio']:.5f} [{lo:.5f},{hi:.5f}] "
                  f"{g['al_proxy']:.4f} {zh:.4f} {g['unary_al_proxy']:.4f} "
                  f"{g['topk_al_proxy']:.4f} {g['walk_proxy']:.4f}")


if __name__ == "__main__":
    main()
