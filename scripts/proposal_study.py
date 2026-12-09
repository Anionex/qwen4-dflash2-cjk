"""Chinese validation only. Counterfactual proposal trees and variable verification width."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from common import ROOT, atomic_json
from continuation_audit import nonsealed
from validation_prefix import digest, trace_row


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def policies(record):
    # A four-row verification consumes the anchor and at most three proposals.
    main, leaf7, leaf9, tree7, tree9, tree11, confidence = record
    yield "chain8", main, 8
    yield "chain4", min(main, 3), 4
    for threshold in (0.05, 0.10, 0.25, 0.50):
        short = confidence < threshold
        yield f"adaptive-{threshold:.2f}", min(main, 3) if short else main, 4 if short else 8
    yield "leaves8", leaf7, 8
    yield "leaves10", leaf9, 10
    yield "tree8", tree7, 8
    yield "tree10", tree9, 10
    yield "tree12", tree11, 12


def summarize(rows, cap=128):
    """The continuation is pinned. A different block end changes the next anchor."""
    counts = {}
    for row in rows:
        n = min(row["tokens"], cap)
        require(len(row["anchors"]) == row["tokens"]-1 and n > 1, "missing anchors")
        choices = [dict((k, (h, w)) for k, h, w in policies(a)) for a in row["anchors"][:n-1]]
        for name in choices[0]:
            acc = counts.setdefault(name, Counter())
            acc["tokens"] += n
            cursor = 0
            while cursor < n-1:
                hits, width = choices[cursor][name]
                require(0 <= hits < width and hits <= 7, "illegal prefix length")
                acc["calls"] += 1
                acc["rows"] += width
                acc["short_calls"] += int(width == 4)
                cursor += 1 + hits
    base = counts["chain8"]["calls"]
    for item in counts.values():
        item["al_proxy"] = item["tokens"]/item["calls"]
        item["equal_cost_ratio"] = base/item["calls"]
        if item["short_calls"]:
            item["break_even_short_call_ratio"] = 1 + (base-item["calls"])/item["short_calls"]
    return dict(counts)


class Forks:
    """Rerank on the actual predecessor for each of four choices at positions 1–2."""
    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.compute_logits = model.compute_logits
        self.candidate_selector = self
        self.history = []

    def __call__(self, *a, **kw):
        return self.model(*a, **kw)

    def greedy_path(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        import torch
        selector = self.model.candidate_selector
        walks = []
        for left, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
            prev = anchor_token_ids
            path, probs = [], []
            for i in range(7):
                ids = candidate_ids[:, i]
                scores = selector.score_candidates(candidate_ids=ids, unary_logits=unary_logits[:, i],
                                                  hidden_states=hidden_states[:, i], predecessor_ids=prev)
                best = scores.argmax(-1, keepdim=True)
                if (i == 0 and left) or (i == 1 and right):
                    best = scores.scatter(1, best, -math.inf).argmax(-1, keepdim=True)
                prev = ids.gather(1, best).squeeze(1)
                path.append(prev)
                probs.append(scores.float().softmax(-1).gather(1, best).squeeze(1))
            walks.append((torch.stack(path, -1), torch.stack(probs, -1).cumprod(-1)))
        self.history.append(tuple(torch.stack(group, 1) for group in zip(*walks)))
        return walks[0][0]


def anchor_stats(paths, masses, truth):
    """Select nodes using scores only, then compare each entire prefix to the labels."""
    nodes = {}
    for path, mass in zip(paths, masses, strict=True):
        for length, value in enumerate(mass, 1):
            require(math.isfinite(value) and 0 <= value <= 1, "bad selector confidence")
            nodes.setdefault(tuple(path[:length]), value)
    # Shorter prefixes win mass ties. Stable insertion order honors selector tie breaking.
    order = sorted(nodes, key=lambda prefix: (-nodes[prefix], len(prefix)))
    for i, prefix in enumerate(order):
        require(len(prefix) == 1 or prefix[:-1] in order[:i], "disconnected tree")
    primary = [tuple(paths[0][:i]) for i in range(1, 8)]
    leaves = [tuple(paths[2][:1]), tuple(paths[1][:2])]
    truth = tuple(truth)

    def longest(branches):
        return max((len(p) for p in branches if truth[:len(p)] == p), default=0)

    return [longest(primary), longest(primary[:5]+leaves), longest(primary+leaves),
            *(longest(order[:k]) for k in (7, 9, 11)), masses[0][3]]


def collect(a):
    import torch
    from convert import draft_config, sha
    from train import materialize
    from train_data import cpu_batch, index_records, to_device

    index, reference = nonsealed(a.val), nonsealed(a.reference)
    ref = json.loads(reference.read_bytes())
    meta = ref["shared"]
    require(ref["rows_sha256"] == digest(ref["rows"]) and len(ref["rows"]) == 98
            and meta["index_sha256"] == sha(index) and meta["bindings_sha256"] == sha(a.bindings)
            and meta["draft_schema_sha256"] == sha(ROOT/"configs/draft.yaml")
            and sha(a.draft/"model.safetensors") == ref["draft"]["weights_sha256"]
            and sha(a.draft/"config.json") == ref["draft"]["config_sha256"], "changed inputs")
    records = index_records(index, draft_config())
    signature = digest([(r.id, r.ids_hash, r.supervised, r.lang, r.scenario) for r in records])
    require(signature == meta["validation_sha256"], "wrong validation inputs")
    rows = []
    with torch.no_grad():
        engine = Forks(materialize(a.draft, a.bindings, "sdpa", "cuda").eval())
        for rec, old in zip(records, ref["rows"], strict=True):
            if rec.lang != "zh":
                continue
            batch = to_device(cpu_batch([rec]), "cuda")
            engine.history.clear()
            result = trace_row(engine, rec, batch, meta["chunk"])
            require(result == old, "greedy proposal path drifted")
            ids, mass = (torch.cat(x).cpu().tolist() for x in zip(*engine.history))
            truth = batch["input_ids"][0, rec.length-rec.supervised+1:].cpu().tolist()
            anchors = []
            for i, (paths, scores) in enumerate(zip(ids, mass, strict=True)):
                v = anchor_stats(paths, scores, truth[i:i+7])
                mask = bytes.fromhex(old["masks"])[3*i]
                require(v[0] == next((j for j in range(7) if not mask & (1 << j)), 7), "label shift")
                anchors.append(v)
            rows.append(dict(id=rec.id, tokens=rec.supervised, anchors=anchors))
    require(len(rows) == 29, "expected every Chinese validation prompt")
    return dict(split="validation", language="zh", cap=128, prompts=len(rows),
                scope="Fixed responses and target features. No measured tree or dynamic runtime.",
                reference_sha256=sha(reference), script_sha256=sha(__file__), draft=ref["draft"],
                columns=["chain8", "leaves8", "leaves10", "tree8", "tree10", "tree12",
                         "top16_primary_mass_through_four"], rows=rows, results=summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft", type=Path)
    p.add_argument("--val", type=Path, default=Path("work/pilot/indices/val.jsonl"))
    p.add_argument("--bindings", type=Path, default=Path("work/bindings.safetensors"))
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--recheck", type=Path)
    a = p.parse_args()
    if a.recheck:
        report = json.loads(a.recheck.read_bytes())
        require(report["split"] == "validation" and report["results"] == summarize(report["rows"]),
                "failed CPU walk reproduction")
    else:
        if not a.draft or not a.reference or not a.out or a.out.exists():
            p.error("specify --draft, --reference and a fresh --out")
        report = collect(a)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        atomic_json(a.out, report)
    for k, v in report["results"].items():
        print(k, v["calls"], v["rows"], round(v["al_proxy"], 4), round(v["equal_cost_ratio"], 4),
              round(v.get("break_even_short_call_ratio", 0), 4))
