"""Compare the first verification decision at matched prefixes, without timing the trace."""
import argparse
from collections import defaultdict
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean

from prepare import ROOT, pin, sha
import first_verify as probe
from parity_probe import EPS
from common import token_hash


SLOTS = tuple(product(probe.MODES, range(3)))
PATHS = ("historical", "bare", "scored")


def export(raw, source, proof):
    reference, live, pairs = probe.load_panel(source, proof)
    records = {}
    for mode in probe.MODES:
        data = json.loads((raw / (mode + ".json")).read_bytes())
        assert data["mode"] == mode and data["proof"] == probe.PROOF
        assert data["source"] == reference[mode]["completion_sha256"]
        assert data["script"] == sha(Path(probe.__file__).read_bytes())
        assert len(data["rows"]) == 600
        for row in data["rows"]:
            name, t = row["id"], row["trial"]
            old = live[mode][name, t]
            assert row["historical"] == old["output_ids"][:2] and row["lang"] == old["lang"]
            assert token_hash(old["input_ids"]) == row["input_sha256"] and list(pairs[name]) == row["pair"]
            assert (name, mode, t) not in records
            records[name, mode, t] = row
    for name in sorted(pairs):
        labels = {}
        for m, t in SLOTS:
            source_row = records[name, m, t]
            def class_id(seq):
                assert len(seq) == 2
                return [labels.setdefault(v, len(labels)) for v in seq]
            out = dict(id=name, mode=m, trial=t, lang=source_row["lang"],
                       historical=class_id(source_row["historical"]))
            for path in ("bare", "scored"):
                record = source_row[path]
                assert record["checks"] == int(m != "ar")
                out[path] = class_id(record["ids"])
                if m != "ar":
                    assert 0 <= record["correct"] <= 7
                    out[path + "_hit"] = int(record["correct"] > 0)
            score = source_row["scored"]["scores"]
            focus = score["focus"]
            assert focus["emitted"] == source_row["scored"]["ids"][1]
            out.update(logprob=focus["logprob"], margin=focus["top2_gap"],
                       deficit=focus["deficit"], nonmax=[r["position"] for r in score["nonmax"]])
            yield out


def rates(items, name):
    """All pairs are local to one prompt. A changed prefill is never silently paired."""
    values = [x for x in items if x["mode"] == name]
    aligned = [x for x in values if x["bare"][0] == x["scored"][0] == x["historical"][0]]
    out = dict(rollouts=len(values), aligned=len(aligned),
               changed_during_scoring=sum(r["bare"] != r["scored"] for r in aligned),
               nonmax_tokens=sum(len(r["nonmax"]) for r in values),
               zero_margin=sum(r["margin"] <= EPS for r in values))
    if aligned:
        out["mean_chosen_probability"] = mean(math.exp(r["logprob"]) for r in aligned)
        if name != "ar":
            for path in ("bare", "scored"):
                out[path + "_hit"] = mean(r[path + "_hit"] for r in aligned)
    return out


def summarize(rows):
    index = defaultdict(dict)
    for r in rows:
        key = (r["mode"], r["trial"])
        assert key not in index[r["id"]] and key in SLOTS
        assert math.isfinite(r["logprob"]) and r["logprob"] <= EPS and r["margin"] >= 0
        assert (r["deficit"] > EPS) == (1 in r["nonmax"])
        index[r["id"]][key] = r
    assert len(index) == 200 and all(set(x) == set(SLOTS) for x in index.values())
    out = {}
    for lang in ("zh-Hans", "en"):
        group = [x for x in index.values() if x["ar", 0]["lang"] == lang]
        assert len(group) == 100 and all(r["lang"] == lang for x in group for r in x.values())
        aligned = [x for x in group if len({r[p][0] for r in x.values() for p in PATHS}) == 1]
        stable = [x for x in aligned if len({r["bare"][1] for r in x.values()}) == 1]
        high = [x for x in stable if all(math.exp(x["ar", i]["logprob"]) >= .9 and
                x["ar", i]["scored"] == x["ar", i]["bare"] for i in range(3))]
        metrics = {}
        for name, sample in [("all", group), ("common_prefill", aligned),
                             ("same_untraced_second", stable), ("also_high_ar_confidence", high)]:
            items = [r for x in sample for r in x.values()]
            metrics[name] = dict(prompts=len(sample), modes={m: rates(items, m) for m in probe.MODES})
        disagreement = {}
        for path in PATHS:
            result = {}
            for left in probe.MODES:
                for right in probe.MODES[probe.MODES.index(left):]:
                    pairs = list(combinations(range(3), 2) if left == right else product(range(3), repeat=2))
                    total = sum(x[left, a][path][1] != x[right, b][path][1] for x in aligned for a, b in pairs)
                    result[left + "_vs_" + right] = dict(different=total, pairs=len(aligned)*len(pairs))
            disagreement[path] = result
        out[lang] = dict(groups=metrics, disagreement=disagreement)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--panel", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "evidence/flores200/first-verify")
    a = p.parse_args()
    proof = ROOT / "evidence/flores200/followup/primary/measurements.json"
    assert sha(proof.read_bytes()) == probe.PROOF
    path = a.out / "classes.jsonl"
    if a.raw:
        if not a.panel:
            p.error("--raw needs --panel")
        pin(path, b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode()
                           for r in export(a.raw, a.panel, proof)))
    ledger = path.read_bytes()
    result = dict(measurements=probe.PROOF, ledger=sha(ledger), driver=sha(Path(probe.__file__).read_bytes()),
                  definition="Within-prompt equality classes only. Historical cap 128, bare and scored cap 2.",
                  scope="Untimed diagnostic at the first verification only. Stability groups condition on outcomes.",
                  greedy_tolerance=EPS, languages=summarize(list(map(json.loads, ledger.splitlines()))))
    pin(a.out / "summary.json", (json.dumps(result, sort_keys=True, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
