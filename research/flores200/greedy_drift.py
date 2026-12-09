"""Separate repeated greedy variation from differences between decoding modes.

Each row contains only equality classes, independently numbered at each prefix.
All comparisons and intervals use a complete sentence as the sampling unit.
"""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from prepare import EXPECTED, PANELS, ROOT, pin, sha
from bench_report import completed
from common import token_hash


MODES = ("ar", "original", "incoai", "Tiled9600")
LENGTHS = (1, 2, 4, 8, 16, 32, 128)
SLOTS = tuple(product(MODES, range(3)))
SEED, DRAWS = 2026120917, 20000
LETTERS = "ABCDEFGHIJKL"


def partition(values):
    items = list(values)
    codes = dict(zip(dict.fromkeys(items), LETTERS))
    return "".join(codes[x] for x in items)


def extract(raw, panel, reference):
    runs = {}
    for mode in MODES:
        path = raw / panel / mode / "greedy"
        record = reference["modes"][mode]
        assert sha((path / "complete.json").read_bytes()) == record["completion_sha256"]
        manifest, runs[mode] = completed(path)
        assert manifest == record["manifest"] and manifest["split"] == "flores200_diagnostic"
        assert len(runs[mode]) == 3 * 100 * len(PANELS[panel])
    for lang, number in product(PANELS[panel], range(1, 101)):
        name = f"flores200-{number:04}-{EXPECTED[lang]}"
        rows = [runs[m][name, t] for m, t in SLOTS]
        assert len({r["prompt_sha256"] for r in rows}) == 1
        sequences = [tuple(r["output_ids"]) for r in rows]
        assert all(0 < len(ids) <= 128 for ids in sequences)
        yield dict(id=name, partitions=[partition(ids[:k] for ids in sequences) for k in LENGTHS],
                   ids_hash=sha("".join(map(token_hash, sequences)).encode()))


def checked(rows, public, panel):
    index = {(r["id"], r["mode"], r["trial"]): r for r in public}
    assert len(index) == len(public) == 100 * len(PANELS[panel]) * len(SLOTS)
    keys = [f"flores200-{i:04}-{EXPECTED[lang]}"
            for lang, i in product(PANELS[panel], range(1, 101))]
    assert [r["id"] for r in rows] == keys
    for row in rows:
        hashes = [index[row["id"], m, t]["output_sha256"] for m, t in SLOTS]
        assert row["ids_hash"] == sha("".join(hashes).encode())
        parts = row["partitions"]
        assert len(parts) == len(LENGTHS) and parts[-1] == partition(hashes)
        for p in parts:
            assert len(p) == len(SLOTS) and partition(p) == p
        for short, long in zip(parts, parts[1:]):
            assert len(set(zip(short, long))) == len(set(long)), "separated prefixes rejoined"
    return np.array([[list(p) for p in r["partitions"]] for r in rows])


def pairs(table, left, right):
    a, b = [range(3 * i, 3 * i + 3) for i in (left, right)]
    slots = combinations(a, 2) if left == right else product(a, b)
    # Three unordered within-mode pairs or nine cross-mode pairs per prompt.
    return sum((table[:, :, i] != table[:, :, j]).astype(np.int64) for i, j in slots)


def summarize(table, freq):
    own = [pairs(table, i, i) for i in range(4)]
    out = {}
    for i, j in combinations(range(4), 2):
        cross = pairs(table, i, j)
        delta = 2 * cross - 3 * (own[i] + own[j])
        bounds = np.quantile(freq @ delta / (18 * len(table)), [.025, .975], axis=0)
        out[MODES[i] + "_vs_" + MODES[j]] = {
            str(n): dict(left=float(own[i][:, k].mean() / 3), right=float(own[j][:, k].mean() / 3),
                         cross=float(cross[:, k].mean() / 9), excess=float(delta[:, k].mean() / 18),
                         excess_ci95=bounds[:, k].tolist())
            for k, n in enumerate(LENGTHS)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, help="Optional original private FLORES ledgers")
    p.add_argument("--source", type=Path, default=ROOT / "evidence/flores200/followup")
    p.add_argument("--out", type=Path, default=ROOT / "evidence/flores200/greedy-drift")
    a = p.parse_args()
    result = dict(modes=MODES, repeats=3, lengths=LENGTHS, draws=DRAWS, seed=SEED,
                  metric="Probability of any difference in the first k tokens, including early stops.",
                  excess="Cross-mode disagreement minus mean within-mode disagreement.",
                  interval="Exploratory paired 95% percentile interval over sentence IDs, unadjusted.",
                  caveat="Pair counts are dependent. Mode and run time were not randomized.",
                  sources={}, estimates={})
    freq = np.random.default_rng(SEED).multinomial(100, np.full(100, .01), size=DRAWS)
    for panel, languages in PANELS.items():
        proof = json.loads((a.source / panel / "measurements.json").read_bytes())
        trials = (a.source / panel / "trials.jsonl").read_bytes()
        assert sha(trials) == proof["table_sha256"]
        path = a.out / (panel + ".jsonl")
        if a.raw:
            pin(path, b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode()
                               for r in extract(a.raw, panel, proof)))
        stored = path.read_bytes()
        table = checked(list(map(json.loads, stored.splitlines())), list(map(json.loads, trials.splitlines())), panel)
        result["sources"][panel] = dict(equality_sha256=sha(stored), trials_sha256=sha(trials))
        for k, lang in enumerate(languages):
            result["estimates"][lang] = summarize(table[k*100:(k+1)*100], freq)
    pin(a.out / "summary.json", (json.dumps(result, sort_keys=True, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
