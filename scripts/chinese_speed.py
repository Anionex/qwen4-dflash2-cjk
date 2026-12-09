"""Simultaneous intervals for the single predeclared server throughput family."""
import argparse
from collections import Counter, defaultdict
from math import ceil, exp, log
from pathlib import Path
import random

import bench
import bench_report
from common import LOCK, ROOT, atomic_json
from freeze import commitments, require


CONTROLS = ("ar", "mtp", "original", "incoai", "tc", "onpolicy", "be", "dmtp", "heretic", "dmtpft")
MODES = ("candidate", *CONTROLS)
DRAWS = 20000
SEED = 20261209


def rates(sample):
    """One cluster contains (visible tokens, nanoseconds) for each mode in order."""
    totals = list(map(sum, zip(*sample, strict=True)))
    return [n * 1e9 / t for n, t in zip(totals[::2], totals[1::2], strict=True)]


def estimate(strata, controls=CONTROLS, draws=DRAWS):
    require(strata and all(strata.values()) and draws > 0, "empty bootstrap cell")
    cells = [strata[k] for k in sorted(strata)]
    point = rates([row for cell in cells for row in cell])
    require(len(point) == len(controls) + 1, "wrong comparison family")
    ratios = [point[0] / t for t in point[1:]]
    rng = random.Random(SEED)
    deviations = []
    for _ in range(draws):
        speeds = rates([row for cell in cells for row in rng.choices(cell, k=len(cell))])
        deviations.append(max(abs(log((speeds[0] / t) / r)) for t, r in zip(speeds[1:], ratios)))
    radius = sorted(deviations)[ceil(.95 * draws) - 1]
    comparisons = {name: dict(tokens_s=t, ratio=r, simultaneous_95=[r * exp(-radius), r * exp(radius)])
                   for name, t, r in zip(controls, point[1:], ratios)}
    return dict(metric="Pooled Chinese end-to-end output tokens per second, greedy server test.",
                method="Paired prompt bootstrap within suite. Maximum absolute centered log ratio.",
                seed=SEED, draws=draws, prompts={k: len(strata[k]) for k in sorted(strata)},
                log_radius=radius, candidate_tokens_s=point[0], candidate_vs=comparisons,
                fastest_control=controls[point[1:].index(max(point[1:]))],
                strictly_fastest=min(ratios) > 1,
                all_lower_bounds_above_one=all(c["simultaneous_95"][0] > 1 for c in comparisons.values()))


def clusters(runs, expected):
    """Keep every trial and every mode of a prompt together, in sorted prompt order."""
    ar = runs["ar"]
    ids = sorted({k[0] for k in ar})
    grid = {(key, i) for key in ids for i in range(3)}
    require(all(set(runs[m]) == grid for m in MODES), "incomplete three-trial grid")
    counts, cells = Counter(), defaultdict(list)
    for key in ids:
        row = ar[key, 0]
        group = row["suite"], row["lang"]
        totals = []
        for mode in MODES:
            items = [runs[mode][key, i] for i in range(3)]
            require(all((r["suite"], r["lang"]) == group and r["prompt_sha256"] == row["prompt_sha256"]
                        and r["params"] == bench.params("greedy", 128, True) for r in items),
                    "changed prompt, stratum or decoding parameters")
            totals.extend((sum(len(r["output_ids"]) for r in items), sum(r["elapsed_ns"] for r in items)))
        counts[group] += 1
        if row["lang"] == "zh":
            cells[row["suite"]].append(totals)
    require(counts == expected, "test suite counts changed")
    return cells


def analyze(root, freeze):
    summary = bench_report.compare(root, MODES, "greedy", "ar", "candidate", 0)
    meta = summary["metadata"]
    seal = bench.load(freeze)
    sources = commitments(seal.get("panel", "initial"))
    require(summary["split"] == "test" and not summary["settings_differences"]
            and summary["stopping"] == "natural_eos_or_cap" and seal["sources"] == sources
            and meta["ar"]["freeze"] == seal and meta["ar"]["prompts_sha256"] == seal["test_sha256"]
            and meta["ar"]["target"] == LOCK["teacher"]["revision"]
            and meta["candidate"]["draft_sha256"] == seal["candidate_sha256"]
            and meta["candidate"]["draft_config_sha256"] == seal["config_sha256"],
            "incorrect target, seal or measurement plan")
    for mode in CONTROLS[2:]:
        require(meta[mode]["draft_sha256"] == bench.locked_draft(mode)[1], "unlocked draft " + mode)
    for mode in MODES:
        require(meta[mode]["width"] == {"ar": 0, "mtp": 4}.get(mode, 8)
                and all(meta[mode][k] == meta["ar"][k] for k in ("seed_policy", "prewarm")),
                "width, seed policy or warmup changed")
    runs = {m: bench_report.completed(root/m/"greedy")[1] for m in MODES}
    expected = {(s, g): n for s, data in sources.items() for g, n in data["languages"].items()}
    result = estimate(clusters(runs, expected))
    return dict(result, candidate_sha256=seal["candidate_sha256"], freeze_file_sha256=bench.sha(freeze),
                ledgers={m: bench.sha(root/m/"greedy/raw.jsonl") for m in MODES})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, default=ROOT/"evidence/server")
    p.add_argument("--freeze", type=Path, default=ROOT/"evidence/release/freeze.json")
    p.add_argument("--out", type=Path, default=ROOT/"evidence/summary/chinese_speed.json")
    a = p.parse_args()
    result = analyze(a.server, a.freeze)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, result)
    print("Fastest control:", result["fastest_control"], "candidate strictly fastest:",
          result["strictly_fastest"], "all lower bounds > 1:", result["all_lower_bounds_above_one"])
