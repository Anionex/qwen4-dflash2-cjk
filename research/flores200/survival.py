"""Account for the observed AL gap using complete verification histograms."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from prepare import ROOT, pin, sha


DRAWS, SEED = 20000, 2026120918
NAMES = ("original", "incoai", "Tiled9600")
ZH, EN = "zh-Hans", "en"


def interval(x):
    return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]


def tally(rows):
    hist = np.zeros(8, dtype=np.int64)
    n = elapsed = tail = 0
    assert len(rows) == 3 and sorted(r["trial"] for r in rows) == [0, 1, 2]
    for row in rows:
        h = row["histogram"]
        assert 1 <= len(h) <= 8 and row["verifies"] == sum(h) > 0
        assert row["accepted"] == sum(i * v for i, v in enumerate(h))
        assert row["proposed"] == 7 * sum(h)
        assert row["output_tokens"] == 1 + sum(h) + row["accepted"] - row["tail"]
        hist[:len(h)] += h
        n += row["output_tokens"]
        elapsed += row["elapsed_ns"]
        tail += row["tail"]
    return [*hist, n, elapsed, len(rows) - tail]


def terms(x):
    h = x[:, :8]
    v = h.sum(1)
    p = np.cumsum(h[:, ::-1], axis=1)[:, ::-1] / v[:, None]
    first, second = p[:, 1], p[:, 2]
    assert np.all(second > 0)
    factors = (first, second / first, p[:, 2:].sum(1) / second)
    al, edge = x[:, 8] / v, x[:, 10] / v
    np.testing.assert_allclose(al, 1 + accepted(factors) + edge, atol=1e-12, rtol=0)
    return dict(factors=factors, edge=edge, al=al, tps=x[:, 8] * 1e9 / x[:, 9],
                ms=x[:, 9] / v / 1e6, survival=p[:, 1:])


def accepted(f):
    first, second_given_first, remaining_given_two = f
    return first * (1 + second_given_first * remaining_given_two)


def contrast(a, b):
    # Average the marginal contribution over every order of replacing factors.
    delta = np.zeros((3, len(a["al"])))
    for order in permutations(range(3)):
        current = list(a["factors"])
        for k in order:
            prior = accepted(current)
            current[k] = b["factors"][k]
            delta[k] += (accepted(current) - prior) / 6
    edge = b["edge"] - a["edge"]
    difference = b["al"] - a["al"]
    np.testing.assert_allclose(delta.sum(0) + edge, difference, atol=1e-12, rtol=0)
    return dict(al_difference=interval(difference), first=interval(delta[0]),
                conditional_second=interval(delta[1]), after_two=interval(delta[2]),
                boundary=interval(edge), relative_tps=interval(b["tps"] / a["tps"]),
                relative_ms_per_check=interval(b["ms"] / a["ms"]))


def estimate(index, ids, draws=DRAWS):
    n = len(ids)
    freq = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=draws)
    weights = np.vstack([np.ones(n, dtype=np.int64), freq])
    stats, levels, contrasts = {}, {}, {}
    for m in NAMES:
        levels[m] = {}
        for lang in (ZH, EN):
            data = np.array([tally(index[m, lang, i]) for i in ids])
            t = stats[m, lang] = terms(weights @ data)
            levels[m][lang] = dict(
                histogram=data[:, :8].sum(0).tolist(), survival=[interval(v) for v in t["survival"].T],
                second_given_first=interval(t["factors"][1]), remaining_given_two=interval(t["factors"][2]),
                boundary=interval(t["edge"]), al=interval(t["al"]), ms_per_check=interval(t["ms"]))
        contrasts[m + "_en_minus_zh"] = contrast(stats[m, ZH], stats[m, EN])
    c = stats[NAMES[-1], ZH]
    for m in NAMES[:-1]:
        for lang in (ZH, EN):
            contrasts["Tiled9600_minus_" + m + "_" + lang] = contrast(stats[m, lang], stats[NAMES[-1], lang])
    target = 1.2 * stats["original", ZH]["tps"]
    need = c["ms"] * target / 1000
    first, cond, remaining = c["factors"]
    required = (need - 1 - c["edge"]) / (1 + cond * remaining)
    matched = 1 + c["edge"] + accepted((stats[NAMES[-1], EN]["factors"][0], cond, remaining))
    return dict(n=n, levels=levels, contrasts=contrasts,
                fixed_cost_sensitivity=dict(target_tps=interval(target), target_al=interval(need),
                    first_needed=interval(required), first_increase=interval(required - first),
                    al_if_english_first=interval(matched),
                    ratio_to_original_if_english_first=interval(1.2 * matched / need)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "evidence/flores200/followup/primary")
    p.add_argument("--out", type=Path, default=ROOT / "evidence/flores200/survival.json")
    args = p.parse_args()
    raw = (args.source / "trials.jsonl").read_bytes()
    summary = json.loads((args.source / "summary.json").read_bytes())
    assert sha(raw) == summary["table_sha256"]
    index = {}
    for r in map(json.loads, raw.splitlines()):
        index.setdefault((r["mode"], r["lang"], r["sentence"]), []).append(r)
    report = dict(table_sha256=sha(raw), draws=DRAWS, seed=SEED,
        interval="Estimate and pointwise paired 95% percentile bounds over matched sentence IDs.",
        survival="P(K >= k), k=1..7. K counts drafts accepted before final truncation.",
        identity="AL = 1 + P(K>=1) * (1 + P(K>=2 | K>=1) * E[K-1 | K>=2]) + (requests-tail)/checks.",
        allocation="Mean over the six replacement orders. Contributions are descriptive in AL units.",
        sensitivity="Fix amortized ms/check, boundary and all conditional survival beyond slot one. "
                    "Changes in later anchors or amortization would change these projections.")
    for group in ("all", "common"):
        report[group] = estimate(index, summary[group]["ids"])
        for mode in NAMES:
            for lang in (EN, ZH):
                reference = summary[group]["languages"][lang][mode]["al"][0]
                assert abs(report[group]["levels"][mode][lang]["al"][0] - reference) < 1e-12
    pin(args.out, (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
