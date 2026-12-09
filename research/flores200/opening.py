"""Estimate opening acceptance and bound later acceptance without inventing call order."""
import argparse
import json
from pathlib import Path

import numpy as np
from prepare import ROOT, pin, sha
from survival import NAMES, ZH, EN, interval


SEED = 2026120922
DRAWS = 20000


def trimmed(histogram, remove):
    """Sharp bounds over permutations of a single request's verification histogram."""
    n = sum(histogram)
    if remove < 0 or not histogram or min(histogram) < 0 or n <= 0:
        raise ValueError("invalid count or trim")
    positive = n - histogram[0]
    left = max(0, n - remove)
    return max(0, positive - remove), min(positive, left), left


def evaluate(follow, opening, ids):
    rng = np.random.default_rng(SEED)
    n = len(ids)
    weights = np.vstack([np.ones(n, dtype=np.int64), rng.multinomial(n, np.full(n, 1/n), size=DRAWS)])
    result = {}
    for m in NAMES:
        languages = {}
        for lang in [ZH, EN]:
            rows = [[follow[i, lang, m, t] for t in range(3)] for i in ids]
            probes = [[opening[r["id"], m, r["trial"]] for r in group] for group in rows]
            assert all(s["lang"] == lang and s["historical"][0] == s["bare"][0] == s["scored"][0]
                       for group in probes for s in group)
            rates = {path: (weights @ np.array([sum(x[path + "_hit"] for x in g) for g in probes])) / (3*n)
                     for path in ("bare", "scored")}
            for k in [0, 1, 4, 8]:
                counts = np.array([[trimmed(r["histogram"], k) for r in group] for group in rows]).sum(1)
                lo, hi, total = counts.T
                bottom = weights @ total
                assert bottom.min() > 0 and np.all(lo <= hi) and np.all(hi <= total)
                rates[f"trim_{k}_lower"] = (weights @ lo) / bottom
                rates[f"trim_{k}_upper"] = (weights @ hi) / bottom
                if k in (0, 1):
                    assert total.min() > 0
                    rates[f"equal_sentence_{k}_lower"] = (weights @ (lo/total)) / n
                    rates[f"equal_sentence_{k}_upper"] = (weights @ (hi/total)) / n
            languages[lang] = rates
        def summarize(items):
            return {key: interval(v * 100) for key, v in items.items()}
        zh, en = languages[ZH], languages[EN]
        gaps = {path: zh[path] - en[path] for path in ("bare", "scored")}
        for name in ("trim_0", "trim_1", "trim_4", "trim_8", "equal_sentence_0", "equal_sentence_1"):
            gaps[name + "_lower"] = zh[name + "_lower"] - en[name + "_upper"]
            gaps[name + "_upper"] = zh[name + "_upper"] - en[name + "_lower"]
        result[m] = {ZH: summarize(zh), EN: summarize(en), "zh_minus_en_pp": summarize(gaps)}
    return dict(n=n, modes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = ROOT / "evidence/flores200"
    parser.add_argument("--out", type=Path, default=root / "first-verify/opening.json")
    args = parser.parse_args()
    follow = root / "followup/primary"
    probe = root / "first-verify"
    table = (follow / "trials.jsonl").read_bytes()
    head = (probe / "classes.jsonl").read_bytes()
    summary = json.loads((follow / "summary.json").read_bytes())
    audit = json.loads((probe / "summary.json").read_bytes())
    assert sha(table) == summary["table_sha256"] and sha(head) == audit["ledger"]
    assert all(audit["languages"][l]["groups"]["common_prefill"]["prompts"] == 100 for l in (ZH, EN))
    full = {(x["sentence"], x["lang"], x["mode"], x["trial"]): x for x in map(json.loads, table.splitlines())}
    first = {(x["id"], x["mode"], x["trial"]): x for x in map(json.loads, head.splitlines())}
    assert len(full) == len(first) == 2400
    assert all(sum(x["histogram"]) == x["verifies"] for x in full.values())
    result = dict(sources=[sha(table), sha(head)], code=sha(Path(__file__).read_bytes()), draws=DRAWS, seed=SEED,
                  metric="First proposal accepted, percent. Differences are Chinese minus English in percentage points.",
                  opening="Separate cap-2 runs, bare or with log probabilities. No linkage of sampled outcomes across caps.",
                  trim="Drop up to k initial verification calls per cap-128 request. Bound all orders consistent with each histogram.",
                  weighting="Pool remaining calls. Equal-sentence variants pool three repetitions within sentence, then average sentences.",
                  uncertainty="Point and paired 95% bootstrap interval per endpoint. Resample sentence IDs. Exploratory, no adjustment.")
    for panel in ("all", "common"):
        result[panel] = evaluate(full, first, summary[panel]["ids"])
    pin(args.out, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(result["all"]["modes"]["Tiled9600"]["zh_minus_en_pp"])


if __name__ == "__main__":
    main()
