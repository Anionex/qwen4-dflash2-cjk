"""Direct, paired validation contrasts between observed and uniform block starts."""
import argparse
from pathlib import Path

from bench import load
from bench_report import completed
from check_selection import compare_decisions
from common import ROOT, atomic_json
from select_online import aggregate, choose, resample


PAIRS = (("Observed100", "Matched100"), ("Observed200", "Matched200"),
         ("FullObserved200", "FullMatched200"))


def compare(records, selection):
    plan = [r["alias"] for r in load(ROOT/"configs/finalists.json") if r["stage"] <= 7]
    compare_decisions(choose(records, plan), load(selection))
    contrasts = []
    for observed, uniform in PAIRS:
        arms = []
        for name in (observed, uniform):
            _, requests = completed(records/name/"greedy")
            grouped, repeats = aggregate(requests)
            if repeats != 3 or len(grouped) != 98:
                raise ValueError("expected all three validation trials")
            arms.append(grouped)
        contrasts.append(dict(observed=observed, uniform=uniform, **resample(*arms, draws=2000)))
    return dict(split="validation", prompts=98, repeats=3, draws=2000, seed=42,
                estimand="Observed / matched uniform, within training pool and step. "
                         "Paired prompt bootstrap by language and suite. Exploratory, unadjusted.",
                comparisons=contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ROOT/"evidence/online")
    p.add_argument("--out", type=Path, default=ROOT/"evidence/live-study/contrasts.json")
    a = p.parse_args()
    results = compare(a.records, ROOT/"evidence/online/selection-7.json")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, results)
    for row in results["comparisons"]:
        print(row["observed"], "vs", row["uniform"])
        for key in ("speed", "al", "score"):
            print(key, " ".join(f"{x-1:+.2%}" for x in (row[key], *row["paired_95_intervals"][key])))
