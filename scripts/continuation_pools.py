"""Derive disjoint second-round pools from the versioned training inventory."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from common import ROOT, atomic_json, read_rows
from data_sources import file_sha256
from pools import checked_data, write


LANGS = ("zh", "ja", "ko", "en", "code")
# Previous intake after the 16 smoke rows were removed, including all pilots.
INTAKE = {"train": 4000, "train_medium": 610, "train_long": 350}
RESERVED = {"train": (60, 10, 10, 10, 10), "train_medium": (6, 1, 1, 1, 1),
            "train_long": (6, 1, 1, 1, 1)}
FIRST = {"train": (1440, 240, 240, 240, 240), "train_medium": (84, 14, 14, 14, 14),
         "train_long": (60, 10, 10, 10, 10)}


def order(row):
    return hashlib.sha256(("q4-live-v2/" + row["id"]).encode()).digest()


def summary(rows, path):
    return dict(rows=len(rows), sha256=file_sha256(path),
                ids_sha256=hashlib.sha256("".join(x["id"] + "\n" for x in rows).encode()).hexdigest(),
                languages=Counter(x["lang"] for x in rows), scenarios=Counter(x["scenario"] for x in rows))


def prepare(data, out, previous=None):
    smoke = {x["id"] for x in checked_data(data, "smoke")}
    old, extra, first, rest = [], [], [], []
    for name, start in INTAKE.items():
        rows = [x for x in checked_data(data, name) if x["id"] not in smoke]
        old.extend(rows[:start])
        for lang, reserve, count in zip(LANGS, RESERVED[name], FIRST[name], strict=True):
            eligible = sorted((x for x in rows[start:] if x["lang"] == lang), key=order)
            if len(eligible) < reserve + count:
                raise ValueError(f"insufficient unused {name}/{lang} inventory")
            extra.extend(dict(x, suite="original" if name == "train" else "long")
                         for x in eligible[:reserve])
            first.extend(eligible[reserve:reserve + count])
            rest.extend(eligible[reserve + count:])
    if previous is not None and old != list(read_rows(previous)):
        raise ValueError("first-round training inventory differs from the registered intake")
    previous_val = [dict(x, suite=suite) for name, suite in
                    (("validation_public", "public"), ("validation", "original"), ("validation_long", "long"))
                    for x in checked_data(data, name)]
    all_rows = old + first + rest + extra + previous_val
    for key in ("id", "prompt"):
        if len({x[key] for x in all_rows}) != len(all_rows):
            raise ValueError(f"duplicate {key} across pools")
    holdout = sorted(extra, key=order)
    expansion = previous_val + holdout
    if len(holdout) != 120 or len(expansion) != 218 or len(first) != 2640:
        raise ValueError("unexpected continuation study sizes")
    subsets = dict(validation=expansion, new_validation=holdout,
                   chinese=[x for x in expansion if x["lang"] == "zh"],
                   fresh=sorted(first, key=order), remaining=sorted(rest, key=order), prior=old)
    report = {"schema": "qwen4-continuation-pools/v1", "prior_counts": INTAKE,
              "smoke_excluded": len(smoke), "pools": {}}
    for name, rows in subsets.items():
        path = out / (name + ".jsonl")
        if path.exists() and list(read_rows(path)) != rows:
            raise ValueError(f"changed pool at {path}")
        write(path, rows)
        report["pools"][name] = summary(rows, path)
    atomic_json(out / "inventory.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Cross-check the original scale run's ordered input")
    args = parser.parse_args()
    print(json.dumps({k: v["rows"] for k, v in
                      prepare(args.data, args.out, args.previous)["pools"].items()}))
