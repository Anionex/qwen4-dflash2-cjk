"""Rank offline checkpoints on the committed validation IDs only, with paired uncertainty."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import random

from common import ROOT, atomic_json, read_rows


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


WEIGHTS = read(ROOT / "configs/experiment.json")["language_weights"]


def fixed_prompts(data):
    locks = read(ROOT / "data/verified.json")["splits"]
    by_id = {}
    for name, suite in (("validation", "original"), ("validation_long", "long"),
                        ("validation_public", "public")):
        path = data / (name + ".jsonl")
        if checksum(path) != locks[name]["sha256"]:
            raise ValueError("unexpected validation split " + name)
        for row in read_rows(path):
            if row["id"] in by_id:
                raise ValueError("duplicate validation prompt")
            by_id[row["id"]] = dict(lang=row["lang"], scenario=row["scenario"], suite=suite)
    return by_id


def ordered(rows, fixed):
    indexed = {r["id"]: r for r in rows}
    if fixed.keys() != indexed.keys() or len(rows) != len(fixed):
        raise ValueError("validation IDs differ from committed prompts")
    result = []
    for key, meta in fixed.items():
        row = indexed[key]
        if (meta["lang"] != row["lang"] or meta["scenario"] != row["scenario"]
                or not 1 <= row["walk_steps"] <= row["tokens"]
                or row["anchors"] != row["tokens"] - 1 or row["tokens"] < 2
                or row["slots"] <= 0 or not math.isfinite(row["nll"])):
            raise ValueError("invalid validation row " + key)
        result.append(row | {"suite": meta["suite"]})
    return result


def groups(rows):
    result = defaultdict(list)
    for i, r in enumerate(rows):
        for key in ("all", r["lang"], "suite:" + r["suite"],
                    r["lang"] + "/suite:" + r["suite"], "context:" + r["bucket"],
                    r["lang"] + "/context:" + r["bucket"]):
            result[key].append(i)
    return result


def summary(rows, ids):
    def total(key):
        return sum(rows[i][key] for i in ids)

    return dict(prompts=len(ids), tokens=total("tokens"), steps=total("walk_steps"),
                walk_proxy=total("tokens") / total("walk_steps"),
                prefix_proxy=1 + total("matched") / total("anchors"),
                token_ce=total("nll") / total("slots"))


def weighted(values):
    return math.exp(sum(w * math.log(values[lang]) for lang, w in WEIGHTS.items()) / sum(WEIGHTS.values()))


def compare(rows, ref, iterations):
    for a, b in zip(rows, ref, strict=True):
        fields = ("id", "lang", "tokens", "bucket", "input_tokens", "suite", "scenario", "anchors", "slots")
        if any(a[k] != b[k] for k in fields):
            raise ValueError("unpaired replay streams")
    parts = groups(rows)
    result = {}
    for key, ids in parts.items():
        item, control = summary(rows, ids), summary(ref, ids)
        result[key] = item | {k + "_ratio": item[k] / control[k]
                              for k in ("walk_proxy", "prefix_proxy")}
    # With identical continuations, the token count cancels within each paired ratio.
    rng = random.Random(42)
    cells = {lang: [parts[k] for k in parts if k.startswith(lang + "/suite:")] for lang in WEIGHTS}
    draws = []
    for _ in range(iterations):
        relative = {}
        for lang, blocks in cells.items():
            ids = [i for block in blocks for i in rng.choices(block, k=len(block))]
            relative[lang] = (sum(ref[i]["walk_steps"] for i in ids)
                              / sum(rows[i]["walk_steps"] for i in ids))
        draws.append(weighted(relative))
    draws.sort()
    return dict(score=weighted({k: result[k]["walk_proxy_ratio"] for k in WEIGHTS}),
                prefix_score=weighted({k: result[k]["prefix_proxy_ratio"] for k in WEIGHTS}),
                paired_95_interval=[draws[int(p * (len(draws)-1))] for p in (.025, .975)],
                groups=result)


def matching_pilot(runs):
    arms = {name: read(runs / name / "run.json") for name in "ABC"}
    audits = {name: read(runs / name / "audit.json") for name in arms}
    if (len({r["control_sha256"] for r in arms.values()}) != 1
            or len({r["validation_sha256"] for r in arms.values()}) != 1
            or arms["A"]["schedule_sha256"] != arms["B"]["schedule_sha256"]
            or arms["A"]["sha256"]["train"] != arms["B"]["sha256"]["train"]
            or arms["C"]["sha256"]["init"] != arms["B"]["sha256"]["init"]):
        raise ValueError("unmatched optimizer, validation, training data, anchors or initialization")
    evidence = {}
    for k, run in arms.items():
        actual = audits[k]
        if (not actual["complete"] or actual["step"] != run["options"]["steps"]
                or actual["schedule_sha256"] != run["schedule_sha256"]
                or actual["totals"]["anchors"] != run["options"]["anchor_budget"]
                or actual["groups"]["all"]["anchors"] != actual["totals"]["anchors"]
                or run["options"]["arm"] != k):
            raise ValueError("incomplete controlled run " + k)
        evidence[k] = dict(controls=run["control_sha256"], schedule=run["schedule_sha256"],
                           totals=actual["totals"], groups=actual["groups"])
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True, help="Pilot root containing incoai/ and original/")
    p.add_argument("--extra", action="append", default=[], help="NAME=run-directory to include a sweep")
    p.add_argument("--data", type=Path, default=ROOT/"data")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--matched-pilot", action="store_true", help="Require complete, matched A/B/C audits")
    args = p.parse_args()
    if args.draws < 100:
        p.error("at least 100 bootstrap draws are required")
    fixed = fixed_prompts(args.data)
    control = args.runs / "incoai"
    ref = ordered(read(control / "validation.json")["rows"], fixed)
    signature = read(control / "run.json")["validation_sha256"]
    directories = {k: args.runs / k for k in ("incoai", "original", "A", "B", "C")}
    for item in args.extra:
        label, path = item.split("=", 1)
        if not label or label in directories or not Path(path).is_dir():
            p.error("invalid additional run " + label)
        directories[label] = Path(path)
    report = dict(split="validation", reference="incoai", validation_sha256=signature,
                  language_weights=WEIGHTS, draws=args.draws, seed=42,
                  metric="Weighted geometric mean of offline walk ratios to IncoAI. No engine timings.",
                  interval="Paired prompt bootstrap within language and suite. No selection correction.",
                  controlled=matching_pilot(args.runs) if args.matched_pilot else None, checkpoints={})
    for label, directory in directories.items():
        if not directory.is_dir():
            if label in ("original", "incoai"):
                raise FileNotFoundError(directory)
            continue
        run = read(directory / "run.json")
        if run["validation_sha256"] != signature:
            raise ValueError("changed validation token stream in " + label)
        for path in sorted(directory.glob("**/validation.json")):
            step = 0 if path.parent == directory else int(path.parent.name.removeprefix("step-"))
            key = label if not step else f"{label}@{step}"
            rows = ordered(read(path)["rows"], fixed)
            item = compare(rows, ref, args.draws)
            item.update(step=step, lr=run["options"]["lr"] if step else None,
                        sha256=checksum(path), run_sha256=checksum(directory / "run.json"))
            if key in report["checkpoints"]:
                raise ValueError("duplicate checkpoint " + key)
            report["checkpoints"][key] = item
    if not {"original", "incoai"} <= report["checkpoints"].keys():
        raise ValueError("missing untrained baselines")
    scores = report["checkpoints"]
    report["ranking"] = sorted(scores, key=lambda k: (-scores[k]["score"], -scores[k]["prefix_score"], k))
    print("checkpoint     score   prefix     zh      ja      ko      en    code  public    long")
    for key in report["ranking"]:
        c = scores[key]
        values = [c["score"], c["prefix_score"]] + [c["groups"][k]["walk_proxy_ratio"]
                for k in (*WEIGHTS, "suite:public", "suite:long")]
        print(f"{key:<13} " + " ".join(f"{v:7.4f}" for v in values))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
