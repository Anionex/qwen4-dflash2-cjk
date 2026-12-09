"""Commit a replacement holdout from untouched inventory without invoking a model."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from common import LOCK, ROOT, read_rows, tokenizer
import data_public as public
from data_build import stats
from data_sources import file_sha256
from pools import checked_data
from prompts_smoke import serialize
from prompts_filter import Dedup

SALT = "cjk-followup-20261209-v1"
LANGS = ("zh", "ja", "ko", "en", "code")
UNUSED = "0f6232b53f41996ea8b12bd9ec97483a38640e5c8eb4edc4f69b15bcc654dd93"
PUBLIC = [("zh", "MGSM", 18), ("zh", "MMMLU", 10), ("ja", "MGSM", 10),
          ("ja", "MMMLU", 4), ("ko", "KMMLU", 6), ("ko", "MMMLU", 8),
          ("en", "GSM8K", 12), ("code", "HumanEval", 12)]

def order(r):
    return hashlib.sha256((SALT + "/" + r["id"]).encode()).digest()

def partition(pool):
    cells = defaultdict(list)
    for r in pool:
        cells[r.get("bucket", "short"), r["lang"]].append(r)
    selected = defaultdict(list)
    unused = []
    for bucket, scale in (("short", 10), ("medium", 1), ("long", 1)):
        for lang in LANGS:
            rows = sorted(cells.pop((bucket, lang)), key=order)
            quota = scale * (6 if lang == "zh" else 1)
            if len(rows) < quota:
                raise ValueError("insufficient untouched rows")
            selected["test" if bucket == "short" else "test_long"].extend(rows[:quota])
            unused.extend(rows[quota:])
    if cells or len(unused) != len(pool) - 120:
        raise ValueError("incomplete partition")
    return {k: sorted(v, key=order) for k, v in selected.items()}, sorted(unused, key=order)

def build(a):
    registry = json.loads((ROOT/"evidence/continuation/inventory.json").read_text())
    banks = {}
    for k in ("remaining", "fresh", "prior", "validation"):
        source = a.pools/(k + ".jsonl")
        if file_sha256(source) != registry["pools"][k]["sha256"]:
            raise ValueError("changed source inventory " + k)
        banks[k] = list(read_rows(source))
    if registry["pools"]["remaining"]["sha256"] != UNUSED:
        raise ValueError("unexpected unused pool")
    selected, spare = partition(banks["remaining"])
    # Replay the original priority order. All previous source groups, in any language,
    # are ineligible for the new draw, including the originally sealed benchmark groups.
    tok = tokenizer(a.teacher)
    old = json.loads((ROOT/"data/public_manifest.json").read_text())
    chosen, _ = public.select(public.load_sources(), tok, plans={**public.PLAN, "second": PUBLIC})
    for name in ("validation", "test"):
        if stats(chosen[name])["sha256"] != old["splits"][name + "_public"]["sha256"]:
            raise ValueError("old public reconstruction mismatch")
    selected["test_public"] = chosen["second"]
    groups = {t["source_group"] for k in ("validation", "test") for t in chosen[k]}
    new_groups = {t["source_group"] for t in chosen["second"]}
    if len(new_groups) != 80 or new_groups & groups:
        raise ValueError("source groups overlap")
    dedup = Dedup()
    for t in chosen["second"]:
        dedup.add(t["prompt"], force=True)
    for r in banks["remaining"] + banks["fresh"] + banks["prior"] + banks["validation"]:
        if dedup.add(r["prompt"], check_only=True):
            raise ValueError("public/private prompt overlap")
    smoke = list(checked_data(ROOT/"data", "smoke"))
    known = banks["prior"] + banks["fresh"] + banks["validation"] + spare + smoke
    new = sum(selected.values(), [])
    for field in ("id", "prompt"):
        if len({r[field] for r in known + new}) != len(known) + len(new):
            raise ValueError("ID or prompt overlap")
    if list(map(len, (selected["test"], selected["test_long"], selected["test_public"]))) != [100, 20, 80]:
        raise ValueError("incorrect panel sizes")
    report = dict(schema="cjk-independent-acceptance/v1", seed=SALT, revision=LOCK["teacher"]["revision"],
        inventory=file_sha256(ROOT/"evidence/continuation/inventory.json"), inputs=UNUSED,
        public_sources=file_sha256(public.SPEC), previous_public_manifest=file_sha256(ROOT/"data/public_manifest.json"),
        splits={k:stats(v) for k,v in selected.items()}, available_for_training=stats(spare),
        excluded_public_groups=len(groups), public_groups=len(new_groups), public_benchmarks=Counter(
          r["lang"]+"/"+r["benchmark"] for r in chosen["second"]))
    if a.expected and report != json.loads(a.expected.read_text()):
        raise ValueError("new commitment differs from the registered panel")
    for k, v in selected.items():
        public.save(a.out/"sealed"/(k + ".jsonl"), serialize(v), private=True)
    public.save(a.out/"training.jsonl", serialize(spare), private=True)
    public.save(a.out/"commitment.json", public.json_bytes(report))
    print({k:(v["rows"], v["sha256"]) for k,v in report["splits"].items()})

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pools", "teacher", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--expected", type=Path)
    build(p.parse_args())
