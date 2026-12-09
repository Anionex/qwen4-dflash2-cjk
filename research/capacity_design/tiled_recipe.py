"""Rebuild the frozen 9,600-step schedule without a GPU, a tokenizer or the source text.

Run with no options to verify the public inventory. --private recreates that
inventory from the original two capture directories without publishing prompts,
answers, token IDs or teacher activations.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import anchor_coverage
import full_pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import token_hash
from train_groups import BUCKETS, bucket


DATA = ROOT / "evidence/capacity"
RECORDS = DATA / "records"
FILES = (
    ("fresh01", "stage2640-all", "92ff794bccb5c6c632bb3525640d0cff037e100501f84a2ffeb69d7956c7d578"),
    ("more01", "answers1200", "6bf7f62d73981e9482b604196731e1136131b7737b8cc9ee6b75d379738dd66d"),
)
WEIGHTS = dict(zh=60, ja=10, ko=10, en=10, code=10)
INVENTORY = "462810ef555258190c4e91cad9fab25b343020b2c19d1c73e14bb96a43ca784e"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def encode(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def pinned(path, blob):
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"changed inventory or reconstruction: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(blob)


def read(path):
    return json.loads(path.read_bytes())


def inputs(path, identity, aligned_hash):
    prompts = (path / "aligned.jsonl").read_bytes()
    assert sha(prompts) == aligned_hash
    answers = {r["id"]: r for r in map(json.loads, prompts.splitlines())}
    data = identity.read_bytes()
    for r in map(json.loads, data.splitlines()):
        x = answers[r["id"]]
        assert x["source"] == r["source"] and x["lang"] == r["lang"]
        assert token_hash(x["prompt_ids"]) == r["prompt_sha256"]
        assert token_hash(x["prompt_ids"] + x["output_ids"]) == r["input_sha256"]
        assert len(x["output_ids"]) == r["assistant_tokens"] and len(x["prompt_ids"]) == r["prompt_tokens"]
        assert x["sampling"]["temperature"] == 0 and x["sampling"]["top_k"] == 1
        source_row = x.get("source_row")
        assert isinstance(source_row, int) or (source_row is None and x["source"] == "synthetic/train")
        yield dict(id=r["id"], lang=r["lang"], scenario=r["scenario"], source=r["source"],
                   source_row=source_row, capture=path.name, prompt=r["prompt_tokens"],
                   length=r["tokens"], supervised=r["assistant_tokens"], response=r["response"],
                   max_new_tokens=x["sampling"]["max_new_tokens"], prompt_sha256=r["prompt_sha256"],
                   input_sha256=r["input_sha256"], raw_output_sha256=x["raw_output_sha256"])


def private_index(root, spec):
    for (folder, stage, digest), meta in zip(FILES, (spec["bank_receipt"], spec["bank_receipt"]["additional_training"])):
        file = root / stage / "train.jsonl"
        assert sha(file.read_bytes()) == meta["train"]["hash"]
        for row in inputs(root / folder, file, digest):
            if row["id"] not in spec["cal"]["rows"]:
                yield row


def archive():
    z = RECORDS / "transfer.zip"
    lock = read(RECORDS / "transfer.json")
    assert sha(z.read_bytes()) == lock["sha256"]
    result = {}
    with ZipFile(z) as bundle:
        for name in ("protocol.json", "schedule.json", "B/final.json", "B/progress.jsonl"):
            key = "c/factor/full9600-tile/" + name
            content = bundle.read(key)
            assert sha(content) == lock["entries"][key]
            result[name] = content
    return result


def rebuild(rows, spec):
    assert len(rows) == 3545 and not set(spec["cal"]["rows"]).intersection(r["id"] for r in rows)
    assert sha(encode([x["id"] for x in rows])) == spec["bank_receipt"]["unified_training_ids"]
    for k in ("id", "input_sha256", "prompt_sha256"):
        assert len({r[k] for r in rows}) == len(rows)
    assert all(r["prompt"] + r["supervised"] == r["length"] for r in rows)
    items = {v["id"]: SimpleNamespace(**v) for v in rows}
    seed, width = spec["seed"], spec["width"]
    order, inventory = full_pass.build(items.values(), seed, spec["steps"], spec["batch"], width,
                                       WEIGHTS, BUCKETS, bucket)
    assert sha(encode(order)) == spec["ordered_replies"] and inventory == spec["tile_inventory"]
    plan, coverage = full_pass.assign(order, items, anchor_coverage.Coverage(seed), width, bucket, spec["save"])
    assert coverage == spec["coverage"] and sha(encode(plan)) == spec["schedule"]["sha256"]
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path)
    parser.add_argument("--inventory", type=Path, default=DATA / "tiled-sources.jsonl")
    parser.add_argument("--write-schedule", type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("integrity checks require Python without -O")
    files = archive()
    spec = json.loads(files["protocol.json"])
    end = json.loads(files["B/final.json"])
    origin = read(DATA / "exports/Tiled9600/origin.json")
    seal = read(ROOT / "evidence/release/candidate.lock.json")
    assert sha(encode(spec)) == end["identity"] == origin["protocol"]
    assert sha(files["B/progress.jsonl"]) == end["log"]
    assert end["checkpoints"][-1]["sha256"] == origin["canonical"]
    assert origin["base"] == seal["initialization"]["revision"] and origin["target"] == seal["teacher_revision"]
    assert origin["schedule"] == end["schedule"] == spec["schedule"]["sha256"]
    assert read(DATA / "exports/Tiled9600/roundtrip.json")["export_sha256"] == seal["candidate_sha256"]
    assert spec["steps"] == origin["step"] == seal["step"] == 9600
    for name, digest in spec["code"].items():
        path = HERE / name if (HERE / name).is_file() else ROOT / "scripts" / name
        assert sha(path.read_bytes()) == digest, name
    if a.private:
        blob = b"".join(encode(r) + b"\n" for r in private_index(a.private, spec))
        assert sha(blob) == INVENTORY
        pinned(a.inventory, blob)
    blob = a.inventory.read_bytes()
    assert sha(blob) == INVENTORY
    rows = list(map(json.loads, blob.splitlines()))
    plan = rebuild(rows, spec)
    assert plan == json.loads(files["schedule.json"])
    if a.write_schedule:
        pinned(a.write_schedule, files["schedule.json"])
    print(json.dumps(dict(schedule=origin["schedule"], inventory=sha(blob), steps=len(plan),
                          sources=Counter(r["source"] for r in rows), responses=Counter(r["response"] for r in rows),
                          distinct=spec["coverage"]["9600"]["total"], **spec["schedule"]["groups"]["all"])))


if __name__ == "__main__":
    main()
