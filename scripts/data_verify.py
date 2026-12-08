"""Check all prompt pools without displaying held-out texts or token streams."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import LOCK, atomic_json, prompt_ids, read_rows, token_hash, tokenizer
from data_audit import LANGS, bucket_of
from data_sources import ROOT, file_sha256


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def verify(a):
    data, sealed = a.data, a.sealed
    short, long, public = [
        json.loads((data / name).read_text())
        for name in ("manifest.json", "long_manifest.json", "public_manifest.json")
    ]
    checked(long["revision"] == public["revision"] == LOCK["teacher"]["revision"], "tokenizer revision")
    checked(short["sources_sha256"] == file_sha256(data / "sources.json"), "train sources mismatch")
    checked(
        public["sources_sha256"] == file_sha256(data / "public_sources.json"), "public sources mismatch"
    )
    checked(public["ids_sha256"] == file_sha256(a.ids), "public source ID mismatch")
    lengths = json.loads((data / "prompt_lengths.json").read_text())
    specs = {**short["splits"], **long["splits"], **public["splits"]}
    for k in ("probe32k", "probe32k_safe"):
        specs[k] = dict(rows=1, sha256=public["screened_sha256"][k])
    indices = json.loads(a.ids.read_text())
    seen_ids, seen_tokens, groups, train_ids, smoke_ids = set(), set(), {}, set(), set()
    report = {"revision": LOCK["teacher"]["revision"], "splits": {}}
    tok = tokenizer(a.teacher)

    def encode(r):
        seq = prompt_ids(tok, r["prompt"])
        return r, len(seq), token_hash(seq)

    with ThreadPoolExecutor(a.workers) as workers:
        for split, spec in specs.items():
            directory = sealed if split.startswith("test") else data
            if split == "test_public":
                directory = a.public_sealed or sealed
            if split == "validation_public":
                directory = a.public_dir or data
            path = directory / (split + ".jsonl")
            digest = file_sha256(path)
            checked(digest == spec["sha256"], f"{split}: file hash")
            if split in public["screened_sha256"]:
                checked(digest == public["screened_sha256"][split], f"{split}: unscreened revision")
            n, languages, scenarios, order = [], Counter(), Counter(), []
            for r, count, fingerprint in workers.map(encode, read_rows(path)):
                uid = r["id"]
                checked(uid == hashlib.sha256(r["prompt"].encode()).hexdigest()[:20], f"{split}: prompt ID")
                checked(r["lang"] in LANGS, f"{split}: unknown language")
                if split == "smoke":
                    smoke_ids.add(uid)
                else:
                    checked(
                        uid not in seen_ids and fingerprint not in seen_tokens,
                        f"{split}: duplicate ID or tokenization",
                    )
                    seen_ids.add(uid)
                    seen_tokens.add(fingerprint)
                    if split == "train":
                        train_ids.add(uid)
                if split.startswith("probe"):
                    checked(
                        r["max_new_tokens"] == 128 and 32630 <= count <= 32640, f"{split}: probe headroom"
                    )
                elif split in long["splits"]:
                    checked(
                        r["bucket"] in ("medium", "long")
                        and all(
                            bucket_of(dict(prompt_ids=range(count), output_ids=range(size))) == r["bucket"]
                            for size in (1, 512)
                        ),
                        f"{split}: long input headroom",
                    )
                else:
                    checked(count <= 3500, f"{split}: short prompt length")
                if split not in short["splits"]:
                    checked(
                        count == r["prompt_tokens"] and fingerprint == r["prompt_sha256"],
                        f"{split}: prompt token stream mismatch",
                    )
                if split in public["splits"]:
                    group = r["source_group"]
                    checked(groups.setdefault(group, split) == split, "translation across splits")
                    order.append(
                        {k: r[k] for k in ("id", "lang", "benchmark", "source_id", "source_group")}
                    )
                n.append(count)
                languages[r["lang"]] += 1
                scenarios[r["scenario"]] += 1
            if split in public["splits"]:
                checked(order == indices[split.split("_")[0]], f"{split}: different benchmark IDs")
            if split in short["splits"]:
                checked(
                    lengths[path.name]
                    == dict(
                        rows=len(n),
                        min=min(n),
                        max=max(n),
                        sum=sum(n),
                        samples_over_500=sum(m > 500 for m in n),
                        sha256=digest,
                    ),
                    f"{split}: prompt lengths",
                )
            result = dict(
                rows=len(n),
                min=min(n),
                max=max(n),
                tokens=sum(n),
                sha256=digest,
                languages=languages,
                scenarios=scenarios,
            )
            for field in result.keys() & spec.keys():
                checked(result[field] == spec[field], f"{split}: {field} mismatch")
            report["splits"][split] = result
            print(split, len(n), min(n), max(n), sum(n), flush=True)
    checked(smoke_ids <= train_ids, "smoke outside train")
    report["unique_ids"] = len(seen_ids)
    report["unique_token_streams"] = len(seen_tokens)
    report["benchmark_groups"] = Counter(groups.values())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--sealed", type=Path, default=ROOT / "data")
    p.add_argument("--public-dir", type=Path)
    p.add_argument("--public-sealed", type=Path)
    p.add_argument("--ids", type=Path, default=ROOT / "data/public_ids.json")
    p.add_argument("--out", type=Path, default=ROOT / ".run/data/verified.json")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    a = p.parse_args()
    report = verify(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out, report)
    print("Verified", report["unique_token_streams"], "unique encoded inputs")
