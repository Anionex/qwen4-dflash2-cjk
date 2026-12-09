"""Build an auditable, proposal-only vocabulary from the frozen training C bank."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from common import LOCK, read_rows, token_hash

VOCAB = 248320
INDEX_SHA = "0ed7db760423973439c892dfc149b95b1e47bc64e1297119a2a17115473fe6c1"
RAW_SHA = "e49df3fbb2c603dee8425ac742dd16e304d1c6ab36c897224ba97d4437ef0824"
FORMAT = "qwen4-dflash2-cjk/shortlist-v1"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(counts, size):
    if not 256 <= size <= VOCAB or size % 256:
        raise ValueError("size must fit the vocabulary and be divisible by 256")
    order = sorted(counts, key=lambda i: (-counts[i], i))
    chosen = {248044, 248046}
    for group in (order, range(VOCAB)):
        for token in group:
            if len(chosen) == size:
                break
            chosen.add(token)
    return sorted(chosen)


def frequencies(index_rows, raw_rows):
    index = {r["id"]: r for r in index_rows}
    if not index or len(index) != len(index_rows):
        raise ValueError("expected unique training IDs")
    seen, inputs, counts = set(), set(), Counter()
    for row in raw_rows:
        ident = row["id"]
        if ident not in index:
            continue
        item = index[ident]
        ids = row["output_ids"]
        fingerprint = token_hash(row["prompt_ids"] + ids)
        if (ident in seen or fingerprint in inputs or not ids
                or row["teacher_revision"] != LOCK["teacher"]["revision"]
                or item["input_sha256"] != fingerprint or item["assistant_tokens"] != len(ids)
                or item["lang"] != row["lang"] or any(type(i) is not int or not 0 <= i < VOCAB for i in ids)):
            raise ValueError("changed or duplicate training answer")
        seen.add(ident)
        inputs.add(fingerprint)
        counts.update(ids)
    if seen != index.keys():
        raise ValueError("missing training answers")
    return counts


def build(scale, size):
    index, raw = scale / "indices/C.jsonl", scale / "generated/raw.jsonl"
    if checksum(index) != INDEX_SHA or checksum(raw) != RAW_SHA:
        raise ValueError("source hashes must match the original training C bank and generation log")
    rows = list(read_rows(index))
    counts = frequencies(rows, read_rows(raw))
    ids = select(counts, size)
    return dict(format=FORMAT, size=size, vocab_size=VOCAB, teacher_revision=LOCK["teacher"]["revision"],
                index_sha256=INDEX_SHA, raw_sha256=RAW_SHA, training_rows=len(rows),
                training_answer_tokens=sum(counts.values()), training_unique_ids=len(counts),
                covered_training_tokens=sum(counts[i] for i in ids), token_ids_sha256=token_hash(ids),
                rule="Reserve 248044 and 248046. Rank answer IDs by count descending, ties by ID ascending. "
                     "Fill unused slots by ascending token ID. Store rows in ascending ID order.",
                token_ids=ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", type=Path, default=Path("work/scale"))
    p.add_argument("--size", type=int, default=65536)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true", help="Rebuild in memory and compare exact bytes")
    a = p.parse_args()
    data = build(a.scale, a.size)
    payload = (json.dumps(data, separators=(",", ":")) + "\n").encode()
    if a.verify:
        if a.out.read_bytes() != payload:
            raise ValueError("shortlist differs from the locked training evidence")
    else:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        with a.out.open("xb") as f:
            f.write(payload)
    del data["token_ids"]
    print(json.dumps(dict(**data, file_sha256=checksum(a.out))))


if __name__ == "__main__":
    main()
