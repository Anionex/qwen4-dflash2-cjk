"""Reproduce both ordered, train-only capture inputs. No generation or evaluation."""
import argparse
from collections import defaultdict
from pathlib import Path

from tiled_recipe import DATA, INVENTORY, pinned, read, sha
from common import read_rows
from capture_audit import reconstruct
from servers import server
import json


def fresh_ordered(pool):
    # The order in banks.sh interleaves language within ten-reply blocks.
    assert sha(pool.read_bytes()) == "468229dd53a16c01a7b5aa563323fd4e4cc9932090d4748647ca519a1b941bc2"
    groups = defaultdict(list)
    for row in read_rows(pool):
        groups["prompt_tokens" in row, row["lang"]].append(row)
    def key(row):
        return sha(("live-bank-v1:" + row["id"]).encode())
    for rows in groups.values():
        rows.sort(key=key)
    order = []
    for long, count in [(False, 240), (True, 24)]:
        for _ in range(count):
            group = [groups[long, lang].pop() for lang in ["zh"] * 6 + ["ja", "ko", "en", "code"]]
            order.extend(sorted(group, key=key))
    assert not any(groups.values()) and len(order) == 2640
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in order).encode()


def prepare(fresh, additional, out):
    source = DATA / "tiled-sources.jsonl"
    assert sha(source.read_bytes()) == INVENTORY
    expected = read(DATA.parent / "continuation/capture-audit.json")["captures"]
    first = out / "inputs/fresh_ordered.jsonl"
    second = out / "inputs/more1200.jsonl"
    blob = fresh_ordered(fresh)
    assert sha(blob) == expected["fresh01"]["fields"]["prompts_sha256"]
    pinned(first, blob)
    reconstruct(additional, second)
    available = {}
    for name, path in [("fresh01", first), ("more01", second)]:
        assert sha(path.read_bytes()) == expected[name]["fields"]["prompts_sha256"]
        ids = []
        for row in read_rows(path):
            ident = row["id"]
            assert ident not in available
            available[ident] = (name, row["lang"])
            ids.append(ident)
        assert ids == [x[0] for x in expected[name]["ids_and_hashes"]]
    assert len(available) == 3840
    for r in read_rows(source):
        assert available[r["id"]] == (r["capture"], r["lang"])
    engine = server("incoai", None, ctx=32768, width=8, prefill=-1, draft_backend="flashinfer")
    pinned(out / "servers/incoai.json", (json.dumps(engine, indent=2) + "\n").encode())
    print("Matched 3,840 prompt IDs in capture order and 3,545 retained training rows.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", type=Path, required=True, help="fresh.jsonl from continuation_pools")
    p.add_argument("--additional", type=Path, required=True, help="training.jsonl from reserve_acceptance")
    p.add_argument("--out", type=Path, default=Path("work/capacity-v1"))
    a = p.parse_args()
    if not __debug__:
        p.error("integrity checks require Python without -O")
    prepare(a.fresh, a.additional, a.out)
