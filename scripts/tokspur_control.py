"""Measure the late public control in its own process and directory.

The original benchmark, candidate seal, model registry, panel and primary
comparison family stay byte-identical. Only the supplemental label is new.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

import bench
import common
import freeze
import servers


SEAL = "7c4e13eccd67658ca8d11841eed2214761e479278891a0ee48e57ba6ad8259d3"
PIN = "8daa37dad1fe015a44c57f6c0bc40b718d5459698a71d5ef08a43630f7416bc0"
BENCH = "f814d9a8bc9c0f1cb7772654e691de247f0de3c78016e0ec82cbb06cb1c88a53"
SERVERS = "4fea82fb0ae8ccd794d730420492178a10f782e925713d87852167bd57877ec1"


@contextmanager
def secondary(path=common.ROOT / "configs/tokspur.lock.json"):
    primary = bench.LOCK
    if primary is not common.LOCK or "tokspur" in primary:
        raise ValueError("unexpected primary registry")
    if bench.sha(path) != PIN:
        raise ValueError("wrong public control lock")
    if bench.sha(bench.__file__) != BENCH or bench.sha(servers.__file__) != SERVERS:
        raise ValueError("benchmark changed")
    bench.LOCK = dict(primary, tokspur=bench.load(path))
    try:
        yield
    finally:
        bench.LOCK = primary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.lock_sha256 = SEAL
    freeze.verify(a)
    if any((a.out / m).exists() for m in (*common.LOCK, "ar", "mtp", "candidate")):
        p.error("use a separate output root for the late control")
    cfg = servers.server("candidate", a.draft, width=8, prefill=-1, draft_backend="flashinfer")
    servers.check_files(cfg)
    path = a.out / "servers/tokspur.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    common.atomic_json(path, cfg)
    args = bench.args_for([
        "--server", str(path), "--mode", "tokspur", "--split", "test",
        "--out", str(a.out), "--prompts", str(a.test_dir / "test.jsonl"),
        "--freeze", str(a.test_dir / "freeze.json"), "--phase", "all",
        "--prewarm-contexts", "auto", "--natural-eos", "--max-new-tokens", "128",
        "--repeats", "3", "--sample-repeats", "2", "--draws", "128",
        "--sample-ids", "@" + str(a.test_dir / "ids/sample.txt")])
    with secondary():
        if a.check:
            print(bench.configure(args, bench.check_freeze(args))[1:])
        else:
            bench.run(args)


if __name__ == "__main__":
    main()
