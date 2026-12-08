"""Rebuild and verify every prompt pool in one isolated directory."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import data_build
import data_long
import data_probe
import data_public
import data_verify
from common import ROOT, atomic_json, tokenizer
from prompts_smoke import serialize


def reproduce(args):
    out = args.out.resolve()
    sealed = out / "sealed"
    reference = ROOT / "data"
    if out == reference:
        raise ValueError("use a separate reconstruction directory")
    if not args.test.is_file() or not args.ids.is_file():
        raise FileNotFoundError("supply the original test fixture and public source index from the release")
    out.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(mode=0o700, exist_ok=True)
    for name in ("sources.json", "public_sources.json", "prompt_lengths.json"):
        data_public.save(out / name, (reference / name).read_bytes())
    data_public.save(sealed / "test.jsonl", args.test.read_bytes(), private=True)
    data_build.build(out, sealed / "test.jsonl")
    data_long.generate(args.teacher, out, sealed, 800, 500, args.workers)
    for name in ("manifest.json", "long_manifest.json"):
        if (out / name).read_bytes() != (reference / name).read_bytes():
            raise ValueError(f"{name} does not match release")
    tok = tokenizer(args.teacher)
    for name, limit in (("probe32k", 32640), ("probe32k_safe", 32636)):
        data_public.save(out / f"{name}.jsonl", serialize([data_probe.build(tok, limit)]))
    job = SimpleNamespace(
        data=out,
        out=out,
        sealed=sealed,
        reference_sealed=sealed,
        teacher=args.teacher,
        workers=args.workers,
        ids=args.ids,
        manifest=reference / "public_manifest.json",
        public_dir=out,
        public_sealed=sealed,
    )
    data_public.build(job)
    verified = data_verify.verify(job)
    if verified != json.loads((reference / "verified.json").read_text()):
        raise ValueError("encoded prompt metadata differs from release")
    atomic_json(out / "verified.json", verified)
    print("Verified", verified["unique_token_streams"], "unique encoded inputs under", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--test", type=Path, default=ROOT / "data/test.jsonl")
    p.add_argument("--ids", type=Path, default=ROOT / "data/public_ids.json")
    p.add_argument("--out", type=Path, default=ROOT / ".run/data/reproduced")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    reproduce(p.parse_args())
