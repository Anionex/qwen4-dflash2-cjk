"""Run one prompt with the released draft and the same verifier as the benchmark."""
import argparse
from pathlib import Path
import sys

import bench
from common import ROOT, prompt_ids, tokenizer
from freeze import read_seal, sha
from servers import check_files, server


def request(tok, prompt, limit):
    if not prompt.strip() or limit < 1:
        raise ValueError("pass a nonempty prompt and a positive output length")
    ids = prompt_ids(tok, prompt)
    if len(ids) + limit + 8 > 32768:
        raise ValueError("prompt, output budget and verifier block must fit in 32,768 positions")
    return dict(input_ids=ids, params=bench.params("greedy", limit, natural=True))


def generate(engine, tok, job, cfg):
    _, width = bench.inspect_engine(engine, cfg, "DFLASH")
    if width != 8:
        raise RuntimeError("expected an eight-position DFlash2 verifier")
    row = bench.generate(engine, job, 600, "example")
    audit = bench.check_counts(row, width)
    return tok.decode(row["output_ids"], skip_special_tokens=True), audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--draft", type=Path, default=Path("models/cjk"))
    a = p.parse_args()
    release = ROOT / "evidence/release/candidate.lock.json"
    read_seal(a.draft, sha(release) if release.is_file() else None)
    cfg = server("candidate", a.draft, ctx=32768, width=8,
                 prefill=-1, draft_backend="flashinfer")
    check_files(cfg)
    target = Path(cfg["model_path"])
    tok = tokenizer(target)
    job = request(tok, a.prompt, a.max_new_tokens)
    cache = ROOT / "work/infer"
    cache.mkdir(exist_ok=True, parents=True)
    bench.check_target(target, cache)
    import sglang
    bench.engine_sources(sglang, require_dmtp=True, require_qsa=True)
    engine = sglang.Engine(**cfg)
    try:
        text, audit = generate(engine, tok, job, cfg)
        print(text)
        print(f'Verifier calls = {audit["verify"]}, AL = {audit["al"]}', file=sys.stderr)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
