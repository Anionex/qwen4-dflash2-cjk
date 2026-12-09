"""Capture a bounded CUDA trace on a synthetic prompt. Never a speed benchmark."""
import argparse
from pathlib import Path

import bench
from common import atomic_json, prompt_ids, tokenizer
from servers import server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=128)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = server("candidate", args.draft, 32768, 8, prefill=-1, draft_backend="flashinfer")
    target = Path(cfg["model_path"])
    bench.check_target(target, args.out)
    tok = tokenizer(target)
    import sglang
    sources = bench.engine_sources(sglang, require_qsa=True)
    engine = sglang.Engine(**cfg)
    try:
        resolved, width = bench.inspect_engine(engine, cfg, "DFLASH")
        ids = prompt_ids(tok, bench.WARMUP)
        job = dict(input_ids=ids, input_tokens=len(ids), params=bench.params("greedy", args.tokens))
        bench.check_counts(bench.generate(engine, job, 180, "warm"), width)
        engine.start_profile(activities=["CUDA_PROFILER"], output_dir=str(args.out.resolve()))
        try:
            row = bench.generate(engine, job, 180, "trace")
        finally:
            engine.stop_profile()
        audit = bench.check_counts(row, width)
        report = dict(kind="instrumented CUDA trace, synthetic prompt", audit=audit,
                      row=row, resolved=resolved, sources=sources,
                      hardware=bench.hardware(sources), weights=bench.sha(args.draft/"model.safetensors"))
        atomic_json(args.out/"probe.json", report)
        print(audit, flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
