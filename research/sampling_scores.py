"""Untimed target-score observations on the same two short sampling probes."""
import argparse
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import bench
from bench_report import completed
from common import atomic_json, token_hash
from servers import check_files


def observe(engine, source, width):
    tokens, params = source["input_ids"], source["params"]
    assert params == bench.params("distribution", 2, False)
    with bench.deadline(60):
        result = engine.generate(input_ids=list(tokens), sampling_params=dict(params),
                                 return_logprob=True, top_logprobs_num=32, logprob_start_len=len(tokens))
    ids, info = result["output_ids"], result["meta_info"]
    count = bench.check_counts(dict(meta=info, output_ids=ids, input_tokens=len(tokens), params=params), width)
    assert len(ids) == 2 and count["verify"] == int(width > 0)
    rows = []
    for i in range(2):
        selected_score, emitted = info["output_token_logprobs"][i][:2]
        top = sorted([[int(t), float(v)] for v, t, *_ in info["output_top_logprobs"][i]],
                     key=lambda x: -x[1])
        assert emitted == ids[i] and len(dict(top)) == len(top) == 32
        assert all(math.isfinite(v) for _, v in top) and math.isfinite(selected_score)
        rows.append(dict(chosen=emitted, logprob=selected_score, top=top))
    return dict(first=rows[0], second=rows[1], verify=count["verify"])


def run(a):
    folder = a.root / a.mode / "distribution"
    metadata, runs = completed(folder)
    server_path = a.root / "servers" / (a.mode + ".json")
    assert bench.sha(server_path) == metadata["server_json_sha256"]
    spec = SimpleNamespace(server=server_path, mode=a.mode, context_length=32768)
    server, kind, weights, config = bench.configure(spec, bench.load(a.freeze))
    check_files(server)
    assert (kind, weights, config) == (metadata["algorithm"], metadata["draft_sha256"],
                                      metadata["draft_config_sha256"])
    prompts = {key: runs[key, 0] for key in ("probe-zh", "probe-en")}
    assert all(p["params"] == bench.params("distribution", 2, False) for p in prompts.values())
    if a.check:
        print("input checks passed", a.mode)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / (a.mode + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
        raise RuntimeError("GPU in use")
    bench.check_target(Path(server["model_path"]), a.root)
    import sglang
    assert bench.hardware(bench.engine_sources(sglang, require_qsa=True)) == metadata["hardware"]
    engine = sglang.Engine(**server)
    try:
        resolved, width = bench.inspect_engine(engine, server, kind)
        assert (resolved, width) == (metadata["resolved"], metadata["width"])
        rows = []
        for trial in range(128):
            for key, source in prompts.items():
                rows.append(dict(prompt=key, trial=trial, prefix_hash=token_hash(source["input_ids"]),
                                 **observe(engine, source, width)))
            if (trial+1) % 32 == 0:
                print(a.mode, trial+1, flush=True)
        atomic_json(dest, dict(mode=a.mode, rows=rows, script=bench.sha(__file__),
                               source_manifest=bench.sha(folder / "manifest.json"),
                               server_sha256=bench.sha(server_path), draft_sha256=weights,
                               params=prompts["probe-zh"]["params"]))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("ar", "original", "candidate"), required=True)
    p.add_argument("--root", type=Path, required=True, help="Private 512-draw probe directory")
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
