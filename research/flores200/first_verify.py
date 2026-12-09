"""Untimed paired check of the first post-prefill token on the FLORES primary panel."""
import argparse
from pathlib import Path
import subprocess
from types import SimpleNamespace

import bench
from bench_report import completed
from common import LOCK, atomic_json, token_hash
from parity_probe import scores
from servers import check_files


PROOF = "0bb98e14438c6245c0b70cec04d0cc9aab12f77cb1589c0ed1ef0e36e6c4d464"
MODES = ("ar", "original", "incoai", "Tiled9600")


def measure(engine, row, pair, width, trace):
    tokens = row["input_ids"]
    options = bench.params("greedy", 2, True)
    extra = dict(return_logprob=True, top_logprobs_num=2, token_ids_logprob=list(pair),
                 logprob_start_len=len(tokens)) if trace else {}
    with bench.deadline(60):
        result = engine.generate(input_ids=list(tokens), sampling_params=options, **extra)
    ids, meta = result["output_ids"], result["meta_info"]
    checked = bench.check_counts(dict(meta=meta, output_ids=ids, input_tokens=len(tokens), params=options), width)
    assert len(ids) == 2 and checked["verify"] == int(width > 0)
    record = dict(ids=ids, correct=meta.get("spec_num_correct_drafts"), checks=checked["verify"])
    if trace:
        record["scores"] = scores(result, pair, 1)
    return record


def load_panel(root, proof):
    assert bench.sha(proof) == PROOF
    records = bench.load(proof)["modes"]
    runs = {}
    for name in MODES:
        folder = root / name / "greedy"
        assert bench.sha(folder / "complete.json") == records[name]["completion_sha256"]
        manifest, runs[name] = completed(folder)
        assert manifest == records[name]["manifest"] and manifest["split"] == "flores200_diagnostic"
        assert manifest["target"] == LOCK["teacher"]["revision"] and not manifest["freeze"]
        assert bench.sha(bench.__file__) == records[name]["driver"]["benchmark"]
        assert len(runs[name]) == 600 and runs["ar"].keys() == runs[name].keys()
    prompts = sorted({i for i, _ in runs["ar"]})
    assert len(prompts) == 200
    pairs = {}
    for i in prompts:
        ref = runs["ar"][i, 0]
        choices = []
        for name in MODES:
            for k in range(3):
                row = runs[name][i, k]
                assert row["input_ids"] == ref["input_ids"] and row["output_ids"][0] == ref["output_ids"][0]
                assert row["params"] == bench.params("greedy", 128, True)
                choices.append(row["output_ids"][1])
        # The extra ID is solely a logprob consistency check when all choices agree.
        other = next((x for x in choices if x != choices[0]), (choices[0] + 1) % 248320)
        pairs[i] = (choices[0], other)
    return records, runs, pairs


def run(a):
    records, runs, pairs = load_panel(a.root, a.proof)
    m = records[a.mode]["manifest"]
    path = a.root / "servers" / (a.mode + ".json")
    assert bench.sha(path) == m["server_json_sha256"]
    spec = SimpleNamespace(server=path, mode=a.mode, context_length=32768)
    server, kind, weights, cfg = bench.configure(spec, None)
    check_files(server)
    assert (kind, weights, cfg) == (m["algorithm"], m["draft_sha256"], m["draft_config_sha256"])
    if a.check:
        print("Verified", a.mode, len(pairs), "paired diagnostic prompts")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / (a.mode + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
        raise RuntimeError("GPU in use")
    bench.check_target(Path(server["model_path"]), a.out)
    import sglang
    src = bench.engine_sources(sglang, require_qsa=kind == "DFLASH")
    assert bench.hardware(src) == m["hardware"]
    engine = sglang.Engine(**server)
    try:
        resolved, width = bench.inspect_engine(engine, server, kind)
        assert resolved == m["resolved"] and width == m["width"]
        collected = []
        order = sorted(pairs)
        for rep in range(3):
            for idx, name in enumerate(order):
                row = runs[a.mode][name, rep]
                rec = dict(id=name, lang=row["lang"], trial=rep, pair=pairs[name],
                           input_sha256=token_hash(row["input_ids"]), historical=row["output_ids"][:2])
                for trace in [(rep + idx) % 2, 1 - (rep + idx) % 2]:
                    rec["scored" if trace else "bare"] = measure(engine, row, pairs[name], width, trace)
                collected.append(rec)
            print(a.mode, "round", rep+1, "complete", flush=True)
        atomic_json(dest, dict(mode=a.mode, proof=PROOF, script=bench.sha(__file__),
                               source=records[a.mode]["completion_sha256"], rows=collected))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
