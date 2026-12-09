"""Qwen4 single-request greedy tree verification on validation prompts.

Use --policy mass7 (default) for the tree or --policy chain7 as an ablation,
followed by the ordinary scripts/bench.py arguments. See docs/branch-tree.md.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import bench
import branch_bench
import branch_engine
import branch_runtime
import branch_tree
from branch_runtime import WIDTH, require
from branch_tree import SCHEMA, eligible


def summarize(snap, row, policy):
    meta = row["meta"]
    p, cap = bench.input_count(row), row["params"]["max_new_tokens"]
    require(snap.get("schema") == SCHEMA and snap["policy"] == policy
            and snap["rid"] == meta["id"] and snap["serial"] > 0
            and (p, cap, eligible(p, cap)) == (snap["prompt"], snap["cap"], snap["tree"]),
            "tree worker, route, lengths or request ID mismatch")
    steps = snap["rounds"]
    count = meta.get("spec_verify_ct") or 0
    result = dict(policy=policy, serial=snap["serial"], verifies=count,
                  route="tree" if snap["tree"] else "linear_eager")
    if not snap["tree"]:
        require(not steps and not snap["eager"] and not snap["eager_target"],
                "long request touched the tree")
        return result
    require(len(steps) >= count, "missing tree verification rounds")
    observed = Counter(n-1 for n, *_ in steps[:count])
    hist = Counter(dict(enumerate(meta.get("spec_correct_drafts_histogram") or [])))
    require(observed == hist, "tree and server acceptance histograms disagree")
    totals = Counter()
    for n, lane, row_index, main, deepest, forks in steps[:count]:
        require(1 <= n <= deepest+1 <= WIDTH and n-1 <= row_index < WIDTH
                and 0 <= lane <= 3 and 0 <= main <= deepest and main+forks == WIDTH-1
                and (policy != "chain7" or (not forks and not lane))
                and (not lane or (forks and n >= (2 if lane == 2 else 3))),
                "impossible tree path")
        # lane=1 diverges at the second edge. Lanes 2 and 3 diverge at the first.
        totals.update(dict(rounds_with_forks=int(forks > 0), alternative_nodes=forks,
                           main_nodes=main, max_depth_sum=deepest,
                           alternative_wins=int(lane != 0), first_fork_wins=int(lane >= 2),
                           second_fork_wins=int(lane in (1, 3)), both_forks_win=int(lane == 3),
                           accepted_alternative_tokens=(n-1 if lane >= 2 else n-2 if lane else 0),
                           noncontiguous_commits=int(row_index != n-1)))
    # Retain the true launch boundaries for an independent, teacher-forced
    # replay through the stock linear target. No token IDs in these tuples.
    return dict(**result, rounds=steps[:count], discarded_overlap=len(steps)-count,
                eager_draft_launched=snap["eager"], eager_target_launched=snap["eager_target"],
                **totals)


def aggregate(rows, policy):
    from bench_report import rate
    result = {}
    for route in ("tree", "linear_eager"):
        subset = [r for r in rows if r["tree"]["route"] == route]
        if not subset:
            continue
        counts = Counter()
        for r in subset:
            require(r["tree"]["policy"] == policy, "mixed tree policies")
            counts.update({k: v for k, v in r["tree"].items()
                           if k not in ("policy", "serial", "route", "rounds")})
        result[route] = dict(requests=len(subset), counts=dict(counts), **rate(subset))
    require(rows and sum(v["requests"] for v in result.values()) == len(rows), "unaccounted route")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--policy", choices=branch_tree.POLICIES, default="mass7")
    opts, rest = parser.parse_known_args(argv)
    a = bench.args_for(rest)
    branch_bench.check_args(a)
    cfg = bench.load(a.server)
    require(cfg.get("cuda_graph_max_bs_decode") == 1 and cfg.get("disable_radix_cache")
            and cfg.get("disable_prefill_cuda_graph") and cfg.get("tp_size") == 1
            and cfg.get("pp_size", 1) == 1 and not cfg.get("enable_linear_replayssm_spec")
            and cfg.get("qsa_indexer_dtype") == "bfloat16",
            "expected TP1 PP1 BS1, uncached Qwen4, BF16 QSA and no ReplaySSM")
    import sglang
    from sglang.srt.entrypoints.engine import Engine

    policy = opts.policy
    native_sources, native_generate, native_probe = bench.engine_sources, bench.generate, bench.counter_probe
    last = 0

    def sources(module, **kwargs):
        ledger = native_sources(module, require_dmtp=True, require_qsa=True)
        files = [__file__, branch_engine.__file__, branch_tree.__file__,
                 branch_runtime.__file__, branch_bench.__file__]
        ledger.update({"tree/" + Path(f).name: bench.sha(f) for f in files})
        ledger["tree/policy"] = hashlib.sha256(policy.encode()).hexdigest()
        return ledger

    def snapshot(engine, timeout):
        nonlocal last
        with bench.deadline(timeout):
            state, = engine.get_server_info()["internal_states"]
        snap = state["dspark_info_record"]["tree"]
        require(snap["serial"] > last, "tree state was not reset at prefill")
        last = snap["serial"]
        return snap

    def generate(engine, job, timeout, session):
        row = native_generate(engine, job, timeout, session)
        row["tree"] = summarize(snapshot(engine, timeout), row, policy)
        return row

    def probe(engine, tok, width, timeout, evidence=None):
        rows = native_probe(engine, tok, width, timeout, evidence)
        snap = snapshot(engine, timeout)
        match, = [r for r in rows if r["meta"]["id"] == snap["rid"]]
        counters = summarize(snap, match, policy)
        if evidence is not None:
            evidence["tree"] = counters
        return rows

    with (patch.object(bench, "args_for", lambda: a),
          patch.object(bench, "generate", generate),
          patch.object(bench, "counter_probe", probe),
          patch.object(bench, "engine_sources", sources),
          patch.object(sglang, "Engine", branch_engine.engine_class(Engine, policy))):
        bench.main()
    if a.probe_only:
        return
    folder = a.out/a.mode/"greedy"
    rows = [r for r in bench.read_rows(folder/"raw.jsonl") if r["role"] == "measure"]
    report = dict(schema=SCHEMA, policy=policy, mode=a.mode, routes=aggregate(rows, policy),
                  raw_sha256=bench.sha(folder/"raw.jsonl"))
    bench.atomic_json(folder/"tree.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
