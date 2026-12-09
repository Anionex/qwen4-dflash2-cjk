"""Run the greedy DFlash2 branch-recovery experiment on validation prompts.

Pass --policy both|recover|ngram|control plus scripts/bench.py arguments.
See docs/branch.md for the admission rules and the untimed counter readback.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import bench
import branch_runtime as br
from continuation_audit import nonsealed


def summarize(snapshot, row, policy):
    """Drop speculative overlap launched after the visible request finished."""
    meta = row["meta"]
    require = br.require
    require(snapshot.get("schema") == br.SCHEMA and snapshot["policy"] == policy
            and snapshot["rid"] == meta["id"] and snapshot["serial"] > 0,
            "wrong branch worker, policy or request ID")
    steps = snapshot["rounds"]
    count = meta.get("spec_verify_ct") or 0
    require(len(steps) >= count, "missing branch verification records")
    hist = Counter(n-1 for n, *_ in steps[:count])
    expected = Counter(dict(enumerate(meta.get("spec_correct_drafts_histogram") or [])))
    require(hist == expected, "branch and target acceptance histograms disagree")
    totals = Counter()
    for n, x, y, recovered, match, strong, lost in steps[:count]:
        require(1 <= n <= br.WIDTH and x in (0, 1, 2) and y in (0, 1, 2)
                and recovered in (0, 1, 2) and 0 <= strong <= match <= 1
                and lost in (0, 1) and (not lost or (x and n == 1) or (y and n == 2)),
                "impossible branch record")
        totals.update(dict(recovered_first=int(recovered == 1), recovered_second=int(recovered == 2),
                           match3=match, match6=strong, first_changed=int(bool(x)),
                           second_changed=int(bool(y)), recovered_votes=(x == 1)+(y == 1),
                           ngram_votes=(x == 2)+(y == 2), reached=int(bool(x))+int(bool(y) and n >= 2),
                           accepted=int(bool(x) and n >= 2)+int(bool(y) and n >= 3),
                           original_would_match=lost))
    return dict(policy=policy, serial=snapshot["serial"], verifies=count,
                discarded_overlap=len(steps)-count, eager_launched=snapshot["eager"], **totals)


def check_args(a):
    br.require(a.split == "validation" and a.phase == "greedy" and not a.freeze
               and not a.probe_prompts and not a.sample_ids and not os.getenv("Q4_CJK_TAPS")
               and a.mode.lower() not in bench.DMTP_MODES,
               "branch runs require the greedy validation protocol")
    for path in [a.server, a.prompts, a.out, Path(a.ids[1:]) if a.ids and a.ids.startswith("@") else None]:
        if path is not None:
            nonsealed(path)
    cfg = bench.load(a.server)
    br.require(bench.algorithm(cfg.get("speculative_algorithm")) == "DFLASH"
               and bench.dflash_width(cfg) == br.WIDTH and cfg.get("chunked_prefill_size") == -1
               and cfg.get("max_prefill_tokens", a.context_length) >= a.context_length
               and not cfg.get("allow_auto_truncate") and cfg.get("dtype") == "bfloat16"
               and cfg.get("kv_cache_dtype") == "bf16", "expected full-prefill BF16 width-eight config")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    p.add_argument("--policy", choices=br.POLICIES, default="both")
    branch, rest = p.parse_known_args(argv)
    a = bench.args_for(rest)
    check_args(a)
    import sglang
    from sglang.srt.entrypoints.engine import Engine

    policy = branch.policy
    native_sources, native_generate, native_probe = bench.engine_sources, bench.generate, bench.counter_probe
    last = 0

    def sources(module, **kwargs):
        ledger = native_sources(module, require_dmtp=True, require_qsa=True)
        ledger.update({"branch/" + Path(f).name: bench.sha(f) for f in (__file__, br.__file__)})
        ledger["branch/policy"] = hashlib.sha256(policy.encode()).hexdigest()
        return ledger

    def generate(engine, job, timeout, session):
        nonlocal last
        row = native_generate(engine, job, timeout, session)
        with bench.deadline(timeout):
            state, = engine.get_server_info()["internal_states"]
        snap = state["dspark_info_record"]["branch"]
        row["branch"] = summarize(snap, row, policy)
        br.require(snap["serial"] > last, "branch state did not reset at prefill")
        last = snap["serial"]
        return row

    def probe(engine, tok, width, timeout, evidence=None):
        rows = native_probe(engine, tok, width, timeout, evidence)
        with bench.deadline(timeout):
            state, = engine.get_server_info()["internal_states"]
        snap = state["dspark_info_record"]["branch"]
        match, = [r for r in rows if r["meta"]["id"] == snap["rid"]]
        counters = summarize(snap, match, policy)
        if evidence is not None:
            evidence["branch"] = counters
        return rows

    with (patch.object(bench, "args_for", lambda: a),
          patch.object(bench, "generate", generate),
          patch.object(bench, "counter_probe", probe),
          patch.object(bench, "engine_sources", sources),
          patch.object(sglang, "Engine", br.engine_class(Engine, policy))):
        bench.main()
    if a.probe_only:
        return
    folder = a.out/a.mode/"greedy"
    totals = Counter()
    measurements = []
    for row in bench.read_rows(folder/"raw.jsonl"):
        if row["role"] != "measure":
            continue
        stats = row["branch"]
        br.require(stats["policy"] == policy, "mixed branch policies")
        totals.update({k: v for k, v in stats.items() if k not in ("policy", "serial")})
        measurements.append(row)
    from bench_report import rate
    report = dict(schema=br.SCHEMA, policy=policy, mode=a.mode, requests=len(measurements),
                  counts=dict(totals), overall=rate(measurements),
                  raw_sha256=bench.sha(folder/"raw.jsonl"))
    bench.atomic_json(folder/"branch.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
