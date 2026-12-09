"""Replay first greedy disagreements on validation or FLORES, never the sealed test.

python scripts/parity_probe.py plan --root work/val --modes ar original candidate
python scripts/parity_probe.py run --root work/val --modes ar original candidate --mode ar --out work/parity
python scripts/parity_probe.py report --out work/parity --modes ar original candidate

Run once per mode. The first mode is the reference. Output indices start at zero.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
import uuid

import bench
from bench_report import completed
from common import DMTP_MODES, LOCK, atomic_json, token_hash


EPS = 1e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def prepare(root, modes, limit):
    """Choose at most one trial per prompt and peer, round-robin across peers."""
    meta, runs, provenance, stability = {}, {}, {}, {}
    base = modes[0]
    for mode in modes:
        folder = root/mode/"greedy"
        header = bench.load(folder/"manifest.json")
        require(header.get("split") in ("validation", "flores200_diagnostic")
                and header.get("phase") == "greedy" and header.get("mode") == mode
                and not header.get("freeze"), "only validation or FLORES greedy ledgers are eligible")
        if mode != base:
            require(header["split"] == meta[base]["split"], "mixed diagnostic panels")
        meta[mode], runs[mode] = completed(folder)
        require(meta[mode] == header and runs[mode].keys() == runs[base].keys()
                and all(header[k] == meta[base][k] for k in ("target", "schedule_sha256", "prompts_sha256")),
                "unpaired validation ledgers")
        provenance[mode] = bench.sha(folder/"complete.json")
        repeated = {}
        for key, row in runs[mode].items():
            ref = runs[base][key]
            require("input_ids" in row and row["input_ids"] == ref["input_ids"]
                    and row["params"] == ref["params"] and row["params"]["temperature"] == 0
                    and row["params"]["top_k"] == 1, "need unredacted, paired greedy requests")
            repeated.setdefault(key[0], set()).add(token_hash(row["output_ids"]))
        stability[mode] = dict(prompts=len(repeated), varying_prompts=sum(len(v)>1 for v in repeated.values()))
    banks, counts = {}, {}
    for mode in modes[1:]:
        choices, mismatches, length_only = {}, 0, 0
        for (name, trial), ref in sorted(runs[base].items()):
            left, right = ref["output_ids"], runs[mode][name, trial]["output_ids"]
            pos = first_diff(left, right)
            if pos is None:
                continue
            if pos == min(len(left), len(right)):
                length_only += 1
                continue
            mismatches += 1
            prefix = ref["input_ids"] + left[:pos]
            choices.setdefault(name, dict(peer=mode, id=name, trial=trial, position=pos,
                                           pair=[left[pos], right[pos]], prefix_tokens=len(prefix),
                                           prefix_sha256=token_hash(prefix)))
        banks[mode] = list(choices.values())
        counts[mode] = dict(token_mismatch_rows=mismatches, length_only_rows=length_only,
                            eligible_prompts=len(choices))
    cases = [bank[i] for i in range(max(map(len, banks.values()))) for bank in banks.values()
             if i < len(bank)][:limit]
    return dict(modes=modes, split=meta[base]["split"], counts=counts, repeat_stability=stability,
                complete_sha256=provenance, cases=cases), meta, runs


def scores(reply, pair, position):
    """Check every emitted token against its own forward pass, including bonus tokens."""
    meta, tokens = reply["meta_info"], reply["output_ids"]
    chosen, tops, specific = (meta[k] for k in
                              ("output_token_logprobs", "output_top_logprobs", "output_token_ids_logprobs"))
    require(len(chosen) == len(tops) == len(specific) == len(tokens), "missing or extra output logprobs")
    violating, ties, focus = [], 0, None
    for i, token in enumerate(tokens):
        lp, emitted = chosen[i][:2]
        top = sorted(((float(x[0]), int(x[1])) for x in tops[i]), reverse=True)
        by_id = {int(x[1]): float(x[0]) for x in specific[i]}
        require(token == emitted and len(top) == 2 and top[0][1] != top[1][1] and set(by_id) == set(pair)
                and all(math.isfinite(x) for x in (lp, top[0][0], top[1][0], *by_id.values())),
                "misaligned/nonfinite selected, top-2 or token-specific logprobs")
        require(lp <= top[0][0]+EPS and (token not in by_id or abs(lp-by_id[token]) <= EPS)
                and all(abs(value-by_id[idx]) <= EPS for value, idx in top if idx in by_id),
                "inconsistent target logprobs")
        deficit = top[0][0] - lp
        gap = top[0][0] - top[1][0]
        ties += int(gap <= EPS)
        if deficit > EPS:
            violating.append(dict(position=i, emitted=token, top1=top[0][1], deficit=deficit))
        if i == position:
            focus = dict(emitted=token, logprob=lp, top2=[dict(id=t, logprob=v) for v,t in top],
                         top2_gap=gap, pair_logprobs=[by_id[t] for t in pair],
                         baseline_minus_peer=by_id[pair[0]]-by_id[pair[1]], deficit=deficit)
    return dict(focus=focus, near_ties=ties, nonmax=violating)


def replay(engine, case, row, width, repeats, timeout):
    ids, prior = row["input_ids"], row["output_ids"]
    pos, pair = case["position"], case["pair"]
    prefix = ids + prior[:pos]
    require(token_hash(prefix) == case["prefix_sha256"] and prior[pos] in pair, "changed prefix")

    def call(trace, refill=False):
        prompt = prefix if refill else ids
        params = bench.params("greedy", 1) if refill else row["params"]
        kwargs = dict(return_logprob=True, top_logprobs_num=2, token_ids_logprob=list(pair),
                      logprob_start_len=len(prompt)) if trace else {}
        with bench.deadline(timeout):
            reply = engine.generate(input_ids=list(prompt), sampling_params=dict(params), **kwargs)
        tokens = reply["output_ids"]
        audit = bench.check_counts(dict(meta=reply["meta_info"], output_ids=tokens,
                                        input_tokens=len(prompt), params=params), width)
        result = dict(output_sha256=token_hash(tokens), output_tokens=len(tokens), audit=audit)
        if not refill:
            result.update(first_change=first_diff(prior, tokens),
                          aligned=len(tokens) > pos and tokens[:pos] == prior[:pos],
                          reproduced=len(tokens) > pos and tokens[:pos+1] == prior[:pos+1])
        if trace:
            result.update(scores(reply, pair, 0 if refill else pos))
        return result

    # Tracing may change an optimized forward path. Keep a separate ordinary control.
    return dict(control=call(False), traced=[call(True) for _ in range(repeats)],
                prefix_prefill=call(True, refill=True))


def run(a, plan, meta, rows):
    mode = a.mode
    base = plan["modes"][0]
    todo = [(i,c) for i,c in enumerate(plan["cases"]) if mode in (base, c["peer"])]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out/f"probe-{mode}.json"
    record = dict(plan=plan, mode=mode, repeats=a.repeats, completed=False, results={})
    if path.exists():
        previous = bench.load(path)
        require(all(previous[k] == record[k] for k in ("plan", "mode", "repeats")), "changed replay plan")
        if previous["completed"]:
            return
        record = previous
    if todo:
        server_path = a.server or a.root/"servers"/f"{mode}.json"
        require(bench.sha(server_path) == meta["server_json_sha256"] and
                meta["target"] == LOCK["teacher"]["revision"], "different server or teacher")
        args = SimpleNamespace(mode=mode, server=server_path, context_length=meta["resolved"]["context_length"])
        server, kind, draft, cfg = bench.configure(args, None)
        require(kind == meta["algorithm"] and draft == meta["draft_sha256"]
                and cfg == meta["draft_config_sha256"], "different original draft or config")
        bench.check_target(Path(server["model_path"]), a.out)
        import sglang
        dmtp = mode.lower() in DMTP_MODES
        sources = bench.engine_sources(sglang, require_dmtp=dmtp,
                                       require_qsa=kind == "DFLASH" and bench.dflash_width(server) == 8)
        hardware = bench.hardware(sources)
        require(record.get("hardware", hardware) == hardware, "cannot resume on a different GPU or engine")
        record["hardware"] = hardware
        record["same_hardware_and_source"] = hardware == meta["hardware"]
        if dmtp:
            witness = (a.out/f"native-{uuid.uuid4().hex}.json").resolve()
            os.environ["Q4_CJK_DMTP_WITNESS"] = str(witness)
        engine = sglang.Engine(**server)
        try:
            resolved, width = bench.inspect_engine(engine, server, kind)
            require(width == meta["width"] and resolved == meta["resolved"], "different resolved settings")
            for i, case in todo:
                if str(i) in record["results"]:
                    continue
                result = replay(engine, case, rows[case["id"], case["trial"]], width, a.repeats, a.timeout)
                if dmtp:
                    record["dmtp_worker"] = bench.check_dmtp_worker(bench.load(witness))
                record["results"][str(i)] = result
                atomic_json(path, record)
                print(f"{mode} case {i} at {case['position']} complete", flush=True)
        finally:
            engine.shutdown()
    record["completed"] = True
    atomic_json(path, record)


def summarize(records, modes):
    base = modes[0]
    plan = records[base]["plan"]
    require(plan["modes"] == modes and all(r["completed"] and r["plan"] == plan and r["mode"] == name
            and r["repeats"] == records[base]["repeats"] for name, r in records.items()),
            "incomplete or unpaired replay")
    findings, nonmax = [], 0
    outcomes = Counter()
    for i, case in enumerate(plan["cases"]):
        sides = {}
        for name in (base, case["peer"]):
            result = records[name]["results"][str(i)]
            traces, refill = result["traced"], result["prefix_prefill"]
            violations = sum(len(t["nonmax"]) for t in [*traces, refill])
            nonmax += violations
            sides[name] = dict(control_reproduced=result["control"]["reproduced"],
                               traced_reproduced=sum(t["reproduced"] for t in traces),
                               distinct_traced_outputs=len({t["output_sha256"] for t in traces}),
                               own_nonmax=violations, prefix_prefill=refill["focus"],
                               aligned_scores=[t["focus"] for t in traces if t["aligned"]])
        left, right = sides[base], sides[case["peer"]]
        if any(s["own_nonmax"] for s in sides.values()):
            outcome = "nonmax_emission"
        elif not all(s["aligned_scores"] for s in sides.values()):
            outcome = "prefix_changed"
        elif not all(s["traced_reproduced"] for s in sides.values()):
            outcome = "divergence_not_reproduced"
        elif (any(r["emitted"] == case["pair"][0] and r["baseline_minus_peer"] > EPS
                  for r in left["aligned_scores"])
              and any(r["emitted"] == case["pair"][1] and r["baseline_minus_peer"] < -EPS
                      for r in right["aligned_scores"])):
            outcome = "target_order_reversed"
        else:
            outcome = "tie_within_tolerance"
        outcomes[outcome] += 1
        findings.append(dict(**case, outcome=outcome, sides=sides))
    return dict(plan=plan, repeats=records[base]["repeats"], findings=findings,
                own_nonmax=nonmax, outcomes=dict(outcomes), logprob_tolerance=EPS,
                same_hardware_and_source={name: r.get("same_hardware_and_source") for name, r in records.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("plan", "run", "report"))
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--mode")
    p.add_argument("--modes", required=True, nargs="+", help="Reference first, then peer modes")
    p.add_argument("--server", type=Path)
    p.add_argument("--limit", type=int, default=6, help="Maximum prompt pairs in total")
    p.add_argument("--repeats", type=int, default=2, help="Traced replays per pair and mode")
    p.add_argument("--timeout", type=int, default=180)
    a = p.parse_args(argv)
    if (len(set(a.modes)) != len(a.modes) or len(a.modes) < 2 or
            any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", m) for m in a.modes)
            or min(a.limit, a.repeats, a.timeout) < 1):
        p.error("invalid modes, limit, repeats or timeout")
    if a.action == "report":
        if not a.out:
            p.error("report requires --out")
        result = summarize({m: bench.load(a.out/f"probe-{m}.json") for m in a.modes}, a.modes)
        atomic_json(a.out/"parity.json", result)
        print(json.dumps(dict(pairs=len(result["findings"]), own_nonmax=result["own_nonmax"],
                              outcomes=result["outcomes"], same_hardware_and_source=result["same_hardware_and_source"])))
        return int(bool(result["own_nonmax"]))
    if not a.root:
        p.error("plan and run require --root")
    plan, meta, rows = prepare(a.root, a.modes, a.limit)
    if a.action == "plan":
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    else:
        if a.mode not in a.modes or not a.out:
            p.error("run requires --out and one --mode from --modes")
        run(a, plan, meta[a.mode], rows[a.mode])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
