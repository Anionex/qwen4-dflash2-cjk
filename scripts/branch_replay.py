"""Teacher-forced, same-prefix audit of a private greedy tree validation ledger.

Run with the same server JSON. This process loads the stock DFlash2 verifier,
without the tree engine. It is an untimed audit, never a generation benchmark.
"""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

import bench
from branch_runtime import WIDTH, require
from branch_tree import eligible
from common import LOCK, atomic_json, read_rows, token_hash
from continuation_audit import nonsealed


SCHEMA = "qwen4-tree-linear-replay/v1"


def schedule(row):
    """Rebuild visible [anchor, hits] and [hits, bonus] at the same boundaries."""
    truth = row["output_ids"]
    steps = row["tree"]["rounds"]
    require(row["tree"]["route"] == "tree" and truth
            and eligible(len(row["input_ids"]), row["params"]["max_new_tokens"])
            and len(steps) == row["audit"]["verify"], "ineligible or incomplete validation trace")
    offset, plan = 0, []
    histogram = Counter()
    for i, (n, lane, physical, main, deepest, forks) in enumerate(steps):
        require(1 <= n <= deepest+1 <= WIDTH and 0 <= lane <= 3 and n-1 <= physical < WIDTH
                and main+forks == WIDTH-1 and offset+1 < len(truth),
                "invalid verification boundary")
        histogram[n-1] += 1
        visible = min(n, len(truth)-1-offset)
        require(visible == n or i == len(steps)-1, "early truncated verification round")
        plan.append(dict(offset=offset, n=visible, lane=lane, physical=physical,
                         moved=physical != n-1, after_moved=bool(i and plan[-1]["moved"])))
        offset += visible
    require(offset+1 == len(truth)
            and histogram == Counter(dict(enumerate(row["meta"].get("spec_correct_drafts_histogram") or [])))
            and sum(n-1 for n, *_ in steps) + len(steps) - offset == row["audit"]["truncated_tail"],
            "linear replay does not reconcile with the original ledger")
    return plan


def category(step, j):
    if j == 0:
        return "anchor_after_move" if step["after_moved"] else "anchor"
    split = 1 if step["lane"] >= 2 else 2 if step["lane"] == 1 else WIDTH
    return "alternative_prefix" if j >= split else "main_prefix"


def audit_positions(step, truth, target, logits):
    begin, n = step["offset"]+1, step["n"]
    wanted = truth[begin:begin+n]
    actual = target.reshape(-1)[:n].tolist()
    require(len(wanted) == len(actual) == n, "wrong number of reference tokens")
    records = []
    for j, (gold, predicted) in enumerate(zip(wanted, actual, strict=True)):
        gap = None
        if gold != predicted and logits is not None:
            gap = float((logits[j, predicted].float() - logits[j, gold].float()).item())
            require(math.isfinite(gap) and gap >= 0, "invalid teacher logit gap")
        records.append((begin+j, category(step, j), gold != predicted, gap))
    return records


def report(records):
    positions, mismatches, errors = Counter(), Counter(), []
    for offset, kind, different, gap in records:
        positions[kind] += 1
        if different:
            mismatches[kind] += 1
            errors.append(dict(offset=offset, kind=kind, logit_gap=gap))
    return dict(positions=dict(positions), mismatches=dict(mismatches), errors=errors)


def install(worker, module, jobs):
    """Only supply verification IDs and forced continuation boundaries.

    Stock linear QSA, PLE, GDN, RoPE, state commit and feature append all run.
    Record the real model prediction before forcing any continuation token.
    """
    require(type(worker) is module.DFlashWorkerV2 and worker.block_size == WIDTH
            and worker._verify_planner is None and module.SIMULATE_ACC_LEN <= 0,
            "requires stock fixed-width DFlash2")
    forward = worker.forward_batch_generation
    prepare = module.DFlashVerifyInput.prepare_for_verify
    accept, dump = worker._accept_block, worker.dump_info_records
    jobs = iter(jobs)
    ctx = SimpleNamespace(rid=None, plan=[], step=0, records=[], truth=[])

    def dispatch(batch, *args, **kwargs):
        if batch.forward_mode.is_idle():
            return forward(batch, *args, **kwargs)
        require(len(batch.reqs) == 1 and batch.sampling_info.facts.all_greedy and not batch.return_logprob,
                "linear audit requires one greedy request")
        rid = batch.reqs[0].rid
        prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if prefill:
            row = next(jobs)
            require(ctx.step == len(ctx.plan) and list(batch.prefix_lens) == [0]
                    and batch.input_ids.reshape(-1).tolist() == row["input_ids"],
                    "unexpected prefill order or unfinished linear audit")
            ctx.rid, ctx.step, ctx.plan, ctx.truth = rid, 0, schedule(row), row["output_ids"]
            ctx.records = []
        require(rid == ctx.rid, "unexpected linear replay request")
        result = forward(batch, *args, **kwargs)
        if prefill:
            first = int(result.next_token_ids.item())
            ctx.records.append((0, "prefill", first != ctx.truth[0], None))
            if first != ctx.truth[0]:
                with torch.inference_mode():
                    result.next_token_ids.fill_(ctx.truth[0])
                    result.next_draft_input.bonus_tokens.fill_(ctx.truth[0])
        return result

    def schedule_input(self, batch, target_worker, **kw):
        if ctx.step < len(ctx.plan) and not batch.forward_mode.is_idle():
            step = ctx.plan[ctx.step]
            start, n = step["offset"], step["n"]
            block = self.draft_token.reshape(-1)
            expected = ctx.truth[start:start+n]
            require(block.numel() == WIDTH and int(block[0].item()) == expected[0],
                    "linear verification anchor mismatch")
            # Leave unscored tail inputs as the native linear draft proposed.
            block[:n].copy_(block.new_tensor(expected))
        return prepare(self, batch, target_worker, **kw)

    def compare(**kw):
        if ctx.step >= len(ctx.plan):
            return accept(**kw)  # An abandoned launch after EOS or cap.
        step = ctx.plan[ctx.step]
        offset, n = step["offset"], step["n"]
        expected = ctx.truth[offset:offset+n]
        require(kw["bs"] == 1 and kw["candidates"].reshape(-1)[:n].tolist() == expected,
                "native verification inputs differ from the recorded path")
        logits, target = kw.get("next_token_logits"), kw.get("target_predict")
        if target is None:
            target = logits.argmax(-1)
        require(target.numel() == WIDTH, "missing stock target predictions")
        ctx.records.extend(audit_positions(step, ctx.truth, target, logits))
        ctx.step += 1
        prefix = kw["prefix_lens"]
        length = prefix.new_full((1,), n, dtype=torch.int32)
        tokens = target.reshape(1, WIDTH).long().clone()
        tokens[0, :n].copy_(tokens.new_tensor(ctx.truth[offset+1:offset+1+n]))
        return module.BlockAccept(tokens=tokens, num_correct_drafts=length-1, accept_lens=length,
                                  bonus_tokens=tokens[:, n-1].contiguous(),
                                  new_seq_lens=prefix+n, cap_trim_lens=None)

    def info():
        data = dict(rid=ctx.rid, completed=ctx.step, **report(ctx.records))
        return {**(dump() or {}), "linear_replay": data}

    worker.forward_batch_generation = dispatch
    module.DFlashVerifyInput.prepare_for_verify = schedule_input
    worker._accept_block = compare
    worker.dump_info_records = info


def scheduler_process(jobs, *args, **kwargs):
    from sglang.srt.managers import scheduler
    from sglang.srt.speculative import dflash_worker_v2
    original = scheduler.Scheduler.run_event_loop

    def run(instance):
        install(instance.draft_worker, dflash_worker_v2, jobs)
        return original(instance)

    scheduler.Scheduler.run_event_loop = run
    return scheduler.run_scheduler_process(*args, **kwargs)


def inputs(raw, limit):
    folder = raw.parent
    manifest = bench.load(nonsealed(folder/"manifest.json"))
    require(raw.name == "raw.jsonl" and manifest["split"] == "validation"
            and manifest["phase"] == "greedy" and not manifest["freeze"]
            and manifest["target"] == LOCK["teacher"]["revision"]
            and manifest["algorithm"] == "DFLASH" and manifest["width"] == WIDTH,
            "requires an unfrozen private greedy validation ledger")
    complete = bench.load(nonsealed(folder/"complete.json"))
    require(complete["manifest_sha256"] == bench.sha(folder/"manifest.json")
            and complete["raw_sha256"] == bench.sha(raw), "changed validation ledger")
    rows = []
    for row in read_rows(raw):
        if row["role"] != "measure" or row["tree"]["route"] != "tree":
            continue
        require(row["audit"] == bench.check_counts(row, WIDTH)
                and row["prompt_sha256"] == token_hash(row["input_ids"]), "invalid raw record")
        schedule(row)
        rows.append(row)
        if limit is not None and len(rows) == limit:
            break
    require(rows and len({r["tree"]["policy"] for r in rows}) == 1, "empty or mixed tree ledger")
    return manifest, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New JSON audit report")
    p.add_argument("--limit", type=int, help="First N eligible measured requests, including repeats")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--strict", action="store_true", help="Exit nonzero after reporting any mismatch")
    a = p.parse_args()
    raw, server_file, out = map(nonsealed, (a.raw, a.server, a.out))
    require((a.limit is None or a.limit > 0) and a.timeout > 0 and not out.exists()
            and out.suffix == ".json", "use positive limits and a new output JSON")
    manifest, rows = inputs(raw, a.limit)
    cfg = SimpleNamespace(server=server_file, mode=manifest["mode"],
                          context_length=manifest["resolved"]["context_length"])
    server, kind, draft, config = bench.configure(cfg, None)
    require(bench.sha(server_file) == manifest["server_json_sha256"] and kind == "DFLASH"
            and (draft, config) == (manifest["draft_sha256"], manifest["draft_config_sha256"]),
            "server or draft differs from the tree ledger")
    bench.check_target(Path(server["model_path"]), raw.parents[2])
    import sglang
    from sglang.srt.entrypoints.engine import Engine
    sources = bench.engine_sources(sglang, require_dmtp=True, require_qsa=True)
    require(sources == {k: v for k, v in manifest["hardware"]["engine_source"].items()
                        if not k.startswith("tree/")}, "different base engine")

    class Replay(Engine):
        run_scheduler_process_func = staticmethod(partial(scheduler_process, rows))

    engine = Replay(**server)
    results = []
    try:
        resolved, width = bench.inspect_engine(engine, server, kind)
        require(width == WIDTH and resolved == manifest["resolved"], "resolved engine differs")
        for row in rows:
            truth = row["output_ids"]
            with bench.deadline(a.timeout):
                reply = engine.generate(input_ids=list(row["input_ids"]),
                                        sampling_params=bench.params("greedy", len(truth)))
                state, = engine.get_server_info()["internal_states"]
            data = state["dspark_info_record"]["linear_replay"]
            require(data.pop("rid") == reply["meta_info"]["id"] and list(reply["output_ids"]) == truth
                    and data["completed"] == row["audit"]["verify"]
                    and sum(data["positions"].values()) == len(truth),
                    "incomplete teacher-forced replay")
            results.append(dict(id=row["id"], trial=row["trial"], lang=row["lang"], **data))
    finally:
        engine.shutdown()
    totals = defaultdict(Counter)
    for data in results:
        for key in ("positions", "mismatches"):
            totals[key].update(data[key])
    errors = sum(totals["mismatches"].values())
    counts = dict(requests=len(results), compared=sum(totals["positions"].values()),
                  different=errors, **totals)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, dict(schema=SCHEMA, raw_sha256=bench.sha(raw), script_sha256=bench.sha(__file__),
                          policy=rows[0]["tree"]["policy"], teacher_forced=True, timed=False,
                          hardware=bench.hardware(sources), counts=counts, rows=results))
    print(json.dumps(counts), flush=True)
    if errors and a.strict:
        raise SystemExit("stock linear target disagreed with at least one recorded token")


if __name__ == "__main__":
    main()
