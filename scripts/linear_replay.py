"""Untimed teacher-forced replay of private, greedy validation ledgers on one stock engine.

Example (from a shell using src/sglang-eval):
python scripts/linear_replay.py --server work/engine-plain/servers/MixEarly.json \
  --raw plain=work/engine-plain/MixEarly/greedy/raw.jsonl opt=work/opt/MixEarly/greedy/raw.jsonl \
  --out work/linear-check.json --limit 29 --stride 4 --repeats 2

The first ledger is the unmodified control. No verification boundary is inferred from
the recorded run. Fixed-width teacher computation at forced prefixes can differ from
generation in both block boundaries and floating-point results. This is not a timer.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

import torch

import bench
from bench_report import completed
import branch_replay as native
from branch_runtime import WIDTH, require
from common import LOCK, atomic_json
from continuation_audit import nonsealed
from select_online import PROMPTS
from train_groups import bucket


SCHEMA = "qwen4-greedy-linear-replay/v1"
COLUMNS = ["different_from_recording", "top1_minus_recorded", "top1_minus_top2", "different_from_replay_0"]
INSTALL = native.install


def schedule(row, stride):
    """The prefill predicts position 0. Every subsequent row predicts the next token."""
    n = len(row["output_ids"])
    require(1 <= stride <= WIDTH and n > 0, "invalid forced stride or empty output")
    return [dict(offset=offset, n=min(stride, n-1-offset)) for offset in range(0, n-1, stride)]


@torch.inference_mode()
def scores(truth, target, logits):
    """Return native argmax and both margins. IDs stay in memory for comparing replay passes."""
    n = len(truth)
    require(n > 0 and logits is not None and logits.ndim == 2 and logits.shape[0] >= n
            and logits.shape[1] >= 2 and target.numel() >= n
            and all(type(t) is int and 0 <= t < logits.shape[1] for t in truth),
            "missing full target logits or invalid token")
    rows = logits[:n]
    predictions = target.reshape(-1)[:n].long()
    gold = predictions.new_tensor(truth)
    top = rows.topk(2, dim=1).values.float()
    selected = rows.gather(1, torch.stack([predictions, gold], 1)).float()
    results = torch.stack((predictions.float(), top[:, 0]-selected[:, 1], top[:, 0]-top[:, 1],
                           top[:, 0]-selected[:, 0]), 1).tolist()
    require(all(error == 0 and 0 <= gap < math.inf and 0 <= margin < math.inf
                and (int(pred) != tok or gap == 0) for (pred, gap, margin, error), tok
                in zip(results, truth, strict=True)), "invalid teacher argmax or logit gap")
    return [(int(t), gap, margin) for t, gap, margin, _ in results]


class Hooks:
    """Adapt the stock branch_replay installer in the disposable scheduler process only."""

    def __init__(self, stride):
        self.stride = stride
        self.steps = []
        self.cursor = 0
        self.first = None

    def schedule(self, row):
        self.truth, self.prompt = row["output_ids"], len(row["input_ids"])
        self.steps = schedule(row, self.stride)
        self.cursor, self.first = 0, None
        return self.steps

    def install(self, worker, module, jobs):
        forward = worker.forward_batch_generation
        prepare = module.DFlashVerifyInput.prepare_for_verify

        def capture(batch, *args, **kwargs):
            prefill = not batch.forward_mode.is_idle() and (
                batch.forward_mode.is_extend() or batch.is_extend_in_batch)
            result = forward(batch, *args, **kwargs)
            if prefill:
                logits = result.logits_output.next_token_logits
                require(logits is not None and logits.shape[0] == 1, "missing one-request prefill logits")
                self.first, = scores(self.truth[:1], result.next_token_ids, logits)
            return result

        def pad(spec, batch, target_worker, **kw):
            if self.cursor < len(self.steps) and not batch.forward_mode.is_idle():
                step = self.steps[self.cursor]
                start, n = step["offset"], step["n"]
                tokens = spec.draft_token.reshape(-1)
                pos = self.prompt + start
                require(tokens.numel() == WIDTH and spec.draft_token_num == WIDTH
                        and spec.positions.reshape(-1).tolist() == list(range(pos, pos+WIDTH))
                        and tokens[:n].tolist() == self.truth[start:start+n],
                        "misaligned teacher positions or forced prefix")
                # The parent installer has already copied the anchor and recorded inputs.
                # Never inject a future label into any unscored row or commit its state.
                with torch.inference_mode():
                    tokens[n:].zero_()
            return prepare(spec, batch, target_worker, **kw)

        worker.forward_batch_generation = capture
        module.DFlashVerifyInput.prepare_for_verify = pad
        INSTALL(worker, module, jobs)

    def audit_positions(self, step, truth, target, logits):
        require(step == self.steps[self.cursor] and self.truth == truth and logits is not None
                and logits.shape[0] == WIDTH, "wrong teacher window or sharded logits")
        self.cursor += 1
        begin = step["offset"]+1
        return scores(truth[begin:begin+step["n"]], target, logits)

    def report(self, records):
        if not records:
            return dict(scores=[])  # get_server_info() also runs before the first request.
        require(self.first is not None and records[0][0:3] == (0, "prefill", self.first[0] != self.truth[0]),
                "prefill changed before the audit")
        return dict(scores=[self.first, *records[1:]])

    @contextmanager
    def active(self):
        with patch.multiple(native, schedule=self.schedule, install=self.install,
                            audit_positions=self.audit_positions, report=self.report):
            yield


def scheduler_process(jobs, stride, *args, **kwargs):
    with Hooks(stride).active():
        return native.scheduler_process(jobs, *args, **kwargs)


def no_source(hardware):
    return {k: v for k, v in hardware.items() if k != "engine_source"}


def inputs(specs, limit):
    ledgers, settings, seen = {}, None, set()
    for spec in specs:
        label, sep, path = spec.partition("=")
        raw = nonsealed(Path(path if sep else label))
        if not sep:
            label = raw.parents[2].name if len(raw.parents) >= 3 else ""
        require(raw.name == "raw.jsonl" and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", label)
                and label not in ledgers, "expected distinct labels and raw.jsonl paths")
        folder = raw.parent
        header = bench.load(nonsealed(folder/"manifest.json"))
        require(header["split"] == "validation" and header["phase"] == "greedy" and header["freeze"] is None
                and header["prompts_sha256"] == PROMPTS and header["target"] == LOCK["teacher"]["revision"]
                and header["algorithm"] == "DFLASH" and header["width"] == WIDTH
                and header["hardware"].get("engine_source") and header["hardware"].get("gpu_uuid_hash")
                and header["resolved"]["chunked_prefill_size"] == -1,
                "requires unchunked, registered greedy validation data")
        end = bench.load(nonsealed(folder/"complete.json"))
        require("redaction" not in end and end["raw_sha256"] not in seen,
                "need independent unredacted validation ledgers")
        seen.add(end["raw_sha256"])
        meta, keyed = completed(folder)
        require(meta == header, "manifest changed during validation")
        config = {k: meta[k] for k in ("target", "draft_sha256", "draft_config_sha256",
                  "server_json_sha256", "resolved", "stopping", "seed_policy")}
        config["hardware"] = no_source(meta["hardware"])
        if settings is None:
            settings = config
        require(settings == config, "different weights, server settings or hardware")
        rows = list(keyed.values())
        for row in rows:
            require(row["params"] == bench.params("greedy", 128, meta["stopping"] == "natural_eos_or_cap")
                    and row["input_ids"] and len(row["input_ids"])+128 <= meta["resolved"]["context_length"],
                    "expected ordinary greedy validation settings")
        ledgers[label] = dict(meta=meta, rows=rows[:limit], raw_sha256=end["raw_sha256"],
                              manifest_sha256=end["manifest_sha256"])
    require(ledgers and (limit is None or limit > 0), "empty ledger or invalid limit")
    return ledgers


def check_runtime(sglang, ledgers):
    sources = bench.engine_sources(sglang, require_dmtp=True, require_qsa=True)
    hardware = bench.hardware(sources)
    ref = next(iter(ledgers.values()))["meta"]["hardware"]
    annotations = {"variant/base-python", "variant/flags", "variant/runner",
                   "study/runner", "study/patcher", "study/preset"}
    require(no_source(hardware) == no_source(ref) and
            sources == {k: v for k, v in ref["engine_source"].items() if k not in annotations},
            "first ledger must be the native control on this GPU")
    bases = {v["meta"]["hardware"]["engine_source"].get("variant/base-python") for v in ledgers.values()}
    bases.discard(None)
    if bases:
        root = Path(sglang.__file__).resolve().parents[2]
        inventory = {str(p.relative_to(root)): bench.sha(p) for p in (root/"python/sglang").rglob("*.py")}
        require(inventory and bases == {hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()},
                "reference engine differs from the variant base")
    return hardware


def replay(engine, row, stride, timeout):
    truth = row["output_ids"]
    with bench.deadline(timeout):
        reply = engine.generate(input_ids=list(row["input_ids"]),
                                sampling_params=bench.params("greedy", len(truth)))
        state, = engine.get_server_info()["internal_states"]
    data = state["dspark_info_record"]["linear_replay"]
    require(data["rid"] == reply["meta_info"]["id"] and list(reply["output_ids"]) == truth
            and data["completed"] == len(schedule(row, stride)) and len(data["scores"]) == len(truth),
            "incomplete or changed forced continuation")
    return data["scores"]


def measure(samples):
    n = len(samples)
    diffs = [gap for diff, gap, _, _ in samples if diff]
    paired = [changed for _, _, _, changed in samples if changed is not None]
    return dict(positions=n, different=len(diffs), difference_rate=len(diffs)/n,
                positive_gap=sum(gap > 0 for gap in diffs), tied_disagreements=sum(gap == 0 for gap in diffs),
                max_logit_gap=max(diffs, default=0.), mean_mismatch_gap=sum(diffs)/len(diffs) if diffs else None,
                min_top2_gap=min(s[2] for s in samples), self_repeat_positions=len(paired),
                self_repeat_different=sum(paired), self_repeat_rate=sum(paired)/len(paired) if paired else None)


def summarize(ledger, passes, stride):
    rows, groups = [], defaultdict(list)
    for row, copies in zip(ledger["rows"], passes, strict=True):
        truth = row["output_ids"]
        context = bucket(len(row["input_ids"])+len(truth))
        require(len(copies) >= 2 and all(len(x) == len(truth) for x in copies), "missing replay pass")
        stats = []
        for j, values in enumerate(copies):
            scored = []
            for i, (pred, gap, margin) in enumerate(values):
                require(0 <= gap < math.inf and 0 <= margin < math.inf and (pred != truth[i] or gap == 0),
                        "invalid replay result")
                item = [int(pred != truth[i]), gap, margin, int(pred != copies[0][i][0]) if j else None]
                scored.append(item)
                part = "prefill" if i == 0 else "continuation"
                for g in ("all", part, "context:"+context, "context:"+context+"/"+part,
                          row["lang"], row["lang"]+"/"+part, f"pass:{j}"):
                    groups[g].append(item)
            stats.append(scored)
        rows.append(dict(id=row["id"], trial=row["trial"], lang=row["lang"], context=context,
                         input_tokens=len(row["input_ids"]), output_tokens=len(truth),
                         original_verifies=row["audit"]["verify"], replay_verifies=len(schedule(row, stride)),
                         scores=stats))
    return dict(requests=len(rows), raw_sha256=ledger["raw_sha256"], manifest_sha256=ledger["manifest_sha256"],
                engine_source=ledger["meta"]["hardware"]["engine_source"],
                groups={k: measure(v) for k, v in groups.items()}, rows=rows)


def run(a):
    out, server_file = nonsealed(a.out), nonsealed(a.server)
    require(a.timeout > 0 and a.repeats >= 2 and 1 <= a.stride <= WIDTH and out.suffix == ".json"
            and not out.exists(), "use a new output JSON, positive timeout, stride 1..8 and at least two passes")
    ledgers = inputs(a.raw, a.limit)
    meta = next(iter(ledgers.values()))["meta"]
    cfg = SimpleNamespace(server=server_file, mode=meta["mode"], context_length=meta["resolved"]["context_length"])
    server, kind, draft, config = bench.configure(cfg, None)
    require(bench.sha(server_file) == meta["server_json_sha256"] and kind == "DFLASH"
            and (draft, config) == (meta["draft_sha256"], meta["draft_config_sha256"]),
            "wrong server JSON or serving weights")
    require(not any(v for k, v in os.environ.items() if k.startswith(("Q4_DYNAMIC_", "SGLANG_Q4_")))
            and os.getenv("SGLANG_RAGGED_VERIFY_MODE", "static") == "static",
            "unset dynamic and hotpath flags before starting the stock audit")
    out.parent.mkdir(parents=True, exist_ok=True)
    bench.check_target(Path(server["model_path"]), out.parent)
    import sglang
    from sglang.srt.entrypoints.engine import Engine
    hardware = check_runtime(sglang, ledgers)
    # Keep repeats in separate passes, alternating ledgers by measured request number.
    work = [(name, i, row) for i in range(max(len(v["rows"]) for v in ledgers.values()))
            for name, v in ledgers.items() if i < len(v["rows"]) for row in (v["rows"][i],)]
    jobs = [dict(input_ids=row["input_ids"], output_ids=row["output_ids"]) for _, _, row in work]*a.repeats

    class Replay(Engine):
        run_scheduler_process_func = staticmethod(partial(scheduler_process, jobs, a.stride))

    engine = Replay(**server)
    passes = {k: [[] for _ in v["rows"]] for k, v in ledgers.items()}
    try:
        resolved, width = bench.inspect_engine(engine, server, kind)
        require(resolved == meta["resolved"] and width == WIDTH, "wrong resolved runtime")
        for j in range(a.repeats):
            for n, (name, i, row) in enumerate(work, 1):
                passes[name][i].append(replay(engine, row, a.stride, a.timeout))
                if n % 20 == 0 or n == len(work):
                    print(f"pass {j+1}/{a.repeats}  requests {n}/{len(work)}", flush=True)
    finally:
        engine.shutdown()
    results = {name: summarize(v, passes[name], a.stride) for name, v in ledgers.items()}
    result = dict(schema=SCHEMA, timed=False, teacher_forced=True, split="validation", stride=a.stride,
                  width=WIDTH, filler_id=0, repeats=a.repeats, control=next(iter(ledgers)),
                  target=meta["target"], draft_sha256=draft, draft_config_sha256=config,
                  server_json_sha256=meta["server_json_sha256"], hardware=hardware, resolved=resolved,
                  script_sha256=bench.sha(__file__), branch_replay_sha256=bench.sha(native.__file__),
                  scope="Untimed fixed-stride same-prefix replay. Original verification boundaries are unknown. "
                        "Floating-point execution and argmax may differ from generation, even for the control. "
                        "Only the scored prefix of each eight-row block is committed. Later rows are zero-filled. "
                        "All passes count toward recorded differences. Self-repeats compare each later pass to pass 0.",
                  score_columns=COLUMNS, ledgers=results)
    atomic_json(out, result)
    print(json.dumps({key: r["groups"]["all"] for key, r in results.items()}), flush=True)
    if a.strict and any(r["groups"]["all"]["different"] for r in results.values()):
        raise SystemExit("at least one recorded token disagreed with the stock teacher replay")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--raw", required=True, metavar="LABEL=RAW.JSONL", nargs="+", action="extend",
                   help="Native control first, then optional peers with identical hardware, weights and config")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--limit", type=int, help="First N measured requests per ledger, including trials")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--strict", action="store_true", help="Exit nonzero on disagreement after writing results")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
