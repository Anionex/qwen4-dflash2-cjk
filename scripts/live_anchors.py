"""Pair a uniform DFlash2 control with anchor offsets visited during live verification."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from specforge.algorithms.objectives.inputs import sample_seed, select_anchors

import bench
import live_capture as live
import supervision
import train
from common import LOCK, ROOT, TAPS, atomic_json, read_rows, token_hash
from continuation_audit import nonsealed
from live_select import require, validation_exclusions
from train_data import assert_disjoint, holdout_records, index_records
from train_schedule import digest, schedule, summarize


ARMS = ("matched-uniform", "live")


def offsets(qa):
    """Map a committed offset to the number of accepted successors still in the tap."""
    kept = qa["kept"]
    starts = {}
    pos = 0
    for step in qa["steps"]:
        off, n = step["offset"], step["commit"]
        require(type(off) is int and off == pos and type(n) is int and 1 <= n <= live.WIDTH
                and step["accepted"] == n-1 and off < kept, "invalid verification boundary")
        if off + 1 < kept:
            starts[off] = min(n-1, kept-off-1)
        pos += n
    require(starts and pos == kept + qa["discarded_after_stop"], "no usable starts or incomplete commit")
    return starts


def verified_offsets(bank, a):
    """Revalidate selected receipts, including full tap bytes, exactly once for both arms."""
    index = a.train
    summary = bench.load(nonsealed(index.parent/"summary.json"))
    recipe = bench.load(nonsealed(bank/"recipe.json"))
    fields = recipe["fields"]
    source, hashes = summary["origin"], summary["sha256"]
    require(summary["schema"] == "live-select/v1" and fields["schema"] == live.SCHEMA
            and fields["split"] == "train" and live.signature(fields) == recipe["sha256"] == source["recipe"]
            and fields["teacher"] == source["teacher"] == LOCK["teacher"]["revision"]
            and fields["draft_revision"] == source["draft_revision"] == LOCK["incoai"]["revision"]
            and fields["draft"] == source["draft"] and fields["tap_ids"] == list(TAPS)
            and fields["sampling"] == source["sampling"] == dict(
                bench.params("greedy", fields["sampling"]["max_new_tokens"], natural=True),
                skip_special_tokens=False), "expected a selected greedy training bank")
    require(bench.sha(index) == hashes["train"] and bench.sha(a.val) == hashes["val"]
            and bench.sha(a.bindings) == hashes["bindings"]
            and bench.sha(ROOT/"configs/draft.yaml") == hashes["config"]
            and bench.sha(a.init/"config.json") == source["draft"]["config_sha256"]
            and hashes["init"] == source["draft"]["weights_sha256"] == bench.locked_draft("incoai")[1]
            and hashes["base"] == bench.locked_draft("original")[1], "changed selection or model identity")
    qa_path = nonsealed(bank/"qa.jsonl")
    capture = summary["capture"]
    require(capture == bench.load(nonsealed(bank/"summary.json")) and capture["recipe"] == recipe["sha256"]
            and bench.sha(qa_path) == capture["sha256"]["qa"], "changed QA ledger")
    val_ids, val_streams, val_prompts = validation_exclusions(a.val)
    entries = list(read_rows(index))
    selected = {r["id"]: r for r in entries}
    require(len(entries) == len(selected) == summary["selection"]["selected"]
            and sum(r["assistant_tokens"] for r in entries) == summary["selection"]["tokens"],
            "changed selected supervision")
    starts, skipped = {}, 0
    nonsealed(bank/"taps")
    nonsealed(bank/"records")
    for i, (qa, pair) in enumerate(zip(read_rows(qa_path), fields["plan"], strict=True)):
        key = qa["id"]
        require([key, qa["prompt_sha256"]] == pair and qa["recipe"] == recipe["sha256"]
                and key not in val_ids and qa["input_sha256"] not in val_streams
                and qa["prompt_sha256"] not in val_prompts, "non-training or reordered verification request")
        if key not in selected:
            continue
        entry = selected[key]
        path = nonsealed(index.parent/entry["path"])
        require(path == bank/"taps"/(qa["input_sha256"] + ".safetensors") and key not in starts,
                "foreign or duplicate feature")
        rec = live.receipt(bank, i, recipe)
        row, feature = rec["response"], rec["feature"]
        require(qa == rec["qa"] and feature and entry == dict(feature["index"], path=entry["path"],
                prompt_sha256=qa["prompt_sha256"], feature_sha256=feature["sha256"]),
                "QA, selected feature or file hash mismatch")
        answer = row["output_ids"][:qa["kept"]]
        require(len(row["prompt_ids"]) == entry["prompt_tokens"] and len(answer) == entry["assistant_tokens"]
                and token_hash(row["prompt_ids"] + answer) == entry["input_sha256"]
                and all(s["path"][0] == answer[s["offset"]] for s in qa["steps"]),
                "committed anchor or aligned prefix mismatch")
        starts[key] = offsets(qa)
        skipped += len(qa["steps"]) - len(starts[key])
    require(starts.keys() == selected.keys(), "missing selected offset records")
    identity = dict(recipe=source["recipe"], selection_sha256=bench.sha(index.parent/"summary.json"),
                    qa_sha256=capture["sha256"]["qa"], offsets_sha256=digest(starts),
                    input_sha256=hashes, selected_rows=len(starts), offsets=sum(map(len, starts.values())),
                    dropped_terminal_offsets=skipped)
    return starts, identity


class Sampler:
    """Share the exact per-position random scores used by SpecForge host_anchor_inputs."""

    def __init__(self, starts, arm, seed):
        require(arm in ARMS, "unknown anchor comparison")
        self.starts, self.arm, self.seed = starts, arm, seed
        self.visits = Counter()

    def draw(self, key, first, supervised, count):
        offsets = self.starts[key]
        n = min(len(offsets), count)
        require(n > 0 and min(offsets) >= 0 and max(offsets) < supervised-1, "invalid live offset pool")
        # Exactly L-1 scores, so an eligible position has the same draw in both arms.
        length = first + supervised - 1
        valid = torch.zeros((1, length), dtype=torch.bool)
        if self.arm == "live":
            valid[0, [first + off for off in offsets]] = True
        else:
            valid[0, first:] = True
        seed = sample_seed(self.seed, key, self.visits[key])
        self.visits[key] += 1
        scores = np.random.Generator(np.random.PCG64(seed)).random(length)
        anchors, keep = select_anchors(valid, torch.from_numpy(scores)[None], n, stable=True)
        require(keep.all(), "padded or unavailable anchor")
        return anchors[keep].tolist()


def visits(plan):
    """Same row order, visit counts, visit weights and anchor counts at every step."""
    return [[{k: v for k, v in row.items() if k not in ("prediction_slots", "anchors")}
             | {"count": len(row["anchors"])} for row in update] for update in plan]


def profile(plan, starts, *, live_only=False):
    """Quantify coverage and frozen-IncoAI selection bias on the sampled training positions."""
    groups = summarize(plan)
    for key, values in supervision.exposure(plan).items():
        groups[key] = dict(groups[key], **values)
    bias = defaultdict(Counter)
    seen = set()
    for update in plan:
        current = set()
        for row in update:
            name, lang, b = row["id"], row["lang"], row["bucket"]
            pool = starts[name]
            for absolute in row["anchors"]:
                off = absolute - row["prompt_tokens"]
                at = (name, off)
                require(at not in current, "duplicate anchor in one optimizer update")
                current.add(at)
                on_path = off in pool
                require(on_path or not live_only, "live arm drew an unvisited position")
                for key in ("all", lang, b, b + "/" + lang):
                    bias[key].update(on_path=int(on_path), unique_on_path=int(on_path and at not in seen),
                                     first=int(off == 0), after_128=int(off >= 128),
                                     accepted_on_path=pool.get(off, 0),
                                     no_hits_on_path=int(on_path and not pool[off]))
                seen.add(at)
    for key, group in groups.items():
        stats = bias[key]
        group.update(stats, on_path_share=stats["on_path"] / group["anchors"],
                     first_share=stats["first"] / group["anchors"],
                     mean_observed_hits=(stats["accepted_on_path"] / stats["on_path"]
                                         if stats["on_path"] else None))
    return groups


def design(a, starts, origin):
    cfg = train.draft_config()
    rows = index_records(a.train, cfg)
    assert_disjoint(rows, holdout_records(a.val))
    baseline = schedule(rows, a, cfg)
    reference = bench.load(a.train.parent/"summary.json")["planned"]
    require(digest(baseline) == reference["schedule_sha256"],
            "selection forecast differs from the original C schedule, check seed, budget and sampler")
    plans = {arm: schedule(rows, a, cfg, sampler=Sampler(starts, arm, a.seed)) for arm in ARMS}
    common = visits(plans[ARMS[0]])
    require(common == visits(plans["live"]), "unpaired row or update budgets")
    left = a.anchor_budget
    for update in common:
        n = min(a.anchors * a.batch, left)
        require(sum(r["count"] for r in update) == n, "unmatched anchor count")
        left -= n
    require(left == 0, "incomplete paired schedule")
    controls = {k: v for k, v in vars(a).items() if not isinstance(v, Path) and k not in ("resume", "stop_after")}
    report = dict(schema="live-anchors/v1", source=origin, controls=controls,
                  code_sha256={k: bench.sha(Path(__file__).with_name(k)) for k in
                               ("live_anchors.py", "train.py", "train_schedule.py", "live_capture.py")},
                  shared_visits_sha256=digest(common), schedules={})
    for name, plan in {"original-C": baseline, **plans}.items():
        groups = profile(plan, starts, live_only=name == "live")
        report["schedules"][name] = dict(sha256=digest(plan), groups=groups)
    return report


def train_one(a, arm, starts, study, resume):
    path = a.out/arm
    args = argparse.Namespace(**{**vars(a), "out": path, "resume": resume and path.exists()},
                              live_anchor_arm=arm, live_anchor_design_sha256=digest(study))
    expected = study["schedules"][arm]["sha256"]

    def schedule_fn(records, options, cfg):
        plan = schedule(records, options, cfg, sampler=Sampler(starts, arm, a.seed))
        require(digest(plan) == expected, "training inputs changed after pair construction")
        return plan

    before = time.monotonic()
    train.run(args, schedule_fn=schedule_fn)
    elapsed = time.monotonic() - before
    saved = bench.load(path/"run.json")
    require(saved["schedule_sha256"] == expected and saved["options"]["live_anchor_arm"] == arm
            and saved["options"]["live_anchor_design_sha256"] == digest(study)
            and all(saved["sha256"][k] == study["source"]["input_sha256"][k]
                    for k in ("base", "config", "train", "val", "init", "bindings")),
            "changed training fingerprint")
    plan, actual = bench.load(path/"schedule.json"), bench.load(path/"audit.json")
    last = actual["step"]
    checkpoints = sorted(set(range(a.save_every, last+1, a.save_every)) | {last})
    for step in checkpoints:
        folder = path/f"step-{step:06d}"
        report = supervision.report(path, step)
        groups = profile(plan[:step], starts, live_only=arm == "live")
        require(all(groups[k][field] == n for k, counts in report["groups"].items()
                    for field, n in counts.items()), "executed supervision differs from offset audit")
        audit = bench.load(folder/"roundtrip.json")
        require(audit["bitwise_equal"] and not audit["config_differences"]
                and audit["export_sha256"] == bench.sha(folder/"serving/model.safetensors"),
                "missing or changed serving checkpoint")
        atomic_json(folder/"anchor-exposure.json", dict(report, groups=groups, arm=arm,
                    design_sha256=digest(study), export_sha256=audit["export_sha256"]))
    result = dict(arm=arm, step=last, complete=actual["complete"], attempt_wall_seconds=elapsed,
                  totals=actual["totals"], schedule_sha256=expected)
    train.log(a.out, event="arm", **result)
    return result


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("bank", None), ("indices", None), ("out", None),
                          ("val", "work/pilot/indices/val.jsonl"), ("bindings", "work/bindings.safetensors"),
                          ("base", "models/original"), ("init", "models/incoai")):
        p.add_argument("--" + name, type=Path, required=default is None, default=default)
    p.add_argument("--mode", choices=("both", *ARMS), default="both")
    p.add_argument("--plan-only", action="store_true", help="Print the aggregate forecast without writing a run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for key, value in (("anchor-budget", 38400), ("anchors", 48), ("batch", 4), ("seed", 42),
                       ("save-every", 100), ("chunk", 32), ("lr", 1e-5)):
        p.add_argument("--" + key, type=type(value), default=value)
    opts = p.parse_args(argv)
    for key, value in vars(opts).items():
        if isinstance(value, Path):
            setattr(opts, key, nonsealed(value))
    flags = ["--arm", "C", "--train", str(nonsealed(opts.indices/"C.jsonl")),
             "--defer-validation", "--checkpoint-loss"]
    for k, v in vars(opts).items():
        if v is not None and k not in ("bank", "indices", "mode", "plan_only", "resume"):
            flags += ["--" + k.replace("_", "-"), str(v)]
    return opts, train.args_for(flags)


def run(opts, a):
    start = time.monotonic()
    if not opts.plan_only:
        require(opts.resume == a.out.exists(), "use a fresh output or resume the existing pair")
    starts, origin = verified_offsets(opts.bank, a)
    study = design(a, starts, origin)
    preview = {name: v["groups"]["all"] for name, v in study["schedules"].items()}
    print(json.dumps(dict(source=origin, schedules=preview), allow_nan=False), flush=True)
    if opts.plan_only:
        return study
    if opts.resume:
        require(bench.load(a.out/"pair.json") == study, "changed paired design or source on resume")
    else:
        a.out.mkdir(parents=True)
        atomic_json(a.out/"pair.json", study)
    train.log(a.out, event="verified", seconds=time.monotonic()-start, design_sha256=digest(study))
    for arm in ARMS if opts.mode == "both" else (opts.mode,):
        train_one(a, arm, starts, study, opts.resume)
    train.log(a.out, event="finished", attempt_wall_seconds=time.monotonic()-start)
    return study


if __name__ == "__main__":
    run(*args_for())
