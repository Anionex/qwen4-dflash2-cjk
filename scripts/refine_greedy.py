"""Re-run scale CE400 with per-anchor greedy teacher labels through the first divergence.

From the training checkout, run `python scripts/refine_greedy.py`, optionally
with --resume. The 500-step schedule stops at step 400. The original input IDs,
five causal taps, predecessor IDs and anchor schedule are never rewritten.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

import train
from common import ROOT, atomic_json, read_rows


CONTROL_SHA = "705a5987089ab5d03753d0311812c4c5479a633cdc1aa8d3d9114d65f3e16741"
FIELDS = ("eligible", "sample_differs", "retained", "corrected", "tied_max", "corrected_tie")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@torch.no_grad()
def relabel(sample, mask, greedy, tied):
    """Inputs contain proposal slots only. Keep the first mismatch, censor its successors."""
    require(sample.shape == mask.shape == greedy.shape == tied.shape and sample.ndim == 2,
            "misaligned teacher targets")
    valid = mask.bool()
    differs = valid & (sample != greedy)
    # A teacher row after a mismatched token conditions on the sampled branch.
    # It is still usable by another anchor whose prefix really contains that token.
    cut = (~valid | differs).int()
    keep = valid & (cut.cumsum(-1) == cut)
    changed = differs & keep
    stats = torch.stack((valid, differs, keep, changed, valid & tied, changed & tied), -1)
    return torch.where(keep, greedy, sample), mask * keep, stats


@torch.no_grad()
def project(teacher, chunk):
    """Project the saved H[label_position-1] with the shared frozen BF16 head once."""
    if teacher is None or teacher.head is None or teacher.head.weight.requires_grad:
        raise ValueError("expected verified teacher states and a frozen output head")
    states = teacher.values
    require(states.ndim == 3 and states.shape[1] == 8 and states.dtype == torch.bfloat16
            and teacher.head.weight.dtype == states.dtype and chunk > 0, "bad teacher layout")
    winners, ties, finite = [], [], []
    for slab in states.split(chunk):
        # Skip the known anchor. The same shape is used for padded blocks and
        # clipped tails; those rows are excluded from every supervision count.
        logits = teacher.head(slab[:, 1:])
        best, token = logits.max(-1)  # first vocabulary ID wins ties, as in torch.argmax
        finite.append(torch.isfinite(best).all())
        logits.scatter_(-1, token.unsqueeze(-1), -torch.inf)
        ties.append(best == logits.amax(-1))
        winners.append(token)
        del logits
    if not torch.stack(finite).all():
        raise FloatingPointError("nonfinite greedy teacher maximum")
    return torch.cat(winners), torch.cat(ties)


class GreedyObjective:
    """Change the deferred CE supervision before SpecForge computes D-PACE weights."""

    def __init__(self, base, chunk):
        self.base, self.chunk = base, chunk
        self.pending = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, runtime, batch, **context):
        prepared = self.base(runtime, batch, **context)
        (pred,) = prepared.predictions
        greedy, tied = project(pred.teacher, self.chunk)
        labels, mask, counts = relabel(pred.labels[:, 1:], pred.mask[:, 1:], greedy, tied)
        # Keep the known anchor and all predecessor IDs intact. Every retained
        # predecessor either belongs to the input or agreed with the teacher.
        updated = replace(pred, teacher=None, labels=torch.cat((pred.labels[:, :1], labels), 1),
                          mask=torch.cat((pred.mask[:, :1], mask), 1))
        n = len(batch["input_ids"])
        self.pending.append((counts.reshape(n, -1, 7, len(FIELDS)).sum(1),
                             greedy.masked_fill(~pred.mask[:, 1:].bool(), -1)))
        return replace(prepared, predictions=(updated,))

    def collect(self, visits):
        """After synchronization, record one row per visit even when microbatched."""
        count, ids = zip(*self.pending, strict=True)
        c = torch.cat(count).cpu()
        projected = torch.cat(ids).cpu().contiguous()
        self.pending.clear()
        by_lang = {}
        for row, visit in zip(c, visits, strict=True):
            require(int(row[:, 0].sum()) == visit["prediction_slots"]
                    and int(row[0, 2]) == len(visit["anchors"]), "per-visit mask changed")
            by_lang.setdefault(visit["lang"], torch.zeros_like(row)).add_(row)
        return dict(by_lang={k: value.tolist() for k, value in by_lang.items()},
                    projected_rows=projected.numel(),
                    greedy_sha256=hashlib.sha256(projected.numpy().tobytes()).hexdigest())


def summarize(out):
    """Rebuild the training audit from successful updates, including resumed jobs."""
    run, audit, schedule = (json.loads((out / f"{name}.json").read_text())
                            for name in ("run", "audit", "schedule"))
    require(train.digest(schedule) == run["schedule_sha256"] == audit["schedule_sha256"],
            "schedule fingerprint mismatch")
    steps = {}
    for row in read_rows(out / "progress.jsonl"):
        if row["event"] == "train" and row["step"] <= audit["step"]:
            i = row["step"]
            require(row["examples"] == [r["id"] for r in schedule[i-1]], "visit order changed")
            require(steps.setdefault(i, row["greedy"]) == row["greedy"],
                    "repeated training step changed teacher targets")
    require(sorted(steps) == list(range(1, audit["step"]+1)), "incomplete relabel ledger")
    groups = defaultdict(lambda: torch.zeros((7, len(FIELDS)), dtype=torch.int64))
    for item in steps.values():
        for lang, values in item["by_lang"].items():
            counts = torch.tensor(values, dtype=torch.int64)
            groups[lang] += counts
            groups["all"] += counts
    report = {}
    for lang, values in groups.items():
        slots = {k: column.tolist() for k, column in zip(FIELDS, values.T, strict=True)}
        eligible, diff, retained, corrected, ties, ctie = values.T
        require(int(eligible.sum()) == audit["groups"][lang]["prediction_slots"]
                and int(retained[0]) == audit["groups"][lang]["anchors"]
                and (corrected <= diff).all() and (diff <= eligible).all()
                and (retained <= eligible).all() and (ctie <= corrected).all()
                and (ctie <= ties).all() and (ties <= eligible).all()
                and (retained[1:] <= retained[:-1] - corrected[:-1]).all(),
                "supervision does not match recorded visits")
        slots["censored"] = (eligible-retained).tolist()
        slots["retained_unchanged"] = (retained-corrected).tolist()
        report[lang] = dict(by_proposal=slots, totals={k: sum(v) for k, v in slots.items()})
    return dict(step=audit["step"], schedule_horizon=run["options"]["steps"],
                schedule_sha256=run["schedule_sha256"], run_sha256=train.sha(out/"run.json"),
                projection="BF16 frozen LM head on H[label_position-1], argmax, lowest ID wins ties",
                fields=list(FIELDS), slot_order=list(range(1, 8)),
                scope="Sampled prefixes. Counts precede the selector top-k mask and D-PACE credit. "
                      "Projected rows include padding. Eligible counts exclude anchors and padding.",
                greedy_sha256=train.digest([steps[i]["greedy_sha256"] for i in sorted(steps)]),
                projected_rows=sum(v["projected_rows"] for v in steps.values()), groups=report)


def run(args, reference=None):
    """Use the existing trainer, scoping all overrides to this single offline job."""
    old_needs, old_factory, old_update = train.needs_teacher, train.runtime_for, train.update_once
    require(not old_needs(args) and not hasattr(args, "prefix_objective")
            and args.weighting == "dpace" and args.selector == 1, "expected the original CE recipe")
    if reference:
        require(train.sha(reference) == CONTROL_SHA, "unknown scale CE control")
        parent = json.loads(reference.read_text())
        options = {k: v for k, v in vars(args).items() if k in parent["options"]}
        require(options == parent["options"], "changed CE control options")
        inputs = dict(base=args.base/"model.safetensors", init=args.init/"model.safetensors",
                      bindings=args.bindings, train=args.train, val=args.val, config=ROOT/"configs/draft.yaml")
        require({k: train.sha(v) for k, v in inputs.items()} == parent["sha256"],
                "changed CE control inputs")
        args.greedy_control_sha256 = CONTROL_SHA
    args.greedy_objective_sha256 = train.sha(__file__)

    def checked_schedule(records, a, config):
        plan = train.schedule(records, a, config)
        if reference:
            require(train.digest(plan) == parent["schedule_sha256"], "CE control schedule changed")
        return plan

    def factory(model, a):
        runtime = old_factory(model, a)
        runtime.objective = GreedyObjective(runtime.objective, a.chunk)
        return runtime

    def update(a, runtime, opt, step, visits, records):
        item = old_update(a, runtime, opt, step, visits, records)
        return dict(item, greedy=runtime.objective.collect(visits))

    try:
        # Ask the normal loader to verify the head sidecars. The loss stays CE.
        train.needs_teacher = lambda a: True
        train.runtime_for, train.update_once = factory, update
        train.run(args, schedule_fn=checked_schedule)
    finally:
        train.needs_teacher, train.runtime_for, train.update_once = old_needs, old_factory, old_update
    report = summarize(args.out)
    atomic_json(args.out/"greedy-summary.json", report)
    print(json.dumps(report["groups"]["all"], ensure_ascii=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=Path("work/scale/runs/C/run.json"))
    p.add_argument("--out", type=Path, default=Path("work/scale/refine/C"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, default=400)
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    if a.audit_only:
        report = summarize(a.out)
        require(report == json.loads((a.out/"greedy-summary.json").read_text()), "changed summary")
        print(json.dumps(report, indent=2))
        return
    if not 1 <= a.stop_after <= 400:
        p.error("this experiment ends at step 400 of the original 500-step schedule")
    args = train.args_for([
        "--base", "models/original", "--init", "models/incoai", "--bindings", "work/bindings.safetensors",
        "--train", "work/scale/indices/C.jsonl", "--val", "work/pilot/indices/val.jsonl",
        "--arm", "C", "--anchor-budget", "96000", "--save-every", "100", "--chunk", "32",
        "--lr", "1e-5", "--seed", "42", "--anchors", "48", "--batch", "4", "--checkpoint-loss",
        "--stop-after", str(a.stop_after), "--out", str(a.out), *(["--resume"] if a.resume else [])])
    run(args, a.reference)


if __name__ == "__main__":
    main()
