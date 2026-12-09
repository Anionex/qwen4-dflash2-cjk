"""CPU sensitivity analysis for Greedy400. No model, training features or held-out inputs.

For each visited block consider fixing the first ranking error at position 1 or 2.
Each correction adds one accepted proposal; the next token is the teacher bonus.
Dynamic programming follows the new anchor, including anchors the original walk skipped.
The oracle is an upper bound for this one-repair model only. No throughput is measured.
"""
import argparse
from itertools import takewhile
import json
from pathlib import Path

from common import ROOT, LOCK, read_rows
from continuation_audit import nonsealed
from validation_prefix import digest, evaluate_trace


def calls(row, rate, depth=2, cap=128):
    """Expected verify calls for independent corrections, or optimum if rate is None."""
    n = min(row["tokens"], cap)-1
    trace = bytes.fromhex(row["masks"])
    if (n < 1 or len(trace) != 3*(row["tokens"]-1) or not 1 <= depth <= 7
            or rate is not None and not 0 <= rate <= 1):
        raise ValueError("invalid row or repair policy")
    values = [0.] * (n+3)
    for pos in reversed(range(n)):
        selected, _, covered = trace[pos*3:pos*3+3]
        if selected & ~covered or covered > 127:
            raise ValueError("selected label outside candidate set")
        slots = min(7, n-pos)
        hits = next((i for i in range(slots) if not selected & (1 << i)), slots)
        after = pos + hits + 1
        unchanged = values[after]
        if hits < min(depth, slots) and covered & (1 << hits):
            improved = values[after+1]
            unchanged = (min(unchanged, improved) if rate is None else
                         (1-rate)*unchanged + rate*improved)
        values[pos] = 1 + unchanged
    return values[0]


def summarize(trace):
    rows = trace["rows"]
    if (digest(rows) != trace["rows_sha256"] or len(rows) != 98
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("expected the unaltered 98-prompt validation trace")
    zh = [r for r in rows if r["lang"] == "zh"]
    if len(zh) != 29:
        raise ValueError("expected 29 Chinese prompts")
    base = sum(evaluate_trace(row, 128)["verifies"] for row in zh)
    result = {}
    for rate in (0., .1, .2, .3, .5, 1., None):
        v = sum(calls(r, rate) for r in zh)
        if rate == 0 and v != base:
            raise ValueError("unaltered replay disagrees with validation")
        result["oracle" if rate is None else str(rate)] = dict(expected_calls=v, al_ratio=base/v)
    return dict(rows_sha256=trace["rows_sha256"], validation_sha256=trace["shared"]["validation_sha256"],
                prompts=len(zh), base_calls=base, sensitivity=result)


def paired_prefixes(work):
    """Compare independently generated trajectories only while their prompt and context match."""
    def raw(study, target):
        rows = {}
        for row in read_rows(nonsealed(work/study/"generated/raw.jsonl")):
            sample = row["sampling"]
            if (row["id"] in rows or row["teacher_revision"] != LOCK["teacher"]["revision"]
                    or (sample["temperature"], sample["top_k"], sample["top_p"]) != target):
                raise ValueError("duplicate answer, changed teacher or unexpected sampling")
            rows[row["id"]] = row
        return rows

    sampled, greedy = raw("pilot", (1., 20, .95)), raw("greedy-short", (0., 1, 1.))
    if len(sampled) != 1020 or len(greedy) != 800 or not greedy.keys() <= sampled.keys():
        raise ValueError("expected all paired short training examples")
    common = []
    for key, a in greedy.items():
        b = sampled[key]
        if a["prompt_ids"] != b["prompt_ids"] or a["lang"] != b["lang"]:
            raise ValueError("unaligned training prompts")
        if a["lang"] == "zh":
            common.append(sum(1 for _ in takewhile(lambda x: x[0] == x[1], zip(a["output_ids"], b["output_ids"]))))
    return dict(pairs=len(greedy), zh=len(common),
                identical_first_n={str(n): sum(t >= n for t in common) for n in (1, 2, 4, 8, 16, 32, 128)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-work", type=Path, help="Optional original training logs directory")
    a = p.parse_args()
    lock = json.loads((ROOT/"evidence/online/selection-10.json").read_text())
    result = dict(scope=__doc__, split="validation", draft="MixEarly", cap=128, slots=[1, 2])
    for name in ("grid-replayed", "grid-live"):
        trace = json.loads((ROOT/"evidence/blends"/name/"MixEarly.trace.json").read_text())
        if trace["draft"]["weights_sha256"] != lock["candidates"]["MixEarly"]["weights"]:
            raise ValueError("unexpected MixEarly weights")
        result[name] = summarize(trace)
    if a.training_work:
        result["training_trajectory_comparison"] = paired_prefixes(a.training_work)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
