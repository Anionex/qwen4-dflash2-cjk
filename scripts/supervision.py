"""Count unique response tokens, anchor positions and actual labels in a saved schedule."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from common import atomic_json
from train_groups import bucket


def exposure(schedule):
    seen, by_id = Counter(), {}
    for update in schedule:
        for r in update:
            name, n, cut = r["id"], r["input_tokens"], r["prompt_tokens"]
            signature = r["ids_sha256"], r["lang"], r["bucket"], n, cut
            saved, anchors, labels = by_id.setdefault(name, (signature, set(), set()))
            if (signature != saved or seen[name] != r["visit"] or r["bucket"] != bucket(n)
                    or not 0 < cut < n or n - cut != r["supervised_tokens"]):
                raise ValueError("sequence changed for " + name)
            seen[name] += 1
            positions = r["anchors"]
            if (not positions or len(set(positions)) != len(positions)
                    or not all(cut <= a < n-1 for a in positions)):
                raise ValueError("invalid anchor selection for " + name)
            anchors.update(positions)
            slots = 0
            for a in positions:
                targets = range(a+1, min(n, a+8))
                labels.update(targets)
                slots += len(targets)
            if slots != r["prediction_slots"]:
                raise ValueError("supervised slot count changed for " + name)
    groups = defaultdict(Counter)
    for name, ((_, language, length, n, cut), anchors, labels) in by_id.items():
        for key in ("all", language, length, length+"/"+language):
            groups[key].update(unique_samples=1, visits=seen[name], unique_response_tokens=n-cut,
                               unique_prompt_tokens=cut, supervised_tokens=(n-cut)*seen[name],
                               unique_anchors=len(anchors), unique_predicted_positions=len(labels))
    return dict(groups)


def report(run, step=None):
    read = lambda path: json.loads((run/path).read_bytes())
    identity, audit, schedule = read("run.json"), read("audit.json"), read("schedule.json")
    sha = hashlib.sha256(json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if sha != identity["schedule_sha256"] or sha != audit["schedule_sha256"]:
        raise ValueError("different saved schedule")
    step = audit["step"] if step is None else step
    if not 1 <= step <= audit["step"] <= len(schedule):
        raise ValueError("step outside completed schedule")
    groups = exposure(schedule[:step])
    # A restarted run can have multiple entries for the same step. The final entry wins.
    events = {r["step"]: r for r in map(json.loads, (run/"progress.jsonl").read_bytes().splitlines())
              if r["event"] == "train" and r["step"] <= step}
    if set(events) != set(range(1, step+1)):
        raise ValueError("missing completed update")
    for i, update in enumerate(schedule[:step], 1):
        row = events[i]
        if (row["examples"] != [r["id"] for r in update]
                or row["anchors"] != sum(len(r["anchors"]) for r in update)
                or row["prediction_slots"] != sum(r["prediction_slots"] for r in update)
                or row["assistant_tokens"] != sum(r["supervised_tokens"] for r in update)):
            raise ValueError("training trace disagrees with schedule at step " + str(i))
        for r in update:
            for key in ("all", r["lang"], r["bucket"], r["bucket"]+"/"+r["lang"]):
                groups[key].update(input_tokens=r["input_tokens"], anchors=len(r["anchors"]),
                                   prediction_slots=r["prediction_slots"])
    if step == audit["step"]:
        for group, counts in audit["groups"].items():
            if any(groups[group][k] != v for k, v in counts.items() if k in groups[group]):
                raise ValueError("different realized counts in " + group)
    return dict(step=step, schedule_sha256=sha, groups=groups,
                cuda_event_seconds=sum(r["cuda_event_seconds"] or 0 for r in events.values()),
                scope="Unique positions use (prompt ID, absolute index). All other counts include reuse.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--step", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = report(args.run, args.step)
    atomic_json(args.out, result)
    print(json.dumps(result["groups"]["all"]))
