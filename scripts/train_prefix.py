"""Optional DFlash2 prefix sampling and a CPU-only audit of any saved schedule.

Run `python scripts/train_prefix.py RUN --prefix 128` to compare old and new
runs. Positions are zero-based relative to the start of the assistant reply.
The prefix limits only the block's anchor. Tokens after it remain valid labels.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from train_groups import bucket


class PrefixSampler:
    """Draw every eligible position once before recycling that sample's pool."""

    def __init__(self, seed, prefix):
        if prefix < 1:
            raise ValueError("prefix must be positive")
        self.seed, self.prefix = seed, prefix
        self.pools, self.rounds = {}, Counter()

    def draw(self, ident, first, supervised, count):
        size = min(self.prefix, supervised - 1)
        count = min(count, size)
        if count < 1 or first < 0:
            raise ValueError(f"no eligible anchors for {ident}")
        pool = self.pools.setdefault(ident, [])
        if len(pool) >= count:
            offsets = pool[-count:]
            del pool[-count:]
        else:
            # Finish the old cycle first. In the new cycle, defer its tail so
            # that one visit never uses the same anchor twice across a boundary.
            rng = random.Random(f"prefix-v1/{self.seed}/{self.rounds[ident]}/{ident}")
            self.rounds[ident] += 1
            tail = set(pool)
            fresh = [i for i in range(size) if i not in tail]
            rng.shuffle(fresh)
            take = count - len(pool)
            offsets = pool + fresh[:take]
            remaining = fresh[take:] + pool
            if pool:
                rng.shuffle(remaining)
            self.pools[ident] = remaining
        return [first + i for i in sorted(offsets)]


def coverage(steps, prefix, options, width=8):
    """Recount labels, distinct positions and coverage on visited samples only."""
    if prefix < 1 or width < 2:
        raise ValueError("invalid prefix or block width")
    sampler = (PrefixSampler(options["seed"], options["anchor_prefix"])
               if "anchor_prefix" in options else None)
    examples, visits = {}, Counter()
    groups = defaultdict(Counter)
    remaining = options.get("anchor_budget")
    for update in steps:
        need = min(remaining, options["anchors"] * options["batch"]) if options["arm"] else None
        for row in update:
            ident, lang = row["id"], row["lang"]
            first, n = row["prompt_tokens"], row["supervised_tokens"]
            b, positions = row["bucket"], row["anchors"]
            shape = (lang, first, n, row["ids_sha256"])
            if (n < 2 or first < 0 or first + n != row["input_tokens"]
                    or b != bucket(first + n) or row["visit"] != visits[ident]
                    or (ident in examples and examples[ident][0] != shape)):
                raise ValueError(f"inconsistent sample or visit for {ident}")
            count = options["anchors"] if need is None else min(need, options["anchors"])
            if sampler and sampler.draw(ident, first, n, count) != positions:
                raise ValueError(f"prefix sampler mismatch for {ident}")
            if (not positions or positions != sorted(set(positions)) or positions[0] < first
                    or positions[-1] >= first+n-1 or
                    (not sampler and len(positions) != min(count, n-1))):
                raise ValueError(f"invalid anchors for {ident}")
            if need is not None:
                need -= len(positions)
                remaining -= len(positions)
            # Bitsets keep the audit proportional to sequence length even on
            # long runs with many revisits and overlapping successor labels.
            _, seen, labels = examples.get(ident, (shape, 0, 0))
            current = targets = slots = inside = crossing = 0
            for pos in positions:
                offset = pos - first
                available = min(width-1, n-1-offset)
                slots += available
                current |= 1 << offset
                targets |= ((1 << available) - 1) << (offset + 1)
                if offset < prefix:
                    inside += 1
                    crossing += max(0, offset + available + 1 - prefix)
            if slots != row["prediction_slots"]:
                raise ValueError(f"prediction slot mismatch for {ident}")
            eligible = min(prefix, n-1)
            new = current & ~seen
            for key in ("all", lang, b, b + "/" + lang):
                groups[key].update(
                    visits=1, unique_samples=int(not visits[ident]), input_tokens=first+n,
                    supervised_tokens=n, anchors=len(positions), unique_anchors=new.bit_count(),
                    prefix_anchors=inside, unique_prefix_anchors=(new & ((1 << eligible)-1)).bit_count(),
                    eligible_prefix_positions=eligible if not visits[ident] else 0,
                    first_anchor_visits=int(positions[0] == first), prediction_slots=slots,
                    unique_label_positions=(targets & ~labels).bit_count(),
                    successor_slots_past_prefix=crossing)
            examples[ident] = shape, seen | current, labels | targets
            visits[ident] += 1
        if need:
            raise ValueError("incomplete controlled update")
    for values in groups.values():
        values["prefix_share"] = values["prefix_anchors"] / values["anchors"]
        values["prefix_coverage"] = values["unique_prefix_anchors"] / values["eligible_prefix_positions"]
    return dict(groups=dict(groups), prefix=prefix, block_width=width, steps=len(steps),
                policy="prefix-v1" if sampler else "specforge",
                training_prefix=options.get("anchor_prefix"),
                scope="Coverage denominator includes only visited examples. Successor slots past "
                      "the prefix count labels retained by blocks anchored inside the prefix.")


def audit_run(root, prefix=None):
    """Use the complete schedule hash and the executed step count, including partial runs."""
    run, plan, audit = [json.loads((root / name).read_text()) for name in
                        ("run.json", "schedule.json", "audit.json")]
    raw = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    if (digest != run["schedule_sha256"] or digest != audit["schedule_sha256"]
            or not 0 < audit["step"] <= len(plan) == run["options"]["steps"]):
        raise ValueError("schedule hash or step count mismatch")
    if prefix is None:
        prefix = run["options"].get("anchor_prefix", 128)
    report = coverage(plan[:audit["step"]], prefix, run["options"])
    totals = audit["totals"]
    for key in ("anchors", "input_tokens", "supervised_tokens", "prediction_slots"):
        if report["groups"]["all"][key] != totals["assistant_tokens" if key == "supervised_tokens" else key]:
            raise ValueError(f"executed {key} differs from schedule")
    return dict(report, schedule_sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--prefix", type=int, help="Audit horizon, default training prefix or 128")
    args = parser.parse_args()
    print(json.dumps(audit_run(args.run, args.prefix), indent=2, allow_nan=False))
