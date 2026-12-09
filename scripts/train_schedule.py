"""Build a replayable SpecForge anchor schedule independent of draft weights."""
from collections import Counter, defaultdict
import hashlib
import json
import random
from statistics import median

import torch
from specforge.algorithms.objectives.inputs import host_anchor_inputs

from train_data import LANGS, visits
from train_groups import BUCKETS, bucket

LANG_WEIGHTS = dict(zip(LANGS, (60, 10, 10, 10, 10)))
CONTEXT_WEIGHTS = dict(zip(BUCKETS, (60, 25, 15)))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def controlled_visits(records, arm, seed, mix=None):
    """Balance actual supervised tokens, shuffling each pool without replacement."""
    weights = CONTEXT_WEIGHTS if arm == "C" else {BUCKETS[0]: 100}
    languages = LANG_WEIGHTS if mix is None else mix
    groups = {(b, lang): [] for b in weights for lang in LANGS}
    for row in records:
        key = bucket(row.length), row.lang
        if key in groups:
            groups[key].append(row)
    missing = [key for key, values in groups.items() if not values]
    if missing:
        raise ValueError(f"missing requested context/language pools: {missing}")
    generators = {key: random.Random(f"{seed}/{key[0]}/{key[1]}") for key in groups}
    sizes = {b: median(r.supervised for lang in LANGS for r in groups[b, lang]) for b in weights}
    outputs, by_lang = Counter(), Counter()
    remaining = defaultdict(list)
    while True:
        # Compare the approximate midpoint of each next visit to the desired
        # fraction. Starting all 15 groups at zero would overdraw rare classes.
        b = min(weights, key=lambda k: (2 * outputs[k] + sizes[k]) / weights[k])
        lang = min(LANGS, key=lambda k: (2 * by_lang[b, k] + sizes[b]) / languages[k])
        key = b, lang
        if not remaining[key]:
            remaining[key] = sorted(groups[key], key=lambda r: r.id)
            generators[key].shuffle(remaining[key])
        row = remaining[key].pop()
        outputs[b] += row.supervised
        by_lang[key] += row.supervised
        yield row


def schedule(records, args, config, *, sampler=None):
    """Fix the same number of *eligible* anchors at every controlled update.

    An anchor needs the current token and at least one supervised successor.
    Batches with short replies get extra visits. A custom sampler may select
    fewer positions per visit while preserving the controlled update budget.
    """
    protocol = config.spec_config.protocol
    if (protocol.min_anchor, protocol.anchor_span) != (0, 2):
        raise ValueError("this schedule requires the unconditioned DFlash2 protocol")
    source = (controlled_visits(records, args.arm, args.seed, getattr(args, "mix", None)) if args.arm else
              visits(records, args.steps * args.batch, args.seed, args.mix))
    if hasattr(args, "anchor_prefix"):
        if sampler is not None:
            raise ValueError("supply either an anchor prefix or a custom sampler")
        from train_prefix import PrefixSampler
        sampler = PrefixSampler(args.seed, args.anchor_prefix)
    if getattr(args, "contiguous_anchors", False):
        if sampler is not None:
            raise ValueError("cannot combine an anchor window and a custom sampler")
        from verify_cost import WindowSampler
        sampler = WindowSampler(args.seed)
    counts, steps, remaining = Counter(), [], args.anchor_budget
    for _ in range(args.steps):
        need = min(remaining, args.anchors * args.batch) if args.arm else None
        update = []
        while (need > 0 if args.arm else len(update) < args.batch):
            row = next(source)
            first = row.length - row.supervised
            count = min(need, args.anchors) if args.arm else args.anchors
            if sampler is not None:
                anchors = sampler.draw(row.id, first, row.supervised, count)
                if len(anchors) > count or anchors != sorted(set(anchors)):
                    raise ValueError(f"expected distinct ordered anchors within the budget for {row.id}")
            else:
                # index_records validated the binary suffix. Rebuild the mask
                # without loading a second copy of the frozen hidden states.
                pos = torch.arange(row.length)[None]
                draws = host_anchor_inputs(
                    {"input_ids": pos, "loss_mask": pos >= first},
                    num_anchors=count, seed=args.seed, sample_ids=[row.id], epoch=counts[row.id],
                    min_anchor=protocol.min_anchor, anchor_span=protocol.anchor_span)
                anchors = draws["anchors"][draws["anchor_keep"]].tolist()
            if not anchors or anchors[0] < first or anchors[-1] >= row.length - 1:
                raise ValueError(f"no eligible anchor or invalid draw for {row.id}")
            update.append(dict(id=row.id, visit=counts[row.id], ids_sha256=row.ids_hash,
                               lang=row.lang, bucket=bucket(row.length), input_tokens=row.length,
                               prompt_tokens=first, supervised_tokens=row.supervised,
                               anchors=anchors, prediction_slots=sum(
                                   min(protocol.num_model_slots - 1, row.length - 1 - a)
                                   for a in anchors)))
            counts[row.id] += 1
            if args.arm:
                need -= len(anchors)
                remaining -= len(anchors)
        steps.append(update)
    if args.arm and remaining:
        raise RuntimeError("unmet anchor budget")
    return steps


def batches(update, args):
    """Limit padding and activation memory without changing an optimizer update."""
    part, longest = [], 0
    for row in update:
        size = row["input_tokens"]
        if part and (len(part) == args.batch or
                     max(size, longest) * (len(part) + 1) > args.max_padded_tokens):
            yield part
            part, longest = [], 0
        part.append(row)
        longest = max(size, longest)
    if part:
        yield part


def summarize(steps):
    by_group, ids = defaultdict(Counter), defaultdict(set)
    for update in steps:
        for row in update:
            b, lang = row["bucket"], row["lang"]
            for key in ("all", b, lang, b + "/" + lang):
                ids[key].add(row["id"])
                by_group[key].update(visits=1, input_tokens=row["input_tokens"],
                                     prompt_tokens=row["prompt_tokens"],
                                     supervised_tokens=row["supervised_tokens"],
                                     anchors=len(row["anchors"]),
                                     prediction_slots=row["prediction_slots"])
    for key, values in by_group.items():
        values["unique_samples"] = len(ids[key])
        parent = key.split("/")[0] if "/" in key else "all"
        values["supervised_fraction"] = values["supervised_tokens"] / by_group[parent]["supervised_tokens"]
    return dict(by_group)
