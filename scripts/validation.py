"""Deterministic, all-anchor validation on cached teacher outputs. No online timings."""
from collections import Counter, defaultdict

import torch
from torch.nn import functional as F
from specforge.algorithms.metrics.blocks import compute_walk_accepted_length_terms
from specforge.algorithms.objectives.inputs import prepare_blocks

from train_data import cpu_batch, to_device
from train_groups import bucket, strata


@torch.no_grad()
def replay(model, row, device, block_chunk):
    """Simulate exact-prefix matches against one fixed assistant suffix."""
    batch = to_device(cpu_batch([row]), device)
    config = model.config.draft
    spec = config.spec_config
    width = spec.protocol.num_model_slots
    first = row.length - row.supervised
    anchors = torch.arange(first, row.length - 1, device=device)
    prefixes = []
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    for chunk in anchors.split(block_chunk):
        batch["anchors"] = chunk[None]
        batch["anchor_keep"] = torch.ones_like(batch["anchors"], dtype=torch.bool)
        blocks = prepare_blocks(config, batch)
        out = model(blocks.input_ids, batch["hidden_states"], blocks.layer_inputs,
                    output_logits=False)
        hidden = out.hidden_states.reshape(len(chunk), width, -1)[:, 1:]
        logits = model.compute_logits(hidden)
        values, ids = logits.topk(spec.selector_top_k, dim=-1)
        selected = model.candidate_selector.greedy_path(
            candidate_ids=ids, unary_logits=values, hidden_states=hidden,
            anchor_token_ids=blocks.input_ids.view(-1, width)[:, 0],
        )
        labels, keep = blocks.labels[0, :, 1:], blocks.weights[0, :, 1:].bool()
        prefixes.append(((selected == labels) & keep).long().cumprod(-1).sum(-1))
        nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                              reduction="none").view_as(labels)
        sums += torch.stack(((nll * keep).sum(), keep.sum(),
                             ((ids[..., 0] == labels) & keep).sum(),
                             ((ids == labels[..., None]).any(-1) & keep).sum())).double()
    accepted = torch.cat(prefixes)
    # If a walk ends on the final token it still contributes one anchored step.
    positions = torch.arange(first, row.length, device=device)[None]
    tokens, steps = compute_walk_accepted_length_terms(
        F.pad(accepted, (0, 1))[None], positions, torch.ones_like(positions, dtype=torch.bool))
    if int(tokens) != row.supervised or int(steps) < 1 or not torch.isfinite(sums).all():
        raise RuntimeError(f"invalid validation replay for {row.id}")
    nll, slots, hits, covered = sums.tolist()
    return dict(id=row.id, lang=row.lang, scenario=row.scenario, tokens=int(tokens),
                input_tokens=row.length, prompt_tokens=first, bucket=bucket(row.length),
                walk_steps=int(steps), anchors=len(anchors), matched=int(accepted.sum()),
                nll=nll, slots=int(slots), unary_hits=int(hits), covered=int(covered))


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update({k: v for k, v in row.items() if isinstance(v, (int, float))})
    return dict(examples=len(rows), tokens=totals["tokens"], walk_steps=totals["walk_steps"],
                input_tokens=totals["input_tokens"], anchors=totals["anchors"],
                walk_proxy=totals["tokens"] / totals["walk_steps"],
                prefix_proxy=1 + totals["matched"] / totals["anchors"],
                token_ce=totals["nll"] / totals["slots"],
                unary_top1=totals["unary_hits"] / totals["slots"],
                topk_recall=totals["covered"] / totals["slots"])


@torch.no_grad()
def validate(model, records, device, block_chunk):
    previous = model.training
    model.eval()
    try:
        rows = [replay(model, r, device, block_chunk) for r in records]
    finally:
        model.train(previous)
    groups = defaultdict(list)
    for row in rows:
        for key in strata(row["lang"], row["scenario"], row["input_tokens"]):
            groups[key].append(row)
    return dict(metric="offline exact-prefix proxy on cached teacher continuations",
                pooled=summarize(rows), groups={k: summarize(v) for k, v in groups.items()},
                rows=rows)
