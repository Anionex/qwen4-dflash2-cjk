"""Expected number of verification calls within a contiguous anchor window.

This objective is a soft surrogate for a fixed greedy teacher continuation.
No production scheduling, draft sampling, or verification logic changes.
"""
from dataclasses import dataclass, replace
from collections import Counter
import random

import torch
from specforge.algorithms.objectives.losses import TokenLoss
from specforge.algorithms.objectives.plan import LossTerm
from prefix_objective import _SelectorInputs


class WindowSampler:
    """Choose a contiguous window without truncating the visible answer prefix."""
    def __init__(self, seed):
        self.seed = seed
        self.draws = Counter()

    def draw(self, ident, first, supervised, count):
        size = min(supervised - 1, count)
        if size <= 0 or first < 0:
            raise ValueError("need at least two reply tokens and a positive window")
        rng = random.Random(f"verify-v1/{self.seed}/{ident}/{self.draws[ident]}")
        self.draws[ident] += 1
        start = first + rng.randrange(supervised - size)
        return list(range(start, start + size))


def expected_calls(probability, keep):
    """Compute E[number of calls] for an initial visit to column zero.

    probability[b, i, j] is the chance that proposal j at anchor i matches,
    given that every earlier proposal in its block matched. A miss advances
    by the accepted prefix plus one. Rows beyond this window cost zero.
    """
    if probability.ndim != 3 or keep.shape != probability.shape[:2] or keep.dtype != torch.bool:
        raise ValueError("expected [batch, anchors, proposals] and a boolean row mask")
    batch, width, slots = probability.shape
    if min(batch, width, slots) < 1:
        raise ValueError("empty verification window")
    # Sum over possible lengths, including the extra bonus after a complete block.
    survival = torch.cat([torch.ones_like(probability[..., :1]), probability.cumprod(-1)], -1)
    mass = torch.cat([survival[..., :-1] * (1 - probability), survival[..., -1:]], -1)
    zero = probability.new_zeros(batch)
    future = [zero] * (slots + 1)
    for i in reversed(range(width)):
        expectation = 1 + (mass[:, i] * torch.stack(future, dim=1)).sum(1)
        future = [torch.where(keep[:, i], expectation, zero), *future[:-1]]
    return future[0]


def costs(scores, ids, labels, active, slots, keep, temperature=0.5):
    if temperature <= 0 or scores.ndim != 3 or scores.shape != ids.shape or scores.shape[:2] != labels.shape:
        raise ValueError("expected candidate scores, token IDs and labels with matching shapes")
    if scores.shape[0] != keep.numel() or slots is None or slots.dtype != torch.bool:
        raise ValueError("each complete window must fit in one loss chunk")
    match = ids == labels[..., None]
    # Only the true predecessor is needed on the still-reachable branch.
    prob = ((scores.float() / temperature).softmax(-1) * match).sum(-1)
    prob = (prob * active.bool())[:, slots].reshape(*keep.shape, -1)
    return expected_calls(prob, keep) / keep.sum(1).clamp_min(1)


@dataclass(frozen=True)
class VerificationObjective:
    """Preserve both SpecForge terms, adding one expected cost per valid sequence."""
    base: object
    weight: float

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, runtime, batch, **context):
        loc, keep = batch["anchors"], batch["anchor_keep"]
        valid = ((loc[:, 1:] - loc[:, :-1] == 1) & keep[:, :-1]) | ~keep[:, 1:]
        if not bool(valid.all() & keep[:, 0].all()):
            raise ValueError("expected nonempty contiguous anchor windows with right padding")
        prepared = self.base(runtime, batch, **context)
        (prediction,) = prepared.predictions
        original = prediction.compute
        if len(prediction.plan.terms) != 2 or prediction.plan.terms[1].output != "selector":
            raise ValueError("expected DFlash2 token and selector terms")

        def compute(calc):
            observed = _SelectorInputs(calc)
            original(observed)
            term = calc.request.terms[0]
            rate = costs(observed.scores, observed.ids, calc.labels, term.mask,
                         calc.predictions.acceptance_slots, keep)
            # Divide out the detached position weights exactly once. The shared
            # reduction is still normalized by the original sequence denominator.
            weights = term.weights.reshape(len(loc), -1)
            totals = weights.sum(-1)
            values = (rate / totals.clamp_min(1e-12)).unsqueeze(1).expand_as(weights)
            calc.add(2, values.reshape_as(term.weights))
            calc.ratios["window_cost"] = (rate.detach().sum(), rate.new_tensor(float(len(loc))))

        extra = LossTerm("verify_cost", coefficient=self.weight, loss=TokenLoss("value"))
        plan = replace(prediction.plan, terms=(*prediction.plan.terms, extra))
        return replace(prepared, predictions=(replace(prediction, plan=plan, compute=compute),))
