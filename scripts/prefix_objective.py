"""An optional third DFlash2 term on the selector's conditional prefix probabilities."""
from dataclasses import dataclass, replace

import torch
from specforge.algorithms.objectives.losses import TokenLoss
from specforge.algorithms.objectives.plan import LossTerm


def prefix_terms(scores, candidate_ids, labels, supervised, slots):
    """Return FP32 per-position penalties and detached greedy-prefix hit counts.

    A unit is one complete proposal block. The known anchor and any other
    non-candidate slots are skipped. A missing label or absent candidate ends
    that block's reachable prefix, including for gradients from later slots.
    """
    if (scores.shape != candidate_ids.shape or scores.ndim != 3 or
            labels.shape != scores.shape[:2] or supervised.shape != labels.shape or
            slots is None or slots.shape != labels.shape[1:] or slots.dtype != torch.bool):
        raise ValueError("expected aligned [blocks, slots, candidates] and a protocol slot mask")
    matches = candidate_ids == labels.unsqueeze(-1)
    covered = matches.any(-1)
    target = matches.long().argmax(-1, keepdim=True)
    # The selector sees the true predecessor, which is exactly the predecessor
    # along a prefix with no miss. Work in log space to avoid cumprod backward
    # at zeros. No additional full-vocabulary projection is needed.
    log_p = (scores.float() * 2.0).log_softmax(-1).gather(-1, target).squeeze(-1)
    valid = slots & supervised.bool()
    supported = valid & covered
    broken = (slots & ~supported).int().cumsum(-1) > 0
    log_prefix = log_p.masked_fill(~supported, 0.0).cumsum(-1)
    probability = log_prefix.exp().masked_fill(broken, 0.0)
    depth = slots.int().cumsum(-1)
    penalty = (1.0 - probability) * (1.0 + (depth <= 2).float())
    penalty = penalty.masked_fill(~valid, 0.0)

    with torch.no_grad():
        hit = matches.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        available = (slots & ~valid).int().cumsum(-1) == 0
        accepted = (slots & ~(valid & hit)).int().cumsum(-1) == 0
        counts = {}
        for k in (1, 2):
            at = slots & (depth == k)
            counts[f"prefix_hit_{k}"] = ((accepted & at).sum().float(),
                                         (available & at).sum().float())
    return penalty, counts


class _SelectorInputs:
    """Observe the existing chunk's top-k IDs and scores without re-running either head."""

    def __init__(self, calc):
        self.calc = calc
        self.ids = self.scores = None

    def __getattr__(self, name):
        return getattr(self.calc, name)

    def evaluate(self, key, *args, **kwargs):
        # KL gets its top-k through a separate CE statistic on the same logits.
        result = self.calc.evaluate(key, *args, **kwargs)
        if key == "candidates":
            self.ids = result.statistics["topk_ids"]
        return result

    def evaluate_term(self, index, logits, labels, **kwargs):
        if index == 1:
            self.scores = logits
            if self.ids is None:
                self.ids = self.calc.statistics[0]["topk_ids"]
        return self.calc.evaluate_term(index, logits, labels, **kwargs)


@dataclass(frozen=True)
class PrefixObjective:
    """Keep SpecForge's backbone, CE/KL terms, chunking, D-PACE and denominator."""

    base: object
    weight: float

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, runtime, batch, **context):
        prepared = self.base(runtime, batch, **context)
        (prediction,) = prepared.predictions
        original = prediction.compute
        if len(prediction.plan.terms) != 2 or prediction.plan.terms[1].output != "selector":
            raise ValueError("expected the locked DFlash2 token and selector plan")

        def compute(calc):
            inputs = _SelectorInputs(calc)
            original(inputs)
            if inputs.ids is None or inputs.scores is None:
                raise RuntimeError("DFlash2 did not supply selector candidates")
            term = calc.request.terms[0]
            values, counts = prefix_terms(inputs.scores, inputs.ids, calc.labels,
                                          term.mask, calc.predictions.acceptance_slots)
            calc.add(2, values)
            calc.ratios.update(counts)
            calc.ratios["prefix_loss"] = (calc.numerators[2].detach(), term.denominator)

        extra = LossTerm("prefix", coefficient=self.weight, loss=TokenLoss("value"))
        plan = replace(prediction.plan, terms=(*prediction.plan.terms, extra))
        return replace(prepared, predictions=(replace(prediction, plan=plan, compute=compute),))
