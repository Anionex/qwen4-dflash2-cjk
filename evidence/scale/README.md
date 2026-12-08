# Mixed-context scaling study

The frozen [teacher](../pilot/streams.json) produced the first 1,020 training continuations and the 98 fixed validation continuations during the pilot. Reusing those exact token sequences left 3,940 new training responses. See the [reuse ledger](reused.json), [complete stream commitments](streams.json), [generation statistics](generated/summary.json) and [language signals](language-signals.json).

| Pool | Rows | Response tokens | Scope |
| --- | ---: | ---: | --- |
| [Training source](generated/summary.json) | 4,960 | 1,692,410 | Before filtering or resampling |
| [Short](audit-AB/summary.json) | 1,881 | 599,972 | Language-matched short pool |
| [Mixed](audit-C/summary.json) | 1,778 | 598,834 | Selected for the larger runs |
| [Validation](audit-val/summary.json) | 98 | 16,673 | Fixed greedy responses |
| [Union](capture/summary.json) | 2,636 | 856,039 | Each distinct complete sequence once |

The short and mixed sets overlap. The union includes 9,685,494 prompt tokens. It took [706.73 seconds](measure/replay.json) to initialize, check the output head and collect 10,541,533 positions. The peak device reading was 60.89 GiB. Each [index](indices/) row records one complete prefill, a full-sequence digest, an output-state digest and the frozen binding digest. The [projection check](capture/capture_alignment.json) reproduced native logits at the audited positions.

For like-for-like scoring, all larger training runs use the [original validation bank](../pilot/indices/val.jsonl). The sequence identities and token lengths in the [new validation index](indices/val.jsonl) match those in the original exactly. The validation feature captures have different recipes, and the new bank remains separate.

## Reproduction

First complete the [pilot](../../docs/reproduce.md) in the same checkout. The larger pool and head capture use the code recorded in the [stream ledger](streams.json). The training code at `7726f63` supports both distillation terms. All three runs use Inco AI initialization, seed 42, learning rate 1e-5 and the same 96,000-anchor budget. Keep the baseline and each objective in a distinct output directory.

```bash
export DATA=work/prompts STUDY=work/scale SOURCE_STUDY=work/pilot
export SHORT=4000 MEDIUM=610 LONG=350 POOLS=both QUOTA=600000 TRAIN_SAMPLING=sample
bash scripts/collect.sh generate
bash scripts/collect.sh audit
SOFT_TARGETS=1 BANK=work/features-soft bash scripts/collect.sh capture
export VAL_INDEX=work/pilot/indices/val.jsonl LR=1e-5 BUDGET=96000 INTERVAL=100
RUNS=work/scale/runs bash scripts/pilot.sh C
OBJECTIVE=kl RUNS=work/scale/kl bash scripts/pilot.sh C
OBJECTIVE=kl SELECTOR_OBJECTIVE=kl RUNS=work/scale/dual bash scripts/pilot.sh C
cmp work/scale/{runs,kl}/C/schedule.json
cmp work/scale/{runs,dual}/C/schedule.json
```

The first run uses cross-entropy for both terms. The second uses the teacher distribution for token prediction. The third also uses the teacher distribution restricted to the top 16 for selector learning. These commands prepare scheduled exposures. Check the individual run audits for the actual positions carrying supervision.
