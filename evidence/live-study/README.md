# Training with target states captured during verification

The [capture ledger](capture/summary.json) covers 1,020 ordered training prompts. The [recipe](capture/recipe.json) fixes the target, the draft that generated the paths, the ordered prompt hashes, the sampling policy and the engine. [Resolved settings](capture/resolved.json) record the effective configuration. Capture produced 187,140 aligned answer positions before language and duplicate screening. The untouched responses and tensors remain outside the distribution.

## Six runs

Each run starts from Inco AI and uses a peak learning rate of 0.00001, 200 updates and exactly 38,400 supervised anchors. The smaller pool contains 200 answers. The full pool contains all 965 eligible answers. A sample may be visited repeatedly. Positions are deduplicated by prompt ID and absolute position. GPU seconds sum the CUDA event intervals for optimizer updates. They exclude loading, validation, export, transfer and checkpoint writes.

| Run | Pool | Anchor rule | Visits | Distinct prompts | Distinct answer tokens | Answer tokens with reuse | Distinct anchors | Distinct labels | GPU seconds |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Stream](Stream/live-exposure.json) | Small | Standard | 800 | 200 | 36,838 | 147,761 | 25,455 | 36,520 | 60.41 |
| [Matched](Matched/step-000200/anchor-exposure.json) | Small | Matched uniform | 1,005 | 200 | 36,838 | 185,161 | 24,883 | 36,489 | 68.74 |
| [Observed](Observed/step-000200/anchor-exposure.json) | Small | Inco AI starts | 1,005 | 200 | 36,838 | 185,161 | 12,454 | 35,249 | 67.88 |
| [Broad](Broad/live-exposure.json) | Full | Standard | 805 | 696 | 127,098 | 148,004 | 36,956 | 111,736 | 55.74 |
| [FullMatched](FullMatched/step-000200/anchor-exposure.json) | Full | Matched uniform | 1,005 | 816 | 148,697 | 184,805 | 36,922 | 120,467 | 69.29 |
| [FullObserved](FullObserved/step-000200/anchor-exposure.json) | Full | Inco AI starts | 1,005 | 816 | 148,697 | 184,805 | 32,492 | 123,846 | 64.96 |

The [small](pair/pair.json) and [full](pair-all/pair.json) pair designs lock every sample visit and the number of anchors per visit across the two arms. An observed start is a position reached by the unmodified Inco AI verifier. Uniform draws hit one of those positions 37.11% and 37.19% of the time. The standard runs allow up to 48 anchors per visit. The paired runs additionally cap the draw at the available observed starts, so they require more visits to spend the same budget.

The [small index](Stream/indices/summary.json) balances available examples before scheduling. The [full index](Broad/indices/summary.json) keeps all eligible examples and balances visits only. Its computed pool shares describe available data. Use the executed `usage.with_reuse`, `usage.distinct_visited` and `usage.cells` in [Broad's exposure report](Broad/live-exposure.json) to distinguish supervised volume, unique coverage and reuse. In particular, the long English cell contains only 575 distinct answer tokens.

## Verification

The live training scripts match commit `6e04e3d63e632abbed84d895848aca78f5bb3b7c`. The full index uses the additional selection option from `1f28a7856505c9bbf46a15ff7e3f6510cc9b21ad`. The paired design records individual code hashes. Each export includes the result of reloading 81 tensors and comparing its configuration with the upstream one. All ten exports were independently hashed on the training host, the validation host and the local archive.

[Reproduction commands](../../docs/reproduction.md#training-on-states-captured-during-generation) cover selection, training and validation. Both hosts used the identical 98-row validation ledger. No validation tensors were loaded on the second training host. Training and evaluation on separate hosts do not produce cross-device timing comparisons.

## Direct validation contrasts

[Paired comparisons](contrasts.json) use the same prompts, trials and language weights as [stage seven](../online/selection-7.json). Each ratio compares an observed-start model with its matched uniform arm. The unmodified draft is used for auditing stage seven and cancels from the point estimate. The bootstrap resamples the two arms together. The two small-pool checkpoints share an optimization history. All intervals are exploratory.

Run `python3 scripts/anchor_contrasts.py --out work/recheck/contrasts.json` from the repository root with the release validation ledgers. The [two final exports](complete/) also include separate fixed-continuation replays on [recomputed](complete/replayed/report-96-128-192.json) and [captured](complete/live/report-96-128.json) states.
