# Controlled screening

The 98 validation prompts and the exact teacher continuations are identical across the two unmodified drafts and six checkpoints. The [ranking](ranking.json) compares simulated walks on these continuations. It is an offline selection metric. No held-out outputs enter this directory.

| Arm at step 50 | Source tokens visited | Effective anchors | Valid slots | Unique predicted positions | CUDA training time | Whole process |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · RadixArk short | 65,606 | 9,600 | 66,369 | 42,053 | 5.83 s | 70.51 s |
| B · Inco AI short | 65,606 | 9,600 | 66,369 | 42,053 | 6.03 s | 71.95 s |
| C · Inco AI mixed | 68,725 | 9,600 | 66,421 | 43,270 | 13.59 s | 85.14 s |

Every arm visited 202 distinct sequences. The [A](runs/A/run.json) and [B](runs/B/run.json) schedules have the same digest. The [C exposure ledger](runs/C/step-000050/exposure.json) separates repeated visits from distinct prompt positions. GPU events measure updates. Process wall time also includes initialization, checkpointing and validation.

The [stream receipts](streams.json) bind the original files and token streams. The [audit](audit-C/audit.jsonl) records output hashes, language checks and exclusions. Source terms vary, so the release retains identifiers and digests for reconstruction. The original unedited generations are kept separately. The [replay indices](indices) describe the exact token counts and full-prefix feature keys used in training.

To check the ranking, reconstruct the three validation inputs using the [data instructions](../../data/README.md), then pass that directory to [rank_validation.py](../../scripts/rank_validation.py) with the runs in this directory and the --matched-pilot option. Use [supervision.py](../../scripts/supervision.py) on any completed training run to recount unique labels at a given step.
