# Four-path validation rehearsal

We ran 30 [validation prompts](../../configs/runtime-validation.txt) on one GPU before online selection, with concurrency one. The request timer starts after tokenization and covers prefill, decoding and host overhead. Output ends at EOS or 96 tokens. Each path ran two greedy trials and one sampling trial per prompt. Warmups are excluded. The draft in this rehearsal is the original IncoAI checkpoint. These observations do not measure a fine-tuned candidate.

| Path | Greedy tokens/s | Greedy AL | Sampled tokens/s | Sampled AL | Greedy streams identical to AR |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 110.15 | — | 109.56 | — | 60 / 60 |
| Native MTP | 133.89 | 2.800 | 146.48 | 2.762 | 3 / 60 |
| IncoAI | 159.06 | 3.283 | 158.94 | 3.227 | 2 / 60 |
| DMTP | 151.85 | 3.384 | 148.26 | 3.228 | 2 / 60 |

The four paths share the target, engine, driver and request settings. Native MTP uses width four. IncoAI and DMTP use width eight. AL counts returned output tokens per target verification. The target can change a greedy trajectory even between two ordinary decoding runs. See [the common-prefix diagnostic](../parity-auto/parity.json) for an independent check of returned target scores.

The [sampling check](report-distribution.json) uses two separate prompts, 64 draws per path and prompt, temperature 1, top-p 0.95 and top-k 20. We compared both token positions and their joint distribution with AR. None of the 18 Holm-adjusted permutation tests flagged a difference. All three English first-token comparisons had a single observed outcome. The small draw count leaves limited power. The checks do not establish distributional equivalence.

Each mode directory contains its manifest, request ledger and completion digest. Input IDs are omitted. [The echo audit](echo.json) found no contiguous input match of 16 tokens or more in 120 measured outputs from public validation prompts. To check counters and regenerate the reports, run from a copy of the repository root.

```bash
python scripts/bench_report.py --root evidence/full-smoke --phase all \
  --modes ar mtp incoai dmtp --candidate incoai --iterations 2000
```
