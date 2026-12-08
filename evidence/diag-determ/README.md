# Repeatability under deterministic inference

We reran the same 30 validation prompts twice in each mode at temperature zero and a 96-token cap. The [standard execution](../full-smoke/) and the [diagnostic execution](report-greedy.json) use separate engine checkouts. The latter enables deterministic inference and replaces the unsupported deterministic QSA top-k kernel with a stable sort. The two changes are evaluated jointly.

| Program | AR repeat matches | IncoAI repeat matches | AR vs IncoAI, matched trials |
| --- | ---: | ---: | ---: |
| Standard | 1 / 30 | 1 / 30 | 2 / 60 |
| Diagnostic | 30 / 30 | 30 / 30 | 2 / 60 |

The diagnostic gave identical first tokens for all 60 AR–IncoAI pairs. Only one question produced the same entire token stream in both modes, repeated twice. The execution paths still have different target batch shapes and numerical behavior. The measured slowdown and the patch's effect on the order of selected positions preclude pooling the two sets of timings.

The [CUDA Graph probe](cuda-graph.json) exercises five input shapes. Each case used three replays with an A, B, A input sequence. Repeating A recovered the original output hash in all cases. B changed the output for all four nonempty widths. The empty width always returns the same sentinel.

To reproduce the run see [the diagnostic procedure](../../docs/qsa-deterministic.md). To recompute the table from the checked ledgers, run from the repository root.

```bash
PYTHONPATH=scripts python - <<'PY'
from pathlib import Path
from bench_report import completed
for folder in ("full-smoke", "diag-determ"):
    modes = [completed(Path("evidence") / folder / name / "greedy")[1]
             for name in ("ar", "incoai")]
    assert modes[0].keys() == modes[1].keys()
    repetitions = [sum(r["output_ids"] == records[i, 1]["output_ids"]
                       for (i, n), r in records.items() if n == 0) for records in modes]
    paired = sum(modes[0][k]["output_ids"] == modes[1][k]["output_ids"] for k in modes[0])
    print(folder, repetitions, paired)
PY
```
