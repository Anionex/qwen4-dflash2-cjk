# FLORES-200 continuation with the frozen DFlash2-CJK draft

On Simplified Chinese, DFlash2-CJK reaches **125.56 tokens/s**. Throughput changes by +1.46% versus RadixArk and -9.15% versus target-only decoding. The Chinese speed change needed to match the English multiplier at fixed English throughput is +14.40%.

The [protocol](../../../research/flores200/protocol.md) uses sentence IDs 1–100, three greedy trials, one request at a time, thinking disabled and natural stopping up to 128 tokens. The follow-up reuses byte-identical control records from the [initial study](../README.md). The frozen draft ran later on the same GPU and engine. The analysis resamples paired sentence IDs 20,000 times. The intervals do not capture run-order effects.

Throughput pools all emitted tokens and request seconds, including prefill. AL divides verified outputs by verification calls. Acceptance divides correct proposals by proposed slots. Deviations refer to the language and script check on the output. Full panels retain all IDs.

## English and Simplified Chinese

[Per-request timing](primary/trials.jsonl) · [Settings and hashes](primary/measurements.json) · [Counts, intervals and trial rates](primary/summary.json)

### en

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 138.28 [137.94, 138.60] | 0.56 | — | — | 1.0000× | 0 |
| RadixArk | 141.15 [138.44, 144.09] | 1.29 | 1.900 [1.859, 1.945] | 12.90 [12.32, 13.54] | 1.0208× | 0 |
| IncoAI | 144.42 [141.73, 147.31] | 0.49 | 1.923 [1.883, 1.967] | 13.21 [12.64, 13.84] | 1.0444× | 0 |
| DFlash2-CJK | 143.72 [141.21, 146.50] | 1.74 | 1.903 [1.865, 1.946] | 12.92 [12.36, 13.53] | 1.0393× | 0 |

### zh-Hans

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 138.20 [137.75, 138.59] | 0.34 | — | — | 1.0000× | 3 |
| RadixArk | 123.74 [121.34, 126.31] | 0.88 | 1.622 [1.587, 1.660] | 8.90 [8.41, 9.44] | 0.8954× | 3 |
| IncoAI | 123.27 [120.96, 125.79] | 1.21 | 1.606 [1.572, 1.642] | 8.68 [8.20, 9.20] | 0.8920× | 2 |
| DFlash2-CJK | 125.56 [123.14, 128.15] | 0.46 | 1.631 [1.596, 1.670] | 9.03 [8.52, 9.57] | 0.9085× | 3 |

### Chinese throughput needed at unchanged English speed

| Draft | Extra speed to match English multiplier, % | Required zh-Hans tok/s | Extra speed for 1.20× RadixArk, % |
|---|---:|---:|---:|
| RadixArk | +14.00 [+11.58, +16.51] | 141.07 | +20.00 |
| IncoAI | +17.08 [+14.75, +19.42] | 144.33 | +20.46 |
| DFlash2-CJK | +14.40 [+12.39, +16.42] | 143.63 | +18.27 |

The separate 20% target is **148.49 zh-Hans tok/s**. Matching the English multiplier holds each draft’s English throughput fixed. The multiplier is draft throughput divided by target-only throughput in the same language. Divide the English multiplier by the Chinese multiplier and subtract one to obtain the gap.

### All paired sentences · 100 IDs

| Draft | Reference | en change, % [95% CI] | zh-Hans change, % [95% CI] |
|---|---|---:|---:|
| DFlash2-CJK | RadixArk | +1.82 [+0.72, +2.94] | +1.46 [+0.56, +2.38] |
| DFlash2-CJK | IncoAI | -0.48 [-1.42, +0.48] | +1.85 [+0.93, +2.78] |

### Common language-matched sentences · 98 IDs

Each included sentence passed the visible-language and script check for **every** model, language and repetition in this panel. Subset membership depends on model outputs.

| Draft | en tok/s | zh-Hans tok/s |
|---|---:|---:|
| No draft | 138.26 | 138.20 |
| RadixArk | 141.23 | 123.69 |
| IncoAI | 144.68 | 123.25 |
| DFlash2-CJK | 143.83 | 125.68 |

| Draft | Reference | en change, % [95% CI] | zh-Hans change, % [95% CI] |
|---|---|---:|---:|
| DFlash2-CJK | RadixArk | +1.84 [+0.71, +3.01] | +1.61 [+0.69, +2.52] |
| DFlash2-CJK | IncoAI | -0.59 [-1.55, +0.39] | +1.98 [+1.07, +2.90] |

## Traditional Chinese, Japanese and Korean

[Per-request timing](auxiliary/trials.jsonl) · [Settings and hashes](auxiliary/measurements.json) · [Counts, intervals and trial rates](auxiliary/summary.json)

### zh-Hant

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 138.75 [138.50, 138.97] | 0.28 | — | — | 1.0000× | 17 |
| RadixArk | 116.94 [114.54, 119.65] | 0.24 | 1.501 [1.466, 1.540] | 7.11 [6.62, 7.66] | 0.8428× | 15 |
| IncoAI | 117.71 [115.24, 120.46] | 0.84 | 1.507 [1.472, 1.547] | 7.24 [6.73, 7.81] | 0.8484× | 11 |
| DFlash2-CJK | 119.07 [116.45, 122.00] | 0.64 | 1.542 [1.504, 1.585] | 7.71 [7.16, 8.32] | 0.8582× | 13 |

### ja

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 136.83 [136.37, 137.25] | 0.22 | — | — | 1.0000× | 0 |
| RadixArk | 119.14 [117.04, 121.34] | 0.24 | 1.543 [1.514, 1.574] | 7.82 [7.41, 8.25] | 0.8707× | 1 |
| IncoAI | 119.80 [117.77, 121.96] | 0.72 | 1.544 [1.516, 1.574] | 7.82 [7.43, 8.25] | 0.8755× | 1 |
| DFlash2-CJK | 119.28 [117.25, 121.47] | 1.06 | 1.551 [1.522, 1.582] | 7.90 [7.48, 8.35] | 0.8718× | 0 |

### ko

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 137.31 [136.77, 137.79] | 0.05 | — | — | 1.0000× | 0 |
| RadixArk | 111.07 [109.16, 113.15] | 0.33 | 1.418 [1.392, 1.447] | 6.04 [5.67, 6.45] | 0.8089× | 0 |
| IncoAI | 113.02 [110.98, 115.27] | 1.43 | 1.436 [1.408, 1.466] | 6.27 [5.88, 6.71] | 0.8231× | 2 |
| DFlash2-CJK | 112.99 [111.02, 115.10] | 0.45 | 1.449 [1.421, 1.478] | 6.46 [6.07, 6.89] | 0.8229× | 0 |

### All paired sentences · 100 IDs

| Draft | Reference | zh-Hant change, % [95% CI] | ja change, % [95% CI] | ko change, % [95% CI] |
|---|---|---:|---:|---:|
| DFlash2-CJK | RadixArk | +1.83 [+0.91, +2.84] | +0.12 [-0.78, +1.03] | +1.73 [+0.93, +2.52] |
| DFlash2-CJK | IncoAI | +1.16 [+0.38, +1.93] | -0.43 [-1.21, +0.37] | -0.02 [-0.93, +0.90] |

### Common language-matched sentences · 75 IDs

Each included sentence passed the visible-language and script check for **every** model, language and repetition in this panel. Subset membership depends on model outputs.

| Draft | zh-Hant tok/s | ja tok/s | ko tok/s |
|---|---:|---:|---:|
| No draft | 138.84 | 136.80 | 137.43 |
| RadixArk | 117.74 | 118.96 | 111.08 |
| IncoAI | 118.32 | 119.41 | 112.83 |
| DFlash2-CJK | 119.78 | 118.76 | 112.33 |

| Draft | Reference | zh-Hant change, % [95% CI] | ja change, % [95% CI] | ko change, % [95% CI] |
|---|---|---:|---:|---:|
| DFlash2-CJK | RadixArk | +1.73 [+0.73, +2.80] | -0.17 [-1.19, +0.86] | +1.13 [+0.19, +2.05] |
| DFlash2-CJK | IncoAI | +1.23 [+0.38, +2.10] | -0.55 [-1.50, +0.41] | -0.44 [-1.47, +0.63] |

[First verification and later positions](../first-verify/opening.json) · [Position decomposition](../survival.json) · [Data credits](../../../data/benchmark-notices.md) · [Table generator](../../../research/flores200/summarize.py)
