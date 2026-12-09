# How much faster would Chinese continuation need to be?

See [the frozen release and its paired controls](followup/README.md) for the final draft. The six modes below are the original diagnostic panel.

The [protocol](../../research/flores200/protocol.md) fixes the first 100 FLORES-200 devtest sentence IDs, three trials, one client, greedy decoding, thinking off, natural EOS and a 128-token cap. All six modes used the same RTX PRO 6000 and frozen NVFP4 target. The three project checkpoints were chosen before collection. This diagnostic is separate from model selection and release acceptance.

Rates pool emitted tokens over end-to-end seconds. Trial SD is the sample standard deviation of the three pooled rates. AL divides outputs with at least one verification by their aggregate verification count. Acceptance counts correct proposals over all proposed slots. Brackets show paired percentile intervals from 20,000 resamples of complete sentence IDs. They describe sentence variation. All-mode measurements are serial, so time drift remains possible.

## English and Simplified Chinese

[Per-request timing](primary/trials.jsonl) · [Settings and hashes](primary/measurements.json) · [Counts, intervals and trial rates](primary/summary.json)

### en

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 138.28 [137.94, 138.60] | 0.56 | — | — | 1.0000× | 0 |
| RadixArk | 141.15 [138.44, 144.09] | 1.29 | 1.900 [1.859, 1.945] | 12.90 [12.32, 13.54] | 1.0208× | 0 |
| IncoAI | 144.42 [141.73, 147.31] | 0.49 | 1.923 [1.883, 1.967] | 13.21 [12.64, 13.84] | 1.0444× | 0 |
| Window1600 | 142.38 [139.85, 145.15] | 0.68 | 1.902 [1.864, 1.944] | 12.91 [12.36, 13.51] | 1.0297× | 0 |
| MixEarly | 142.83 [140.24, 145.65] | 0.23 | 1.903 [1.863, 1.947] | 12.93 [12.35, 13.56] | 1.0329× | 0 |
| Window4800 | 143.90 [141.33, 146.66] | 0.30 | 1.909 [1.869, 1.952] | 13.01 [12.44, 13.63] | 1.0406× | 0 |

### zh-Hans

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 138.20 [137.75, 138.59] | 0.34 | — | — | 1.0000× | 3 |
| RadixArk | 123.74 [121.34, 126.31] | 0.88 | 1.622 [1.587, 1.660] | 8.90 [8.41, 9.44] | 0.8954× | 3 |
| IncoAI | 123.27 [120.96, 125.79] | 1.21 | 1.606 [1.572, 1.642] | 8.68 [8.20, 9.20] | 0.8920× | 2 |
| Window1600 | 123.68 [121.44, 126.08] | 0.87 | 1.618 [1.584, 1.655] | 8.85 [8.36, 9.37] | 0.8950× | 3 |
| MixEarly | 124.81 [122.35, 127.46] | 0.26 | 1.623 [1.588, 1.661] | 8.92 [8.42, 9.47] | 0.9031× | 3 |
| Window4800 | 125.49 [123.09, 128.07] | 0.95 | 1.630 [1.596, 1.667] | 8.98 [8.49, 9.51] | 0.9081× | 3 |

### Chinese throughput needed at unchanged English speed

| Draft | Extra speed to match English multiplier, % | Required zh-Hans tok/s | Extra speed for 1.20× RadixArk, % |
|---|---:|---:|---:|
| RadixArk | +14.00 [+11.58, +16.51] | 141.07 | +20.00 |
| IncoAI | +17.08 [+14.75, +19.42] | 144.33 | +20.46 |
| Window1600 | +15.05 [+12.73, +17.40] | 142.30 | +20.06 |
| MixEarly | +14.37 [+12.04, +16.73] | 142.74 | +18.98 |
| Window4800 | +14.60 [+12.41, +16.80] | 143.81 | +18.33 |

The separate 20% target is **148.49 zh-Hans tok/s**. Matching the English multiplier holds each draft’s English throughput fixed. The multiplier is draft throughput divided by target-only throughput in the same language. Divide the English multiplier by the Chinese multiplier and subtract one to obtain the gap.

### All paired sentences · 100 IDs

| Draft | Reference | en change, % [95% CI] | zh-Hans change, % [95% CI] |
|---|---|---:|---:|
| Window1600 | RadixArk | +0.87 [-0.12, +1.87] | -0.05 [-0.94, +0.83] |
| Window1600 | IncoAI | -1.41 [-2.33, -0.47] | +0.33 [-0.39, +1.08] |
| Window4800 | RadixArk | +1.94 [+0.87, +3.01] | +1.41 [+0.51, +2.32] |
| Window4800 | IncoAI | -0.36 [-1.23, +0.53] | +1.80 [+1.02, +2.60] |
| MixEarly | RadixArk | +1.19 [+0.08, +2.31] | +0.86 [+0.02, +1.70] |
| MixEarly | IncoAI | -1.10 [-1.98, -0.17] | +1.25 [+0.41, +2.07] |

### Common language-matched sentences · 99 IDs

Each included sentence passed the visible-language and script check for **every** model, language and repetition in this panel. Subset membership depends on model outputs.

| Draft | en tok/s | zh-Hans tok/s |
|---|---:|---:|
| No draft | 138.27 | 138.20 |
| RadixArk | 141.09 | 123.60 |
| IncoAI | 144.42 | 123.19 |
| Window1600 | 142.35 | 123.55 |
| MixEarly | 142.84 | 124.70 |
| Window4800 | 143.81 | 125.45 |

| Draft | Reference | en change, % [95% CI] | zh-Hans change, % [95% CI] |
|---|---|---:|---:|
| Window1600 | RadixArk | +0.89 [-0.11, +1.91] | -0.04 [-0.93, +0.85] |
| Window1600 | IncoAI | -1.43 [-2.37, -0.50] | +0.29 [-0.45, +1.04] |
| Window4800 | RadixArk | +1.92 [+0.84, +3.02] | +1.50 [+0.61, +2.39] |
| Window4800 | IncoAI | -0.42 [-1.31, +0.45] | +1.83 [+1.04, +2.64] |
| MixEarly | RadixArk | +1.24 [+0.13, +2.37] | +0.89 [+0.04, +1.74] |
| MixEarly | IncoAI | -1.09 [-1.99, -0.18] | +1.22 [+0.39, +2.06] |

## Traditional Chinese, Japanese and Korean

[Per-request timing](auxiliary/trials.jsonl) · [Settings and hashes](auxiliary/measurements.json) · [Counts, intervals and trial rates](auxiliary/summary.json)

### zh-Hant

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 138.75 [138.50, 138.97] | 0.28 | — | — | 1.0000× | 17 |
| RadixArk | 116.94 [114.54, 119.65] | 0.24 | 1.501 [1.466, 1.540] | 7.11 [6.62, 7.66] | 0.8428× | 15 |
| IncoAI | 117.71 [115.24, 120.46] | 0.84 | 1.507 [1.472, 1.547] | 7.24 [6.73, 7.81] | 0.8484× | 11 |
| Window1600 | 118.79 [116.10, 121.86] | 0.61 | 1.521 [1.481, 1.565] | 7.40 [6.84, 8.03] | 0.8562× | 16 |
| MixEarly | 118.35 [115.84, 121.12] | 0.35 | 1.516 [1.479, 1.556] | 7.33 [6.81, 7.91] | 0.8530× | 15 |
| Window4800 | 119.53 [116.93, 122.40] | 0.47 | 1.531 [1.493, 1.572] | 7.54 [7.00, 8.14] | 0.8615× | 13 |

### ja

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 136.83 [136.37, 137.25] | 0.22 | — | — | 1.0000× | 0 |
| RadixArk | 119.14 [117.04, 121.34] | 0.24 | 1.543 [1.514, 1.574] | 7.82 [7.41, 8.25] | 0.8707× | 1 |
| IncoAI | 119.80 [117.77, 121.96] | 0.72 | 1.544 [1.516, 1.574] | 7.82 [7.43, 8.25] | 0.8755× | 1 |
| Window1600 | 120.70 [118.55, 122.98] | 1.02 | 1.551 [1.523, 1.582] | 7.90 [7.49, 8.34] | 0.8821× | 2 |
| MixEarly | 119.47 [117.37, 121.71] | 0.56 | 1.544 [1.516, 1.575] | 7.81 [7.40, 8.26] | 0.8731× | 0 |
| Window4800 | 119.57 [117.48, 121.79] | 1.25 | 1.544 [1.515, 1.575] | 7.79 [7.38, 8.24] | 0.8739× | 0 |

### ko

| Draft | Output tok/s [95% CI] | Trial SD | AL [95% CI] | Accepted, % [95% CI] | vs plain | Off-language / 300 |
|---|---:|---:|---:|---:|---:|---:|
| No draft | 137.31 [136.77, 137.79] | 0.05 | — | — | 1.0000× | 0 |
| RadixArk | 111.07 [109.16, 113.15] | 0.33 | 1.418 [1.392, 1.447] | 6.04 [5.67, 6.45] | 0.8089× | 0 |
| IncoAI | 113.02 [110.98, 115.27] | 1.43 | 1.436 [1.408, 1.466] | 6.27 [5.88, 6.71] | 0.8231× | 2 |
| Window1600 | 113.24 [111.26, 115.41] | 0.53 | 1.435 [1.408, 1.464] | 6.24 [5.87, 6.66] | 0.8247× | 2 |
| MixEarly | 112.42 [110.47, 114.57] | 0.35 | 1.431 [1.405, 1.461] | 6.19 [5.81, 6.61] | 0.8187× | 1 |
| Window4800 | 113.22 [111.25, 115.42] | 0.47 | 1.435 [1.408, 1.466] | 6.24 [5.85, 6.67] | 0.8246× | 3 |

### All paired sentences · 100 IDs

| Draft | Reference | zh-Hant change, % [95% CI] | ja change, % [95% CI] | ko change, % [95% CI] |
|---|---|---:|---:|---:|
| Window1600 | RadixArk | +1.59 [+0.69, +2.56] | +1.31 [+0.25, +2.44] | +1.95 [+1.11, +2.84] |
| Window1600 | IncoAI | +0.92 [+0.16, +1.71] | +0.75 [-0.22, +1.80] | +0.20 [-0.57, +1.00] |
| Window4800 | RadixArk | +2.22 [+1.26, +3.28] | +0.36 [-0.44, +1.18] | +1.93 [+1.06, +2.81] |
| Window4800 | IncoAI | +1.55 [+0.67, +2.44] | -0.19 [-1.07, +0.69] | +0.18 [-0.66, +1.03] |
| MixEarly | RadixArk | +1.21 [+0.31, +2.16] | +0.27 [-0.63, +1.21] | +1.21 [+0.44, +1.98] |
| MixEarly | IncoAI | +0.54 [-0.24, +1.35] | -0.28 [-1.15, +0.60] | -0.53 [-1.43, +0.38] |

### Common language-matched sentences · 69 IDs

Each included sentence passed the visible-language and script check for **every** model, language and repetition in this panel. Subset membership depends on model outputs.

| Draft | zh-Hant tok/s | ja tok/s | ko tok/s |
|---|---:|---:|---:|
| No draft | 138.90 | 136.74 | 137.47 |
| RadixArk | 117.77 | 118.55 | 110.86 |
| IncoAI | 118.27 | 119.34 | 112.79 |
| Window1600 | 119.37 | 120.27 | 112.37 |
| MixEarly | 118.69 | 118.73 | 111.63 |
| Window4800 | 119.58 | 119.12 | 113.04 |

| Draft | Reference | zh-Hant change, % [95% CI] | ja change, % [95% CI] | ko change, % [95% CI] |
|---|---|---:|---:|---:|
| Window1600 | RadixArk | +1.36 [+0.31, +2.51] | +1.45 [+0.30, +2.65] | +1.36 [+0.32, +2.43] |
| Window1600 | IncoAI | +0.93 [+0.04, +1.83] | +0.78 [-0.20, +1.81] | -0.38 [-1.22, +0.48] |
| Window4800 | RadixArk | +1.54 [+0.59, +2.53] | +0.48 [-0.54, +1.47] | +1.97 [+0.96, +2.99] |
| Window4800 | IncoAI | +1.10 [+0.07, +2.14] | -0.19 [-1.28, +0.89] | +0.21 [-0.63, +1.07] |
| MixEarly | RadixArk | +0.78 [-0.20, +1.83] | +0.15 [-0.95, +1.28] | +0.70 [-0.20, +1.58] |
| MixEarly | IncoAI | +0.35 [-0.61, +1.31] | -0.51 [-1.57, +0.58] | -1.03 [-2.06, -0.00] |

[Input commitments](commitment.json) · [Data credits and license](../../data/benchmark-notices.md) · [Table generator](../../research/flores200/summarize.py)
