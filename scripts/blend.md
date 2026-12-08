# Interpolating DFlash2 checkpoints

[blend.py](blend.py) creates a complete serving draft on CPU from two BF16 endpoints. It uses the training environment and the [locked models](../configs/models.lock.json). Run the commands from the repository root after [setting up SpecForge](../docs/reproduction.md). No teacher weights, optimizer state or prompt files are needed for interpolation.

## Inputs and arithmetic

Choose the endpoints and coefficient before comparing their validation scores. With one checkpoint, the left endpoint is the locked IncoAI initialization. With two checkpoints, both must come from the same locked IncoAI or RadixArk initialization and report the same target binding digest. The training data indices can differ.

Pass each checkpoint as a `train.py` directory named `step-NNNNNN`. Keep its `serving/config.json`, `serving/model.safetensors`, `roundtrip.json` and its parent run's `run.json` together. The script verifies `schedule.json` when present. The coefficients below illustrate the command syntax.

```bash
source scripts/env.sh
python scripts/blend.py --base models/incoai \
  --right work/pilot/runs/C/step-000050 --alpha 0.5 \
  --out work/blends/half-C

# Set GREEDY and SAMPLED to the two complete step directories.
python scripts/blend.py --base models/incoai \
  --left "$GREEDY" --right "$SAMPLED" --alpha 0.5 \
  --out work/blends/paired
```

`--alpha` is the right endpoint's weight and must be finite and between zero and one inclusive. Each tensor is converted to FP32. The two products and the sum in `(1 - alpha) * left + alpha * right` use FP32 arithmetic, followed by a single conversion to BF16. The exact endpoints preserve signed zeros. The script checks both inputs for finite values even when one coefficient is zero.

## Integrity and validation

The builder checks the locked initialization bytes and configuration, training options, step range, draft configuration digest and the input round-trip records. It rebuilds the SpecForge tensor schema and computes the same per-model fingerprint as [train.py](train.py) using canonical names and tensor bytes. The serving config comparison tolerates an explicit null for the default unquantized setting. It checks the input digests recorded for training data and bindings for valid syntax. The corresponding data files are outside the interpolation step.

Use a fresh output directory. The script stages the result locally and installs it only after [the serving loader](convert.py) reloads every tensor with identical BF16 bits. A failed reload discards the temporary export. Rebuilding into another fresh directory with identical inputs and versions should reproduce the same output hashes.

| Output | Contents |
| --- | --- |
| `serving/` | Standalone `config.json` and `model.safetensors` for SGLang and SpecForge replay |
| `roundtrip.json` | Export SHA-256, tensor counts, canonical fingerprints and bitwise reload check |
| `blend.json` | Endpoint identities, run and export hashes, coefficients, arithmetic, versions and integrity checks |

Run validation separately with the resulting draft. These examples use the pilot's validation index and the [online comparison setup](../docs/reproduction.md).

```bash
DRAFT=work/blends/half-C/serving
python scripts/train.py --evaluate --base models/original --init "$DRAFT" \
  --bindings work/bindings.safetensors --val work/pilot/indices/val.jsonl \
  --out work/blends/half-C-replay
PHASE=greedy bash scripts/compare.sh validation work/blends/half-C-online \
  work/pilot/prompts/validation.jsonl "$DRAFT" ar incoai candidate
```

Retain the provenance manifest with the validation evidence. The [freeze protocol](../docs/freeze.md) accepts a matching online validation report or a separate validation decision that identifies the candidate and config hashes. Interpolation alone provides no measurement of acceptance length or latency.

## Offline CPU test

The tests use a miniature two-layer DFlash2 model, synthetic weights and the same SpecForge checkpoint export and reload functions. They check both initialization modes, the rounding rule, deterministic rebuilding, malformed sources and cleanup after a failed reload.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_blend.py -v
```

## Matched comparison of two choices of each endpoint

After the CE400 and Early100 mixture led the first nine online entries, we fixed a two-by-two comparison with equal coefficients. The large-pool endpoint is either CE400 or Sharp500. The pilot endpoint is either Early100 or C200. Each label refers to a checkpoint, so both the update count and the objective or anchor rule can vary between endpoints. These comparisons measure the effect of replacing an entire checkpoint.

| Alias | Left checkpoint | Right checkpoint | Directory under `work/blends/` |
| --- | --- | --- | --- |
| MixEarly | CE400 | Early100 | CE-Early100 |
| MixC200 | CE400 | C200 | CE-C200 |
| SharpEarly | Sharp500 | Early100 | Sharp-Early100 |
| SharpC200 | Sharp500 | C200 | Sharp-C200 |

Run `bash scripts/mix_grid.sh` with both validation banks available after the [training and live-state experiments](../docs/reproduction.md). It checks an existing completed cell before reuse, builds the missing combinations, and runs two fixed-continuation replays. The three additional cells enter live validation regardless of their replay rank. All four pairs use disjoint output directories. The same sealed evaluation is reserved for the single draft selected by the online rule.

## Combining drafts trained on different target states

After the first 200-update live-state run, we added two exploratory comparisons. Stream200 improved measured speed in all five validation groups. The [online selection commands](../docs/reproduction.md#repeating-online-selection) give it half the weight in each of two new models.

| Alias | Left checkpoint | Right checkpoint | Total training updates |
| --- | --- | --- | ---: |
| LiveC200 | C200 | Stream200 | 400 |
| LiveDeep | Deep1000 | Stream200 | 1,200 |

C200 matches the number of training anchors in Stream200. Deep1000 covers a larger pool and has a longer learning-rate schedule. All three share the same initialization, frozen embedding and head, and validation stream. Each run uses the complete prefixes belonging to its own state bank. We average only the trained parameters after optimization. This comparison cannot isolate the effect of state capture from the changes in continuation, sampling and pool size.
