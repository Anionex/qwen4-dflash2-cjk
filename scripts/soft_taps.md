# Capturing full-vocabulary teacher targets

The optional capture path adds the frozen target's LM-head inputs to the five DFlash2 feature streams. Generation uses the original engine. This path replays the exact prompt and continuation IDs in a single uncached prefill. Use a separate feature bank so a change of numerical recipe is explicit.

## One-request check

Start with the [training checkout](../docs/reproduction.md) after `patch_sglang.py` and the ordinary preparation of `indices/replay.jsonl`. Run these commands from the repository root in Bash. The subshell limits the modified import path to capture.

```bash
python scripts/patch_soft.py src/sglang src/sglang-soft
(
  export SGLANG_SRC="$PWD/src/sglang-soft"
  source scripts/env.sh
  python scripts/teacher.py --soft-targets --stage capture \
    --server configs/teacher-capture.json --bindings work/soft-bindings.safetensors \
    --prompts work/pilot/indices/replay.jsonl --out work/features-soft --limit 1
)
```

[patch_soft.py](patch_soft.py) copies only the engine's Python tree. It verifies the pinned training patch, Qwen3-VL wrapper and logits processor and checks the resulting Qwen4 module digest. Running it again checks the existing destination. [teacher.py](teacher.py) checks the imported engine against this tree. An existing bindings file must match the target revision and both frozen tables bit for bit. Supply a fresh path to create another copy. Omitting `--bindings` selects an existing `work/bindings.safetensors`.

The command runs a short canary and then replays one input. Inspect `work/features-soft/capture_alignment.json` and the completed index before removing `--limit 1` and repeating the command. The capture requires one tensor-parallel rank, BF16 activations and KV, disabled radix caching, and `chunked_prefill_size=-1`. The full replay uses the same condition for short and long contexts.

## Alignment and evidence

For a prompt of length $P$ and a complete sequence of length $L$, hidden state $H_i$ predicts token $x_{i+1}$. The terminal hyper-connection mixer normalizes the four branches and returns a single 2,048-dimensional stream. Its output goes directly to the LM head. An additional RMS normalization would change the teacher.

The original `taps/<key>.safetensors` keeps the five feature streams and the unshifted token IDs and mask. [soft_taps.py](soft_taps.py) stores `H[P-1:L-1]` in `taps/<key>.head.safetensors`. Its sole tensor is `target_last_hidden_states` of shape `[L-P, 2048]` in BF16. Each file records the input hash, teacher revision, capture recipe, prompt length, inclusive position range `P-1..L-2` and tensor checksum. The index carries the relative `head_path` and SHA-256 of the whole file. A missing, truncated or damaged sidecar triggers replay of the affected sequence. A valid pair can be reused.

The loader restores the saved rows to the same positions in a padded sequence. SpecForge gathers row `label_position - 1` internally. The known anchor occupies slot zero and has zero loss weight. Valid slots 1 through 7 use the teacher distribution conditioned on their actual predecessors. The labels and selector supervision remain available to D-PACE and the covered-candidate selector loss.

The `teacher_projection` record in `capture_alignment.json` checks three independent boundaries on the short canary.

1. The installed LM-head weights must equal the frozen BF16 binding. The saved rows must match SGLang's full final hidden states at the expected offsets.
2. For every assistant label in the canary, the worker calls the native logits processor on the corresponding live rows using a fresh output buffer. It compares the complete vocabulary against a linear projection of the saved rows with the verified head.
3. For the final input position, it compares the actual next-token logits produced by the serving forward pass with a separate linear projection. The greedy reply must match the argmax.

The record reports the maximum and mean absolute errors, both full-logit hashes, top-16 agreement and argmax IDs. The check requires zero absolute difference, matching top-16 IDs and no unexpected scaling, softcap or FP32 head override. It measures the fixed replay path before sampling. A different decode or prefill schedule may produce different numerical results.

## Training and storage

After partitioning, pass `--objective kl` to [train.py](train.py) for forward KL from the raw teacher distribution to the draft, retaining selector CE and D-PACE. Use the same captured bank, locked initialization, anchor schedule, validation set and training controls for the CE comparison. Record both the teacher replay settings and the sampling policy that generated the trajectories.

The five existing streams take 20,480 bytes per input token. The sidecar adds 4,096 bytes per assistant token, roughly 3.81 GiB per million tokens before headers. The training process projects selected positions through the shared frozen head in chunks. A chunk of 32 eight-slot blocks uses about 121 MiB for a single BF16 tensor over 248,320 logits. Additional projection passes, FP32 loss intermediates and backward storage affect peak memory and throughput.

Run the offline checks in the project environment. The overlay test requires the pinned local SGLang checkout. The CPU fixture uses a small synthetic vocabulary. Actual teacher projection evidence comes from the GPU canary above.

```bash
PYTHONPATH=scripts:tests OMP_NUM_THREADS=1 python -m unittest test_teacher test_soft_taps -v
```
