# FLORES-200 paired continuation diagnostic

This protocol was fixed before the first FLORES timing request. The official archive supplies 1,012 parallel lines per language in devtest order. We take lines 1 to 100 inclusive, without filtering or translating. The prompt is the instruction in [ahlag/spec-decode-cjk at ad9859b](https://github.com/ahlag/spec-decode-cjk/blob/ad9859b5cf7e2f5a96664ad1714443c7933c4639/accept.py), two newlines, and the corresponding sentence. The [input receipt](../../evidence/flores200/commitment.json) fixes hashes for the archive, language files, prompts, tokenizer and overlap audit. Nothing here is used to choose a checkpoint, adjust a learning rate, or form the acceptance panel.

## Models and execution

One physical RTX PRO 6000 Blackwell, a single requesting process, the ordinary evaluation SGLang checkout, Qwen4-35B-A3B NVFP4 at revision `b5e5f103d0413640b83981af5b9cb932fd0e6d53`, 32,768 context, BF16 KV, no chunked prefill, no prefix caching, no reasoning, and greedy decoding with natural stopping up to 128 tokens. Each model sees the identical seeded order of all sentence and language combinations in each of three trials. Engine creation, synthetic prewarming, boundary checks and result serialization are excluded. Each measured interval spans the blocking engine call, including prompt processing. Each startup checks for an empty GPU compute process list. [Run order](run.sh) is reversed on the auxiliary panel.

The primary pair is English and Simplified Chinese. Auxiliary languages are Traditional Chinese, Japanese and Korean. The three baselines are plain decoding, the original RadixArk release and untouched IncoAI. Each draft proposes seven tokens plus the known anchor. We include the previously selected MixEarly, the 1,600-step verification-cost candidate, and the 4,800-step checkpoint of a longer run. The latter was added before any FLORES generation because it led the new Chinese short-answer replay panel. The 1,600-step model already has matched server measurements. All three are reported independently. The two training schedules share a starting checkpoint and an initial window sequence but use different learning-rate trajectories. No engine optimization is credited to the weights.

## Estimands

Primary throughput is the total emitted tokens divided by the total end-to-end seconds across all 100 IDs and three trials per language. Completion counts include an EOS token when returned. For language L define S(L) as draft throughput divided by plain throughput in that language. The additional relative Chinese speed needed at the measured English speed is S(en)/S(zh-Hans) − 1. The absolute Chinese target throughput is the Chinese plain rate multiplied by S(en). We report each candidate's throughput change from each untouched draft in both languages. The +20% target uses RadixArk as denominator and remains separate from closing the speedup gap.

SGLang AL is output tokens for requests with verification divided by their total checks. We also report the community convention of one plus accepted proposals per verification. These differ at prefill and the truncated last block. Acceptance is accepted proposals divided by all proposed tokens before final truncation. For every request, the native histogram must reproduce both counts.

The [language checker](reduce.py) uses the visible-reply rules from [data_audit.py](../../scripts/data_audit.py) and the script-specific characters in the pinned OpenCC dictionaries. Only unambiguous characters count. The larger count determines Chinese script, and ties stay unspecified. This conservative detector can reject short or mixed-language outputs. The strict common subset keeps complete sentence IDs where all three responses from every mode match their requested language and script in both languages. We also report a script-agnostic Chinese sensitivity and per-language subsets. All rows remain in the primary analysis including unknown, deviating and mixed-script responses.

For every point estimate, 20,000 draws resample sentence IDs with replacement. The same multiplicities apply to all languages, models and trials. Reports give percentile 95% intervals, plus per-trial pooled rates. These intervals describe variation across sentences, not infrastructure drift or checkpoint search uncertainty. Aggregate language changes are observational, since each mode can generate a different completion. No score from a separate community setup is pooled with these data.

## Reproduction

The quickest check needs only the public timing tables and the project Python environment. Run the following from the repository root. Use `--panels primary` to restrict the analysis to the bilingual comparison. The summary includes a list of off-language IDs, raw counts, rates for each trial, output changes against plain decoding and intervals for the ratios.

```sh
OPENBLAS_NUM_THREADS=1 python -B research/flores200/analyze.py
```

For a new collection, reconstruct the input pools and the reserved training inventory first. The default paths and their locked digests are in [prepare.py](prepare.py). Only the training inventory from the reservation is passed to the overlap audit. The script retrieves and hashes the [official archive](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz) and the pinned community source. It reads the instruction strings as data without executing upstream code. See [source credits](../../data/benchmark-notices.md). Supply the BF16 serving directories for the three experimental drafts, with the exact weight hashes listed in [measure_panel.py](measure_panel.py). Keep the measurements in a new directory.

```sh
python -B research/flores200/prepare.py --out work/flores200/panel \
  --expected evidence/flores200/commitment.json
export WINDOW=work/capacity-v1/exports/Window1600/serving
export LONGER=work/capacity-v1/exports/Window4800/serving
export MIX=work/frozen
bash research/flores200/run.sh
mkdir -p work/flores200/recount
cp evidence/flores200/commitment.json work/flores200/recount/
for panel in primary auxiliary; do
  python -B research/flores200/reduce.py --inputs work/flores200/panel \
    --root work/flores200/results --out work/flores200/recount --panel "$panel"
done
OPENBLAS_NUM_THREADS=1 python -B research/flores200/analyze.py --root work/flores200/recount
```

The reducer uses `opencc-python-reimplemented==0.1.7` and checks both character-table digests. It reconciles raw completions, prompt hashes, native verification counters, trial coverage, model digests, and the resolved runtime settings before emitting a text-free ledger. GPU-specific floating-point reductions can change later tokens even with greedy decoding.
