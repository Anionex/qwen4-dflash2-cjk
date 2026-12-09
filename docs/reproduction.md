# Reproducing the experiment

The target, unmodified drafts and datasets are separate downloads. Use a Linux x86-64 host with CUDA 13.0, Python 3.12, a BF16-capable Blackwell GPU and enough storage for both target shards and the offline feature bank. [Model hashes](../configs/models.lock.json) pin all files, including tokenizer code. [Runtime versions](../configs/requirements-linux.txt) pin Python packages. The setup script checks out SpecForge and SGLang at exact commits. Review the pinned tokenizer code and patches before enabling remote code.

## Preflight

Run these commands at the repository root. The two upstream weights go through the SpecForge exporter untouched. The capture probe then checks the actual teacher, and a separate 16-example run updates the draft ten times and reloads the export. Only the matching training process holds the two frozen projection tables after capture.

```bash
bash scripts/setup.sh
source scripts/env.sh
bash scripts/smoke.sh
bash scripts/profile.sh
```

Setup fetches only the target and the two initializations. Optional SM120 kernels for CUDA 13.0 can be installed separately with `bash scripts/install_cache.sh` before starting a new process. The default path uses FlashInfer’s runtime compilation.

The 32K probe compares one full prefill to a chunked replay of the exact same sequence. Check `work/compare32.json`, `work/train32/profile.json` and `work/measure/`. Device memory readings include the entire physical GPU. Training also records CUDA allocator peaks and event timings per update. The profile weights are excluded from selection. In the 32,748-token trial, input IDs, positions and masks agreed across the two paths. Assistant-position mean cosine ranged from 0.916 to 0.946 across the five taps. Generation and offline feature replay use unchunked prefill, and only complete-prefix features enter the bank. To reproduce the device kernel checks, run `python scripts/qsa_probe.py --out work/qsa-probe.json --repeats 5` on an idle device.

## Teacher responses and controlled screening

[Rebuild the data](../data/README.md) before collecting features. Put the three training pools and the three validation pools in a single directory called `work/prompts` and include the committed `data/smoke.jsonl`. Alternatively, set `DATA` to a matching reconstructed input directory. Keep the held-out files separate. All six pools and the smoke prompts must match the commitments in `data/verified.json`.

```bash
DATA=work/prompts bash scripts/collect.sh all
bash scripts/pilot.sh incoai original C B A
python scripts/rank_validation.py --runs work/pilot/runs --data work/prompts \
  --matched-pilot --out work/pilot/ranking.json
```

The collector supports `generate`, `audit` and `capture` as separate phases. The unmodified ID streams and decoded text remain in `work/pilot/generated`. Inspect each language audit before extending the pool. The replay bank can share an entry only for the same tokens, positions, prompt boundary and capture recipe. Extending the sample pool preserves completed generations and checks their sampling settings. If the model, precision, tap layers or chunking changes, use a new bank.

For a follow-up study, set `SOURCE_STUDY=work/pilot` and give `STUDY` a fresh directory. The default sampled extension copies matching raw training records and the exact validation stream. `TRAIN_SAMPLING=greedy` copies only the validation stream and generates new training responses. Use `POOLS=AB` for short inputs only, `POOLS=C` for the mixed context pool or `POOLS=both` for the controlled comparison. Keep the original raw output and selection logs for every study.

`STUDY` changes the prompt and index root, `BANK` the feature directory, and `QUOTA` the requested supervised response tokens per pool. The sampler can shrink that budget when a stratum runs short. The realized schedule in each run reports the sampled supervision, anchor count, padded inputs and reuse. Set `RUNS` to a fresh directory for a new learning rate or budget. For an interrupted run use the same options and directory. Only a matching optimizer checkpoint can resume. The original initialization and IncoAI initialization use the same short data for A and B. C adds the two longer strata to B. Screening metrics are offline estimates. The [experiment protocol](experiment.md) defines their interpretation.

### Learning rate and generation controls

The longer mixed-context runs restart from the original Inco AI release. Both schedules use the pilot bank and the same 38,400 eligible anchors. [Checkpoint scores](../evidence/pilot/rank-longer.json) use exactly the same validation streams as the 50-step runs.

```bash
for lr in 1e-5 3e-5; do
  RUNS="work/pilot/longer-$lr" BUDGET=38400 INTERVAL=100 LR="$lr" bash scripts/pilot.sh C
done
python scripts/rank_validation.py --runs work/pilot/runs --matched-pilot --data work/prompts \
  --extra C1=work/pilot/longer-1e-5/C --extra C3=work/pilot/longer-3e-5/C \
  --out work/pilot/rank-longer.json
DATA=work/prompts TRAIN_SAMPLING=greedy STUDY=work/greedy-short SOURCE_STUDY=work/pilot \
  SHORT=800 MEDIUM=0 LONG=0 POOLS=AB QUOTA=100000 bash scripts/collect.sh all
python scripts/continuation_audit.py sample=work/pilot/generated/raw.jsonl \
  greedy=work/greedy-short/generated/raw.jsonl --out work/greedy-short/paired.json
STUDY=work/greedy-short bash scripts/pilot.sh B
```

The greedy experiment reuses the entire validation stream and regenerates the training responses. To extend a greedy pool with the same generation configuration, set `REUSE_GREEDY=1` and use a greedy source study. A change of temperature, top-k, top-p or output limit invalidates a reused training answer. Use a fresh study and bank after a change of expert precision or engine variant.

Use `ANCHOR_PREFIX=128` on a separate training run to restrict the starting positions to the first 128 eligible assistant tokens. Every sample cycles through its eligible starts without replacement. The full prefix and any valid successor labels beyond the cutoff are retained. Recount exposure using `python scripts/train_prefix.py RUN --prefix 128` and `python scripts/supervision.py --run RUN --step STEP --out AUDIT.json`.

### Controlled full-vocabulary distillation

The larger replay bank stores the five tap streams and a compact BF16 slice of target hidden states at the LM-head input. [Capture details](../scripts/soft_taps.md) include the canary, the native projection, tensor checksums and positional convention. Use the original validation features for all runs. A separate replay of the validation sequences checks capture. The first KL arm changes only the token loss. The dual arm also trains the candidate selector on the teacher distribution within the top 16.

```bash
RUNS=work/pilot/early-128 BUDGET=38400 INTERVAL=100 LR=1e-5 ANCHOR_PREFIX=128 \
  bash scripts/pilot.sh C
export STUDY=work/scale
DATA=work/prompts TRAIN_SAMPLING=sample SOURCE_STUDY=work/pilot \
  SHORT=4000 MEDIUM=610 LONG=350 POOLS=both QUOTA=600000 bash scripts/collect.sh generate
POOLS=both QUOTA=600000 bash scripts/collect.sh audit
bash scripts/soft_smoke.sh
SOFT_TARGETS=1 BANK=work/features-soft bash scripts/collect.sh capture
export VAL_INDEX=work/pilot/indices/val.jsonl LR=1e-5 BUDGET=96000 INTERVAL=100
bash scripts/pilot.sh C
RUNS=work/scale/kl OBJECTIVE=kl bash scripts/pilot.sh C
RUNS=work/scale/dual OBJECTIVE=kl SELECTOR_OBJECTIVE=kl bash scripts/pilot.sh C
RUNS=work/scale/sharp OBJECTIVE=kl TEACHER_TEMPERATURE=0.5 bash scripts/pilot.sh C
for variant in kl dual sharp; do
  cmp work/scale/runs/C/schedule.json "work/scale/$variant/C/schedule.json"
done
RUNS=work/scale/zh70 LANGUAGE_MIX=70,10,10,5,5 bash scripts/pilot.sh C
RUNS=work/scale/prefix ANCHOR_PREFIX=128 bash scripts/pilot.sh C
RUNS=work/scale/deep ANCHOR_PREFIX=128 BUDGET=192000 INTERVAL=200 bash scripts/pilot.sh C
unset STUDY VAL_INDEX LR BUDGET INTERVAL
```

The smoke test consumes 16 training sequences and exports a reloaded draft at step 10. Allow each process to exit before starting the next one. The target model is absent during optimization. The [selector sweep](selector_scale.md) and [committed-row capture](../scripts/live_capture.md) are independent diagnostics.

The Chinese-heavy arm changes the language distribution in every length bucket. The prefix arm keeps the original language mix and limits the start of each sampled block to the first 128 eligible answer positions. A block may extend beyond that window. The longer run starts again at the locked IncoAI parameters with a 1,000-update cosine schedule. See [the scaling records](../evidence/scale/README.md) for observed counts and validation outputs.

### Training on states captured during generation

Start with the pilot prompt file and an IncoAI server configuration from the same full-prefill evaluation checkout used for validation. Use the original holdout ledger from the pilot. These steps write a new training bank and preserve the original live responses. Do not enable measurement during capture.

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
python scripts/servers.py --out work/live-servers --candidate models/incoai \
  --context 32768 --width 8 --prefill -1 --moe auto --draft-backend flashinfer
python scripts/live_capture.py capture --server work/live-servers/incoai.json --data work/prompts \
  --prompts work/pilot/prompts/training.jsonl --split train \
  --out work/live-train --max-tokens 192 --timeout 180
python scripts/live_capture.py verify --out work/live-train
python scripts/live_select.py --bank work/live-train --data work/prompts \
  --prompts work/pilot/prompts/training.jsonl --val work/pilot/indices/val.jsonl \
  --out work/live-study/indices --tokens 100000 --anchor-budget 38400
STUDY=work/live-study VAL_INDEX=work/pilot/indices/val.jsonl DEFER_VALIDATION=1 \
  BUDGET=38400 INTERVAL=100 LR=1e-5 bash scripts/pilot.sh C
python scripts/live_select.py check --out work/live-study/indices \
  --run work/live-study/runs/C --report work/live-study/runs/C/live-exposure.json --hash-features
python scripts/measure.py work/measure/live-anchors.json python scripts/live_anchors.py \
  --bank work/live-train --indices work/live-study/indices \
  --val work/pilot/indices/val.jsonl --out work/live-anchors
```

The [selection audit](live-select.md) counts only answer tokens with aligned target states. The [paired experiment](live-anchors.md) compares positions visited by the live verifier with random eligible positions. Both paired arms share the per-visit anchor limit imposed by the observed trace. This limit can increase visits relative to ordinary training.

The least populated cell in the 15-way split was long English. We also ran the same optimizer on all eligible answers. In this variant, the sampler controls the language and length shares during training. The bank itself retains its natural distribution. The second paired experiment records only the endpoint for each arm.

```bash
python scripts/live_select.py --bank work/live-train --all-eligible --data work/prompts \
  --prompts work/pilot/prompts/training.jsonl --val work/pilot/indices/val.jsonl \
  --out work/live-broad/indices --anchor-budget 38400
STUDY=work/live-broad VAL_INDEX=work/pilot/indices/val.jsonl DEFER_VALIDATION=1 \
  BUDGET=38400 INTERVAL=100 LR=1e-5 bash scripts/pilot.sh C
python scripts/live_select.py check --out work/live-broad/indices \
  --run work/live-broad/runs/C --report work/live-broad/runs/C/live-exposure.json --hash-features
python scripts/measure.py work/measure/live-complete.json python scripts/live_anchors.py \
  --bank work/live-train --indices work/live-broad/indices \
  --val work/pilot/indices/val.jsonl --out work/live-complete --save-every 200
```

### Training on a second host

When only the primary host has validation features, copy its unchanged
`work/pilot/indices/val.jsonl` to the training host. Set `DEFER_VALIDATION=1`
and `VAL_INDEX=work/pilot/indices/val.jsonl` for `scripts/pilot.sh C`.
The trainer checks IDs, feature paths and complete token-stream hashes against
the ledger. It records zero locally evaluated rows, the number of deferred
rows and the validation-set digest in `run.json`. The ledger hash is part of
the resume check. Export and reload checks still run at every checkpoint.

Transfer each run's `run.json`, each selected `serving/` directory and its `roundtrip.json` back to
the primary host. Check the weight SHA-256 against `export_sha256` and replay
there using the same validation index.

```bash
python scripts/train.py --evaluate --base models/original --init PATH/serving \
  --bindings work/bindings.safetensors --val work/pilot/indices/val.jsonl \
  --out work/replay-NAME --chunk 32
```

Compare the replay and training `validation_sha256` fields before using any scores.
The [batch replay](../scripts/replay_live.sh) checks the frozen bindings, input streams,
initialization and exported weights. It then replays the pilot continuations and a
second set of captured validation states. Prepare that second set following the
[live capture instructions](../scripts/live_capture.md) with the 98 validation
prompts, a 128-token cap and the same Inco AI verifier. The script also expects
the earlier C200 checkpoint from the learning-rate comparison. Run online
selection on the same host as the untouched references.

```bash
export SGLANG_SRC="$PWD/src/sglang-eval" DATA=work/prompts
bash scripts/replay_live.sh work/replay-live \
  Stream=work/live-study/runs/C Matched=work/live-anchors/matched-uniform \
  Observed=work/live-anchors/live Broad=work/live-broad/runs/C
bash scripts/replay_live.sh work/replay-complete \
  FullMatched=work/live-complete/matched-uniform FullObserved=work/live-complete/live
```

## Serving comparisons

The exported draft has eight slots. At the pinned SGLang revision, the [QSA verifier](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py#L415-L430) stores only one four-position group of pending keys. The stock verifier rejects width eight. The smoke test requests four slots on the original capture tree. For head-to-head comparisons, `prepare_eval.sh` installs the [DMTP compatibility patch](../patches/dmtp-55468.md) and the [upstream QSA ring expansion](../patches/qsa-55678.md) in a second SGLang tree. Every mode uses this evaluation tree. DFlash2 drafts use eight rows and BF16 draft KV. The runner warms nine fixed contexts from 320 to 32,636 tokens before measurement and logs those requests separately. The evaluation command checks the patched source hashes, the requested and resolved engine configuration, and speculative counters. Use an isolated GPU with no concurrent workloads.

```bash
bash scripts/prepare_eval.sh
DRAFT=work/pilot/runs/C/step-000050/serving
PHASE=greedy REPEATS=1 bash scripts/compare.sh validation work/screen \
  work/pilot/prompts/validation.jsonl "$DRAFT" ar mtp original incoai candidate
python scripts/bench_report.py --root work/screen --phase greedy \
  --modes ar mtp original incoai candidate
```

To compare multiple checkpoints, append arguments such as `B50=work/pilot/runs/B/step-000050/serving` to the validation command. Include the label `B50` in the report's mode list. These aliases are restricted to validation. Each checkpoint gets its own weight digest, request log and timing record.

The example is a smoke comparison, independent of the selected checkpoint. The full command also supports `tc`, `onpolicy`, `be`, `dmtp` and the [additional transfer probes](comparison.md). Fetch any optional draft before testing, for example `python scripts/fetch.py loop eight`. Set `PHASE=all` to include both a stochastic pass and independent short distribution trials. The default greedy request limit is 128 new tokens with natural EOS, three repeats, one active request and a cold prefix cache. The runner writes every completed request separately before building a checksummed ledger. Repeating an interrupted run checks the saved manifest and advances the seeded sampler through completed draws.

### Repeating online selection

The [shortlist](../configs/finalists.json) gives the path, training step and first evaluation stage of every candidate. The [covered-selector experiment](reachable.md) supplies `Covered`. The following commands supply `Cal075` and the six [equal-weight averages](../scripts/blend.md). They require the earlier CE and KL checkpoints, the early-anchor run, and both validation feature banks. For the two joint prefix checkpoints, rerun the 200-update pilot using the additional term below. For an audit of the published ranking alone, skip all GPU steps and run `python3 scripts/check_selection.py` in the release checkout.

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
src=work/pilot/longer-1e-5/C/step-000200/serving
val=work/pilot/indices/val.jsonl
python scripts/validation_prefix.py --out work/trace-C200 --val "$val" \
  --bindings work/bindings.safetensors --draft "C200=$src" --chunk 32
python scripts/selector_scale.py sweep --source "$src" \
  --reference work/trace-C200/C200.trace.json --val "$val" \
  --bindings work/bindings.safetensors --out work/selector-C200
python scripts/selector_scale.py export --source "$src" --sweep work/selector-C200 \
  --scale 0.75 --out work/calibrated-C200
bash scripts/mix_grid.sh
stream=work/live-study/runs/C/step-000200
python scripts/blend.py --base models/incoai --alpha 0.5 \
  --left work/pilot/longer-1e-5/C/step-000200 --right "$stream" \
  --out work/blends/C200-Stream200
python scripts/blend.py --base models/incoai --alpha 0.5 \
  --left work/scale/deep/C/step-001000 --right "$stream" \
  --out work/blends/Deep1000-Stream200
mkdir -p work/pilot/prefix-1/measure
sha256sum scripts/train.py scripts/prefix_objective.py |tee work/pilot/prefix-1/code.sha256
python scripts/measure.py work/pilot/prefix-1/measure/C.json python scripts/train.py \
  --base models/original --bindings work/bindings.safetensors --val work/pilot/indices/val.jsonl \
  --out work/pilot/prefix-1/C --chunk 32 --lr 1e-5 --seed 42 --anchors 48 --batch 4 --checkpoint-loss \
  --train work/pilot/indices/C.jsonl --arm C --anchor-budget 38400 --save-every 100 --init models/incoai --prefix-objective 1.0
cmp work/pilot/{longer-1e-5,prefix-1}/C/schedule.json
mkdir -p work/scale/refine/measure
sha256sum scripts/{train,train_data,train_schedule,refine_greedy,validation}.py |tee work/scale/refine/code.sha256
python scripts/measure.py work/scale/refine/measure/C.json python scripts/refine_greedy.py
python scripts/refine_greedy.py --audit-only
cmp work/scale/{runs,refine}/C/schedule.json
```

Greedy400 uses the original 500-update CE400 schedule, stopping at update 400. It reads the frozen target's full vocabulary head and corrects the label at each block's first disagreement. The later positions in that block no longer share its prefix and are masked out. See [training counts](../evidence/scale/refine/C/greedy-summary.json).

The study added candidates in eleven stages. With all exports available, the following Bash commands evaluate the same cases in one pass. Repeated runs can produce different tokens and timings. Select the winner of the new run using its own ledgers.

```bash
set -euo pipefail
python scripts/fetch.py tc onpolicy be dmtp heretic dmtpft
mapfile -t drafts < <(python - <<'PY'
import json
for row in json.load(open("configs/finalists.json")):
    print(row["alias"] + "=work/" + row["checkpoint"] + "/serving")
PY
)
test "${#drafts[@]}" = 28
labels=("${drafts[@]%%=*}")
refs=(ar mtp original incoai tc onpolicy be dmtp heretic dmtpft)
out=work/finalists
PHASE=greedy REPEATS=3 CAP=128 WIDTH=8 PREFILL=-1 DRAFT_BACKEND=flashinfer MOE=auto \
  bash scripts/compare.sh validation "$out" work/pilot/prompts/validation.jsonl \
  "${drafts[0]#*=}" "${refs[@]}" "${drafts[@]}"
python scripts/select_online.py --root "$out" --candidates "${labels[@]}" --out work/selection.json
winner=$(python -c 'import json; print(json.load(open("work/selection.json"))["winner"])')
python scripts/echo_audit.py "$out" --public-only --min-span 16 --out work/echo-val.json
python scripts/bench_report.py --root "$out" --phase greedy --modes "${refs[@]}" "${labels[@]}" \
  --candidate "$winner" --iterations 2000 --public-out work/finalists-public
python scripts/select_online.py --root work/finalists-public --candidates "${labels[@]}" \
  --out work/public-selection.json
cmp work/selection.json work/public-selection.json
```

The checksummed public logs omit prompt IDs at the token level. They retain the per-prompt identifier, input count and input hash. Inspect the [echo audit](../scripts/echo_audit.py) before distributing model output. For the untimed score probe, run the following commands in the same shell.

```bash
for mode in ar "$winner"; do
  python scripts/parity_probe.py run --root "$out" --out work/parity-winner \
    --modes ar "$winner" --mode "$mode" --limit 30 --repeats 2
done
python scripts/parity_probe.py report --out work/parity-winner --modes ar "$winner"
```

### Sealed acceptance

Follow the [freeze protocol](freeze.md) to commit the selected export and validation evidence before assembling held-out prompts. Use the winning row of the shortlist for the candidate directory and step, and `work/selection.json` for the decision. For test runs the script reads `freeze.json` next to the assembled prompts. The greedy test uses the complete suite. The stochastic test draws from the committed 20-prompt subset. Distribution probes use independent inputs.

```bash
python scripts/fetch.py tc onpolicy be dmtp heretic dmtpft
modes=(ar mtp original incoai candidate tc onpolicy be dmtp heretic dmtpft)
unset IDS
export PHASE=all REPEATS=3 SAMPLE_REPEATS=2 DRAWS=128 CAP=128 WIDTH=8
export PREFILL=-1 DRAFT_BACKEND=flashinfer MOE=auto DETERMINISTIC=0
export SAMPLE_IDS=work/acceptance/ids/sample.txt
bash scripts/compare.sh test work/test work/acceptance/test.jsonl work/frozen "${modes[@]}"
python scripts/bench_report.py --root work/test --phase all --modes "${modes[@]}" \
  --iterations 2000 --public-out work/test-public
python scripts/echo_audit.py work/test --public-only --min-span 16 --out work/echo.json
```

Recompute a public report by passing the public directory as `--root` without `--public-out`. The public records retain the generated IDs, input length, input digest, timings and counters. Source-specific prompt text is reconstructed separately. See the [Mac protocol](../scripts/mac_protocol.md) for the independent Hybrid Q4 experiment.
