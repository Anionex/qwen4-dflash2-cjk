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

The 32K probe compares one full prefill to a chunked replay of the exact same sequence. Check `work/compare32.json`, `work/train32/profile.json` and `work/measure/`. Device memory readings include the entire physical GPU. Training also records CUDA allocator peaks and event timings per update. The profile is a resource check and its weights are discarded.

## Teacher responses and controlled screening

[Rebuild the data](../data/README.md) before collecting features. Put the three training pools and the three validation pools in a single directory called `work/prompts` and include the committed `data/smoke.jsonl`. Alternatively, set `DATA` to a matching reconstructed input directory. Keep the held-out files separate. All six pools and the smoke prompts must match the commitments in `data/verified.json`.

```bash
DATA=work/prompts bash scripts/collect.sh all
bash scripts/pilot.sh incoai original C B A
python scripts/rank_validation.py --runs work/pilot/runs --data work/prompts \
  --matched-pilot --out work/pilot/ranking.json
```

The collector supports `generate`, `audit` and `capture` as separate phases. The unmodified ID streams and decoded text remain in `work/pilot/generated`. Inspect each language audit before extending the pool. The replay bank can share an entry only for the same tokens, positions, prompt boundary and capture recipe. Extending the sample pool preserves completed generations and checks their sampling settings. If the model, precision, tap layers or chunking changes, use a new bank.

`STUDY` changes the prompt and index root, `BANK` the feature directory, and `QUOTA` the requested supervised response tokens per pool. The sampler can shrink that budget when a stratum runs short. The realized schedule in each run reports the sampled supervision, anchor count, padded inputs and reuse. Set `RUNS` to a fresh directory for a new learning rate or budget. For an interrupted run use the same options and directory. Only a matching optimizer checkpoint can resume. The original initialization and IncoAI initialization use the same short data for A and B. C adds the two longer strata to B. Screening metrics are offline estimates. The [experiment protocol](experiment.md) defines their interpretation.

## Serving comparisons

The exported draft has eight slots. At the pinned SGLang revision, the [QSA verifier](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py#L415-L430) stores only one four-position group of pending keys. The stock verifier rejects width eight. The default server generator therefore requests four slots at inference, retaining the eight-slot weights and configuration. Keep the capture tree intact. Install the [DMTP compatibility patch](../patches/dmtp-55468.md) in a second SGLang tree and run every head-to-head mode from that same copy. The evaluation command checks the patched source hashes, the requested and resolved engine configuration, and speculative counters. Use an isolated GPU with no concurrent workloads.

```bash
bash scripts/prepare_eval.sh
DRAFT=work/pilot/runs/C/step-000050/serving
PHASE=greedy REPEATS=1 bash scripts/compare.sh validation work/screen \
  work/pilot/prompts/validation.jsonl "$DRAFT" ar mtp original incoai candidate
python scripts/bench_report.py --root work/screen --phase greedy \
  --modes ar mtp original incoai candidate
```

The example is a smoke comparison, independent of the selected checkpoint. The full command also supports `tc`, `onpolicy`, `be`, `dmtp` and the [additional transfer probes](comparison.md). Fetch any optional draft before testing, for example `python scripts/fetch.py loop eight`. Set `PHASE=all` to include both a stochastic pass and independent short distribution trials. The default greedy request limit is 128 new tokens with natural EOS, three repeats, one active request and a cold prefix cache. The runner writes every completed request separately before building a checksummed ledger. Repeating an interrupted run checks the saved manifest and advances the seeded sampler through completed draws.

Follow the [freeze protocol](freeze.md) to commit the selected export and validation evidence before assembling held-out prompts. For test runs the script reads `freeze.json` next to the assembled prompts. Set `IDS` and `SAMPLE_IDS` to previously committed subset files when using a subset. The following commands illustrate a full sweep.

```bash
python scripts/fetch.py tc onpolicy be dmtp
modes=(ar mtp original incoai candidate tc onpolicy be dmtp)
bash scripts/compare.sh test work/test work/acceptance/test.jsonl work/frozen "${modes[@]}"
python scripts/bench_report.py --root work/test --phase all --modes "${modes[@]}" \
  --public-out work/test-public
```

Recompute a public report by passing the public directory as `--root` without `--public-out`. The public records retain the generated IDs, input length, input digest, timings and counters. Source-specific prompt text is reconstructed separately. See the [Mac protocol](../scripts/mac_protocol.md) for the independent Hybrid Q4 experiment.
