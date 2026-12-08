# Device preflight

These checks used a single RTX PRO 6000 Blackwell Server Edition. The two untouched initializations passed an 81-tensor round trip through the exporter. See the [RadixArk](../roundtrip-original.json) and [IncoAI](../roundtrip-incoai.json) receipts.

## End-to-end smoke test

The 16 [smoke inputs](../../data/smoke.jsonl) are excluded from the screening pools. The teacher produced 2,048 response tokens. [All 16](smoke-audit/summary.json) passed the script-based language check. The [tap canary](smoke/capture_alignment.json) matched SGLang’s auxiliary outputs bit for bit. Changing features at and after the anchor left [the draft block](smoke-train/alignment.json) unchanged.

Ten optimizer updates sampled [1,920 anchors and 13,083 supervised positions](smoke-train/audit.json) including reuse. The exported snapshots at steps [5](smoke-train/step-000005/roundtrip.json) and [10](smoke-train/step-000010/roundtrip.json) each preserved every tensor on reload. The final checksum matches the draft in the [engine manifest](smoke-serving/candidate/greedy/manifest.json).

The first online check ran on the original four-row verifier, with 32 output tokens per request and one repetition. Both modes agreed on the first token for all 16 requests. Only two full completions matched. The [raw records](smoke-serving) retain these differences. The runner labels this diagnostic `validation` to keep it outside the sealed evaluation path. It uses training smoke examples, so it contributes to neither selection nor final performance estimates.

## Full-prefix replay

The [32K probe](../../data/probe32k_safe.jsonl) used 32,636 prompt tokens and 112 generated tokens. We replayed the identical sequence through two prefill paths. [Positions, input IDs and supervision masks agreed](compare32.json). The five taps showed assistant-position mean cosine similarities of 0.916–0.946. All screening features therefore use full prefill.

| Measurement | Process wall time | Peak device memory |
| --- | ---: | ---: |
| [Generation and full replay](measure/full32.json) | 67.08 s | 55.77 GiB |
| [Chunked replay alone](measure/chunk32.json) | 60.59 s | 47.01 GiB |
| [Two draft updates](measure/train32.json) | 15.44 s | 12.59 GiB |

Process times include initialization. Replay itself took [1.82 s](full32/summary.json) with one prefill and [4.03 s](chunk32/summary.json) with eight chunks. These are single observations. NVML sampled the entire GPU every 200 ms. The [training profile](train32/profile.json) also reports the PyTorch allocator peak for each update.

## Kernel checks

TileLang emitted static write-conflict warnings for two QSA scoring kernels. The [device probe](qsa-probe.json) checked 2,427,411 valid values across seven fixed cases against an independent Torch reference. The largest absolute difference was 2.87 × 10⁻⁶ rounded up. Five repeats produced no bit differences. The probe covers selected kernel shapes and leaves end-to-end verification and sampling as separate checks.
