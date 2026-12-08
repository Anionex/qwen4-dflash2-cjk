# Chinese-first speculative decoding for Qwen4-35B-A3B

## Abstract

How much can a draft model trained primarily on Chinese text reduce the time to generate a full response? We study this question for Qwen4-35B-A3B using a frozen [NVFP4 target](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53). The evaluation separates the time spent serving a request from the number of tokens emitted per verification step. Japanese and Korean measure transfer across languages. English and code provide regression checks. A separate Apple Silicon evaluation uses a different target quantization and inference engine.

## 中文摘要

本研究考察以中文为主的增量训练能为 Qwen4 的投机解码带来多少端到端加速。我们分别衡量完整请求耗时和每次验证产生的输出词元数，并检查日语、韩语的迁移效果以及英语和代码的回归。服务器与 Apple Silicon 使用不同的量化和推理引擎，各自进行同机对照。

## Research question

A draft can predict more accepted tokens per verification and still take longer to answer a request. In a short reply, prefill and the first target token account for much of the latency. In a long reply, each additional verification step adds the cost of the draft, target and cache updates. This distinction matters when the serving runtime changes the amount of work done by each kernel.

Our primary question is whether additional Chinese-first training reduces request time relative to **the same draft before training**. A second comparison measures the benefit of speculative decoding as a whole relative to target-only generation. We separate these effects throughout. A speedup over target-only decoding includes the work of the model authors and runtime implementers.

### What stays fixed

The [RadixArk target](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) supplies the embeddings, output projection and five sets of hidden states. Its weights stay frozen. The [DFlash 2 architecture](https://inco.ai/blog/dflash2/) predicts a block in parallel. Two-tap grouped convolutions exchange information between neighboring slots. A low-rank selector scores the compatibility of each candidate with its predecessor. The target verifies the resulting proposals.

Both five-layer drafts have hidden width 2,048 and a 2,048-token sliding attention window. A block contains one known token and seven prediction slots. Each slot retains 16 candidates for the rank-256 selector. If the correct token falls outside this set, the selector cannot recover it. We therefore record top-16 coverage, unary top-1 accuracy, and the length of the contiguous prefix recovered after selection. The [draft configuration](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/configs/draft.yaml) fixes these choices.

### Model initialization

The [RadixArk draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) supplies the original weights. [Inco AI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) reports additional long-context training from that checkpoint. This history makes Inco AI a useful control for measuring how much a further change in the context distribution buys.

Before any update, we imported both checkpoints and ran the official SpecForge serving exporter. We checked every tensor by name, data type, shape and bits, and compared the serving configurations as structured objects. Container metadata can change the file digest even when all tensor elements are identical.

| Initialization | Tensors compared | Elements | Evidence |
| --- | ---: | ---: | --- |
| RadixArk | 81 | 395,158,784 | [Round trip](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/evidence/roundtrip-original.json) |
| IncoAI | 81 | 395,158,784 | [Round trip](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/evidence/roundtrip-incoai.json) |

## Data and isolation

The [prompt inventory](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/data/README.md) draws short user requests from Aya, OpenAssistant 2, koVast, OpenCodeInstruct and twllm-data. We retain the prompt and generate a new response with the frozen target. Length-controlled documents use independently constructed record collections. Their tasks require retrieving, combining or transforming evidence distributed through a long prefix. These documents let us vary how far the target reads before it answers.

| Prompt pool | Training inventory | Validation | Held out |
| --- | ---: | ---: | ---: |
| Short requests | 10,154 | 50 | 100 |
| Constructed documents | 1,300 | 20 | 20 |
| Public benchmarks | 0 | 28 | 80 |
| Total | 11,454 | 98 | 200 |

The training inventory is the pool available for sampling. Sixteen of its short prompts serve only as a pipeline check and are excluded from candidate training. We checked normalized prompt identities and token sequences across splits and kept translations of the same public problem together. The [split commitments](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/data/verified.json) also include two separate length probes. No held-out output contributes to checkpoint selection.

The public workload samples MGSM, MMMLU, KMMLU, GSM8K, HumanEval, MBPP and MT-Bench. We format each as a single user message with the target chat template. These prompts measure decoding under a common serving protocol. The [source revisions](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/data/public_sources.json) and item IDs support reconstruction. We do not compute or imply official task scores.

### Counting supervision

The training sampler aims to allocate 60% of assistant tokens to Chinese and 10% each to Japanese, Korean, English and code. Code is a task category. Its selection depends on syntax as well as the language of surrounding prose. We retain the raw engine output and the original token IDs. A second pass checks script and code evidence in the whole continuation, final answer and any marked reasoning span. The chat template requests reasoning off. Short, mixed-script and mathematical responses can remain ambiguous under this rule.

Context length includes prompt and assistant tokens. The sampling quota counts only assistant tokens. A 24,000-token document followed by a 100-token answer contributes 100 tokens to the quota. We additionally track unique examples, repeated visits, sampled anchors and valid prediction positions. Overlapping blocks can expose the same response token more than once.

## Feature capture and optimization

The capture patch records the inputs to attention after the target's stream mixing operation. The configured indices 19, 23, 27, 31 and 35 refer to inputs of the following layers, numbered 20, 24, 28, 32 and 36 from zero. Concatenating five BF16 vectors produces 10,240 values, or 20 KiB per token. A sequence of 32,768 positions therefore requires 640 MiB for features alone. This cost makes exact reuse across training runs valuable.

For an anchor at position *a*, the draft receives the known token at *a* and may read target features at positions strictly before *a*. Prediction starts at *a + 1*. We perturb target features starting at the anchor to test for future leakage and separately remove the visible prefix to check that the draft uses it. Each replay entry binds the complete token stream, prompt boundary, absolute positions, teacher revision, tap order and numerical capture configuration. A suffix cut from a long replay still encodes the earlier prefix. We capture short examples independently.

The [SpecForge objective](https://sgl-project.github.io/SpecForge/draft_training.html) trains token prediction through cross-entropy and applies a selector loss where the reference occurs in the retained candidate set. D-PACE weights prediction positions along an anchor's path. We accumulate loss numerators across memory-limited microbatches and normalize once per optimizer update. Gradient clipping operates on the resulting joint gradient. The embedding and output tables remain frozen and are omitted from the released draft.

The sampler controls the share of response tokens visited. The optimizer also accounts for which anchors and slots have valid labels. In particular, D-PACE normalizes over valid anchors within a sequence. A short sequence can therefore contribute more weight per token than a longer one. We report sequence visits, response tokens, anchors and prediction slots separately.

### Measuring the cost of a complete prefix

We ran ten optimizer steps on 16 examples and checked the exported tensors at steps 5 and 10. The [device log](https://github.com/anionex/qwen4-dflash2-cjk/tree/main/evidence/preflight) records 1,920 training anchors and 13,083 supervised positions including reuse. We reloaded the final export into SGLang and generated 32 tokens per request. The original four-row verifier and target-only decoding agreed on the first token on all 16 prompts, but matched for the entire response on just two. This early diagnostic motivated the separate verifier checks below. The smoke checkpoint did not enter model selection.

Next we generated 112 tokens after a 32,636-token prompt. The same sequence passed through one full prefill and a replay split into seven chunks of 4,096 and one of 4,076 tokens. The token IDs, absolute positions and response masks agreed. The [captured feature values](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/evidence/preflight/compare32.json) differed substantially, even when comparing only the response positions.

| Tap index | 19 | 23 | 27 | 31 | 35 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean cosine, all positions | 0.968 | 0.961 | 0.949 | 0.950 | 0.957 |
| Mean cosine, response | 0.946 | 0.931 | 0.932 | 0.931 | 0.916 |

Full replay took 1.82 s and chunked replay took 4.03 s, excluding startup. The corresponding processes peaked at 55.77 and 47.01 GiB of device memory. The first process also performed generation. A separate two-update training probe peaked at 12.59 GiB. We sampled the whole GPU with NVML every 200 ms. These are individual resource measurements on one 96 GB GPU. We used full prefill for the training bank and included the capture settings in the cache identity.

### Controlled comparisons

| Arm | Initialization | Up to 4K | Over 4K to 16K | Over 16K to 32K |
| --- | --- | ---: | ---: | ---: |
| A | RadixArk | 100% | 0% | 0% |
| B | Inco AI | 100% | 0% | 0% |
| C | Inco AI | 60% | 25% | 15% |

These are intended proportions of response supervision. A and B share data order, anchor positions, seed and optimizer settings. B and C change the length mixture, retaining the same language targets and anchor budget. Constructed long documents also change the content, so the B/C contrast cannot identify a pure effect of length. We report wall time and GPU event time separately from supervision.

### Validation before timing

We replay each cached greedy target response from its first assistant token. At each anchor we count consecutive matching proposals until the first mismatch, advance by the matched prefix plus the verified token, and continue to the end. Dividing response tokens by these simulated steps gives a screening proxy. It excludes engine costs and cannot measure runtime acceptance under sampling.

For each language or task group, we divide its pooled proxy by that of the unchanged Inco AI draft. The screening score is the geometric mean of these ratios with weights 60/10/10/10/10. We inspect public prompts, Chinese and long documents separately and check English and code for regressions. A paired bootstrap resamples prompts within each language and suite. Intervals on this set describe variation across validation prompts and do not correct for checkpoint search. The [ranking program](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/scripts/rank_validation.py) refuses changed validation identities.

## Evaluation

We time a single blocking call around generation with already-tokenized input. This includes prompt processing, decoding, verification and host overhead. We exclude model load, explicit warm-up, input tokenization and network transport. End-to-end throughput is the total number of output tokens divided by the sum of request times. A terminating EOS counts as an emitted token. We also report latency because different decoding paths can produce different response lengths.

On the server, acceptance length (AL) is the ratio of total visible output tokens to total verification steps among requests with at least one verification. The numerator includes the first token emitted by prefill. The ledger also reports the ratio after removing that token. We check proposal counts, accepted-prefix histograms, visible length and any discarded suffix at the output boundary. The target-only baseline has no verification steps, so its AL is undefined.

The [pinned SGLang verifier](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py#L415-L431) limits speculative verification to four rows. The sparse indexer compresses keys in groups of four. With three keys pending, an eight-row step can require eleven live keys before compression. We applied the six runtime changes from [SGLang PR 55678](https://github.com/sgl-project/sglang/pull/55678) in an isolated evaluation checkout. The expanded ring holds sixteen keys at width eight. We also installed the [DMTP compatibility changes](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/patches/dmtp-55468.md) in that checkout so all server modes use identical source files.

Two TileLang indexer kernels produced static write-conflict warnings. We compared their outputs at 2,427,411 valid positions in seven cases against a separate PyTorch calculation. The largest absolute error was 2.86 × 10⁻⁶. All five repetitions agreed bitwise in each case. The [probe](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/evidence/preflight/qsa-probe.json) checks specific scoring shapes. Cache updates, rejection handling and the distribution of sampled outputs require separate measurements.

## Limitations

The [public benchmark subsets](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/data/public_sources.json) measure generation speed on a fixed selection of prompts. They do not provide official task accuracy scores. The long-context workloads use constructed documents, which limit conclusions about natural multi-turn conversations.

## Reproduction

The [model lock](https://github.com/anionex/qwen4-dflash2-cjk/blob/main/configs/models.lock.json) records the upstream revisions and file hashes. The [report build instructions](README.md) describe how to regenerate the figures and the typeset report.
