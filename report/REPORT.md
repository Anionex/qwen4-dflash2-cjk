# Faster Chinese Decoding with Qwen4 DFlash2

**Anionex**

## Abstract

A draft can assign higher probability to the target token and still lose the same number of verification rounds. We study this mismatch in Chinese speculative decoding with a frozen Qwen4-35B-A3B NVFP4 target. We train a 395M-parameter DFlash2 draft on the states encountered during verification. Contiguous windows of anchors let us penalize the expected number of calls needed to traverse an answer. On a separate 100-prompt Chinese test, under a fixed SGLang runtime, the released draft reaches 187.74 tokens/s, up from 179.57 for RadixArk and 179.46 for Inco AI. It leads the fastest of ten prespecified controls by 4.23% (simultaneous 95% interval, 0.31 to 8.31%). The gain varies by workload. On parallel sentence continuation, Chinese remains slower with speculation than without it. We examine why fitting a correction is easier than transferring it, and where greedy and sampled decoding diverge.

## 中文摘要

草稿即使给正确词分配了更高概率，也可能在相同位置出错，浪费一次验证。我们冻结 Qwen4 主模型，用实际验证路径上的特征训练草稿，并在连续起点上估算走完一段回答所需的验证次数。独立验收中，100 道中文题各测三轮，原版与新草稿分别达到每秒 179.57 和 187.74 个词元，纯权重提速 4.55%。日语和韩语也有改善，英语和代码尚不能排除小幅回退。中文平行语料续写仍慢于无草稿解码，Mac 上也未观察到稳定收益。我们公开采样日程、逐题计时和失效分析。

## Introduction

Speculative decoding lets a small model propose tokens that a larger model checks in parallel [[1](#paper-bib-leviathan), [2](#paper-bib-chen)]. For a team deploying a multilingual model, two decisions follow. The first is whether to enable speculation on its hardware. The second is whether to invest in a specialized draft when a general-purpose draft already exists. The two decisions have different baselines.

We measure the gain over the original RadixArk draft and over our starting checkpoint from Inco AI. We also report performance against target-only decoding, the target’s native multi-token prediction head (MTP), and independently trained drafts. Japanese and Korean measure transfer within the intended deployment languages. English and programming tasks help detect losses outside the primary workload.

There are two reasons to keep acceptance and speed separate. First, a verification step can cost more than several single-token passes on a particular runtime. Second, processing a long prompt can dominate total latency even if the draft predicts the response accurately. We therefore time complete requests, retain their actual output lengths and report repeated trials by language, scenario and context length.

We find that the first missed proposal is especially informative. In a controlled continuation task, the first position accounts for most of the Chinese–English acceptance gap. In a separate fitting experiment, one existing projection can repair every training error in a small sample, yet few repairs transfer to new answers. We therefore measure generalization on fresh prompts and, ultimately, on the serving path itself. Figure [1](#paper-fig-heldout) summarizes the result.

<a id="paper-fig-heldout"></a>

![Figure 1](figures/heldout.png)

**Figure 1.** Independent evaluation on one Blackwell GPU. A, change in end-to-end tokens/s over the public RadixArk draft. Each interval resamples prompt IDs with their three trials. B, fraction of all verification calls accepting at least $k$ proposals before terminal truncation. Each mode visits its own sequence of anchors.

## Background and model

The original DFlash model drafts a block in parallel [[3](#paper-bib-dflash)]. DFlash 2 adds grouped dynamic convolutions and a selector that scores candidate transitions [[4](#paper-bib-dflash2)]. Our two starting points are the RadixArk release and the Inco AI continuation for longer contexts [[5](#paper-bib-radix), [6](#paper-bib-inco)]. They have the same five-layer architecture and 395,158,784 draft parameters. Each has hidden width 2,048 and a sliding attention window of 2,048 positions.

For an anchor at position $a$, the draft receives the known token $x_a$ followed by seven mask tokens. It may attend to target features at positions strictly before $a$. It proposes tokens for positions $a+1$ through $a+7$. Each position retains 16 candidates for a rank-256 selector. If the reference token falls outside this set, no transition score can recover it. We measure top-16 coverage, unary top-1 accuracy and the matched prefix after selection.

The target is the [RadixArk NVFP4 release](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53). It supplies the tokenizer, input embedding and output projection. The target and both shared tables stay frozen. We import the two initializations into SpecForge [[7](#paper-bib-specforge)] and export them back into serving format. For each initialization all 81 tensors agree bitwise, and the serving configurations agree as structured objects.

## Data and experimental design

### Separation before generation

We partition the prompt inventory before requesting any training responses. Short user requests come from Aya, OpenAssistant 2, koVast, OpenCodeInstruct and twllm-data. We use only the prompt side. For long contexts we construct independent collections of records and ask the model to retrieve, combine or transform information across them. This gives us control over length, with less coverage of natural dialogue.

<a id="paper-tab-pools"></a>

**Table 1.** Initial prompt inventory before sampling. The follow-up experiment uses a fresh holdout. The 16 smoke examples are a subset of the short training pool. We exclude them from candidate training.

| Source                |  Train | Valid. | Test |
|:----------------------|-------:|-------:|-----:|
| Short requests        | 10,154 |     50 |  100 |
| Constructed documents |  1,300 |     20 |   20 |
| Public benchmarks     |      0 |     28 |   80 |
| Total                 | 11,454 |     98 |  200 |

We check normalized prompt text, near-duplicate character sequences and token-stream digests. Translations of a public problem stay in one split. Table [1](#paper-tab-pools) describes the inventory. The public workload draws from MGSM [[8](#paper-bib-mgsm)], MMMLU, KMMLU, GSM8K, HumanEval, MBPP and MT-Bench [[9](#paper-bib-mtbench)]. We apply the same zero-shot single-turn serving protocol throughout. The measurement is decoding performance on these inputs. We do not compute official benchmark scores.

The first selection was frozen and testing began before we reopened development. We retired that test panel. No outcomes from it enter the subsequent experiments or the reported acceptance results. We committed a replacement panel of 100 short, 20 long and 80 public prompts from unused source groups, with 100 requests in Chinese. We excluded the replacement IDs before constructing the additional training intake. Only the independent panel is used to assess the release.

### Supervision and language checks

Our initial allocation is 60% Chinese and 10% each Japanese, Korean, English and code. Code is a task category. The quota counts only response tokens. A 24,000-token prompt followed by a 100-token response contributes 100 tokens. Total sequence length, including the chat template, determines the context bucket.

We disable reasoning in the native chat template. We retain the raw token IDs, decoded text, engine text and stop reason. An independent check uses script and code markers to assess the whole stream, the visible answer and any marked reasoning span. Script heuristics can mistake a table or a multilingual code explanation for a language switch. We retain response hashes, reasons for exclusion and counts by stratum.

The first pass used temperature 1, top-$k$ 20, top-$p$ 0.95 and a limit of 384 new tokens. The frozen teacher generated 348,792 response tokens on 1,020 training prompts. Of these, 965 responses passed the filters. Language checks excluded the remaining 55. We kept all 98 validation requests, including one Japanese table that the script detector could not classify. Their fixed greedy continuations contain 16,673 tokens.

### Full-prefix feature capture

We record five 2,048-dimensional BF16 vectors per position. Tap indices 19, 23, 27, 31 and 35 refer to the mixed inputs of the following attention layers, numbered from zero. At 20 KiB per token, a 32,768-token replay occupies 640 MiB before metadata. We cache only complete sequences with matching token IDs, positions, prompt boundary, target revision, precision, tap order and runtime settings. A suffix extracted from a longer prompt would retain information from the missing prefix.

An independent canary matched the engine’s public auxiliary output bit for bit. Altering features at and after the anchor left the current block unchanged. Removing the visible prefix changed the output. Ten optimizer updates on 16 examples covered 1,920 anchors and 13,083 prediction slots, including reuse. The exports at steps 5 and 10 preserved every tensor on reload.

We then generated 112 tokens after a 32,636-token prompt. We replayed this exact sequence in one pass and in eight chunks of up to 4,096 positions. IDs, positions and response masks agreed. The mean cosine similarity of the two sets of response features ranged from 0.916 to 0.946 across layers (Table [2](#paper-tab-replay)). We consequently used unchunked prefill for the training bank.

<a id="paper-tab-replay"></a>

**Table 2.** Full versus chunked prefill on the same 32,748 tokens. Each entry averages position-wise cosine similarity.

| Tap | All tokens | Response only |
|----:|-----------:|--------------:|
|  19 |      0.968 |         0.946 |
|  23 |      0.961 |         0.931 |
|  27 |      0.949 |         0.932 |
|  31 |      0.950 |         0.931 |
|  35 |      0.957 |         0.916 |

Full replay took 1.82 seconds and chunked replay took 4.03 seconds, excluding startup. The corresponding process peaks were 55.77 and 47.01 GiB. The first process also generated the response. A two-update training probe peaked at 12.59 GiB. These are individual observations with NVML sampling the entire GPU every 200 ms. The screening bank required 515 distinct full sequences, or 1,939,128 positions, after pooling the two training selections and validation. We unloaded the target before training.

### Matched comparisons

Arms A and B start from RadixArk and Inco AI, respectively. They share short-context records, order, initialization-independent anchor draws, optimizer settings and random seed 42. Arm C starts from the same Inco AI weights as B. It allocates 60%, 25% and 15% of response supervision to sequences of at most 4,096 tokens, 4,097–16,384 tokens and 16,385–32,768 tokens. We target the same language mix within each bucket. Sampling whole responses produced eligible pools of 99,693 tokens for A and B and 97,546 for C.

We use token cross-entropy with D-PACE position weighting [[10](#paper-bib-dpace)] and a selector loss where the reference is among the retained candidates. We sum loss numerators across microbatches and normalize once per optimizer update. D-PACE normalizes valid anchors within a sequence. A short response can therefore contribute more weight per token than a long one. We distinguish tokens in the selected pool, response tokens actually visited, valid anchors and individual prediction slots.

### Supervision from the frozen output head

The sampled token tells the draft which word occurred. It discards the probability assigned to other plausible words. We therefore compare token cross-entropy with forward KL divergence from the teacher distribution to the draft. A separate ablation replaces the selector’s cross-entropy with forward KL over its 16 candidates. In that comparison we renormalize the teacher logits within the draft’s candidate set and keep the same reference-coverage mask. Neither loss changes the draft architecture at inference.

For a sequence of length $L$ with $P$ prompt tokens, we store the teacher’s pre-projection states at positions $P-1$ through $L-2$. The projection at position $i$ predicts $x_{i+1}$. We restore the states at their original positions because SpecForge already subtracts one from the label index. Each supervised token requires 4,096 bytes for the extra BF16 state, compared with 496,640 bytes for the full BF16 logit vector. Projection in chunks preserves the full vocabulary while bounding peak memory.

We checked the reconstruction against the engine at two response positions and at the next-token boundary. All 248,320 scores in each row matched bit for bit. We then ran ten KL updates on 16 training examples and reloaded the export. All 81 draft tensors survived both intermediate and final export unchanged relative to their in-memory values.

## Selection and measurement

### Offline screening

For each cached greedy response we start at the first assistant token. At a visited anchor, we advance by the length of the consecutive matching draft prefix plus one verified token. The walk ends when all response tokens have been consumed. For group $g$ and checkpoint $m$ let $R_{mg}$ be the total number of response tokens divided by the total number of steps. With the unmodified Inco AI draft as reference $b$, we rank checkpoints by

<a id="paper-eq-screen"></a>

$$
S_m = \exp\left(\sum_g w_g \log\frac{R_{mg}}{R_{bg}}\right).\tag{1}
$$

The weights $w_g$ are the five target language and task shares. This fixed-response proxy excludes the cost of running either model. It also omits changes in the sampled generation path. We inspect Chinese, long-context, English and code results separately.

The screening walk counts a terminal anchor if it lands exactly on the last response token. An online verifier can already have emitted that token as a bonus in the preceding step. To assess sensitivity to this difference we also replay the matching prefixes with the first token available at prefill, stopping as soon as the last output is visible. These two conventions can differ by one step per response. Neither uses wall time.

The first round of selection uses direct generation on the original 98 validation prompts, with three greedy trials per prompt and a cap of 128 tokens. Within each group we pool counts and durations over requests. We compute a relative speed $T_{mg}/T_{bg}$ and a relative acceptance length $A_{mg}/A_{bg}$ against Inco AI. We use the same group weights as in Equation [(1)](#paper-eq-screen). The selection score is

<a id="paper-eq-choose"></a>

$$
Q_m=\exp\left(\frac{1}{2}\sum_g w_g
\log\frac{T_{mg}A_{mg}}{T_{bg}A_{bg}}\right).\tag{2}
$$

We fixed this score before timing the first trained candidate. The rule gives equal weight to speed and AL in log space. A checkpoint can win on this criterion while another is faster when pooling every language.

We resample paired validation prompts within language and source strata 2,000 times. These intervals describe variation across the validation prompts. Repeated checkpoint selection can still bias the best observed score upward. We commit the chosen weights, configuration and validation evidence before assembling the held-out prompts.

In the second selection round, 120 additional requests bring the validation panel to 218. Each model generates twice on every prompt. We first minimize the number of groups among Japanese, Korean, English and code with lower measured throughput than RadixArk. Ties use Equation [(2)](#paper-eq-choose), then weighted throughput and a stable checkpoint name. This rule expresses a preference during selection. Establishing preservation out of sample requires a separate check.

### Serving protocol

On the server we time a blocking SGLang call [[11](#paper-bib-sglang)] with pre-tokenized input. The interval includes prompt processing, decoding, verification and host overhead. It excludes loading, explicit warm-up, tokenization and network transport. Let $n_i$, $t_i$ and $v_i$ denote visible output tokens, elapsed seconds and verification calls for request $i$. For $V=\{i:v_i>0\}$ we use

<a id="paper-eq-metrics"></a>

$$
T=\frac{\sum_i n_i}{\sum_i t_i},
\qquad
\mathrm{AL}=\frac{\sum_{i\in V}n_i}{\sum_{i\in V}v_i}.\tag{3}
$$

AL includes the first token emitted by prefill. We also report a version that removes it. Target-only decoding has no verification steps. We retain natural stopping and count a terminating EOS as one emitted token. Different numerical paths can change output length, so we report request latency alongside throughput.

The server uses one RTX PRO 6000 Blackwell Server Edition with 96 GB of memory, BF16 KV storage and the NVFP4 expert path. We process one request at a time, disable prefix reuse and prefill each input in full. The context limit is 32,768. We warm nine context lengths from 320 to 32,636 tokens before measurement. Each mode runs in its own process. The prompt order changes by trial and is shared across modes. Native MTP uses four verification rows. DFlash 2 and the two conditional MTP drafts use eight. For the latter two, we retain the target’s native first proposal and apply no external MTP weight overlay.

On an Apple M5 Pro with 48 GB of unified memory, we use the existing [Hybrid Q4 target](https://huggingface.co/anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX) and [Splash](https://github.com/incoai/splash/tree/150a5c52b1a89f6ed398ca2079a477daf7ca993f). Expert gate and up projections use four bits, down projections five, and attention projections and the output head eight. Splash requantizes draft projections to eight bits at load time. We use an 8-bit KV cache, a 6 GiB expert cache and a 4,096-token context. Each request starts with a cold KV cache. Timing spans the engine’s request entry and exit. Apple AL divides all visible outputs by all decode cycles, including any prefill-only output in the numerator.

The independent Apple study samples 10 original prompts per language or task, rotating through scenarios. Each of three trials runs five modes with a different mode order. The second trial reverses prompt order. A separate public benchmark sample adds two independently trained drafts. All Apple timing runs use greedy decoding with a 128-token cap. We keep these results separate from server timings.

### Uncertainty and comparisons

After inspecting validation runs and before opening the test set, we specified pooled Chinese greedy throughput on the server as the primary measure. We compare the frozen candidate with all ten controls at once. For control $j$, let $d_j$ be the log throughput ratio of our draft to that control. We resample prompts within each of the three Chinese source groups, preserving all modes and repetitions for each prompt. For each of 20,000 draws we compute

<a id="paper-eq-simultaneous"></a>

$$
D^* = \max_j |d_j^* - d_j|.\tag{4}
$$

With $c$ the empirical 95th percentile of $D^*$, the approximate simultaneous intervals are $\exp(d_j \pm c)$. We distinguish the highest observed speed from evidence of an advantage over every control. The latter requires every lower bound to exceed one. Other comparisons use pointwise paired prompt intervals. We report trial variation separately. Resampling prompts cannot capture effects of hardware drift or the order in which server modes ran.

### Verification and sampling

The original Qwen sparse attention implementation in our pinned engine limits speculative verification to four rows. The indexer compresses keys in groups of four. When three keys are pending, an eight-row step can require eleven live keys before compression. We applied the six runtime changes from [SGLang PR 55678](https://github.com/sgl-project/sglang/pull/55678) to a separate evaluation tree. The expanded ring has 16 slots at width eight. We installed the [DMTP compatibility changes](https://github.com/Anionex/qwen4-dflash2-cjk/blob/main/patches/dmtp-55468.md) in that same checkout for all modes.

Two TileLang indexer kernels emitted static write-conflict warnings. We compared 2,427,411 valid values across seven cases with an independent PyTorch calculation. The maximum absolute difference was $2.86\times10^{-6}$. Five repetitions agreed bitwise in each case. These checks cover scoring at selected shapes. Cache updates and rejection handling require separate end-to-end tests.

Our early four-row smoke test reproduced the target-only first token on all 16 prompts. Only two of the 16 responses agreed for all 32 tokens. We therefore distinguish agreement across execution paths from the question of whether each verifier emits a maximum-scoring token under its own target evaluation. We trace the first disagreement on paired validation requests and compare target scores on their common prefix. These additional calls are excluded from timing.

For stochastic generation, block verification uses proposal and target probabilities [[12](#paper-bib-block)]. A separate speed experiment uses 20 prompts, two trials, temperature 1, top-$k$ 20 and top-$p$ 0.95. Under the same sampling settings we collect 128 two-token draws per mode on each of two independent probe prompts. We compare the distributions of the first token, the second token and their ordered pair with target-only generation. We use 2,000 label permutations for each total variation test and Holm correction across the 60 tests. Concentration on one outcome limits the power to detect errors.

## Results

### Initialization and context length

<a id="paper-tab-pilot"></a>

**Table 3.** Matched screening on 98 validation prompts. Entries for each group are fixed-continuation tokens per simulated step. The score uses Eq. [1](#paper-eq-screen). The last column gives paired 95% bootstrap intervals for that score. These measurements do not include runtime costs.

| Checkpoint | All | Chinese | Japanese | Korean | English | Code | Long | Score | Interval |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RadixArk | 3.338 | 3.011 | 2.859 | 3.072 | 3.818 | 4.623 | 4.124 | 0.9945 | \[0.988, 1.001\] |
| Inco AI | 3.367 | 3.015 | 2.931 | 3.096 | 3.799 | 4.715 | 4.248 | 1.0000 | Reference |
| A, step 50 | 3.343 | 3.015 | 2.865 | 3.084 | 3.789 | 4.658 | 4.142 | 0.9958 | \[0.989, 1.003\] |
| B, step 50 | 3.372 | 3.007 | 2.953 | 3.115 | 3.785 | 4.723 | 4.257 | 0.9996 | \[0.997, 1.002\] |
| C, step 50 | 3.374 | 3.011 | 2.950 | 3.115 | 3.799 | 4.715 | 4.281 | 1.0005 | \[0.996, 1.004\] |

Each arm received 9,600 effective anchors over 50 updates at a peak learning rate of $10^{-5}$. The A and B schedule digests agree. Each visited 202 distinct sequences, covering 65,606 response tokens and 66,369 supervised slots. Arm C visited 202 distinct sequences with 68,725 response tokens and 66,421 slots. Of these response tokens, 59.79%, 25.10% and 15.11% came from the short, medium and long buckets. The longer prompts raised total input volume from 86,175 to 1,147,731 tokens.

GPU events measured 5.83, 6.03 and 13.59 seconds of training for A, B and C. Complete process times, including setup, validation and saving two checkpoints per arm, were 70.51, 71.95 and 85.14 seconds. Within C, the three length buckets contributed 6,037, 2,219 and 1,344 anchors, respectively. The full per-language and per-bucket counts are in the [training ledgers](https://github.com/Anionex/qwen4-dflash2-cjk/tree/main/evidence/pilot/runs).

Table [3](#paper-tab-pilot) shows that the strongest point estimate, C at step 50, was only 0.045% above Inco AI. Its long-context proxy improved by 0.78%, while Chinese fell by 0.13%. All three score intervals include 1. We chose C for further experiments because it preserved the English and code point estimates and had the highest long-context score. The first run alone offers little evidence of an overall improvement.

### Duration and learning rate

We restarted C from Inco AI twice, with 200 updates and the same 38,400 anchors in each run. At $10^{-5}$, the score reached 1.0041 at step 100 and 1.0045 at step 200. At $3\times 10^{-5}$, it reached 1.0038 and 1.0020. The final paired 95% intervals were $[0.9980,1.0112]$ and $[0.9925,1.0121]$, respectively. Training took 56.48 and 58.17 GPU seconds, excluding validation and checkpoint I/O.

The higher learning rate improved the long-document proxy by 2.74%, compared with 1.69% at the lower rate. Chinese moved in the opposite direction, losing 0.13% at the higher rate and gaining 0.39% at the lower one. We therefore prioritized the lower rate for the next comparison. Both schedules made 271,670 response-token visits to the same pool of 97,546 tokens. Additional steps increased reuse without adding new prompts.

<a id="paper-fig-screening"></a>

![Figure 2](figures/screening.png)

**Figure 2.** Pilot selection and failure analysis on 98 validation prompts. Left, the change in the weighted walk score relative to Inco AI. The numbers denote optimizer updates. All paired 95% intervals include zero. Right, the fraction of blocks that first miss at a position, conditional on reaching it, for the original Inco AI draft at an output cap of 128. Only 589 blocks reach the seventh proposal, compared with 3,587 at the first.

### Where the draft first fails

We sampled anchors from the first 128 eligible response positions, keeping the full target prefix and all available successor labels. This run visited exactly the same sequence IDs at every update as C. Its score reached 1.0048 at step 100, then fell to 1.0029 at step 200. The long-context ratio rose from 1.0216 to 1.0286 over the same interval. The early advantage was small relative to the uncertainty across prompts (Figure [2](#paper-fig-screening)).

Of 3,038 first misses by Inco AI in the 128-token replay, 962 occurred because the correct token was absent from the top 16. In the remaining 2,076 cases the correct token was present and the selector chose a different candidate. Chinese accounted for 961 misses, including 685 within the candidate set. Later positions have lower conditional miss rates because only blocks with a correct prefix reach them. We used this breakdown to motivate the selector loss experiment.

### Teacher generation policy

We regenerated responses to the same 800 short prompts using greedy decoding. One pair had exactly the same output IDs. On these prompts the sampled and greedy streams contained 268,212 and 267,181 output tokens, respectively. A cross-script heuristic flagged 67 sampled answers and 22 greedy answers. Of the 79 Korean prompts, 65 and 20 triggered that heuristic. It counts four or more Han characters outside code spans in a Korean response, which can include legitimate names and citations.

Greedy generation also produced two responses ending in a short repeating cycle. The longest cycle spanned 275 tokens and occurred in a Korean request whose response failed the language filter. A single aggregate language label would miss the diversity of these failure modes.

The greedy responses yielded 752 eligible records. We selected 317 of them, totaling 99,929 response tokens. We repeated arm B with 9,600 anchors, the same learning rate and the same validation continuations. The step-50 score was 0.9991, compared with 0.9996 for sampled training. The Chinese ratios were both 0.9974. Different response lengths and filtering change which prompts enter the optimizer, so this measures the effect of the full generation and selection policy. The result gave us little reason to replace sampling in the larger mixed-context run.

### Scaling the response pool

Extending the pilot to 4,960 prompts yielded 1,692,410 response tokens. The language screen retained 4,696 responses. Of 2,977 Chinese prompts, 2,789 produced a predominantly Chinese stream, 112 yielded code, 46 yielded English and 30 were unclassified. Only one response had an explicitly delimited reasoning span. Its Japanese answer followed English reasoning. We could check the full visible stream in all other cases, but could not assign a separate reasoning language.

The larger mixed-context pool contains 598,834 response tokens from 1,778 examples. Chinese accounts for 359,705 tokens (60.07%). By total sequence length, the short, medium and long buckets contribute 359,963, 149,642 and 89,229 response tokens. Applying the same language targets to short prompts alone yields 599,972 tokens.

### Does full-vocabulary supervision help?

We trained three drafts on the larger mixed pool. All three schedules matched byte for byte, including the order of prompts and all 96,000 anchor positions. Across 500 updates the optimizer visited 680,535 response tokens. The overlapping blocks contained 664,884 valid predictions at 397,116 distinct positions. The common feature bank took 706.7 seconds to collect. CUDA events for optimization totaled 144.6 seconds for cross-entropy, 163.8 for token KL and 163.5 for token plus selector KL. End-to-end training processes took 411.4, 418.4 and 428.5 seconds including evaluation and checkpoint writes.

<a id="paper-fig-scaling"></a>

![Figure 3](figures/scaling.png)

**Figure 3.** Offline validation on matched anchor schedules. Each point is the percent change in the fixed-continuation walk score relative to the unmodified Inco AI draft. The interval table applies to the language-weighted score in panel A. Chinese prompts in B and public benchmark prompts in C can overlap. We resampled prompts within language and suite without correcting for checkpoint search.

Cross-entropy attained the highest weighted score of the three runs at step 400, up 0.84% (paired 95% interval $[0.19,1.48]$%). The Chinese group gained 0.92% and the long-document suite gained 2.51%. The public validation subset lost 0.51% (Figure [3](#paper-fig-scaling)). The score fell to a 0.54% gain at step 500. Token KL peaked at a 0.60% gain at step 400, and the two KL terms together reached 0.58% at step 300. The small differences and choice among multiple checkpoints make the held-out serving test important.

### Which tokens warrant more training?

<a id="paper-tab-expanded"></a>

**Table 4.** Offline screening on the expanded response pool. Each row shows the checkpoint with the highest weighted score in its run. Changes are percentages relative to Inco AI on fixed continuations. GPU seconds cover optimization for the whole run, including updates after the selected checkpoint. Each sweep tested five checkpoints. The long and public subsets overlap the language columns.

| Training variant | Step | GPU s | Score | Chinese | Japanese | Korean | English | Code | Long | Public |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cross-entropy | 400 | 144.6 | +0.84 | +0.92 | +1.28 | +0.40 | +0.62 | +0.62 | +2.51 | $-0.51$ |
| Token KL | 400 | 163.8 | +0.60 | +0.39 | +1.28 | +0.80 | +1.25 | +0.31 | +2.62 | $-0.39$ |
| Dual KL | 300 | 163.5 | +0.58 | +0.46 | +1.39 | +0.20 | +1.00 | +0.46 | +2.27 | +0.13 |
| Token KL, $T=0.5$ | 500 | 164.5 | +0.86 | +0.85 | +1.61 | +0.40 | +1.12 | +0.31 | +2.97 | $-0.13$ |
| 70% Chinese | 200 | 146.1 | +0.70 | +0.66 | +0.96 | +1.10 | +0.50 | +0.46 | +2.27 | $-0.26$ |
| Early anchors | 500 | 146.0 | +0.92 | +0.72 | +2.27 | +0.70 | +0.62 | +1.25 | +3.09 | +0.13 |
| Early, twice the budget | 1,000 | 290.2 | +0.95 | +0.79 | +1.39 | +0.70 | +1.12 | +1.56 | +3.93 | $-0.39$ |

We varied three aspects of supervision (Table [4](#paper-tab-expanded)). First, halving the teacher temperature in token KL concentrated probability on likely successors. With exactly the same anchors as ordinary KL, the best score rose from 1.0060 to 1.0086. Second, shifting five percentage points each from English and code to Chinese gave an early gain. At step 200 the Chinese group improved by 0.66% versus 0.39% with the original mixture. At step 400 the order reversed.

Third, we sampled from the first 128 eligible answer positions, retaining each complete input and all valid successor labels. The 2,015 sequence visits and per-visit anchor counts matched the ordinary cross-entropy run. Earlier starts left more room for complete prediction blocks, adding 5,382 supervised slots. With this rule, doubling the budget to 192,000 anchors increased the best weighted gain by only 0.035 percentage points. The long-context gain grew from 3.09% to 3.93%, while the public subset fell below the reference. Both runs started from Inco AI and used a cosine schedule over their respective budgets.

### Greedy disagreements in the runtime

We compared Inco AI with target-only generation on 30 validation prompts using the W4A4 expert path, a 96-token cap and a single request at a time. Only one completion matched exactly. Four prompts differed at the first token, all with more than 4,096 input tokens. Even within the target-only mode, two scored replays produced different completions for 27 of the 29 disputed prompts.

We checked every scored emission in two replays per mode and one fresh prefill of each common prefix. Across 5,504 target-only and 5,456 draft-assisted tokens, no emission fell more than $10^{-5}$ in log probability below the highest score in its own target pass. At the original disagreement, seven cases reproduced opposite target rankings on the same prefix. Sixteen failed to reproduce the disagreement and six diverged earlier. This evidence supports local greedy selection while leaving cross-path output equality unresolved.

We also captured an initial proposal block and the block after a two-token commit. Replaying the observed prefix features through SpecForge reproduced all fourteen proposal IDs. Final hidden-state cosines were 0.999915 and 0.999956. Some candidates near the top-16 boundary changed. These two blocks check the position convention at a partial commit but give limited coverage of the verifier’s state transitions.

We next asked whether improving repeatability within each path would also improve agreement between paths. Deterministic inference failed at CUDA Graph capture in the pinned engine’s top-512 kernel. In a separate checkout we enabled deterministic inference with a stable sort for that operation. Repeated greedy requests then matched on all 30 prompts within each mode, up from one prompt per mode under standard execution. Across modes, all 60 pairs now agreed on the first token, but only two agreed on the full sequence. We excluded this slower diagnostic configuration from the performance comparisons.

### Rejected proposals and Apple numerics

On five separate pilot prompts, the default Apple runtime reproduced the full target-only response in one of 15 pairs. In a controlled three-row verification we changed only the last two proposed tokens. Both were rejected in either case. The target score of the same first-row token changed from 20.1023 to 20.1519. The first observed difference was one BF16 unit in a single coordinate at the second expert layer. The implementation selected a different expert kernel depending on how many rows reached an expert.

Forcing the matrix kernel removed the difference in that probe. In the full pilot the change alone yielded agreement in two of 15 pairs. Using the same kernel choices for one through eight rows and replaying the recurrent state on each tree path increased agreement to 11 of 15. A single proposal chain with no history lookup reproduced all 15 pairs. We used this last configuration for Apple measurements. It limits DFlash 2 to seven proposals and native MTP to two. The [diagnostic logs](https://github.com/Anionex/qwen4-dflash2-cjk/blob/main/scripts/mac_numerics.md) distinguish this configuration from the faster default tree path.

### What does offline replay miss?

We traced all 98 validation prompts with the unmodified Inco AI draft. We recorded each proposal path, the committed tokens and the target features that the draft received. Of 11,657 emitted tokens, 31 at the ends of replies had no corresponding target input. We retained the remaining 11,626 tokens and all their prompt positions. We then ran the same offline draft twice. One pass used the captured states. The other used states recomputed by the target on each complete sequence.

At each live verification point we counted consecutive correct proposals up to the first error, clipping all paths to the available continuation. Of 3,516 verification calls, 3,508 had a comparable successor. With captured states, the offline count differed from the live count at 58 positions. Recomputing the states raised this number to 493 (Figure [4](#paper-fig-replay)). Full replay disagreed more often on 92 prompts, less often on one and equally often on five.

<a id="paper-fig-replay"></a>

![Figure 4](figures/replay.png)

**Figure 4.** Acceptance-length mismatches at the same live verification points. The difference in pooled rates is in percentage points. We resampled prompts 10,000 times within each language or task group, keeping each prompt’s verification points together.

Allowing each replay to advance by its own acceptance decisions largely concealed the difference. On the aligned prefixes, live AL was 3.314, captured-state replay gave 3.310 and full replay gave 3.301. Even the sign of a small validation gain could change. At a cap of 128, the early-anchor draft at step 100 scored 1.0031 relative to Inco AI on recomputed states and 0.9970 on captured states. We therefore used direct generation to choose the release. This comparison holds the continuation fixed. It does not identify how much of the gap comes from batching, quantization or the choice of kernels.

### Training on the verifier’s own states

The mismatch in Figure [4](#paper-fig-replay) suggested two experiments. First, can training on target states captured while decoding help? Second, given the same states, does it help to sample anchors where the verifier actually started a block?

We generated a fresh greedy response for each of 1,020 training prompts using the frozen target with the unmodified Inco AI draft. We retained each complete prompt and the target states that survived verification. Across 71,677 blocks we recorded 187,496 visible output tokens. A final bonus token can be visible without ever being fed to the target. We excluded 356 such tokens. We separately dropped 1,105 internal positions beyond the stopping boundary. This left 187,140 aligned answer tokens. Language checks rejected 54 answers, and duplicate detection removed one more.

Balancing the pool itself across all 15 cells limited us to 200 examples. There were just three eligible long English answers, totaling 575 tokens. We therefore compared this small pool with all 965 eligible examples. Both schedulers controlled the shares of answer tokens during training. The larger pool allowed the ordinary sampler to visit 696 distinct prompts instead of 200 with nearly the same amount of supervision. Its observed Chinese share was 60.12%, and the three context shares were 59.96%, 25.01% and 15.03%. The three long English answers were visited 12 times.

<a id="paper-tab-paths"></a>

**Table 5.** Coverage after 38,400 anchor draws per run. Rows within a pair use identical prompt visits and aligned states. The last two columns count distinct anchors and distinct supervised target positions.

| Sampling rule   | Prompts | Anchors | Targets |
|:----------------|--------:|--------:|--------:|
| Small, ordinary |     200 |  25,455 |  36,520 |
| Small, matched  |     200 |  24,883 |  36,489 |
| Small, observed |     200 |  12,454 |  35,249 |
| Full, ordinary  |     696 |  36,956 | 111,736 |
| Full, matched   |     816 |  36,922 | 120,467 |
| Full, observed  |     816 |  32,492 | 123,846 |

In each pair, the observed arm could draw only from actual Inco AI block starts. The matched arm drew the same number of eligible positions from each visit, uniformly across the answer. About 37% of its draws landed on observed starts. Both arms visited 1,005 examples counting repetitions. Restricting anchors nearly halved the number of distinct starts on the small pool. On the full pool it instead reached more distinct target positions with fewer distinct anchors (Table [5](#paper-tab-paths)). A block start selected by the initial draft need not be visited by an updated draft.

We compared these arms directly during live validation. On the small pool, observed starts improved language-weighted throughput over matched uniform sampling by 0.97% at step 100 and 1.26% at step 200. On the full pool the improvement at step 200 was 1.71%. The respective paired 95% intervals were $[-0.21,2.12]$, $[-0.04,2.70]$ and $[-0.01,3.50]$ percent. The direction held across all three comparisons, but each interval included zero. The two small-pool checkpoints also share a training trajectory.

Greater coverage alone did not yield higher throughput. With ordinary sampling, the full pool covered three times as many distinct target positions as the small pool. At step 200 its speed fell 0.27% below the unmodified draft, while the small pool improved speed by 1.61%. Changes in answer mix and reuse accompany this change in coverage.

## Improving the first two proposals

### Averaging independently trained weights

We averaged pairs of drafts with the same initialization and frozen target tables. For each of their 81 tensors, we computed the mean in FP32 and rounded once to BF16. The exported model has the original architecture. Inference requires a single draft pass. The two runs contribute separate optimizer histories.

We first paired two larger-pool drafts, ordinary cross-entropy at step 400 (CE400) and sharpened token KL at step 500 (Sharp500), with two pilot drafts. Early100 restricts anchor starts to the first 128 eligible answer positions and stops halfway through a 200-step schedule. C200 uses all eligible positions and completes that schedule. With CE400, the two combinations improved the validation score in Eq. [(2)](#paper-eq-choose) by 1.75% and 0.75%, respectively. With Sharp500 the gains were 0.03% and 0.72%. Only the first pair, which we call MixEarly, exceeded both of its individual components. Its advantage over C200 alone was 0.05 percentage points.

We then paired the small-pool live-state checkpoint at step 200 with C200 and with the 1,000-update early-anchor model. These combinations scored 0.32% and 1.54% above Inco AI. The latter increased AL by 2.07% but speed by just 1.02%. This gap illustrates the cost of using acceptance as a surrogate for speed.

### A differentiable prefix term

On Chinese validation requests, MixEarly accepted zero proposals in 1,130 verification calls and one proposal in 709. Together these account for 57.63% of 3,191 calls. To test whether a direct learning signal at these positions helps, we repeated the C200 schedule with one extra loss. Let $p_{bi}$ denote the probability of the recorded successor at position $i$ in block $b$, conditional on its recorded predecessor. We normalize the 16 selector scores at temperature 0.5. If the successor is absent or masked, we set $p_{bi}=0$. We add

<a id="paper-eq-prefix"></a>

$$
L_{\mathrm{prefix}} =
\frac{1}{D}\sum_{b,j} w_{bj} c_j
\left(1-\prod_{i=1}^j p_{bi}\right)\tag{5}
$$

to the original loss. We set $c_1=c_2=2$ and $c_j=1$ thereafter. The detached position weights $w_{bj}$ and normalization $D$ are those of the original D-PACE loss. The product sends gradients to the conditional selector and backbone through each reachable prefix. The vocabulary loss still supervises labels outside the candidate set.

Verification-aware training [[13](#paper-bib-vat)] and direct optimization of expected acceptance [[14](#paper-bib-dreal)] also distinguish early failures from later errors. Our fixed continuations provide no target scores following an incorrect proposal. Equation [(5)](#paper-eq-prefix) is a surrogate on a recorded path. We make no claim of an unbiased gradient for live decoding.

The prefix term increased training time from 150 to 171 seconds for 38,400 anchors. At 100 and 200 updates the measured Chinese speed gains over Inco AI were 0.60% and 0.09%. The matched 200-update run without the term gained 2.07%. Training both parts of the draft on these products failed to improve the live result.

### Changing the label at the first error

The sampled continuation and the target’s greedy answer can disagree at any token. We kept CE400’s batches, anchor locations and learning-rate schedule. At each eligible offset we projected the saved target readout for the preceding position through the frozen output head and took the argmax. We included the first mismatch as a corrected training label. We then masked every later offset in that block because the saved target states already included the sampled token. This intervention varies both the labels and the number of supervised positions. A new anchor receives its own complete observed history. Across 76,800 anchors we retained 380,930 of 531,833 eligible offsets. We corrected 39,642 labels, including 1,811 at tied maxima. The run took 418 seconds.

The corrected run improved Chinese throughput over Inco AI by 0.61%, compared with 1.25% for CE400. Across the five strata its overall selection gain was 0.93%, placing it eleventh. Matching the deployment’s greedy choice at an observed prefix did not compensate for the reduction in supervision.

### The first selection round

Figure [5](#paper-fig-finalists) shows all 28 entries from eleven stages of online selection. The highest scoring entry, MixEarly, combined the 400-update and 100-update runs. Relative to Inco AI, its weighted throughput gain was 1.57% and its AL gain was 1.94%. The joint score increased by 1.75%, with a nominal paired 95% interval of $[0.36,3.26]$%. The next entry, C200, was only 0.05 percentage points behind. Overlapping intervals and the number of comparisons argue against treating the ranking as a reliable estimate of differences between these recipes.

<a id="paper-fig-finalists"></a>

![Figure 5](figures/finalists.png)

**Figure 5.** Selection on 98 validation prompts, ordered by the geometric mean of the two weighted ratios. Each point uses three measured generations per prompt. The left panel combines speed and acceptance. The middle and right panels separate them. Intervals resample prompts within language and source. We used the point estimate in the left panel to choose one model for the held-out study.

<a id="paper-sec-diagnosis"></a>

## Why the draft misses Chinese tokens

### Separating input and output language

We wrote 48 pairs of semantically matched Chinese and English scenes. Each scene combines both input languages with both requested output languages for copying, rewriting and continuation. The 576 greedy requests generate 34,670 tokens in 16,593 verification rounds. We repeat 16 scenes for the two natural generation tasks, giving 128 additional requests. These synchronized traces record scores and hidden states. We exclude their timings from performance comparisons.

All 192 copies match the requested text after stripping boundary whitespace and stop markers. Every first proposal matches. The first-proposal hit rates on continuation are 27.5% and 29.7% for Chinese output given Chinese and English input, respectively. For English output they are 49.5% and 50.2%. These rates count a position when the teacher’s chosen token contains a character of the corresponding script. Thus output language predicts a substantial gap even when the instructions change language.

We next restrict the two natural tasks to script-bearing first proposals whose target ID has yet to occur in the prefix. There are 5,946 Chinese and 4,784 English opportunities. Each input language and each task receives equal weight. Mean teacher entropy is 0.872 versus 0.644 nats, and the mean probability of its own first choice is 73.44% versus 79.41%. These diagnostics use unit-temperature logits during greedy decoding. Full-vocabulary forward KL to the draft is 2.960 versus 1.914 nats. Top-16 coverage is 74.53% versus 87.93%, and the final hit rates are 35.40% versus 51.36%.

Within each task and input language, we divide positions into six teacher-confidence bins with interior cutoffs at 0.2, 0.4, 0.6, 0.8 and 0.9. We standardize the two outputs to the mean proportions on common support. Of the 15.95 percentage point gap, 5.04 points correspond to the change in confidence mix and 0.19 to unmatched bins. The remaining gap is 10.72 points (95% interval 7.87 to 13.46, 5,000 paired scene resamples). Binning leaves differences in vocabulary, token length and context within cells. The residual motivates intervening on the draft, but its magnitude has no causal interpretation.

### Calibration can improve without a change in rank

A permutation control isolates one way distillation can succeed on its training metric yet leave the verifier unchanged. For each prefix we sort the new backbone probabilities and reassign them to vocabulary IDs in their original rank order. On 395 held-out Chinese responses from the same sources as the original training run, the KL checkpoint reduces forward KL by 0.1368 nats. Reassigning its sorted probabilities recovers 0.1231 nats of that reduction (90.0%) while preserving the original ordering. In the actual trained draft, 239 first proposals become correct and 231 previously correct proposals become errors. The net change is eight hits in 18,929 opportunities. The permutation control is diagnostic and uses both checkpoints at the same prefix.

### Can the existing architecture express the correction?

We sample one missing candidate, one selector error and one correct proposal per Chinese training answer. We reserve entire answers for evaluation. The final feed-forward down projection receives activations from two slots contributing to a causal convolution. Across 576 training positions the stacked activation matrix has full row rank, 1,152. A constrained edit requires a positive margin for the teacher choice under both the vocabulary projection and the selector. We constrain the original correct examples to retain both slot contributions. Perturbing target features at or beyond the anchor has zero effect on the first proposal.

With a margin of 0.5, changing this one matrix by 3.02% in relative Frobenius norm yields 576 correct predictions out of 576 after BF16 reload. On 288 withheld positions, correct proposals increase from 96 to 99 (six gains and three losses). AdamW on the same matrix also reaches 576/576 with conventional KL and selector supervision. At epoch 36 it gains and loses ten on the withheld set. This test establishes realizability for a small stratified sample. Its holdout deliberately oversamples errors.

To test added capacity directly we cross a ranking penalty with an expansion of every feed-forward layer from 6,144 to 9,216 units. Zero-initialized output projections make the additional branches function preserving at step zero. We verify initial predictions and subsequent nonzero gradients. Five seeds share examples, order and anchors across arms. Each run takes 256 updates. The primary endpoint is top-16 coverage for high-confidence Chinese script tokens unseen in the prefix. The 96 independent evaluation scenes contain 4,367 eligible positions. We resample scenes and seeds jointly in 20,000 paired replicates.

At original width the penalty adds 0.184 percentage points of coverage (97.5% interval $[-0.096,0.635]$). With the penalty fixed, widening changes coverage by $-0.032$ points ($[-0.190,0.079]$). Both intervals lie below the preregistered two-point threshold. This specific expansion adds 94,371,840 parameters and gets only a short, clipped training schedule. The study leaves open whether new input information or longer training could make extra capacity useful.

<a id="paper-sec-windows"></a>

## Learning how often the verifier must run

### A differentiable cost on neighboring anchors

Each correction can change the next anchor. We use a window of 24 adjacent legal anchors and retain the whole causal prefix for each. Let $p_{ij}$ denote the selector probability at anchor $i$ assigned to reference proposal $j$ conditional on the preceding reference tokens, using temperature 0.5. Missing candidates and unavailable positions have probability zero. Define $s_{i0}=1$ and $s_{ik}=\prod_{j=1}^{k}p_{ij}$. The probability mass for advancing $k+1$ positions is $s_{ik}(1-p_{i,k+1})$ for $k<7$, with mass $s_{i7}$ for advancing eight. Writing these masses as $q_{ik}$, we evaluate

<a id="paper-eq-verifycalls"></a>

$$
C_i=1+\sum_{k=0}^{7} q_{ik} C_{i+k+1}.\tag{6}
$$

We set $C_i=0$ beyond the window. The extra loss is $C_0$ divided by the number of valid anchors. A fixed calibration batch of four training responses sets its coefficient to the ratio of the base and auxiliary gradient norms. We retain full-vocabulary teacher KL, selector cross-entropy and D-PACE. The soft recurrence approximates the cost of traversing a fixed continuation. It omits changes in the continuation, hard candidate admission and hardware time.

### Fresh trajectories and repeated exposure

We reserve 120 additional validation requests before expanding the data. We capture 2,640 greedy training responses with a cap of 192 and 1,200 more with a cap of 512. We save the committed target features, output-head inputs and raw responses. The two training collections yield 2,505 and 1,044 usable responses with a total of 885,408 response tokens before removing calibration examples and ineligible short windows. Each cached feature is tied to the teacher, its precision, the five extraction layers, the complete token prefix and its absolute position.

On 57 validation answers in Chinese, augmenting KL and selector training with Equation [(6)](#paper-eq-verifycalls) improves replay AL by 1.46% over Inco AI after 1,600 updates. The matched control improves it by 1.17%. Their direct paired contrast is $+0.29\%$ ($[-0.12,0.73]$%). We retain the term in a longer comparison using 614,400 anchor exposures. Raising the peak learning rate from $10^{-5}$ to $3\times10^{-5}$ lifts training-sample AL substantially but adds only 0.34% on validation ($[-0.37,1.07]$%). The higher rate corrects 65 additional first proposals while losing 61 more (Figure [6](#paper-fig-transfer)A).

<a id="paper-fig-transfer"></a>

![Figure 6](figures/transfer.png)

**Figure 6.** Transfer and deployment measure different outcomes. A, replay AL relative to Inco AI on the Chinese subsets of a fixed training sample and validation set. Vertical bars show whole-answer 95% intervals at the last update. B, end-to-end rates on FLORES-200 divided by target-only rates in each language. Horizontal bars use paired sentence resampling. The vertical dashed line marks break-even.

Keeping visits, seed and supervision budget fixed, we also tile each response with contiguous windows in random order before repeating any tile. After 1,600 steps this covers 151,582 distinct anchors versus 132,560 with random placement. Replay AL improves by 1.39% relative to random placement ($[0.62,2.18]$%). By step 4,800, the contrast is 0.42% ($[-0.38,1.20]$%) despite 412,906 versus 273,676 distinct anchors. Overlap explains part of the early learning curve. Greater exposure alone yields diminishing returns.

### Long prefixes change which tasks benefit

In a pilot on the expanded pool, equal budgets of 153,600 anchors compare short-only training with the 60/25/15 context mix. Among 12 long Chinese validation responses, the mixed schedule reduces verification calls from 405 to 363, increasing replay AL by 11.57% ($[7.96,15.34]$%). On 57 short Chinese responses the contrast is $-0.57\%$. The long prompts have disjoint content but similar task templates. Their prefill cost can dominate an end-to-end request.

### From coverage to a deployable checkpoint

The final training pool contains 3,545 answers after quality checks and removal of four calibration examples. For an answer with $n$ eligible anchors we use $\lceil n/24\rceil$ windows per pass. When the length is not a multiple of 24, we distribute the necessary overlaps across successive windows. We shuffle the windows, keep all prefix features and avoid repeating an answer within a gradient update. This gives late positions a chance to train even when a different first error would have skipped them at inference.

The release run starts from Inco AI. It uses a batch of four responses, 24 consecutive anchors per response, seed 719 and 9,600 updates with a peak learning rate of $3\times10^{-5}$, 5% warm-up and gradient norm clipping at 1. The calibrated cost coefficient is 21.09. Of 921,600 anchor visits, 847,916 are distinct. The seven possible labels per anchor yield 6,372,734 valid prediction slots after masking. The training loop records 1,888 GPU seconds. This figure excludes capture, validation and the other experiments.

The language quotas are 60/10/10/10/10 by anchor visit. Counting response tokens in visited examples instead gives 65.19/5.53/10.68/9.50/9.10%. We exhaust available medium and long windows once and fill remaining quotas with short responses. The resulting short, medium and long strata contain 881,088, 23,232 and 17,280 anchor visits. The 60/25/15 context split was an earlier intervention. Prompt tokens never consume a supervision quota.

On the matched 9,600-step schedule, tiling reaches 281,231 more distinct anchors than random placement and improves Chinese replay AL by 1.12% ($[0.46,1.77]$%). Starting the same tiled run from RadixArk instead requires 5,370 verification calls on the Chinese replay set, compared with 5,346 for Inco AI. The AL contrast is $-0.45\%$ ($[-0.89,0.02]$%). Parameter updates from the two initializations have cosine similarity 0.934. Neither averaging the updates nor keeping only coordinates with matching signs improves on the best individual replay.

The final online comparison evaluates the earlier context winner and the tiled checkpoint against both public starting points. Only the tiled checkpoint clears the four language and task guards in this run. It reaches 166.51 tokens/s on 101 Chinese validation prompts, 2.66% ahead of RadixArk. We freeze this checkpoint as DFlash2-CJK. The measured effect belongs to the complete recipe. The matched ablations do not identify the contribution of each term to final serving speed.

### Where coverage still fails

We repeat a fixed-prefix comparison on a separate bank of 96 bilingual scenes with 768 requests. Of these, 763 match the requested output language. On 16,583 Chinese anchors the release corrects 573 first-position errors and loses 437 previous hits relative to RadixArk. Mean full-vocabulary KL falls by 0.114 nats, top-16 coverage improves by 0.46 percentage points and first-position acceptance rises from 38.65% to 39.47%. The mean number of consecutive correct proposals increases by only 0.019. These values weight recorded anchors, including overlapping positions, and should be read separately from realized serving AL.

When each instruction language and task receives equal weight, the English advantage is 12.72 percentage points. We stratify by the target’s maximum probability in 20 equal-width bins. Different confidence mixtures account for 2.78 points and bins without shared support account for 0.11. The within-bin gap is still 9.82 points ($[8.45,11.24]$), with 10.01 points from shortlist coverage and a small offset from ranking errors within the shortlist. Rounding affects the sum. Confidence alone therefore gives an incomplete account of the observed gap. Token identity, context and content can still differ within bins.

We count how often a target token appears as a first-position training label and look separately at its first occurrence in the current prefix. At target confidence of at least 0.90, the selected draft admits 77.74% of 4,645 new Chinese tokens to the top 16, versus 94.05% of 4,272 English tokens. Even for tokens seen at least 100 times as first-position labels, these rates are 87.79% and 98.17%. These counts cover the adaptation run only.

Among 4,367 high-confidence new Han-bearing tokens, 1,013 miss the shortlist and 425 rank below 128. Widening selection slightly cannot reach the latter cases. For 184 misses that have a same-token counterpart in another scene, 78 counterparts enter the shortlist and 50 rank first. The same vocabulary item can behave quite differently across prefixes. There are too few identical tokens shared across languages to estimate a controlled language effect from those matches.

<a id="paper-sec-release"></a>

## Independent evaluation

### Throughput and useful output

Table [6](#paper-tab-acceptance-server) covers all registered modes on identical prompts. On the Chinese panel the draft emits 37,559 tokens in 200.06 seconds. RadixArk emits 37,510 in 208.88 seconds. The throughput gain is 4.55% ($[3.31,5.77]$% by paired prompt bootstrap), or 4.61% over the Inco AI initialization. The ratio to target-only generation is $1.452\times$. Native MTP reaches $1.390\times$. Holding the baseline fixed, reaching a 20% gain over RadixArk would require another 14.78% beyond our result.

<a id="paper-tab-acceptance-server"></a>

**Table 6.** Standard SGLang with the NVFP4 target on one RTX PRO 6000 Blackwell. Throughput pools visible output tokens and wall time, including prefill, over three greedy trials of 200 prompts (100 Chinese). SD is the sample standard deviation of the three Chinese throughput measurements. AL is output tokens per verification across requests that reached verification. A dash marks undefined AL.

| Mode                | All tok/s | Chinese tok/s | Chinese SD (tok/s) | Chinese AL |
|:--------------------|----------:|--------------:|-------------------:|-----------:|
| Target only (AR)    |    130.47 |        129.33 |               0.16 |          — |
| Native MTP          |    189.35 |        179.73 |               0.64 |      2.545 |
| RadixArk DFlash2    |    198.14 |        179.57 |               0.59 |      2.736 |
| Inco AI DFlash2     |    198.56 |        179.46 |               1.65 |      2.737 |
| TC-v1               |    197.73 |        180.11 |               1.81 |      2.762 |
| OnPolicy Distill    |    196.59 |        177.46 |               0.95 |      2.721 |
| BE-DFlash2          |    197.63 |        177.92 |               0.83 |      2.721 |
| DMTP                |    185.96 |        171.69 |               0.52 |      2.842 |
| Heretic DFlash2-ft2 |    198.70 |        179.49 |               0.63 |      2.743 |
| Abliterated-v2 DMTP |    189.27 |        174.97 |               1.96 |      2.924 |
| **DFlash2-CJK**     |    205.71 |        187.74 |               1.20 |      2.901 |

<a id="paper-tab-acceptance-mac"></a>

**Table 7.** Chinese throughput on Apple M5 Pro using Splash and the Hybrid Q4 target. The main suite has 50 prompts (10 Chinese) and the public supplement has 20 (4 Chinese). Pooled throughput includes prefill. The mean and sample SD summarize three greedy trial throughputs in tokens/s. Mac AL divides all visible output tokens by verification cycles. A dash marks undefined AL. The main suite omits the two modes marked n/r.

<table>
<thead>
<tr>
<th style="text-align: left;"></th>
<th colspan="3" style="text-align: center;">Main suite (Chinese)</th>
<th colspan="3" style="text-align: center;">Public supplement (Chinese)</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-4</span>(lr)<span>5-7</span> Mode</td>
<td style="text-align: right;">Pooled tok/s</td>
<td style="text-align: right;">Mean <span class="math inline">±</span> SD</td>
<td style="text-align: right;">AL</td>
<td style="text-align: right;">Pooled tok/s</td>
<td style="text-align: right;">Mean <span class="math inline">±</span> SD</td>
<td style="text-align: right;">AL</td>
</tr>
<tr>
<td style="text-align: left;">Target only (AR)</td>
<td style="text-align: right;">29.45</td>
<td style="text-align: right;">29.48 <span class="math inline">±</span> 1.15</td>
<td style="text-align: right;">—</td>
<td style="text-align: right;">25.54</td>
<td style="text-align: right;">25.61 <span class="math inline">±</span> 1.58</td>
<td style="text-align: right;">—</td>
</tr>
<tr>
<td style="text-align: left;">Native MTP</td>
<td style="text-align: right;">33.84</td>
<td style="text-align: right;">33.90 <span class="math inline">±</span> 1.73</td>
<td style="text-align: right;">2.088</td>
<td style="text-align: right;">36.39</td>
<td style="text-align: right;">36.43 <span class="math inline">±</span> 1.54</td>
<td style="text-align: right;">2.676</td>
</tr>
<tr>
<td style="text-align: left;">RadixArk DFlash2</td>
<td style="text-align: right;">28.59</td>
<td style="text-align: right;">28.60 <span class="math inline">±</span> 0.84</td>
<td style="text-align: right;">2.140</td>
<td style="text-align: right;">40.53</td>
<td style="text-align: right;">40.58 <span class="math inline">±</span> 1.75</td>
<td style="text-align: right;">4.209</td>
</tr>
<tr>
<td style="text-align: left;">Inco AI DFlash2</td>
<td style="text-align: right;">28.22</td>
<td style="text-align: right;">28.22 <span class="math inline">±</span> 0.29</td>
<td style="text-align: right;">2.148</td>
<td style="text-align: right;">38.73</td>
<td style="text-align: right;">38.78 <span class="math inline">±</span> 1.75</td>
<td style="text-align: right;">4.171</td>
</tr>
<tr>
<td style="text-align: left;">TC-v1</td>
<td style="text-align: right;">n/r</td>
<td style="text-align: right;">n/r</td>
<td style="text-align: right;">n/r</td>
<td style="text-align: right;">34.85</td>
<td style="text-align: right;">35.30 <span class="math inline">±</span> 5.05</td>
<td style="text-align: right;">4.287</td>
</tr>
<tr>
<td style="text-align: left;">OnPolicy Distill</td>
<td style="text-align: right;">n/r</td>
<td style="text-align: right;">n/r</td>
<td style="text-align: right;">n/r</td>
<td style="text-align: right;">39.58</td>
<td style="text-align: right;">39.70 <span class="math inline">±</span> 2.70</td>
<td style="text-align: right;">4.287</td>
</tr>
<tr>
<td style="text-align: left;"><strong>DFlash2-CJK</strong></td>
<td style="text-align: right;">28.70</td>
<td style="text-align: right;">28.87 <span class="math inline">±</span> 2.70</td>
<td style="text-align: right;">2.230</td>
<td style="text-align: right;">40.51</td>
<td style="text-align: right;">40.60 <span class="math inline">±</span> 2.24</td>
<td style="text-align: right;">4.248</td>
</tr>
</tbody>
</table>

The fastest prespecified control is TC-v1 at 180.11 tokens/s. The gain over it is 4.23%, with a simultaneous interval of $[0.31,8.31]$%. The lower bounds exceed zero against all ten controls, including RadixArk ($[0.61,8.64]$%). The interval accounts for prompt sampling across comparisons. It cannot remove drift from sequential execution. A further public draft, [Tokspur](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2/tree/84fb99ec6b85c4a41d8007d53a6d41d835ae1d00), became part of a separate comparison after our freeze. It reaches 178.11 tokens/s on the same Chinese requests, a 5.41% advantage for DFlash2-CJK ($[4.22,6.66]$%, unadjusted).

A Chinese prompt need not produce a Chinese answer. All 100 Chinese prompts stay in the primary estimate. For 91 prompts every response across all 11 modes and three trials passes the Chinese language check. Counting Han characters in the fully decoded answers and retaining all elapsed time gives 145.16 characters/s for RadixArk and 151.68 for DFlash2-CJK, a 4.49% increase ($[2.48,6.55]$%). Counting tokens that individually decode to at least one Han character gives a 3.79% increase. This second rule misses characters split across token boundaries. Both diagnostics condition on observed outputs.

We run an additional pass over all 200 prompts with the three draft weights in reverse order. Chinese speed is 186.80 tokens/s for DFlash2-CJK, 182.83 for Inco AI and 180.62 for RadixArk. The gains are 2.17% over Inco AI and 3.42% over RadixArk ($[1.47,5.45]$% for the latter). The order check preserves the direction of both Chinese contrasts with smaller point estimates. We keep it separate from the three prespecified trials.

### How fewer calls translate into time

Let $K$ count accepted proposals before the end-of-sequence cap. The right panel of Figure [1](#paper-fig-heldout) plots $\Pr(K\geq k)$. Summing these seven probabilities gives the mean accepted count. Add the mandatory target token and adjust for the prefill token and terminal truncation to recover visible AL. On Chinese requests the fraction of proposed tokens accepted rises from 25.00% to 27.40%. First-position acceptance rises from 59.04% to 61.00%. Even the new draft accepts zero or one proposal on 60.41% of calls.

We decompose mean accepted count as $p_1(1+p_{2|1}r)$, with $p_1=\Pr(K\geq1)$, $p_{2|1}=\Pr(K\geq2\mid K\geq1)$ and $r=\mathbb{E}[K-1\mid K\geq2]$. Averaging marginal differences over all six orders of replacing these three factors assigns 0.060, 0.048 and 0.061 tokens of the AL gain to the three factors. Boundary effects contribute $-0.003$. This is a descriptive identity across different trajectories.

Verification calls fall from 13,712 to 12,948. With all request time charged to the calls, mean cost rises from 15.23 to 15.45 ms. The 6.04% rise in output per call and the 1.43% rise in time per call together explain the 4.55% speed gain. On the 84 prompts where all three draft weights produce 128 tokens in every trial, the advantage over RadixArk is 4.61%. This restriction tests sensitivity to early stopping.

### Transfer to other workloads

The gain over RadixArk is 4.53% on 60 short Chinese prompts, 5.56% on 12 constructed long prompts and 3.27% on 28 public questions. The six Chinese examples above 16,384 tokens give a 3.72% gain. The long-context strata are too small to support extrapolation to unrestricted document workloads.

Japanese and Korean gain 4.76% and 3.52% over RadixArk. English and code gain 0.68% and 1.31%, with respective intervals of $[-2.13,3.69]$% and $[-0.69,3.27]$%. Relative to Inco AI, English changes by $-0.52\%$ and code by $+0.86\%$. Small regressions remain plausible. Across all 200 prompts, pooled throughput rises from 198.14 to 205.71 tokens/s over RadixArk.

Table [7](#paper-tab-acceptance-mac) shows the deployment boundary. On the M5 Pro, 28.70 tokens/s on the main Chinese sample is 0.39% above RadixArk ($[-3.23,3.76]$%) and below native MTP at 33.84. In the public supplement our draft and RadixArk reach 40.51 and 40.53. All 1,820 retained score comparisons in the separate Apple audit agree, and timed outputs agree with target-only generation. We changed the hardware, quantization, implementation and prompt mix together. Brief local CPU activity also overlapped part of the Mac study.

### Parallel continuation exposes a language gap

We adapt a community continuation test [[18](#paper-bib-flores), [19](#paper-bib-parallel)] to the first 100 matched FLORES-200 devtest IDs. The ordinary engine generates up to 128 tokens with natural stopping, greedy decoding and thinking disabled. Each prompt runs three times. A follow-up adds the frozen draft to the stored baseline runs for the same GPU and version. We resample the paired sentence IDs 20,000 times. These diagnostics are separate from selection and acceptance.

The workload reverses the choice between speculation and target-only decoding for Chinese (Figure [6](#paper-fig-transfer)B). DFlash2-CJK reaches 125.56 tokens/s in Simplified Chinese and 143.72 in English, compared with 138.20 and 138.28 without a draft. Its AL is 1.631 and 1.903, and token acceptance is 9.03% and 12.92%. Over RadixArk it gains 1.46% in Chinese ($[0.56,2.38]$%) and 1.82% in English. Over Inco AI the changes are $+1.85\%$ and $-0.48\%$. On the 98 pairs passing every language check, the Chinese gain over RadixArk is 1.61%.

For language $\ell$ let $S_\ell$ be draft throughput divided by target-only throughput. At fixed English speed, matching the English multiplier requires a further $S_{\rm en}/S_{\rm zh}-1=14.40\%$ in Chinese ($[12.39,16.42]$%). Achieving 20% over RadixArk here would require a further 18.27%. First-position acceptance is 38.31% in Chinese and 52.29% in English. The same order-averaged decomposition assigns 0.236 of the 0.272 AL gap to this factor. With the measured later-position behavior and cost fixed, first-position acceptance would need to reach roughly 56.4% for the 20% target. Changing the first proposal would itself change which anchors are reached.

Secondary continuation runs on Traditional Chinese, Japanese and Korean reach 119.07, 119.28 and 112.99 tokens/s. All three are slower than target-only generation. The same model can help substantially on structured tasks and still cost time on open-ended continuation.

### First position in a block versus in an answer

A block can start anywhere in the response. To isolate the opening, we repeat each English and Simplified Chinese prompt three times with a cap of two output tokens. Prefill produces one token and a single verification produces the next. We check that all four modes share the initial token in every trial, including instrumented runs. Without logging scores, the first proposed token matches in 174 of 300 Chinese openings (58.00%) and 127 of 300 English openings (42.33%). The difference is $+15.67$ percentage points (paired 95% interval $[1.33,30.00]$). The sign reverses when pooling verification calls over the full continuation.

We can bound the later gap without assuming that a two-token request reproduces the start of a 128-token request. For a complete request with $V$ verification calls and $H$ first-position hits, discard the first $k$ calls and write $R=\max(0,V-k)$. For every ordering of that request’s histogram, the remaining number of hits $H'$ satisfies

<a id="paper-eq-opening"></a>

$$
\max(0,H-k)\leq H'\leq\min(H,R).\tag{7}
$$

Summing each bound over requests and dividing by the sum of $R$ gives the sharp range under unknown call order. With $k=1$, Chinese is in $[37.44,38.86]$% and English in $[51.53,53.12]$%. Even the ordering most favorable to Chinese leaves a 12.68-point deficit. Equal sentence weighting leaves at least 12.59 points. With $k=8$, the most favorable gap still favors English by 2.39 points. These are identification bounds on the observed sample. Paired resampling places the upper endpoint of the Chinese-minus-English contrast for $k=1$ between $-13.65$ and $-11.69$ points. This exploratory comparison localizes the deficit to continued generation while leaving its cause open.

### Output consistency and sampling

Repeated greedy runs can diverge. On 96 of 100 Chinese acceptance prompts, at least one complete output differs across the three trials with DFlash2-CJK. The corresponding count is 97 for target-only decoding. On 32 selected bilingual continuation disagreements, traced reruns show seven reversals in the target ranking on a common prefix, one near tie, five changes of prefix and 19 failures to reproduce the disagreement. Each observed choice belongs to its own scored target maximum within tolerance. These probes cannot establish equality of the two decoding paths.

In the separate sampled speed trial, the four Chinese prompts give 175.93 tokens/s for DFlash2-CJK and 176.21 for RadixArk ($-0.16\%$, $[-4.31,3.29]$%). In the two-token distribution check, seven of 60 tests meet the corrected threshold. All involve the Chinese probe, across RadixArk, BE, DMTP and Heretic. For DFlash2-CJK the Chinese second-token and joint tests give Holm-adjusted $p=0.122$ and $0.078$. The small sample does not resolve equivalence. We limit the primary throughput claim to greedy generation.

We repeated the two probes in fresh engine processes, retaining seed 42 and collecting 512 draws each for target-only decoding, RadixArk and DFlash2-CJK. The second-token and joint distributions differ from target-only on the Chinese probe for both drafts (all four adjusted $p=0.006$ across 12 tests). The other eight comparisons do not cross the threshold. For a separate exploratory check we permuted second tokens within strata defined by the first token. We weighted each stratum by its smaller arm count. The conditional total variation is 0.250 for DFlash2-CJK versus target-only, 0.241 for RadixArk versus target-only and 0.105 between drafts (adjusted $p=0.0006$, $0.0006$ and $0.8384$ across six tests). We used one engine seed. These randomization tests assume exchangeable draws under their respective nulls.

We then requested the top 32 target log probabilities on 128 additional two-token draws per probe and mode. We fixed the most frequent first token in the previous 512-draw experiment. For Chinese this leaves 86 target-only, 87 DFlash2-CJK and 87 RadixArk observations. We averaged probabilities for the 15 second-token IDs present in every top-32 list and pooled the remaining mass in a single bin. The total variation of these coarsened vectors is 0.258, 0.240 and 0.049 in the same comparison order. For example, the mean reported probability of token 96966 after token 96343 is 0.188, 0.308 and 0.265 in target-only, DFlash2-CJK and RadixArk mode. The first-token vectors coincide. The discrepancy is already visible in the reported target scores at a shared prefix. Instrumentation can change the computation, and this check neither isolates a specific kernel nor proves the untraced sampler correct.

<a id="paper-sec-runtime"></a>

## Exploratory runtime experiments

The following experiments use the earlier MixEarly draft and the original validation workloads. They change the inference path. All weights-only comparisons in the release use the shared evaluation path without these optimizations.

### Verification width and branching

Motivated by confidence scheduling [[15](#paper-bib-dspark)] and probability-ranked draft trees [[16](#paper-bib-ddtree), [17](#paper-bib-dfork)], we simulated two changes on the 29 Chinese validation prompts. First we kept the eight-row draft forward intact and compared verifying four or eight rows. We used the product of the first four selected conditional probabilities to decide which length to retain. This score measures confidence within the truncated candidate set and can be miscalibrated. Second we allowed the runner-up at each of the first two positions and recomputed each later selector decision given its own predecessor. We merged shared prefixes and ranked complete nodes by cumulative conditional probability, breaking ties in favor of shorter prefixes. Branches share backbone logits, so an early fork may invalidate later predictions.

Each simulated path advances by its own accepted prefix plus a target token. We check the unmodified path against the stored seven-position masks before counting any alternative. On two versions of the same recorded continuations, a threshold of 0.25 saved 27.6–28.3% of target rows at a cost of 0.36–0.64% more calls. Allocating two fixed leaves saved only 8 and 17 calls. Ranking a seven-node tree by path probability saved 78 and 82 calls. These calculations omit graph dispatch, cache updates and all changes in the continuation induced by fresh generation.

### What does one verification cost?

We isolated the 29 Chinese validation prompts and ran three interleaved-length trials with the same greedy stopping policy. The estimate for the MixEarly weight change fell from 2.13% in the original multilingual order to 0.77% in this rerun, with a paired 95% interval of $[-1.51,3.03]$%. For the following experiments we retained the Chinese-only order and the same GPU. We timed each call end to end. Kernel microbenchmarks served only to choose what to optimize.

The average cost per verification, including amortized prefill and host time, is $\sum_i t_i/\sum_i v_i$. Four-row verification reduced this cost from 16.02 to 14.03 ms but reduced AL from 2.98 to 2.52. We therefore kept the eight-row draft and built two target graphs with separate attention metadata and shared caches. The chosen width applies to the token IDs, positions, KV writes, logits and hidden states. After a verification the recurrent backend commits the accepted state before switching graphs.

With a synchronous scheduler, 1,822 of 3,227 calls took the four-row graph and 1,405 took the eight-row graph. The target processed 18,528 rows, 28.2% fewer than eight times the observed call count. All 737 width changes used captured graphs. The resulting rate was 184.00 tokens/s. Synchronizing on the current draft’s confidence can consume the time saved by skipping target rows.

The matching synchronous control reached 183.94 tokens/s. Under overlap scheduling, reading the current confidence yielded 187.41 tokens/s. We then queried the previous block’s completion event without waiting. The scheduler used the wide graph when the score was unavailable, including the first block of each request. In 87 requests we observed 87 such fallbacks. This variant reached 193.12 tokens/s, 3.80% above the ordinary overlapped chain. Its AL was 2.95, below the control’s 2.98. The target processed 19,672 rows in 3,408 launches, including 488 rows discarded after request completion.

### Committing a noncontiguous path

We implemented a greedy tree verifier for requests whose prompt, generation budget and two speculative windows fit within 2,048 positions. Each tree node uses its depth for rotary position encoding. Sparse attention sees the input prefix, ancestors and current node. The gated delta network (GDN) keeps a separate FP32 recurrent snapshot for each node. Token n-grams and convolution history follow the same ancestry. At the first disagreement the rejected subtree becomes unreachable. We gather the winning KV rows and five sets of target features into contiguous positions and commit the recurrent state at the winning endpoint.

In 2,750 measured tree calls, 1,901 trees contained forks. Alternative paths won 348 times and contributed 529 accepted tokens. Of the 2,750 commits, 399 required noncontiguous rows. On these 25 prompts AL rose from 2.82 to 3.03. Throughput rose by 1.68% with a paired interval of $[-1.08,4.37]$%. Four longer prompts exposed a severe limitation of this implementation. Its eager linear fallback lowered their throughput from 148.16 to 43.16 tokens/s, bringing the full 29-prompt rate down to 127.55.

We replaced 40 separate index and write operations on the 20 KV tensors with one kernel, and fused the ancestry and acceptance calculations. The kernels matched a PyTorch reference on 40 test paths. With the same eligibility rule, throughput on short requests reached 208.73 tokens/s, 6.90% above the stock chain. The full workload still reached only 132.73 tokens/s. This result motivated a second graph for the long requests.

<a id="paper-tab-runtime"></a>

**Table 8.** Exploratory Chinese throughput on the same GPU and MixEarly weights. The final two rows use the same 25 short prompts. The eager fallback is included in the full tree row.

| Verifier or proposal change | $N$ |    $T$ |   AL |
|:----------------------------|----:|-------:|-----:|
| Ordinary eight-row chain    |  29 | 186.05 | 2.98 |
| Fixed four-row chain        |  29 | 179.48 | 2.52 |
| Next-round recovery         |  29 | 184.71 | 2.96 |
| Fused KV write and gather   |  29 | 189.70 | 2.99 |
| Draft shortlist             |  29 | 190.70 | 2.95 |
| Tree with eager fallback    |  29 | 127.55 | 3.19 |
| Ordinary chain, short       |  25 | 195.26 | 2.82 |
| Probability tree, short     |  25 | 198.54 | 3.03 |

### Reducing per-call overhead

A cheaper alternative stored the runner-up branches to guide the next round. We combined this signal with matches against the request’s own history. Of 32 changed proposals, 31 reached verification. The new choice matched the target ten times and displaced a correct choice ten times. Table [8](#paper-tab-runtime) also shows two changes that leave the target verifier’s decision rule intact.

First, we fused cache writes with the gather for eight consecutive queries. A graph test exercised 28 prefixes, including partial groups, page transitions and a 32,768-token boundary. The visible pages, counts, cache contents and attention outputs matched the separate operators bit for bit. Second, we restricted the draft projection to 65,536 rows selected from training responses. The target retained all 248,320 rows. This approximation changes which proposals can be made. The projection and top-16 microbenchmark fell from 705 to 208 $\mu$s. The full request improved by 2.50%, with an unadjusted interval of $[0.68,4.44]$%.

Operator durations alone can exaggerate opportunities for fusion. In a separate instrumented run, 56 normalization kernels following GDN averaged 28.58 $\mu$s each. Of this time, 27.15 $\mu$s overlapped their respective predecessors. The non-overlapping segment averaged only 1.44 $\mu$s.

We also changed where the engine dispatches a request. The prompt length and output cap are known before decoding, so one can select a graph once per request. With a second captured chain graph for long inputs, the tree system recovered from 43.16 to 148.24 tokens/s on the four long Chinese prompts. The standard chain ran at 148.16. Across all 29 prompts, dual dispatch reached 194.79 tokens/s. Sharing the prefix pages among branches brought this figure to 196.00. A simpler chain with a specialized short-request attention graph and the draft shortlist reached 197.19, a 5.99% improvement over the ordinary chain ($[4.06,8.06]$%). These intervals describe an exploratory search over several implementations.

##### A check on branch correctness.

We forced the visible path of the first tree run through the linear verifier, keeping commit boundaries. Its top token disagreed with the recording at 625 of 8,339 positions. All 75 prefill decisions matched. The mismatch rate was 271/4,987 on the main path and 69/527 on alternatives. For anchors the counts were 226/2,356 after contiguous commits and 59/394 after moves. This comparison changes the execution layout and the state update along with the path. Kernel tests of the cache gather alone cannot establish that both verifiers implement the same conditional distribution.

##### The cost of switching widths changes after kernel tuning.

On the eight-row path we tiled the value dimension of the recurrent GDN update while retaining the full-precision state and the verification buffer. A kernel test reduced GDN plus normalization from 26.94 to 8.47 $\mu$s per layer. With only this change, the Chinese requests ran at 195.39 tokens/s. Combining it with the shortlist and the cache kernel raised the ordinary eight-row path to 204.10. Adding lagged adaptive verification gave 203.30. The amortized time per verification fell from 14.48 to 14.25 ms, but AL fell from 2.95 to 2.90. Reducing the number of verified rows had a smaller payoff after optimizing the wide path.

A separate change to the residual combine reduced its isolated median time from 3.38 to 1.72 $\mu$s, matching the reference bitwise in six test cases. Applied with the short-request graph, it raised throughput to 208.52 tokens/s. Against the ordinary verifier on the same weights, this was a 12.07% gain ($[8.77,15.59]$%). Against the ordinary verifier and untuned IncoAI draft, the combined difference was 12.94% ($[10.07,15.96]$%). These estimates come from the same 29 validation prompts used to explore the settings.

We made a further five-pass check on 15 validation requests, holding the forced commit boundaries and all eight input rows fixed. The stock chain differed from its own second pass at 130/1,724 target decisions. The stock and tree implementations differed at 123/1,724 when the tree copied a single chain. Within one tree calculation, 13 of 587 pairs of cloned prefixes disagreed on the top token. Retaining all eight full-precision GDN states and reusing the immediately preceding parent in registers improved the tree system to 202.64 tokens/s on all 29 prompts. The stock-chain path with tuned kernels remained faster in this workload.

## Limitations

The tuned linear kernels matched their isolated reference cases, but the full runtime showed numerical variation even across repeated greedy inference. We replayed each of 29 Chinese validation requests twice on the same ordinary eight-row verifier. Every four tokens we forced the recorded prefix and zero-filled unused lookahead rows. Ordinary recordings differed from the replay at 452/6,618 target decisions (6.83%). The selected optimized recordings differed at 445/6,568 (6.78%). Comparing the two forced passes directly gave 214/3,309 (6.47%) and 217/3,284 (6.61%), respectively. The comparison changes verification boundaries and cannot establish bitwise equality. The optimized preset is limited to single-request greedy inference.

The constructed long documents measure specific retrieval and transformation workloads. A public benchmark prompt used for timing says little about the correctness of the answer. Script detection can miss mixed-language artifacts even when it identifies the dominant language correctly. Finally, the server and Apple Silicon deployments use different target quantization and runtime implementations. Every comparison is local to its deployment.

## Conclusion

On the independent Chinese workload, adapting a public draft saves 764 verification calls across 300 requests. A 6.04% improvement in tokens per call yields a 4.55% improvement in end-to-end throughput. The largest unresolved gap appears when a confident target token is absent from the draft shortlist at the first proposal. The experiments suggest measuring whether a correction transfers to new prefixes before investing in wider selection or longer optimization.

The [project repository](https://github.com/Anionex/qwen4-dflash2-cjk) provides the training inventory, code, per-request measurements and figure sources. The [model release](https://huggingface.co/Anionex/Qwen4-35B-A3B-DFlash2-CJK) contains the BF16 weights and configuration.

## References

<a id="paper-bib-leviathan"></a>

**[1]** Y. Leviathan, M. Kalman, and Y. Matias. *Fast Inference from Transformers via Speculative Decoding*. 2023. <https://arxiv.org/abs/2211.17192>

<a id="paper-bib-chen"></a>

**[2]** C. Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. <https://arxiv.org/abs/2302.01318>

<a id="paper-bib-dflash"></a>

**[3]** J. Chen, Y. Liang, and Z. Liu. *DFlash: Block Diffusion for Flash Speculative Decoding*. 2026. <https://arxiv.org/abs/2602.06036>

<a id="paper-bib-dflash2"></a>

**[4]** Inco AI. *DFlash 2: Keep Drafting Parallel*. August 2026. <https://inco.ai/blog/dflash2/>

<a id="paper-bib-radix"></a>

**[5]** RadixArk. *Qwen4-35B-A3B-Dflash2*. Revision 162f0a55. <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>

<a id="paper-bib-inco"></a>

**[6]** Inco AI. *Qwen4-35B-A3B-DFlash2*. Revision c5a91526. <https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2>

<a id="paper-bib-specforge"></a>

**[7]** S. Li et al. *SpecForge: A Flexible and Efficient Open-Source Training Framework for Speculative Decoding*. 2026. <https://arxiv.org/abs/2603.18567>

<a id="paper-bib-mgsm"></a>

**[8]** F. Shi et al. *Language Models are Multilingual Chain-of-Thought Reasoners*. 2022. <https://arxiv.org/abs/2210.03057>

<a id="paper-bib-mtbench"></a>

**[9]** L. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. 2023. <https://arxiv.org/abs/2306.05685>

<a id="paper-bib-dpace"></a>

**[10]** T. Wu et al. *D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting*. 2026. <https://arxiv.org/abs/2605.18810>

<a id="paper-bib-sglang"></a>

**[11]** L. Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs*. 2023. <https://arxiv.org/abs/2312.07104>

<a id="paper-bib-block"></a>

**[12]** Z. Sun et al. *Block Verification Accelerates Speculative Decoding*. 2024. <https://arxiv.org/abs/2403.10444>

<a id="paper-bib-vat"></a>

**[13]** G. Gu et al. *Verification-Aware Training for Speculative Decoding*. 2026. <https://arxiv.org/abs/2608.30135>

<a id="paper-bib-dreal"></a>

**[14]** M. Wei et al. *D-REAL: Acceptance-Length Optimization with Unbiased Gradients for Speculative Decoding*. 2026. <https://arxiv.org/abs/2611.10432>

<a id="paper-bib-dspark"></a>

**[15]** X. Cheng et al. *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*. 2026. <https://arxiv.org/abs/2607.05147>

<a id="paper-bib-ddtree"></a>

**[16]** L. Ringel and Y. Romano. *Accelerating Speculative Decoding with Block Diffusion Draft Trees*. 2026. <https://arxiv.org/abs/2604.12989>

<a id="paper-bib-dfork"></a>

**[17]** Z. Zheng, C. Cheng, C. Tang, and T. Zhao. *DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees*. 2026. <https://arxiv.org/abs/2611.12356>

<a id="paper-bib-flores"></a>

**[18]** NLLB Team. *No Language Left Behind: Scaling Human-Centered Machine Translation*. 2022. <https://arxiv.org/abs/2207.04672>

<a id="paper-bib-parallel"></a>

**[19]** ahlag. *CJK speculative decoding continuation test*. Commit ad9859b5. <https://github.com/ahlag/spec-decode-cjk/blob/ad9859b5cf7e2f5a96664ad1714443c7933c4639/accept.py>
