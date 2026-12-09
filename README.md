# Qwen4 DFlash2 CJK

[![Technical report](https://img.shields.io/badge/Technical%20Report-PDF-8B283C?style=flat-square)](report/REPORT.pdf)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-F4C95D?style=flat-square)](https://huggingface.co/Anionex/Qwen4-35B-A3B-DFlash2-CJK)
[![ModelScope](https://img.shields.io/badge/ModelScope-Weights-4B55CD?style=flat-square)](https://modelscope.cn/models/Anionex/Qwen4-35B-A3B-DFlash2-CJK)
[![Measurements](https://img.shields.io/badge/Evaluation-Raw%20Results-00796E?style=flat-square)](evidence/summary/paired_results.md)
[![GitHub](https://img.shields.io/badge/GitHub-Code-142F43?style=flat-square)](https://github.com/Anionex/qwen4-dflash2-cjk)
[![License](https://img.shields.io/badge/License-Apache%202.0-425E73?style=flat-square)](LICENSE)

**只换 DFlash2 草稿权重，中文端到端吞吐从 179.57 提升到 187.74 token/s，较 RadixArk 原版提高 4.55%。** 在同一张 RTX PRO 6000 Blackwell 上，固定 Qwen4-35B-A3B NVFP4 主模型和 SGLang 配置，100 道中文题各跑三次。DFlash2-CJK 在下表四款草稿中最快，较 TC-v1 提高 **4.23%**。

DFlash2-CJK 是一个 395M 参数的 BF16 草稿模型。它一次提出七个后续词元，由冻结的主模型并行验证。我们在真实验证路径上采集教师状态，把相邻的预测起点放在同一训练窗口里，直接估计走完这段回答需要几次验证。

![DFlash2-CJK 与 RadixArk DFlash2 的分语言吞吐变化和中文连续命中率](report/figures/heldout.png)

[英文技术报告与中文摘要](report/REPORT.md) · [训练与复现](docs/tiled-reproduction.md) · [FLORES-200 多语续写](evidence/flores200/followup/README.md) · [逐轮研究笔记](docs/research-notes.md)

## 四款 DFlash2 草稿的中文实测

同一组 300 次中文请求中，原版需要 13,712 次验证，新草稿需要 12,948 次，**减少 764 次**。首位命中率从 59.04% 升至 61.00%。在所有模式、所有轮次均判定为中文的 91 道题上，按完整请求耗时折算，汉字吞吐从 **145.16 升至 151.68 字/秒**。

| DFlash2 草稿权重 | 端到端 token/s ↑ | 每轮输出 AL ↑ | 草稿接受率 ↑ |
| --- | ---: | ---: | ---: |
| RadixArk DFlash2 | 179.57 | 2.736 | 25.00% |
| IncoAI DFlash2 | 179.46 | 2.737 | 25.00% |
| DFlash2 TC-v1 | 180.11 | 2.762 | 25.40% |
| **DFlash2-CJK** | **187.74** | **2.901** | **27.40%** |

单请求、关闭思考、贪心、自然结束、最多 128 个输出词元，32K 上下文，禁用前缀复用。计时覆盖预填充、生成、验证和调用开销，排除装载、显式预热、分词和网络。AL 为经过验证的请求总输出除以总验证次数，接受率为正确提议占全部提议的比例。

相对 RadixArk 的提速为 **+4.55%**，逐题配对 95% 区间为 **+3.31% 至 +5.77%**。完整验收包括预先指定的 11 种模式。[联合 95% 区间](evidence/summary/chinese_speed.json)仍按 CJK 与全部 10 个对照的比较计算，其中相对 TC-v1 为 **+0.31% 至 +8.31%**。

<details>
<summary><strong>实际部署对照</strong> · 展开查看 NVIDIA 服务器与 Mac 上的无草稿、原生 MTP 和 DFlash2</summary>

下表比较不同解码方案。各行均为中文端到端吞吐（token/s），包含预填充，每题三轮。请在同一行内比较。两台设备使用不同的主模型量化、引擎和上下文长度。

| 设备与题集 | 无草稿 AR | 原生 MTP | RadixArk | IncoAI | TC-v1 | DFlash2-CJK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA 服务器 · 100 题 | 129.33 | 179.73 | 179.57 | 179.46 | 180.11 | **187.74** |
| Mac · 中文短题 10 题 | 29.45 | **33.84** | 28.59 | 28.22 | — | 28.70 |
| Mac · 中文公开题 4 题 | 25.54 | 36.39 | **40.53** | 38.73 | 34.85 | 40.51 |

- **NVIDIA**　RTX PRO 6000 Blackwell，NVFP4，SGLang，32K 上下文。原生 MTP 与 DFlash2 的块宽不同，因此这里按端到端速度比较。
- **Mac**　M5 Pro，Hybrid Q4，Splash，4K 上下文。短题上原生 MTP 最快，TC-v1 未测。公开题上 RadixArk 和 CJK 仅差 0.02 token/s，四题不足以判断谁稳定领先。

![部署方案对照。左图为 NVIDIA 中文验收题，右图为 Mac 中文短题，两侧使用独立坐标轴](report/figures/overview.png)

图中比较了两台设备各自测过的解码方案。右图仅含 Mac 短题，公开题单列在上表。两侧下方的分语言百分比均以 IncoAI 为基线。

[服务器完整结果](evidence/summary/paired_results.md) · [Mac 分组、波动与配对区间](evidence/mac/results.md)

</details>

- **跨语言**　相对原版，日语 +4.76%，韩语 +3.52%，英文 +0.68%，代码 +1.31%。后两项区间跨零。相对 IncoAI，中文 +4.61%，英文 −0.52%。现有样本不足以排除小幅回退。
- **额外对照**　冻结后单列的 [Tokspur](evidence/late-control/report-greedy.json) 为 178.11 token/s。它未纳入上述十项联合区间。公开题只用于测量解码速度。
- **适用范围**　距原版的 1.20 倍仍需在当前速度上再提高 14.78%。FLORES-200 简中续写较 RadixArk 提高 1.46%，仍慢于无草稿解码。Mac 短题和公开题的结果见上方部署对照。
- **一致性**　同一引擎贪心复跑也可能改变输出。中文随机采样探针每种模式复测 512 次，新草稿和原版的第二词分布都与无草稿有显著差异。下方配置和速度结论限于贪心生成。[同前缀分数复核](docs/sampling-audit.md) · [验证与采样分析](report/REPORT.md#output-consistency-and-sampling)

[逐语言和场景](evidence/summary/results.md) · [配对置信区间](evidence/summary/paired_results.md) · [联合区间](evidence/summary/chinese_speed.json) · [汉字计数](evidence/summary/greedy/actual-outputs.json) · [接受位置分解](evidence/summary/positions.json)

## 快速开始

使用 Linux x86-64、CUDA 13、Python 3.12 和 uv，从项目根目录运行。安装脚本下载固定版本主模型并准备与对照相同的 SGLang 兼容补丁。主模型需单独下载，草稿本身约 790 MB。

```bash
env -u SGLANG_SRC bash scripts/setup.sh --inference
HF_HUB_OFFLINE=0 env/train/bin/hf download Anionex/Qwen4-35B-A3B-DFlash2-CJK \
  model.safetensors config.json candidate.lock.json \
  --revision 227507484d1781b39a6488a7ba32d9c4279d5390 --local-dir models/cjk
cmp evidence/release/candidate.lock.json models/cjk/candidate.lock.json
bash scripts/infer.sh '请用两句话解释海边为什么会涨潮和退潮。'
```

<details>
<summary>模型版本、文件摘要和实验环境</summary>

- [冻结主模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)提供嵌入表、输出投影及五路特征。草稿从 [IncoAI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) 初始化，沿用原架构。
- `model.safetensors` 的 SHA-256 为 `0cce53cb7f633002eee65e2b2c382606040ce8eb29442c84b335adb34281bf9f`。81 个张量从训练检查点重新导出后逐位一致。
- [完整模型锁](configs/models.lock.json) · [依赖版本](configs/requirements-linux.txt) · [训练检查点来源](evidence/capacity/exports/Tiled9600/origin.json) · [最终冻结收据](evidence/release/candidate.lock.json)

</details>

## 复现和研究材料

| 需要做什么 | 从这里开始 |
| --- | --- |
| 下载模型和完整复现包 | [魔搭 ModelScope](https://modelscope.cn/models/Anionex/Qwen4-35B-A3B-DFlash2-CJK) · [Hugging Face](https://huggingface.co/Anionex/Qwen4-35B-A3B-DFlash2-CJK) · [GitHub Release](https://github.com/Anionex/qwen4-dflash2-cjk/releases/tag/v1.0.0) |
| 重建训练和评测 | [发布权重配方](docs/tiled-reproduction.md) · [早期消融](docs/reproduction.md) · [数据来源和许可](data/README.md) |
| 核对原始实测 | [服务端逐请求记录](evidence/server/) · [Mac 复测](evidence/mac/results.md) · [公开对照](docs/comparison.md) |
| 研究中文草稿为什么容易首错 | [固定前缀对照](evidence/capacity/cross-followup.json) · [置信度分层](evidence/capacity/cross-confidence.json) · [回答开头与后续验证](evidence/flores200/first-verify/opening.json) |
| 复算与制图 | [LaTeX](report/REPORT.tex) · [图表源码和构建](report/README.md) · [研究笔记](docs/research-notes.md) |
| 查看授权和归属 | [NOTICE](NOTICE) · [Apache 2.0](LICENSE) |

首轮的[引擎实验](docs/engine-study.md)使用另一份草稿与验证题，单独保留供研究。主表的四款草稿共用相同的 SGLang 配置。
