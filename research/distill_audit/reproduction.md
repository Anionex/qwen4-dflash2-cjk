# 如何复核这次蒸馏诊断

本文档对应 [诊断报告](README.md)。所有相对命令从项目根目录执行。[公开诊断目录](../../evidence/diagnostics/distill-audit/)提供汇总表、起点清单、文件摘要和当次校验输出。历史脚本还依赖本地 `.run` 内的原始特征与数组，公开包未收录这些缓存。独立验收的逐题复算不依赖这些缓存，见[发布版本的复现](../../docs/tiled-reproduction.md)。

## 已完成实验的本地复算

已有数据可以完全离线复核，不需要 CUDA、网络或教师推理。需要当前项目的 Python 环境、此前回传的历史运行账本、已锁定的分词表、交叉诊断原始数据和本次结果目录。下列命令只重算诊断摘要和在线选型的独立核对记录。

```bash
bash research/distill_audit/verify.sh
```

程序检查所有 42 份原始文件、7 个进程的退出状态、原始选择记录和全部配对指标。GPU 端与本地按文件名排序后逐项列出 SHA-256，清单本身的 SHA-256 是 `d8283e28b9ab873aaabf8593f4cd476bd08af1ecf9fa6bfa111cca25e945cff4`。该值绑定本次诊断，包含当次耗时。独立再跑一次并不会生成字节相同的时间记录。

| 材料 | 用途 |
|---|---|
| [计划](../../evidence/diagnostics/distill-audit/plan.json) 和 [生成程序](plan.py) | 在读取模型结果之前，以语言、来源和场景匹配 395 对中文与 73 对英文回答。C 与 AB 差集的完整提示 ID 序列无交集。|
| [历史对照](history.py) 和 [损失复算](loss_check.py) | 检查实际训练排程、混合来源、验证题顺序、日志与检查点。损失只计算前向值。 |
| [冻结回放](frozen.py) | 对照全词表投影、原始序列标签、重算教师首选、候选选择器、D-PACE。 |
| [交换概率和排序](order.py) | 比较单独交换概率、单独交换词序、两种替换顺序平均及并列敏感性。 |
| [完整路径](walk.py) 与 [历史检查点](controls.py) | 严格复用原七位置回放函数。逐锚点保存候选覆盖、选择器前后命中掩码。 |
| [位置统计](analyze.py)、[权重归因](credit.py)、[场景配对及 AL](summary.py) | 统计样本量、计数、配对变化、95% 区间和历史在线对照。 |

## 代码和权重锁定

- 项目历史代码为 `3426a60ae7b1ffd84acd68a6f670036b08283193`。[训练配置](../../scripts/train.py#L230) 与[分母归并](../../scripts/train.py#L323)以该提交为准。本地工作树另有尚未在这些历史组启用的参数。可用 `git show 3426a60:scripts/train.py | shasum -a 256` 核对 GPU 实际程序摘要 `e4b92d76a369539bf59e2ec48d26350752148f8ac1b61f5c7f1ef9364f98c0b5`。
- [教师读出检查](../../scripts/train_data.py#L34) 和 [H 的绝对位置](../../scripts/train_data.py#L154) 绑定完整 token 流、教师版本、层号、读出位置及冻结输出头。生成配置来自历史索引，不从命令默认值推断。原始 [抽起点程序](../../scripts/train_schedule.py#L53) 与实际排程逐项对照。
- 本地 SpecForge 为 `daeb05c5538010166febac668a4d0370effa4599`，已比对 GPU 侧相关文件摘要。见 [选择器门控](https://github.com/sgl-project/SpecForge/blob/daeb05c5538010166febac668a4d0370effa4599/specforge/algorithms/objectives/protocols/dflash2.py#L130)、[标签解析](https://github.com/sgl-project/SpecForge/blob/daeb05c5538010166febac668a4d0370effa4599/specforge/algorithms/objectives/execution.py#L86)、[D-PACE 概率和默认参数](https://github.com/sgl-project/SpecForge/blob/daeb05c5538010166febac668a4d0370effa4599/specforge/algorithms/objectives/losses.py#L610)、[位置权重](https://github.com/sgl-project/SpecForge/blob/daeb05c5538010166febac668a4d0370effa4599/specforge/losses/position_weights.py#L17)、[归一化](https://github.com/sgl-project/SpecForge/blob/daeb05c5538010166febac668a4d0370effa4599/specforge/algorithms/objectives/execution.py#L305) 和 [前向 KL](https://github.com/sgl-project/SpecForge/blob/daeb05c5538010166febac668a4d0370effa4599/specforge/losses/fused.py#L658)。
- 教师为 RadixArk/Qwen4-35B-A3B-NVFP4，版本 `b5e5f103d0413640b83981af5b9cb932fd0e6d53`。初始草稿为 incoai/Qwen4-35B-A3B-DFlash2，版本 `c5a9152602aa9af9165e518f1df3aa09688217fe`。绑定表摘要 `86105f5ae1d542232444f42e3f45e75a705643c535207522b62461dca759a2db`。

## 冻结前向的复现顺序

下列是本次实际使用的命令顺序，供在单独的诊断副本中复算。历史 GPU 目录需保留冻结权重、各步导出、训练及验证的完整特征和头部向量，以及 `work/cross-language-v1/main01`。在本地用 `plan.py` 从账本生成计划，放入副本的 `work/distill-audit-v1/results/plan.json`。把本目录中的 Python 程序放入该副本的 `work/distill-audit-v1/src`。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
d=work/distill-audit-v1/src
python -B "$d/frozen.py" cross init kl dual sharp ce mix
python -B "$d/frozen.py" soft init kl dual sharp ce
python -B "$d/frozen.py" credit init kl
python -B "$d/order.py"
python -B "$d/walk.py"
python -B "$d/controls.py"
python -B "$d/loss_check.py"
```

本次用同一张 RTX PRO 6000 Blackwell、BF16、SDPA、推理模式运行，使用已有的按量实例，未新租资源。各进程独立落日志，最长限制 1,800 秒。没有创建优化器或执行梯度更新。每次用固定权重重新加载整份草稿，未写入任何模型目录。只比较输出，未把进程运行时间用作吞吐依据。

## 统计约定

- `soft` 有 74,311 个中英首位，采用相同完整前缀重算的教师头。训练样本、同回答其他起点、新题和原验证题分开。与历史选型使用的老验证特征分别保存。
- `credit` 是相同排程下两个固定权重端点的全部 664,884 个有效槽。读取位置为起点加槽序号减一。每条访问权重除以有效起点数、该次更新的访问记录数。D-PACE 梯度量是输出分数层面的绝对值之和，无法推断参数更新的方向。
- `cross` 复用实际生成时的教师首选、置信度和特征。只保存过教师分布摘要的位置不重建教师全分布。单位置投影用于分数分析，七位置回放用于主命中与独立行走。按 token 是否含汉字或拉丁字母、是否已在提示或回答前文出现，沿用上轮定义。
- 置信区间使用配对非参数重采样，种子 20261209。新题按回答、交叉诊断按场景，共 5,000 次。区间反映题目变化，不含训练随机种子、候选搜索和推理数值误差。各种后验分组均作探索性解释。
