# DFlash2-CJK 发布版本的复现

正式权重为 **Tiled9600**，从 IncoAI 的 `c5a91526` 开始训练。冻结时的项目提交是 [0e4975f](https://github.com/Anionex/qwen4-dflash2-cjk/tree/0e4975fa082763a67af5d94dfed3ffdfb8ae5fc6)，发布快照另含收尾评测、索引和复算入口。早期 MixEarly 实验有独立的[候选收据](../evidence/initial-release/)，其引擎优化和测试题都未计入本次验收。

## 1. 先在 CPU 上复算

Python 3.12 标准库即可重建 9,600 步的每次选题、次序和起点，验证检查点与导出文件的来源。第二条命令重放所有压缩日志的校验。完整的逐题计算另需 NumPy，建议在已有隔离环境中运行。命令均从仓库根目录执行。

```bash
set -euo pipefail
python3 -B -S research/capacity_design/tiled_recipe.py --write-schedule work/recheck/tiled.json
python3 -B research/capacity_design/replay_archive.py check
python3 -B scripts/check_selection.py
python3 -B research/capacity_design/expanded_validation.py --release
python3 -B scripts/export_engine_study.py --verify evidence/server
python3 -B scripts/export_engine_study.py --verify evidence/late-control
python3 -B scripts/export_engine_study.py --verify evidence/reverse-order
python3 -B scripts/export_engine_study.py --verify evidence/sampling-followup
python3 -B research/conditional_sampling.py --out work/recheck/conditional.json
cmp work/recheck/conditional.json evidence/summary/conditional_sampling.json
python3 -B research/analyze_sampling_scores.py --out work/recheck/scores.json
cmp work/recheck/scores.json evidence/summary/sampling_scores.json
python3 -B scripts/mac_release.py verify --root evidence/mac
python3 -B scripts/chinese_speed.py --out work/recheck/zh.json
cmp work/recheck/zh.json evidence/summary/chinese_speed.json
python3 -B scripts/acceptance_positions.py --server evidence/server --out work/recheck/positions.json
cmp work/recheck/positions.json evidence/summary/positions.json
for p in greedy sample; do
  python3 -B scripts/acceptance_outputs.py --server evidence/server --out evidence/summary --phase "$p" --verify
done
python3 -B research/flores200/followup_report.py
python3 -B research/flores200/first_verify_audit.py
python3 -B research/flores200/opening.py
```

第一轮选型、第二轮选型及最终测试分别对应 [28 个候选](../evidence/online/selection.json)、[扩展验证集](../evidence/capacity/expanded-validation/decision.json)和[封存清单](../evidence/release/freeze.json)。复算在线选型时保留原始决定。允许的末位浮点舍入见[项目约定](../AGENTS.md)。

[公开训练索引](../evidence/capacity/tiled-sources.jsonl)只有来源行号、长度、语言和摘要。提交的日程摘要为 `d8972f304137d3856835f7ef36f85ba43b808a39dd94df9b00c9b2d44f21584c`。它由排序后的紧凑 JSON 计算，和带换行的文件摘要可能不同。[原始训练日志](../evidence/capacity/records/transfer.zip)包含逐步损失、梯度、GPU 耗时和检查点哈希。涉及第三方内容的教师回答、输入文本、完整词元序列和大体积激活保留在私有副本中。[本地回载](../evidence/capacity/exports/Tiled9600/local-replay.json)由原训练检查点重新导出，逐位核对 81 个张量和文件哈希。

## 2. 重建输入和隔离分区

在 Linux x86-64、Python 3.12、CUDA 13 上按[环境准备](reproduce.md#2-准备训练环境和权重)安装。以下步骤使用已固定的 SpecForge、SGLang、主模型及两种草稿。先跑两个格式往返、16 条冒烟样本和 10 步训练回载，同时生成冻结的嵌入表与词表投影。初次重建需要网络和[上游数据](../data/README.md)的合法访问权限。

```bash
set -euo pipefail
bash scripts/setup.sh
uv pip install --python env/train/bin/python opencc-python-reimplemented==0.1.7
uv pip check --python env/train/bin/python
source scripts/env.sh
bash scripts/smoke.sh
bash scripts/prepare_eval.sh
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
python scripts/data_reproduce.py --teacher models/teacher --out work/input --workers 4
python scripts/continuation_pools.py --data work/input --out work/continuation/prompts
cmp work/continuation/prompts/inventory.json evidence/continuation/inventory.json
python scripts/reserve_acceptance.py --pools work/continuation/prompts --teacher models/teacher \
  --out work/independent --expected data/independent-acceptance.json
d=work/capacity-v1
python research/capacity_design/tiled_inputs.py --fresh work/continuation/prompts/fresh.jsonl \
  --additional work/independent/training.jsonl --out "$d"
```

`work/independent/sealed` 包含新划分的 100 道短题、20 道长题和 80 道公开题。采集与训练只读上面的两份训练输入及七份非测试输入。复现实验若要求物理隔离，可把 `work/input` 中的 `train`、`train_medium`、`train_long`、`validation`、`validation_long`、`validation_public`、`smoke` 七份 JSONL 单独复制到采集机作 `--data`，封存目录留在评测机。

## 3. 采集验证时的状态并退出教师进程

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
d=work/capacity-v1
r=research/capacity_design
collect_bank() {
  python -u "$r/live_soft.py" capture --server "$d/servers/incoai.json" \
    --data work/input --prompts "$d/inputs/$1.jsonl" --split train --out "$d/$2" \
    --max-tokens "$3" --limit "$4" --timeout 240
  python -u "$r/live_soft.py" verify --out "$d/$2"
}
collect_bank fresh_ordered fresh01 192 2640
collect_bank more1200 more01 512 1200
```

每条轨迹按 19、23、27、31、35 层输入、原始前缀、绝对位置、词元和冻结输出头核对。每次采集只固定一套教师与草稿。完整前缀预填充，关闭分块和前缀缓存。把 32K 的最后一段切下当作 4K 样本会改变教师可见信息。每条输出以实际验证路径写入，保留原始回答及质量审计。采集进程结束后训练只加载草稿、固定投影和离线特征。

## 4. 重训及导出

```bash
python -B research/capacity_design/retrain_tiled.py --bank work/capacity-v1 --recaptured
python -Bu research/capacity_design/retrain_tiled.py --bank work/capacity-v1 --recaptured \
  --train --out work/retrained
```

第一条只检查元数据与日程。第二条逐文件核对特征和读出向量，调用原训练循环，检查点写在 `work/retrained/B/`，服务权重在 `work/retrained/step-009600/serving/`。去掉 `--recaptured` 会要求两批训练记录和原始日程逐项相同。普通贪心生成仍有数值波动。新回答改变时，脚本只使用符合原语言、长度桶和质量筛选的训练记录，重新生成起点与监督掩码，记录替换数量及新日程摘要。重采集的结果可能与发布文件不同。此入口已按原始索引、日程及 CPU 权重回载核验，完整 GPU 训练使用的是同一更新循环的[原实验入口](../research/capacity_design/full_trial.py)。

| 训练量 | 实际值 |
| --- | ---: |
| 去重后可用回答 | 3,545 |
| 总更新次数 × 每步回答 × 每个回答的连续起点 | 9,600 × 4 × 24 |
| 起点访问次数 / 不同起点 | 921,600 / 847,916 |
| 有效后续预测位置，含重复访问 | 6,372,734 |
| 中文、日语、韩语、英文、代码的起点比例 | 60% / 10% / 10% / 10% / 10% |
| 同一日程按整段回答词元访问量计 | 65.19% / 5.53% / 10.68% / 9.50% / 9.10% |
| ≤4K、4K–16K、16K–32K 起点访问 | 881,088 / 23,232 / 17,280 |

种子 719，峰值学习率 3e−5，预热 5%，梯度范数上限 1，BF16。损失结合全词表 KL、选择器监督、D-PACE 和相邻起点的预计验证次数，后者的校准系数为 21.09017。[训练循环](../research/capacity_design/windows.py) · [覆盖策略](../research/capacity_design/anchor_coverage.py) · [辅助损失](../scripts/verify_cost.py) · [起点配平的初始化对照](../evidence/capacity/matched-radix.json)。早期 C 组的长上下文实验单列在[研究笔记](research-notes.md)，与此表的实际分布不同。

## 5. 重跑冻结版本的验收

以下命令使用[快速开始](../README.md#快速开始)下载的原始发布权重和第 2 节重建的输入，复用同一张空闲 GPU。新训练的候选应有自己的验证记录、冻结收据和未用过的测试集。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
key=7c4e13eccd67658ca8d11841eed2214761e479278891a0ee48e57ba6ad8259d3
python scripts/freeze.py assemble --candidate models/cjk --lock-sha256 "$key" \
  --sealed-dir work/independent/sealed --out work/assembled
cmp work/assembled/freeze.json evidence/release/freeze.json
python scripts/fetch.py tc onpolicy be dmtp heretic dmtpft --workers 6
export FREEZE=work/assembled/freeze.json SAMPLE_IDS=work/assembled/ids/sample.txt
export PHASE=all CAP=128 REPEATS=3 SAMPLE_REPEATS=2 DRAWS=128
export WIDTH=8 PREFILL=-1 MOE=auto DRAFT_BACKEND=flashinfer
bash scripts/compare.sh test work/independent-run work/assembled/test.jsonl models/cjk \
  ar mtp original incoai candidate tc onpolicy be dmtp heretic dmtpft
python scripts/export_engine_study.py --layout bench --encode-long --phase all \
  --root work/independent-run --out work/public-run --iterations 2000
python scripts/chinese_speed.py --server work/public-run --out work/independent-zh.json
```

原始记录包含输入，发布时只使用最后两步产生的公开版本。逐条计时、输出长度、终止原因、接受直方图及顺序可复算。对第三方基准与长文，输出词元改为每题局部的等价类编号，不能直接送入分词器。实际输出语言和汉字数在编码前从原序列提取，随后按逐题摘要绑定。外部读者可以复算聚合值，不能从等价类恢复原文或独立重做语言识别。

额外对照来自[独立模型锁](../configs/tokspur.lock.json)。该对照、逆序复测和随机采样复查分别使用独立目录，原始的十项同时区间保持不变。

```bash
HF_HUB_OFFLINE=0 env/train/bin/hf download san-digital/Qwen4-35B-A3B-tokspur-DFlash2 \
  model.safetensors config.json --revision 84fb99ec6b85c4a41d8007d53a6d41d835ae1d00 --local-dir models/tokspur
python scripts/tokspur_control.py --candidate models/cjk --test-dir work/assembled \
  --draft models/tokspur --out work/late-control
bash scripts/reverse_acceptance.sh models/cjk work/assembled work/reverse-order
bash scripts/sampling_followup.sh models/cjk work/assembled work/sampling-followup
for mode in ar candidate original; do
  python -B research/sampling_scores.py --mode "$mode" --root work/sampling-followup \
    --freeze work/assembled/freeze.json --out work/sampling-scores
done
```

[Mac 复测协议](../scripts/mac_protocol.md)单列另一套量化与运行时。更多配置、锁定提交和按题置信区间见[完整复现说明](reproduce.md)及[技术报告](../report/REPORT.md)。
