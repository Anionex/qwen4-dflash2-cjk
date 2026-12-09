# 连续接受损失

本实验检验一个假设。把梯度集中到选择器连续命中的概率，尤其是最先预测的两个位置，可能增加中文贪心解码的接受长度。英文、代码、日文、韩文和长文仍按原验证协议检查。训练损失或固定续写上的命中率不能代替实际解码结果。

## 目标与边界

`--prefix-objective 1.0` 在原词表损失和选择器损失上增加一项。省略参数或显式传 `0` 沿用原训练流程和恢复身份。该选项与 `--anchor-prefix` 独立，后者改变锚点抽样范围。本实验沿用完整回答的锚点分布。

每块含一个已知锚点和七个预测位。位置从第一个待预测的 token 开始编号。沿原记录的正确前驱，用同一次前向中选择器对 16 个候选的分数算出目标概率。温度固定为 0.5，计算采用 FP32。设第 $i$ 位的概率为 $p_i$，第 $j$ 位的累计概率为 $P_j$。

$$
P_j = \prod_{i=1}^j p_i, \qquad
L = L_{\mathrm{base}} + \lambda\,\frac{\sum_{b,j} w_{b,j} c_j (1-P_{b,j})}{D}.
$$

其中 $c_1=c_2=2$，其余位置取 1。$w$ 和 $D$ 沿用 SpecForge 对原训练项的权重与分母。默认 D-PACE 用词表头对硬标签的概率计算权重，平滑系数为 0.5，权重本身不传梯度。新项对选择器的累计概率求梯度，因此后续连续命中的收益也作用于前面的分数。实现只对每块的候选分数做额外运算，复用原词表投影、特征、分块和重算。

锚点、填充和无监督位置不直接计损失。任一预测位缺少监督，或正确 token 未进入候选集，其后的累计概率归零，后续位置不再向该项传递梯度。词表损失仍在全部有效位置训练，原选择器损失仍作用于所有覆盖位置。此处的软概率是代理量。只要此前的选择全部正确，记录中的前驱就和自回归解码一致。

默认使用硬标签 CE，离线只需原有五路特征和冻结绑定表。可与词表 KL 或选择器 KL 同用，此时原流程还要求校验通过的教师输出头特征。新项仍沿记录中的硬标签计算，选择器温度与教师温度互相独立。推理、验证和导出格式均不变。

## 复现 C200 配对实验

先按[复现说明](reproduce.md)准备环境、权重、绑定表和 pilot 特征。以下命令沿用 [C200 对照的实际参数](../evidence/pilot/longer-1e-5/measure/C.json)，从锁定的 IncoAI 草稿开始。两组使用同一批 292 条训练记录和 98 条验证记录。

```bash
set -euo pipefail
source scripts/env.sh
R=work/pilot/prefix-1
python scripts/measure.py "$R/measure/C.json" python scripts/train.py \
  --base models/original --init models/incoai --bindings work/bindings.safetensors \
  --train work/pilot/indices/C.jsonl --val work/pilot/indices/val.jsonl \
  --arm C --anchor-budget 38400 --anchors 48 --batch 4 --seed 42 \
  --chunk 32 --checkpoint-loss --lr 1e-5 --save-every 100 \
  --out "$R/C" --prefix-objective 1.0
cmp "$R/C/schedule.json" evidence/pilot/longer-1e-5/C/schedule.json
python scripts/rank_validation.py --runs evidence/pilot/runs \
  --extra C200=evidence/pilot/longer-1e-5/C --extra Prefix="$R/C" \
  --out "$R/rank.json"
```

按原索引和种子重放时，两组的 `schedule_sha256` 都应为 `8bf5994a598a0606327b79e96482f32b2dcbc641e9347ccf9b1e09560cd938f4`。核查 `run.json` 中的训练、验证、初始化和绑定表摘要。若重新采集改变了续写或调度，应在同一套新数据上去掉新选项、换独立输出目录重训对照，排序时也换到同一套基线。恢复时在原训练命令末尾加 `--resume`。新项启用时 `run.json` 同时绑定系数和实现文件摘要。

每 100 步保存一次，200 步共计 38,400 个有效锚点。`progress.jsonl` 的 `prefix_loss` 是乘系数前的新项。`prefix_hit_1` 与 `prefix_hit_2` 分别是首位命中率、前两位连续命中率。相应 `_counts` 字段依次存命中数和具备足够监督的锚点数。跨步汇总时分别累加分子、分母再求比值。训练记录来自不断变化的参数，模型选择使用独立验证记录。若追加 `--defer-validation`，需单独回放导出权重后再评估。

## CPU 回归

使用已安装依赖和锁定的 SpecForge 源码，测试合成数据上的解析梯度、截断、覆盖、CE 与双 KL、投影次数、断点恢复、导出和回载。

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/tests:$PYTHONPATH" \
  python -m unittest -v test_prefix_objective test_train test_train_prefix
```
