# 只训练 DFlash2 选择器的可达前缀消融

假设是，贪心验证遇到首个错误后会重新起草，继续用真实前词监督同一块中更晚的排序，可能分散对实际可达位置的学习。实验比较两种遮罩对中文和整体连续接受长度的影响。验证续写固定，在线收益仍需用同一引擎实测。

## 两组共用的计算

[reachable.py](../scripts/reachable.py) 复用 [训练排程](../scripts/train_schedule.py)、SpecForge 的 `prepare_blocks`、`CandidateSelector.score_candidates`、D-PACE 和 BF16 优化器。每个八词块的第零位是已知锚点，后七位是预测。只更新 `candidate_selector` 的前驱码表、后继码表和隐藏态投影，共 127,664,128 个参数。冻结其余草稿权重及教师嵌入、输出头。每个样本保留完整上下文和后继标签。

一次生成两组共用的内存缓存。按样本 ID 和锚点位置去重，保存 BF16 隐藏态、候选 ID、FP32 单词得分、真实前词、标签在候选中的索引、有效位置和 D-PACE 权重。同一锚点再次抽中时仍按排程计入训练。候选来自冻结草稿的全词表 `topk(16)`，与 [validation.py](../scripts/validation.py) 使用相同的计算路径。

- **covered** 沿用原始选择器 CE 遮罩。所有有效且标签在候选中的位置参与排序损失。
- **reachable** 还要求本块此前所有预测都正确。首个排序错误仍受监督。若首错是缺少正确候选，该槽无可用排序标签，之后的槽也不参与。每步用当前选择器重新计算到达条件，遮罩不反传梯度。首错之前真实前词与贪心前词一致。

两组的 D-PACE 均以冻结草稿全词表中真实词的概率计算，`alpha=0.5`。每次取样先按该次有效锚点数取平均，每次更新再按取样次数取平均。两组分母相同，屏蔽后保留的损失权重总量记入 `active_weight`。这里的对照只复现选择器监督，骨干在两组中都冻结。

## 成对训练

在已准备好训练环境和离线特征的机器，从仓库根目录执行。示例从 C 组第 200 步出发，重新初始化两份相同的优化器。也可以指定 `--init models/incoai` 从锁定的公开权重直接训练。使用 C 权重时保留同一步的 `roundtrip.json` 和上一级 `run.json`，脚本校验起点哈希、配置、教师绑定及上游版本。

```bash
source scripts/env.sh
src=work/pilot/longer-1e-5/C/step-000200/serving
out=work/reach-C200
data=work/pilot/indices
python scripts/measure.py work/measure/reach-C200.json \
  python scripts/reachable.py --base models/original --init "$src" \
  --bindings work/bindings.safetensors --train "$data/C.jsonl" --val "$data/val.jsonl" \
  --out "$out" --arm C --anchor-budget 38400 --anchor-prefix 128 \
  --anchors 48 --batch 4 --seed 42 --lr 1e-4 --chunk 32 --save-every 50
```

`--arm C` 复用三档上下文和五种语言的排程。仅短上下文时用 `--arm B --train "$data/AB.jsonl"`。`--anchor-prefix 128` 限制锚点来自回答的前 128 个可用位置，保留跨越边界的后继标签。省略它即可在全回答上抽样。`--masks covered` 或 `--masks reachable` 可单跑一组。

每组默认每 50 步原子保存一次 `last.pt`，含选择器、FP32 主权重、优化器、调度器、随机数状态和累计量。`--stop-after N` 让两组都在第 N 步保存后暂停。恢复时沿用原训练选项，去掉 `--stop-after` 并加入 `--resume`。新进程重建缓存，要求运行参数、排程和缓存字节哈希匹配。外层 `measure.py` 每次使用不同的测量文件名可保留各次耗时。只有走完排程才导出候选并完成整套验证。

## 核对和选择

根目录 `schedule.json` 给出每次取样和锚点，`cache.json` 记录去重数量、骨干实际处理的输入量、缓存字节数与 SHA-256。两组各自的 `run.json` 绑定同一排程和缓存。`sha256.init` 是锁定的 IncoAI 根权重，`sha256.source` 是直接起点，`source.step` 是前一轮步数。`progress.jsonl` 按步记录七个位置的监督和首错数。`audit.json` 按语言、总长度和交叉分组汇总输入、回答、锚点、有效预测、覆盖、可达、实际监督、接受和两类首错数。可核对 `reached = accepted + ranking_misses + coverage_misses`，以及实验组 `active = accepted + ranking_misses`。训练、缓存和验证导出分别记录耗时、CUDA 事件间隔和内存峰值，整项开销参见外层测量。

下列示例在相同的 98 条验证续写上比较源模型和两组终点。先读完整续写排序，再复算 128 和 192 词上限下的首错位置、中文和加权结果。用同一验证集筛选多个候选时，配对区间没有校正多次选择。

```bash
python scripts/rank_validation.py --runs work/pilot/runs \
  --extra sourceC=work/pilot/longer-1e-5/C \
  --extra covered="$out/covered" --extra reachable="$out/reachable" \
  --out "$out/rank.json"

python scripts/validation_prefix.py --val "$data/val.jsonl" \
  --bindings work/bindings.safetensors --draft sourceC="$src" \
  --draft covered="$out/covered/step-000200/serving" \
  --draft reachable="$out/reachable/step-000200/serving" \
  --reference sourceC --caps 128 192 --chunk 32 --out "$out/prefix"
```

每组 `step-000200/` 下的 `serving/`、`roundtrip.json` 和 `validation.json` 沿用现有格式。脚本逐张量比较起点与导出，任何选择器之外的变更都会报错。两组在同一验证续写上的单词预测和候选覆盖应保持一致。比较中文与整体的贪心路径长度，并同时核查英文和代码回退。选择候选后按[冻结流程](freeze.md)操作，示例中 `--init incoai --step 200` 指根权重和本轮步数。选择证据绑定本轮 `run.json`，可沿源权重与上游审计文件哈希追溯 C 起点。

## CPU 自测

```bash
PYTHONPATH="$PWD/scripts:$PWD/.run/SpecForge" .venv/bin/python -B \
  -m unittest discover -s tests -p test_reachable.py -v
```

测试使用合成特征与小型 SpecForge DFlash2，检查首错梯度、动态遮罩、贪心路径、原始 D-PACE 选择器梯度、缓存去重与防篡改、断点恢复、冻结层逐位一致性、导出回载、验证排序及选择证据。
