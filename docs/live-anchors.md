# 用真实验证块起点训练草稿

贪心验证一次可以提交多个 token。若第一个块接受了三个候选，下一块会从回答的第 4 号位置开始，按零起算。训练时均匀抽取回答位置，可能将较多预算花在一次推测已经跨过的位置。本实验检验把预算集中到原始 IncoAI 实际访问过的起点，能否改善中文与整体的在线接受长度。

## 受控比较

[live_anchors.py](../scripts/live_anchors.py) 使用 [live_select.py](live-select.md) 筛选的同一个 C 组索引、同一份教师特征和同一个 IncoAI 初始化。每次验证的 `offset` 是回答内部的锚点位置，训练绝对位置等于 `prompt_tokens + offset`。必须满足 `0 ≤ offset < kept - 1`。最后的奖励词如果未送回教师，会缺少对应特征。即使日志记载了最后一次验证，当锚点没有可用后继标签时也要排除。例如有效回答长 9、起点为 0 和 8 时，只能训练起点 0。

每次取样的锚点数取三者最小值，即每次上限 48、本步剩余预算、当前回答中可用的真实起点数。两组共用相同的样本顺序、每条取样次数和锚点数，使用 SpecForge 的 `sample_seed`、PCG64 和 `select_anchors`。对每个样本、访问轮次和绝对位置，两组使用相同的随机分数。

| 排程 | 可选位置 | 用途 |
| --- | --- | --- |
| `matched-uniform` | 有后继标签的所有回答位置 | 成对训练的对照 |
| `live` | 有后继标签、且冻结 IncoAI 实际验证过的起点 | 成对训练的实验组 |
| `original-C` | 原有全回答均匀采样，沿用原每次取样数 | 只复算开销与覆盖率，不额外训练 |

一次取样内无放回，返回排序后的不同位置。一个优化步内重复同一题的同一锚点会被拒绝。跨步再次访问允许复用位置，并按访问轮次重新抽签。若某题只有 31 个真实起点，两组这次最多都取 31 个，再按同一排程补充其他样本直至每步 192 个。这样可保持每条访问在 D-PACE 分母中的权重一致。相对原 C 可能增加样本访问和上下文计算量。两个配对组的有效后继槽位数、标签覆盖率和损失权重仍可能不同。

完整输入和因果特征保持不变，七个后继预测槽仍按原 CE、选择器 CE 和 D-PACE 训练，不会按该次真实接受数截断标签。上下文和语言混合沿用 C 的监督量调度，三档长度占 60%、25%、15%，每档中、日、韩、英、代码目标为 60%、10%、10%、10%、10%。

以合成测试为例，每条回答有 168 个词，每四词一个可用验证块起点。原 C 每步取四条，各 48 个锚点。配对两组每步取五条，分别取 42、42、42、42、24 个锚点。总访问量从 800 次增至每组 1,000 次，各组仍为 38,400 个锚点。

## 运行

从训练机项目根目录执行。应保留训练库的 `records/`、`taps/`、`qa.jsonl`、`recipe.json` 和 `summary.json`，以及同一次选样的 `indices/C.jsonl`、`indices/summary.json`。验证清单只读取元数据，两组都在训练时延后验证。示例对应全回答抽样、默认 38,400 个锚点的选样预演。预演的原 C 排程哈希必须匹配。

```bash
source scripts/env.sh
python scripts/measure.py work/measure/live-anchors.json \
  python scripts/live_anchors.py --bank work/live-train \
  --indices work/live-study/indices --val work/pilot/indices/val.jsonl \
  --out work/live-anchors --anchor-budget 38400 --anchors 48 --batch 4 \
  --seed 42 --lr 1e-5 --chunk 32 --save-every 100
```

单卡顺序训练两组，各 200 步，分别在 100、200 步导出标准 `serving/`。默认使用 `models/original`、`models/incoai` 和 `work/bindings.safetensors`。可通过 `--base`、`--init`、`--bindings` 指定已有目录或文件。脚本会复核每份入选特征的实际 SHA-256、提示和完整输入 ID、五层特征位置、监督遮罩、提交长度、奖励词、验证计数和偏移量。只接受训练库。

- `--plan-only` 在 CPU 复核数据并打印三种排程的预计暴露量，不创建输出目录。正式命令启动时也会做这一步。单独预演会额外读取一次入选特征。
- `--stop-after 100` 在原定学习率日程内将两组暂停于第 100 步。去掉它、加 `--resume` 即可按原目录恢复。外层测量文件应换新名字，以保留上次耗时。
- `--mode matched-uniform` 或 `--mode live` 可先训练一组。在相同目录追加另一组时指定对应的 `--mode` 并加 `--resume`。两组共享一份 `pair.json`。改变选择清单、QA、特征、排程、超参或相关脚本版本后应使用新目录。

## 核算开销与偏差

两组总计 76,800 个有效锚点、400 次优化更新和四份导出。每个导出有 395,158,784 个 BF16 元素，权重约 0.79 GB。两份滚动优化器检查点和四份权重合计约 14.2 GB，原子保存期间还需要临时空间。预留约 22 GB 较稳妥，不含原始特征库。

`pair.json` 记录两组按步访问序列的共同哈希、三种排程的独立哈希、样本访问、上下文输入、监督量及各语言和长度桶的预计覆盖。每组 `audit.json` 记录优化步耗时、CUDA 事件间隔、峰值内存、微批实际处理的填充量等。根目录 `progress.jsonl` 记录共同核验时间及每次调用中各组的墙钟时间。外层 `measure.py` 记录整个进程的墙钟和整卡峰值，使用实际租赁账单核算费用。

每个导出旁的 `anchor-exposure.json` 逐步核对已执行日志、排程和导出哈希。`live_select.py check` 只适用于原 C 排程。重点看 `unique_anchors`、`unique_predicted_positions`、`prediction_slots`、`first_share`、`after_128`、`on_path_share` 和 `unique_on_path`。实验组的 `on_path_share` 必须为 1。`mean_observed_hits` 只在和原 IncoAI 路径重合的锚点上统计采集时已有的接受数，按可用后继标签截断。这些数描述样本偏差。微调后实际走过的路径会变化，需将两组相同步数的权重回传同一台验证机，比较 98 条固定续写、独立在线中文与整体 AL、端到端速度及英文和代码回退。

## CPU 自测

```bash
PYTHONPATH="$PWD/scripts:$PWD/.run/SpecForge" .venv/bin/python -B \
  -m unittest discover -s tests -p test_live_anchors.py -v
```

测试包含完整 38,400 锚点的合成排程、官方均匀抽样对齐、真实格式的合成回执与特征、末端缺标签处理，以及小型 SpecForge 在两组分别训练、导出、恢复和逐字节比对。
