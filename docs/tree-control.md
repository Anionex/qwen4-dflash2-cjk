# 固定前缀的树验证对照

[tree_control.py](../scripts/tree_control.py) 读取已完成的未脱敏贪心验证账本。每题使用原验证边界、当前锚词和已提交的输入前缀。末轮按实际可见长度截断。先读取目标预测，再强制写回记录中的输出及提交长度。此流程检查计算及状态提交，不计时。

## 运行

沿用[短树验证](branch-tree.md)的评测环境和同一份服务器 JSON。将 `raw` 指向实际的验证运行。默认取前三条走树的测量请求，重复轮次分别计数。加 `--chain-only` 只跑下表前三遍。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
server=work/tree-check/servers/incoai.json
raw=work/tree-check/dual-mass/incoai/greedy/raw.jsonl
python scripts/tree_control.py --server "$server" --raw "$raw" \
  --out work/tree-check/control-3.json --limit 3
python -m unittest discover -s tests -p 'test_tree_control*.py' -v
```

| 遍次 | 验证输入与状态提交 |
| --- | --- |
| `native` | 双图引擎的标准线性目标图，每轮未使用的物理行补零。 |
| `chain` | 同样的八行和顺序，改用树目标图，所有行组成一条链。 |
| `repeat` | 原样再跑一遍 `native`，检查重复波动。 |
| `clone` | 把相同前缀再放入兄弟分支的空余行，强制提交连续的主链行。 |
| `move` | 与 `clone` 的输入及拓扑完全相同。可见提交长度为 2 至 4 时改为提交非连续的兄弟分支行，其他轮次继续走主链。 |

五遍共用同一教师、草稿、独立的两张目标图和完整 FP32 GDN 中间状态。与独立启动的原版服务相比，这里的线性对照共享树引擎的状态存储配置。检查系统按题验证路由、提交序号、前缀、逻辑位置、图调用、目标输出长度和逐词强制结果。同步读回只在这个诊断进程内使用。

## 读数

- `summary.pairs` 给出各对照的 argmax 差异数和分母。`native/chain` 对应相同输入、不同算子路径，`native/repeat` 是自重复。`chain/clone` 改变未提交行，`clone/move` 只改变完整分支可用时的提交位置。分项包括预填充、首轮锚点、换位后下一轮锚点、其他锚点和轮内后续位置。
- `summary.cases` 中的 `recorded_different` 比较当前预测与原始生成。原始生成使用真实草稿尾部，受控回放使用零填充或复制前缀。它与两张图相互比较的差异数口径不同。
- `twins` 是同一轮中拥有完全相同词序列和逻辑位置的重复行对数。`twin_argmax_different` 统计预测不同的行对。`twin_logit_pairs` 是能读取完整词表 logits 的行对数，`max_twin_logit_delta` 是这些行对内最大的绝对 logit 差。若引擎只提供预测 ID，报告中不会填入虚构的 logit 差。
- `rows` 只保留题号、轮次、语言、长度、差异位置和统计量。偏移从零开始，零对应预填充预测。原始 ID 序列不写入结果。

树卷积与线性卷积的累加顺序不同。Qwen4 的 PLE 选用独立窗口后，短卷积形状和 SiLU 融合路径也会变化。对照应结合自重复、重复行和换位后的下一轮分别解读。该探针不会复原原始运行中未保存的所有候选分支。

## 追查最早的层间差异

[逐层探针](../scripts/tree_control_layers.py) 给两张目标图加入相同的激活拷贝。默认只分析每题前两轮，可按需选择 1 至 8 轮。下例检查从零编号的 11 个层。图上的拷贝会增加开销，测吞吐时应回到常规测速入口。

```bash
python scripts/tree_control_layers.py --server "$server" --raw "$raw" \
  --out work/tree-check/layers-1.json --limit 1 --first-rounds 2 \
  --layers 0,1,2,3,4,7,11,19,27,35,39
```

`rows[].layer_rounds` 对已选路径和同轮重复前缀分别比较，给出不同元素数、元素总数、最大绝对差，以及所选层和阶段中的首个差异。观测点包含可直接取得的层输入、该层启用时的 PLE 输出、注意力输入和 GDN 或 QSA 输出。若前一层输出已经不同，后一层的差异可能从上游传入。原始激活只在进程内部短暂保存。
