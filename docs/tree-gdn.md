# 宽 8 短树的 GDN 递归

Qwen4 的 30 个 GDN 层在推理时需要保留每个树节点的父状态。单节点的完整 FP32 状态含 32 × 128 × 128 个数，占 2 MiB。宽 8 每层写入 16 MiB 快照，并为七个子节点读取最多 14 MiB。上游在树路径使用父索引访问完整状态，直链实验缓存的 u、k、g 元组只记录一次状态更新。上游实现见[固定版本的递归内核](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L384)及[快照写入](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L577)。

[tree_gdn.py](../scripts/tree_gdn.py) 复用该内核的递归和状态布局。数字表示每个 Triton 程序处理的 V 列数，原版为 32。`keep` 在父节点恰好为上一行时直接读取寄存器中的 FP32 状态，其他节点依旧查父快照。两种改动均写出各节点的完整状态，现有选择与提交代码继续使用真实物理行。

## 运行

在 RTX PRO 6000 Blackwell 的固定评测环境使用独立进程。先运行合成 CUDA 图探针。示例在四个层间轮换存储，检查全深链、浅分叉和重复前缀。每个候选均须逐位匹配 BF16 输出、每个 FP32 快照、填充及未写入的状态槽。探针将选定物理端点传给下一轮，覆盖非连续提交。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
plan=work/hotpath/tree-gdn.json
python scripts/tree_gdn.py --probe-gdn "$plan" --sites 4 --trials 20 \
  --tiles 2 4 2keep 4keep 32keep
python -m unittest discover -s tests -p 'test_tree_gdn*.py' -v
```

`selection` 从所有通过逐位比较的候选及原版中，按三种父布局等权平均的 CUDA 事件中位耗时选择。`savings_us` 给出各布局的每层差值。单次验证从 16.234 ms 降至 14.362 ms，若全部收益来自这 30 层，平均每层需节省 62.4 μs。探针只计 GDN 递归，完整生成另测。

副卡 RTX PRO 6000 Blackwell Server Edition 在四个层间轮换，每个计时样本回放 20 次，六轮交替顺序。`4keep` 通过了七组树形、有效行数和输入幅值组合的逐位检查。BV=2 的两种变体均出现差异，已从选择中排除。详见[探针原始记录](../evidence/engine/hotpath/tree-gdn-secondary.json)。

| 父节点布局 | 原版 μs/层 | `4keep` μs/层 | 每层节省 μs |
| --- | ---: | ---: | ---: |
| 深链 | 20.07 | 9.18 | 10.89 |
| 浅分叉 | 20.02 | 9.75 | 10.27 |
| 两条重复前缀 | 20.01 | 9.25 | 10.76 |

以三种布局等权均值 10.64 μs 外推 30 层，验证轮次约可节省 0.319 ms，距离 1.872 ms 的目标约差 1.553 ms。

以下例子复用[双图和页共享的服务器配置](branch-combo.md)。在同一服务器 JSON、权重、提示、生成设置和重复次数下，和 [branch_pages.py](../scripts/branch_pages.py) 比较。加载器按哈希与 GPU 型号校验探针结果，短树捕图检查 30 份不同 GDN 层参数。长请求使用独立完整直链图。

```bash
server=work/tree-check/servers/incoai.json
python scripts/tree_gdn.py --plan "$plan" --server "$server" --mode incoai \
  --split validation --phase greedy --out work/tree-gdn-probe --probe-only \
  --prewarm-contexts 320,2304,768,3500
python scripts/tree_gdn.py --plan "$plan" --server "$server" --mode incoai \
  --split validation --phase greedy --out work/tree-gdn --policy mass7 \
  --prompts work/pilot/prompts/validation.jsonl --ids @configs/runtime-validation.txt \
  --natural-eos --max-new-tokens 128 --repeats 2 --prewarm-contexts auto
```
