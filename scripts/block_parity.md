# 同一推测块的 SGLang 与 SpecForge 前向对照

这个诊断只运行一条内置合成请求，默认用中文写作题，贪心生成 64 个 token。单独进程中的钩子会同步 GPU、复制张量并写盘。诊断结果不计入吞吐、AL 排名或封存验收。

## 运行

在项目根目录使用已通过 `prepare_eval.sh` 校验的评测树、训练用的 `work/bindings.safetensors` 和已有的宽度 8 服务 JSON。支持与本项目同构的 5 层 BF16 DFlash2、TP 1、单并发、禁用前缀复用、BF16 草稿缓存。下例中的路径可换成实际服务配置。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
server=work/val/servers/candidate.json
python scripts/block_parity.py run --server "$server" --out work/block-default --also-fused
python scripts/block_parity.py run --server "$server" --out work/block-eager --eager
```

每次采集使用新目录。`run` 先校验目标分片、分词器和两张 BF16 绑定表，再启动 SGLang。生成结束后先关闭引擎，再按 [train.materialize](train.py) 加载 SpecForge 草稿。可改用 `capture` 仅采集，随后使用同一个目录、脚本、服务 JSON、草稿和绑定表执行 `replay`。只重跑离线部分时不用启动教师。

```bash
python scripts/block_parity.py capture --server "$server" --out work/block-long --prompt-tokens 4224
python scripts/block_parity.py replay --server "$server" --out work/block-long --also-fused
```

`--prompt-tokens` 取 [固定预热材料](../data/probe32k_safe.jsonl)的前 N 个 token，按 [bench.prewarm_plan](bench.py) 核对哈希。可用 2047 检查滑窗边界，或在 32K 配置下用 4224 跨过第一次 4096 分块。两者都直接截取合成输入 ID，可能截在句中。该选项不接受外部样本或测试题。若要对比整段预填充与分块预填充，分别使用两份已记录差异的服务 JSON，并先核对输入哈希和实际生成前缀是否相同。

## 采集的两块

1. `first` 是预填充完成后的第一块。锚点位于绝对位置 A，真实教师特征来自位置 0 到 A−1，草稿使用位置 A 到 A+7。
2. `after_partial` 是第一次部分接受之后紧接的那一块。上一步的提交量含锚点，取值 2 至 7，表示七个提议中至少一个被接受、至少一个被拒绝。只将已提交的验证输入行纳入下一块。全收和全拒的轮次仍逐次累计已提交前缀。输出上限之后多调度的块会被忽略。

[脚本](block_parity.py) 使用 SGLang 的 `Engine.run_scheduler_process_func` 入口，在调度器初始化和图捕获完成后绑定实际 worker。冻结引擎源码保持不变。入口分别观察预填充写入、每次 decode 的 `commit_lens`、草稿 runner 的输入与最终隐态、交给目标验证的提议，以及首尾两层缓存中最近至多 2047 个已提交位置的 K/V。缓存按实际写入的物理位置读取，范围取首个查询可见的历史行。这里不核查内核实际遍历的页表、当前块内部的临时 K/V 或目标采样器。

默认沿用服务图设置。图内已折叠的 selector 只公开候选 ID 和选中路径，脚本从图输出缓冲区读取这两项。若要核对实际 unary 和 7×16×16 转移得分，单独用 `--eager` 关闭 CUDA graph。检查 `graph` 和 `observed_lattice` 判断每个块的实际路径。关闭图可能改变数值和后续前缀，不能把另一次请求的内部得分直接认作图内观测。

## 如何读报告

回放使用 [validation.py](validation.py) 相同的官方 `prepare_blocks`、SDPA、`compute_logits`、`torch.topk` 和 `greedy_path`。输入给两端的可见五层特征完全相同。离线计算补零的未来行由位置掩码排除。服务端分块产生的特征与训练库中整段预填充特征的差异需要另行测量。单块回放的 GEMM 形状也可能与训练时多锚点批处理不同。

| 报告字段 | 解释 |
| --- | --- |
| `prefix_ids_and_positions_match` | 逐项检查已提交前缀、锚点、掩码、绝对位置和上下文截止位置，错位时抛错。 |
| `embedding`、`context_kv`、`hidden` | 对比绑定嵌入、首尾层缓存的 RoPE 后 K 与 V、八行最终隐态。报告元素变化数、最大绝对误差、RMSE 和展平余弦。逐行余弦另见 `hidden_slot_cosines`。 |
| `full_replay` | 从同一服务特征重算整个草稿，比较七个位置各自的候选集合、顺序和贪心提议。 |
| `same_hidden` | 直接将服务端末层隐态交给 SpecForge 投影和选择，隔离草稿骨干的误差。 |
| `fixed_candidates_path` | 再固定服务端候选 ID 和顺序。`fixed_unary_source` 指明使用服务端观测分数还是从该隐态重新投影。仅有真实分数时才报告 unary 和 lattice 误差。 |
| `cutoff_ties`、`differing_sets_on_tied_slots` | 统计 SpecForge 第 16、17 名同分的位置数，以及其中两端候选集合不同的位置数。不能据此单独判定差异由同分引起。 |
| `equal_prefix`、`mismatch_slots_1_based` | 两个草稿路径相同的连续前缀长度和不同提议的位置，以 1 至 7 编号。这里没有把目标验证计入前缀长度。 |

`--also-fused` 在原始 `training` 回放后，再用同一组权重和观测数据打开 SpecForge 各层的融合卷积，单列 `fused_conv`。两组都保持同一 SDPA 设置。该开关只改变离线回放进程内的卷积运算。

退出码 0 表示两个指定块均已完成该阶段，数值差异仍需查看 `report.json`。若没有遇到部分接受后的有效下一块，退出码为 2，保留首块，回放报告标记 `complete_pairs=false`。可换新目录增加 `--max-new-tokens` 后再试。输入错位、绑定不一致、非有限值或无法读取预期形状的缓存会使诊断失败。

仅分享 `report.json`。原始 `*.safetensors` 包含请求和输出 ID、候选、隐态与缓存。两个块各保留完整前缀，粗估合计每个输入 token 40 KiB，另加约 8 MiB 的缓存与小张量。4224 token 约需 175 MiB，32K 约需 1.3 GiB。

## 本机单元测试

在已配置 SpecForge 的环境执行以下命令。测试使用 32 维、2 层的真实 BF16 SpecForge 小草稿和合成调度器，覆盖嵌套缓存写入、输出缓冲区复用、全收全拒后部分接受、同分边界、错位和注入单元素误差。服务端实际数值需要在 CUDA 设备上运行上面的命令。

```bash
python -m unittest discover -s tests -p test_block_parity.py -v
```
