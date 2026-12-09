# 单请求 DFlash2 动态验证

本实验在同一条贪心请求里按块选择 4 行或 8 行教师计算。草稿始终生成 7 个提议，KV 预留空间也始终按 8 行分配。教师只计算锚点和选定的 3 个或 7 个提议。第一个拒绝位置由教师给出替代 token，全部命中时最后一行给出 bonus。覆盖的模型是单卡 Qwen4 NVFP4 与带候选选择器的八位置 DFlash2。此实验只用于验证集。

## 复现

按[复现说明](reproduce.md)和[引擎补丁](../patches/qsa-55678.md)准备 `src/sglang-eval`、主模型、草稿和锁定的验证提示。以下示例用 `models/incoai`，也可以在相同配置下换成要对比的导出目录并同时更改模式名。每次运行使用独立目录。启动器校验基础引擎、复制到临时目录、应用[增量补丁](../patches/sglang-dynamic.patch)，逐文件核对[清单](../patches/sglang-dynamic.json)，然后才导入该副本。

```bash
set -euo pipefail
source scripts/env.sh
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1
export Q4_DYNAMIC_VERIFY=dual Q4_DYNAMIC_POLICY=confidence Q4_DYNAMIC_SYNC=current
for t in 0.25 0.10; do
  d="$PWD/work/dynamic/current-$t"
  export Q4_DYNAMIC_THRESHOLD="$t" Q4_DYNAMIC_TRACE="$d/verify.jsonl"
  python scripts/engine_variant.py --patch dynamic --mode incoai --draft models/incoai \
    --out "$d" --limit 29 --repeats 3 --synchronous
  python scripts/dynamic_audit.py --trace "$d/verify.jsonl" \
    --raw "$d/incoai/greedy/raw.jsonl" --out "$d/physical.json"
done
```

首次可先用 `--limit 2 --repeats 1` 和新目录验证链路。加 `--prepare-only` 只检查副本和补丁，不启动模型。固定宽度控制组分别设置 `Q4_DYNAMIC_POLICY=fixed8` 和 `fixed4`。这两组保留八行草稿开销，另需报告标准引擎固定宽度的速度，分离记录轨迹、切图和置信度开销。对照的重叠调度、热身、场景、输出上限和权重必须相同。移除 `--synchronous` 可独立评估重叠调度，所有对照一起改。使用其他输出目录可避免混用不同启动参数或重试记录。

| 开关 | 含义 |
| --- | --- |
| `Q4_DYNAMIC_VERIFY=dual` | 启动时为第二种形状单独建立目标 attention backend 和 CUDA graph。每次要求命中对应宽度的图。 |
| `Q4_DYNAMIC_VERIFY=hybrid` | 短块沿引擎原生宽度不匹配分支走 eager，用于诊断。 |
| `Q4_DYNAMIC_POLICY=confidence` | 在实际贪心路径上，以温度 1 对每个位置所用的 16 个边分数做 FP32 softmax，取前 4 个已选 token 概率的乘积。严格低于阈值选 4 行，默认阈值 0.25。 |
| `Q4_DYNAMIC_SYNC=current` | 当前块草稿完成后立即发起一个 FP32 标量到锁页内存的异步复制，选择教师图前等待关联 CUDA 事件。等待时间计入端到端速度。 |
| `Q4_DYNAMIC_SYNC=lagged` | 只查询前一块的事件。首块或未就绪时走 8 行。这个策略的决策信号有一轮延迟，单独报告。 |
| `Q4_DYNAMIC_POLICY=previous` | 按调度器最近已结算的正确草稿数选择。设置 `Q4_DYNAMIC_THRESHOLD=2` 时，少于 2 个走 4 行。首块走 8 行，重叠调度下可滞后一轮。 |
| `Q4_DYNAMIC_POLICY=alternate` | 从 8 行起交替选择两张图，用于检查连续切换。 |

## 状态与核算

固定版 SGLang 的 GDN 验证需要等宽矩形块。这里每批只有一条请求，保持普通 dense 验证。短块在构建 `DFlashVerifyInput` 前同时收窄 token、位置、写入槽和 `IterationIds` 的写列。元数据用本轮 `draft_token_num` 生成，QSA 使用启动时按 8 行分配的共享环。两套独立注意力元数据共用请求池、KV 和 GDN 状态。提交时按接受长度选择正确的 GDN 中间状态，完成后恢复原后端。草稿侧也只接收本轮教师产生的隐藏状态及相同位置的缓存槽。

每条轨迹保存请求 ID、决策来源、图宽度、输入行数、位置数、KV 写槽数、两处请求宽度、logits 和隐藏状态行数。任何形状偏差都中止运行。原始 `spec_num_proposed_drafts` 继续表示草稿生成量，等于验证次数乘 7。已结算的真实教师行数由 `spec_cap_lens_histogram` 加权求和，同时对照逐次轨迹。已验证的提议数等于上述行数减去验证次数。重叠调度可能在上轮终止消息到达前多发一块，`teacher_rows` 包括多发的物理计算，`extra_rows` 单列这部分。预热和边界探针单独核算，未出现在给定请求账本的轨迹另列。报告 AL 仍沿用可见输出 token 总数除以验证次数。

效率结论需要计入每块的实际成本和多出的验证次数。检查固定 8、固定 4、交替和两档置信度，逐请求核对输出尾部、接受数、验证次数及图宽度。候选与控制的贪心输出若有分歧，应与同配置自重复差异一起核查；行数正确不能证明数值完全一致。

## 本地测试

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/tests:$PYTHONPATH" python -m unittest -v test_dynamic_verify
```

CPU 用合成路径检查两档阈值、双图选择及异常恢复、无同步回退、错误形状和计数拒绝。若本地存在 `src/sglang-dynamic` 独立补丁副本，还会提取并执行锁定源码中的贪心接受逻辑，穷举两种宽度下的 12 种接受长度。真实 GPU 仍需检查 CUDA Graph 捕获、缓存状态和端到端速度。
