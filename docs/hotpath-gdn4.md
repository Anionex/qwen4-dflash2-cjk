# 动态 4/8 行验证的 GDN 分块

[八行实测](../evidence/engine/hotpath/gdn8.json)在 RTX PRO 6000 Blackwell 上比较了单层 GDN 和紧随其后的门控归一化。原实现的合成图中位耗时为 26.942 微秒，`2f` 为 8.465 微秒。四行探针复用这个八行设置，单独选择四行的分块。两条路径的开关彼此独立。补丁有顺序依赖，先应用 [GDN8](../patches/sglang-hotpath-gdn8.patch)，再应用 [GDN4](../patches/sglang-hotpath-gdn4.patch)。[清单](../patches/sglang-hotpath-gdn4.json)中前置文件的 SHA-256 必须等于 GDN8 的输出哈希。

## 实际槽位间距

[短图](../scripts/dynamic_verify.py)复用已分配的八行缓存池。[动态验证补丁](../patches/sglang-dynamic.patch)按本块宽度设置 `draft_token_num`。固定版本中的 `srt/layers/attention/linear/gdn_backend.py` 将它作为 `cache_steps` 传给 Triton 包装函数。`srt/mem_cache/memory_pool.py` 按创建池时的宽度分配三元组。最终 `kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py` 依照 `u_states_buffer.shape[1]` 计算实际槽位间距。

因此，双图中的短图应打印 `[q4-hotpath] GDN4` 和 `cache_steps=4 pitch=8`。固定四行池应为 `4/4`。探针也检查四行输入携带八行上限的 `8/8`。三元组必须是连续 FP32 张量，u 和 k 为 `[slots, pitch, 32, 128]`，g 为 `[slots, pitch, 32]`。短图分支不更改内核的槽位寻址、掩码、状态重建和提交。

## 复现

从[固定评测引擎](hotpath-tune.md)运行，保持原源码树不变。

```bash
set -euo pipefail
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
SGLANG_EVAL_SOURCE="$SGLANG_SRC" python -B -m unittest discover -s tests -p 'test_hotpath_gdn4.py' -v
python scripts/hotpath_gdn4.py --out work/hotpath/gdn4.json
```

[探针](../scripts/hotpath_gdn4.py)使用合成 QKV、FP32 初始状态槽 1 和三元组槽 2。每个八行池的两张 CUDA 图交替重放，检查既有尾部和其他槽未被覆盖。三种布局合计 26 次输入变化。逐位比较原始 GDN 输出、门控归一化、逆标准差和全部 u/k/g 缓存。只有所有布局均通过的分块才能按 `4/8` 下的四行延迟入选。微基准在每步重设初始状态，不包含接受后的 GDN 重建。真实切图和提交还要用[动态验证审计](dynamic-verify.md)复核。

以下示例只在探针选出更快且逐位一致的四行分块时启动验证。两组都启用八行分块，保持四行以外的条件相同。

```bash
tile=$(python -c 'import json; print(json.load(open("work/hotpath/gdn4.json"))["fastest_exact"])')
if [ "$tile" != stock ]; then
  export Q4_DYNAMIC_VERIFY=dual Q4_DYNAMIC_POLICY=confidence Q4_DYNAMIC_SYNC=current
  export Q4_DYNAMIC_THRESHOLD=0.25 SGLANG_Q4_HOTPATH_GDN8=2f
  export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1
  for short in 0 "$tile"; do
    d="$PWD/work/hotpath/gdn4-$short"
    export Q4_DYNAMIC_TRACE="$d/verify.jsonl" SGLANG_Q4_HOTPATH_GDN4="$short"
    python scripts/engine_variant.py --patch dynamic --patch hotpath-gdn8 --patch hotpath-gdn4 \
      --mode incoai --draft models/incoai --out "$d" --limit 29 --repeats 3
    python scripts/dynamic_audit.py --trace "$d/verify.jsonl" --raw "$d/incoai/greedy/raw.jsonl" \
      --out "$d/physical.json"
  done
fi
```

同样复测候选，替换草稿目录、模式名和结果目录。用同一权重的两组结果衡量引擎变化，另在相同引擎条件下比较权重。
