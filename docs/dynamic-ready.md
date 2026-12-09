# 提前准备动态验证图

本实验只改变[动态验证](dynamic-verify.md)中准备图输入和等待标量的先后顺序。首块预备 4 行，后续按上一块实际宽度预备。当前块的四步联合置信度仍决定实际验证宽度。预测正确时直接使用已排队的输入和注意力元数据，预测错误时在原流上重新准备当前宽度，再启动教师图。每个块只调用一次教师。

两套解码图的输入存储可能共享。代码从不在排好两套输入后回头调用第一套图。准备阶段不采样、不写入新 token 的 KV，也不提交 GDN 状态。若图不可用则终止。只支持单请求、无语法和水印的普通贪心解码。运行时计入当前块等待、元数据重做、轨迹记录与重叠调度多发的尾块。

在同一台机器上复用相同草稿、提示、输出上限和重叠调度设置，分别运行对照组及[增量补丁](../patches/sglang-dynamic-ready.patch)。启动器按顺序校验两份补丁的哈希。每次使用新目录。

```bash
set -euo pipefail
source scripts/env.sh
export Q4_DYNAMIC_VERIFY=dual Q4_DYNAMIC_POLICY=confidence Q4_DYNAMIC_SYNC=current
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1
export Q4_DYNAMIC_THRESHOLD=0.25
for variant in baseline ready; do
  d="$PWD/work/check-dynamic-$variant"
  export Q4_DYNAMIC_TRACE="$d/verify.jsonl"
  patch=(--patch dynamic)
  if [[ "$variant" == ready ]]; then patch+=(--patch dynamic-ready); fi
  python scripts/engine_variant.py "${patch[@]}" --mode incoai --draft models/incoai \
    --out "$d" --limit 29 --repeats 3
  python scripts/dynamic_audit.py --trace "$d/verify.jsonl" \
    --raw "$d/incoai/greedy/raw.jsonl" --out "$d/physical.json"
done
```

用每个请求的 `verify.jsonl` 逐行重算元数据准备次数。第一次预备宽度为 4，之后为上一行的 `width`。预备与当前 `width` 不同的每一行多准备一次。计算中保留全部图调用，包括重叠调度最后可能未结算的一行。按请求 ID 和原始记录的 `role=measure` 过滤预热。由于算子数值波动可能改变输出，还应对照相同配置下重复运行的计时、首词和 AL。

本地 CPU 测试执行增量补丁中的真实预备函数，覆盖首次选择、状态复位、两种宽度、镜像缺失、图不可用、异常恢复及不支持的采样设置。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/scripts:$PWD/tests" \
  python -m unittest -v test_dynamic_verify test_dynamic_ready
```
