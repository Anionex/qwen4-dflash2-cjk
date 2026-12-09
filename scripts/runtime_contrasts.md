# 中文验证集的块长、运行时与权重对照

在仓库根目录用 Python 3.11 或更高版本复算。只用标准库和仓库脚本，无需模型、GPU 或测试题面。

```bash
python -B -S scripts/runtime_contrasts.py \
  --validation evidence/online --width4 evidence/engine/width4 \
  --plain evidence/engine/plain --optimized evidence/engine/optimized \
  --out evidence/engine/contrasts.json
```

只比较宽 4 和原始宽 8 时，省略 `--plain` 与 `--optimized`。`--validation` 默认指向 `evidence/online`。每个目录下按 `<模式>/greedy/{manifest.json,complete.json,raw.jsonl}` 存放脱敏账本。宽 4 只含 `MixEarly`，其余目录还需 `incoai`。

原始两份宽 8 清单绑定到 [MixEarly 首次入选记录](../evidence/online/selection-4.json)。从混排的 98 题中取全部 29 道中文题，其他批次独立运行这 29 题。每题三轮，温度 0，自然 EOS，最多 128 个输出 token。脚本核对 GPU、引擎、权重、配置、预热、输入散列、采样参数和轮次，按题号与轮次配对。表中 `*` 表示跨批次，`†` 表示中文题顺序有变化。

- `weights` 在同一批次内对比 MixEarly 与 IncoAI。只为这类比较报告距 +10% 和 +20% 的差距，单位为百分点，正值表示还差多少。
- `width` 对比 MixEarly 宽 4 与宽 8。`rerun` 对比同一草稿的中文单独运行与原始混排运行。
- `runtime` 对比同一草稿优化前后。两项开关为 `SGLANG_OPT_DFLASH_AUX_GRAPH` 和 `SGLANG_OPT_DFLASH_COMMIT_METADATA`。`plain` 均为 0，先跑 IncoAI。`optimized` 均为 1，先跑 MixEarly。开关值和启动顺序需另核执行日志，两项一起切换只能估计合计变化。

吞吐为可见输出 token 总数除以端到端总秒数。AL 为有验证步骤的请求输出 token 总数除以验证总次数。每次验证均摊毫秒数含预填充与主机开销。接受 0、1 或至多 1 个草稿的比例来自末尾截断前的直方图，以验证次数为分母。表中 ± 为三轮独立汇总值的样本标准差。95% 区间复用 [bench_report.paired](bench_report.py)，按题配对重采样 2,000 次，每题保留三轮，种子 20261209。区间未校正选型和多次比较，也未覆盖跨批次的系统性波动。
