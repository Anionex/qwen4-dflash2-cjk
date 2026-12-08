# QSA 确定性排序诊断

此诊断用于检查同一教师在 AR 和推测解码之间的贪心输出差异。固定版 SGLang 的 QSA 在 NVIDIA GPU 的 batch-invariant 模式下请求 FlashInfer 的确定性、可捕获 Top-K。在本次 SM120 环境中，这条路径在捕获时因共享内存条件失败。[诊断脚本](../scripts/qsa_deterministic.py) 从现有评测树复制出单独的 Python 源码树，只替换 `qsa_fast_topk` 的这一个分支。正式评测继续使用原评测树。诊断耗时、接受长度和输出一致率单独保存。

| 校验项 | 值 |
| --- | --- |
| SGLang 提交 | `3d4f0658d19e0db14c20b03f120ba74be814f361` |
| 文件 | `python/sglang/srt/layers/attention/qsa/kernel.py` |
| 原文件 SHA-256 | `b01ec6d172bf76022e9bd35c662e2551c434ad9f691304904b3e6912a3a295e9` |
| 诊断文件 SHA-256 | `73fd5e72f95f8fd448ecc2b8ef7b23b5f2c20ab8bfb42dabc21f309658899a44` |

## 运行条件

在仓库根目录用独立的 Bash 子 shell 运行，保持正式任务的 `SGLANG_SRC` 不变。[`prepare_eval.sh`](../scripts/prepare_eval.sh) 所建的评测树须已通过 [DMTP](../patches/dmtp-55468.md) 和 [QSA 环](../patches/qsa-55678.md) 两组校验。`prepare` 只接受新目录。已有副本从 `verify` 开始。若原数值诊断使用了独立的 Marlin 变体，将 `--source` 改为那份经过同样校验的评测树，并对齐 MoE 等其他参数。

```bash
(
set -euo pipefail
export SGLANG_SRC="$PWD/src/sglang-determ"
source scripts/env.sh
python scripts/qsa_deterministic.py prepare --source src/sglang-eval
python scripts/qsa_deterministic.py verify
python scripts/patch_dmtp.py "$SGLANG_SRC" --verify
python scripts/patch_qsa.py "$SGLANG_SRC" --verify
SGLANG_SOURCE=src/sglang-eval SGLANG_EVAL_SOURCE=src/sglang-eval \
  python tests/test_qsa_deterministic.py -v
python scripts/qsa_deterministic.py graph --out work/diag-determ/cuda-graph.json
)
```

`verify` 核对两个补丁覆盖的 17 个文件、Marlin 文件、诊断内核及副本根目录的 `qsa-deterministic.json`。收据包含两个补丁摘要和内核前后摘要。CPU 测试可独立运行。若缺少本地固定源码，依赖源码的用例会跳过。

## CUDA Graph 与数值检查

`graph` 在真实 NVIDIA GPU 上导入副本中的 `qsa_fast_topk`，打开 SGLang 的 batch-invariant 模式。它分别捕获形状为 `8×0`、`8×7`、`1×8192`、`8×8192` 和 `4096×8192` 的 FP32 logits，固定 K 为 512。每次捕获先预热，再用两组数据按 A、B、A 的顺序回放。回放会更新分数及区间边界。每次输出须与独立的 Python 排序逐元素相等。记录包含设备、CUDA、PyTorch、各次输出哈希及相对于输入就位后的 PyTorch 峰值额外分配。缺少 CUDA、捕获失败或结果有误时，命令非零退出。使用新的输出路径，避免误读先前成功的结果。

探针通过后，先用两种模式检查实际模型启动和验证计数。下例使用默认自动 MoE、32K 上下文、完整预填充和宽 8 草稿。若先前的失败案例使用了不同配置，重复该案例的选项。

```bash
(
set -euo pipefail
export SGLANG_SRC="$PWD/src/sglang-determ"
source scripts/env.sh
OUT=work/diag-determ
python scripts/servers.py --out "$OUT/servers" --candidate models/incoai \
  --deterministic --width 8 --prefill -1 --draft-backend flashinfer
for m in ar incoai; do
  python scripts/qsa_deterministic.py bench --server "$OUT/servers/$m.json" \
    --mode "$m" --split validation --out "$OUT" --probe-only
done
)
```

对照实际验证题时，将 `--probe-only` 换为下面的参数。两个模式使用同一份验证文件、选题和运行选项。可添加 `--ids @路径` 限定已有差异题。汇总命令在同一项目环境内执行。

```bash
--prompts work/pilot/prompts/validation.jsonl --phase greedy \
  --natural-eos --max-new-tokens 128 --repeats 2 --prewarm-contexts auto
```

```bash
python scripts/bench_report.py --root work/diag-determ --phase greedy \
  --modes ar incoai --candidate incoai
```

`bench` 只接受启用确定性推理与 CUDA Graph 的贪心验证。它复用 [bench.py](../scripts/bench.py) 的原始校验，在本次进程里把诊断内核摘要追加到 `hardware.engine_source`，并在每个模式下保留收据。读取报告时检查 `settings_differences` 和 `greedy_parity`。正式引擎和诊断引擎应使用不同的结果根目录。

## 选择语义与限制

有效区间为每行的 `[start, end)`，输入沿用上游的合法边界与有限分数约定。先把每行有效分数左对齐，屏蔽其余列，再用 PyTorch 稳定降序排序。同分取较小的相对下标。输出是形状 `[rows, K]` 的 int32，短行在右侧补 `-1`，空行全为 `-1`。区间外即使含 NaN 也不参与选择。单个排序块最多处理 1,048,576 个分数或一整行。这个限制约束显式临时张量，实际总显存还包括输入、输出、排序内部工作区及图内存池。

稳定全排序会改变原快速路径的开销，也可能改变同一组块被送入后续注意力归约的顺序。探针验证的是选择规则和该算子的 CUDA Graph 回放。整模型能否捕获、模式间的数值差异及输出是否逐 token 一致，须分别看真实启动与配对验证记录。本诊断不进入选型、正式速度排名或随机采样检验。
