# 引擎实验的复现入口

所有改动先在锁定源码的独立副本中应用。普通验证和正式测试保留默认引擎。引擎实验限定单请求、完整且不复用缓存的预填充、贪心、上限 128。所有对照均使用同一份模型文件、计时边界与题序。

## 从时间线定位瓶颈

[合成请求的跟踪](../evidence/engine/profile/probe.json)含一道固定预热题的 token、版本和 58 个已结算的验证轮次。用 Nsight Systems 2025.3.1.0 打开节点级跟踪。跟踪带来的额外时间不作吞吐比较。以下命令使用 [复现说明](reproduce.md) 的环境和 MixEarly 路径。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
export SGLANG_OPT_DFLASH_AUX_GRAPH=1 SGLANG_OPT_DFLASH_COMMIT_METADATA=1
mkdir -p work/profile-zh profiling
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output=profiling/zh \
  --export=sqlite python scripts/profile_decode.py \
  --draft work/blends/CE-Early100/serving --out work/profile-zh
nsys stats --report cuda_gpu_kern_sum --format csv --output - profiling/zh.sqlite
python scripts/profile_tables.py --sqlite profiling/zh.sqlite --dir work/profile-zh --all-pairs
python scripts/profile_tables.py --dir evidence/engine/profile --all-pairs
unset SGLANG_OPT_DFLASH_AUX_GRAPH SGLANG_OPT_DFLASH_COMMIT_METADATA
```

[前五千个内核](../evidence/engine/profile/window.csv)中，紧跟 GDN 的 56 次归一化平均耗时 28.58 微秒，其中 27.15 微秒与前驱重合。减少一次内核调用的收益要结合时间线和完整请求测量。

## 按整个请求选择 QSA 图

QSA 每行可以保留 512 个四词压缩组。只要输入长度加输出上限再加 16 不超过 2,048，直到结束也不会丢掉任何完整组。两个额外窗口覆盖最后一轮和重叠调度多发的一轮。这时第二张目标图直接提供顺序组号，融合算子按每行的有效长度屏蔽无效列并补齐尾部。只在捕获这张图时跳过索引打分，仍使用原 GDN、原 KV 和原位置。长请求从预填充开始保留稀疏索引，走原图。短请求一旦错过所选图就停止，避免读取没有写入的压缩键。

```bash
out=work/variants/cover-first
SGLANG_Q4_HOTPATH_QSA8=strict SGLANG_OPT_DFLASH_AUX_GRAPH=0 \
SGLANG_OPT_DFLASH_COMMIT_METADATA=0 python scripts/engine_variant.py \
  --patch hotpath-qsa8 --full-cover --out "$out" --repeats 3
python scripts/cover_qsa.py --trace "$out/coverage.jsonl" \
  --raw "$out/MixEarly/greedy/raw.jsonl" --out "$out/routes.json"
```

[动态验证](dynamic-verify.md)和[多分支实验](branch-tree.md)分别改变验证行数与候选拓扑。[内核说明](hotpath.md)给出其它补丁的开关。各试验的 `variant-*.json` 固定生效环境与源码哈希。用 `scripts/variant_report.py` 比较同顺序、同设备的已脱敏中文记录。用 `scripts/tree_routes.py` 将多分支实验按真实可见范围与普通引擎配对。

## 单独核算权重和引擎

`scripts/engine_study.sh` 按固定顺序执行[四组对照](engine-factorial.md)。先在验证集确定配置，用同一个配置文件和完整的冻结清单运行测试。默认配置路径为 `configs/engine-study.json`。每次独立加载引擎，检查原始源码、补丁顺序、实际写入的文件和激活变量。以下两条命令的最后一个参数分别为选定的验证配置和已组装的验收目录。

```bash
bash scripts/engine_study.sh validation work/engine-val work/blends/CE-Early100/serving configs/engine-study.json
bash scripts/engine_study.sh test work/engine-test work/frozen work/acceptance
```

检查公开题的重合长度之后，输出才会排除输入 token 并再次核对逐题计数。可使用相同路径恢复中断的测量。若运行中发现检查失败，应保留失败记录并查明原因。封存数据只用于核算已冻结方案。

## 复算选择并生成一个回答

[中文筛选清单](../evidence/engine/screen.json)按相同 MixEarly 权重、同一张卡、相同的 29 道中文验证题和三轮实测排序。对照组均开启重叠调度，使用自然结束和 128 token 上限。胜出的[配置](../configs/engine-study.json)固定八行验证、提议词表、QSA 图路由、GDN 分块及四路残差合并。在 Blackwell 服务器上按[安装说明](reproduce.md)准备主模型、草稿和引擎后，可以用同一配置运行一个贪心请求。

```bash
python3 scripts/engine_screen.py --out work/check-engine-screen.json
cmp evidence/engine/screen.json work/check-engine-screen.json
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
python scripts/engine_study.py --arm optimized --mode candidate --draft models/cjk \
  --out work/example-optimized --prompt '请用两句话解释潮汐。' --max-new-tokens 128
```

代码在单独的临时目录中准备新引擎，按摘要核对每个补丁。教师仍使用完整词表。这一配置只覆盖已测试的单请求、纯文本、贪心生成。采样及 Apple Silicon 使用各自的常规路径。文件名中的 `cover-branch` 指四路残差合并，目标验证沿单条链进行。
