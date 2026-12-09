# 宽 8 验证的内核诊断

三个可选实验复用[原评测引擎与启动器](hotpath.md)。固定 SGLang `3d4f0658d19e0db14c20b03f120ba74be814f361`，先应用采集、DMTP 与 QSA 环形缓存补丁。在独立副本运行，所有新开关默认关闭，设置为 `0` 也会关闭。以下 CUDA 探针使用合成张量，无需加载教师、草稿或题面。

## 时间线

[Nsight 内核汇总](../evidence/engine/profile/kernels.csv)中，`_gemv_kernel` 占累计内核时间的 11.5%，HC 混合占 7.9%，门控归一化占 6.8%。相邻内核可通过 CUDA Programmatic Dependent Launch 提前启动，直接相加会重复计算等待时间。[导出的前 5,000 条记录](../evidence/engine/profile/window.csv)中，同一 CUDA 流上的相邻调用如下。时间单位为微秒。

| 生产者 → 消费者 | 对数 | 消费者时长均值 | 与生产者重叠 | 消费者独占的尾部 |
| --- | ---: | ---: | ---: | ---: |
| 卷积 → GDN | 56 | 30.080 | 2.611 | 27.469 |
| GDN → 门控归一化 | 56 | 28.583 | 27.146 | 1.438 |
| QSA 注意力 → 门控 | 18 | 9.607 | 8.460 | 1.147 |

尾部按消费者时长减去两段时间的交集计算，排除启动间隔。其他流也可能执行内核。该窗口用于选择优化对象，端到端收益要在同一请求配置下实测。用 [profile_tables.py](../scripts/profile_tables.py) 复算，默认只输出 GDN 后的归一化。提供 `--sqlite FILE --dir DIR` 可从 Nsight SQLite 导出新的 launch.csv 和 window.csv。

```bash
python -B -S scripts/profile_tables.py --all-pairs
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
export SGLANG_EVAL_SOURCE="$SGLANG_SRC"
python -B -m unittest discover -s tests -p 'test_hotpath*.py' -v
python scripts/hotpath_gdn.py --out work/hotpath/gdn8.json
python scripts/hotpath_gemv.py --out work/hotpath/gemv8.json
python scripts/hotpath_combine.py --out work/hotpath/combine8.json
```

## 选择与复测

每个探针核对原代码、依赖和补丁 SHA-256，使用未改动的评测引擎作对照。预热后捕获 CUDA 图，六轮交替正反序计时，记录每个算子的中位数与各轮微秒数。数据类型、非有限数和各浮点字的比特均参与核对，包括正负零。执行下列实验时，按表中字段读取选项，每次只启用一项，并检查服务日志中相应的 `[q4-hotpath]` 标记。选择值为 `stock` 或 `0` 时跳过该实验。

| 探针与补丁 | JSON 字段 | 环境变量 | 启动器参数 |
| --- | --- | --- | --- |
| [GDN 与归一化](../scripts/hotpath_gdn.py) · [补丁](../patches/sglang-hotpath-gdn8.patch) | `fastest_exact` | `SGLANG_Q4_HOTPATH_GDN8` | `--patch hotpath-gdn8` |
| [八行 BF16 投影](../scripts/hotpath_gemv.py) · [补丁](../patches/sglang-hotpath-gemv8.patch) | `plan` | `SGLANG_Q4_HOTPATH_GEMV8` | `--patch hotpath-gemv8` |
| [HC 残差合并](../scripts/hotpath_combine.py) · [补丁](../patches/sglang-hotpath-combine8.patch) | `selected` | `SGLANG_Q4_HOTPATH_COMBINE8` | `--patch hotpath-combine8` |

- GDN 只覆盖 SM120 单请求、8 行线性验证、16 个 K 头和 32 个 V 头、每头 128 维、FP32 状态和三元组缓存。比较 V 分块宽度 2、4、8、16，后缀 `f` 显式使用一次 FMA 更新。原实现在 Blackwell 上已提示窄块可能改变舍入。探针按实际 256 个 warp 的布局连跑原门控归一化，另做仅关闭其 PDL 的对照。在有效长度 8、5、1、0 和不同输入尺度下核对输出、归一化、逆标准差、u/k/g、填充、空闲槽和输入状态。只从逐位一致的组合与原内核中选最快项。计时不含前置卷积或提交后重建。
- GEMV 保留 256 列一段的 K 轴累加顺序，按 `N×K` 选择列分块、warp 数和流水级数。仅处理白名单内的连续 BF16 无偏置八行投影，完整词表与 FP32 输出不切换。每个形状默认轮换至少 192 MiB 的不同权重，五次更换输入，核对所有位置的 BF16 和首尾两组权重的 FP32 累加结果。只有运行结束的 JSON 才含 `plan`。日志中的形状表示实际命中的投影。
- HC 残差合并独立于 [HC 低秩混合](hotpath.md)。在临时目录中从锁定的 CUDA 头文件生成 JIT 特化。`branch` 按 token 和分支分派 256 线程块，保留原通道点积顺序。`split` 复用原两阶段算法，将每段的线程数设为 128，恰好覆盖 2,048 维分支的半行。六档输入逐位复测同图与原版输出。GEMV 和 HC 选择要求六轮中的至少五轮更快，且中位耗时下降至少 3%。

以下以 GDN 为例。换用其他补丁时同步更换环境变量、结果字段和输出目录。

```bash
tile=$(python -c 'import json; print(json.load(open("work/hotpath/gdn8.json"))["fastest_exact"])')
if [ "$tile" != stock ]; then
  SGLANG_Q4_HOTPATH_GDN8="$tile" python scripts/engine_variant.py \
    --patch hotpath-gdn8 --out work/hotpath/gdn8-candidate
  SGLANG_Q4_HOTPATH_GDN8="$tile" python scripts/engine_variant.py \
    --patch hotpath-gdn8 --mode incoai --draft models/incoai --out work/hotpath/gdn8-incoai
fi
```

合成样本通过后还要复核真实请求的相同前缀、接受数、状态回放与输出。使用相同优化分别评估候选与公开对照，单独报告引擎变化和权重差异。原子累加的 HC 低秩混合在重复调用间也可能存在末位差异。
