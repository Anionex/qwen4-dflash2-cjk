# 单请求贪心解码实验

三个实验都以固定的 SGLang `3d4f0658d19e0db14c20b03f120ba74be814f361` 为起点，先应用 [DMTP](../patches/dmtp-55468.md) 和 [QSA 环形缓存](../patches/qsa-55678.md) 补丁。[独立启动器](../scripts/engine_variant.py) 核验原树、临时应用增量、检查改动清单与前后哈希，再加载引擎。每组使用独立输出目录。只运行验证集，TP 1、并发 1、贪心、宽 8，自然 EOS 或 128 个输出 token。默认取原混排验证集的 29 道中文题各三轮，`--all-languages` 可复核 98 题。

| 单独启用的实验 | 可观察的变化 | 必须核对的证据 |
| --- | --- | --- |
| [QSA8](../patches/sglang-hotpath-qsa8.patch) | 在完整八行链上合并 KV 写入、选中位置展开、计数和收集。沿用原 TRT-LLM 注意力。 | 下述探针完成全部比较，服务日志出现 `Q4_HOTPATH_QSA8 fused rows=8`。 |
| [草稿词表](../patches/sglang-hotpath-head.patch) | 仅缩小草稿候选搜索范围。保留 BF16 源权重，对选出的 16 个候选先恢复全局 ID，再查原选择器。教师仍投影完整词表。 | 服务日志出现 `Q4_HOTPATH_VOCAB active rows=65536` 和文件哈希。提议改变，需要重新测 AL、速度和逐位置正确性。 |
| [HC8](../patches/sglang-hotpath-hc8.patch) | 在 8 行、4 路、2048 维的残差混合中，将 32 个 FP32 分片的原子加法改为固定顺序归约，保留中间的 BF16 舍入。 | 服务日志出现 `Q4_HOTPATH_HC8 split tile=`。目标模型加法顺序改变，按独立数值路径比较两份草稿。 |

## 合成探针

在已配置的 GPU 环境运行，无需加载模型或题面。每个脚本只读取固定源文件，HC8 和草稿词表探针会临时应用相应补丁。脚本按 CUDA 事件计时，不能用内核耗时代替端到端吞吐。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
python scripts/hotpath_qsa.py --out work/hotpath/qsa8-graph.json
python scripts/hotpath_probe.py head --out work/hotpath/head-probe.json
python scripts/hotpath_probe.py hc8 --out work/hotpath/hc8-probe.json
```

[QSA 探针](../scripts/hotpath_qsa.py) 让同一张 CUDA 图重放 28 种前缀。前九次模拟连续提交 1 至 8 行、覆盖拒绝尾部，其余覆盖 64 行页、2048 个选中 token 和 32K 上下文边界。新 KV 与缓存来自不同地址，对照组显式写入后调用原展开、计数和收集算子。逐位核对完整缓存、计数、可见页、页尾补零与 TRT-LLM 输出。融合缓冲区预置 NaN，以检测消费端越界读取。微基准以两次 `index_copy_` 模拟原缓存写入。`--skip-attention` 仅用于定位失败。探针没有运行索引打分、GDN 或完整生成。

[HC 和草稿词表探针](../scripts/hotpath_probe.py) 交替正反序计时六轮。HC 使用 24 组不同权重，记录四档输入下相对原实现及独立 FP32 算式的误差和原实现重复差异。上投影列块可选 8、16、32。词表探针检查 BF16 行复制和局部到全局词表 ID 的映射，只计矩阵乘与 top-16。

## 独立复测

先清除上轮可选变量，基准和实验使用相同的其他运行时设置。以下示例中的 HC 列块 16 可按合成探针结果更换。每种设置均须同法复测 IncoAI，使用 `--mode incoai --draft models/incoai`。只将同一设置内两份草稿的差异计为权重收益。

```bash
unset SGLANG_Q4_HOTPATH_QSA8 SGLANG_Q4_HOTPATH_HC8 SGLANG_Q4_HOTPATH_VOCAB SGLANG_Q4_HOTPATH_VOCAB_SHA256
python scripts/engine_variant.py --out work/hotpath/control
SGLANG_Q4_HOTPATH_QSA8=strict python scripts/engine_variant.py \
  --patch hotpath-qsa8 --out work/hotpath/qsa8
SGLANG_Q4_HOTPATH_HC8=16 python scripts/engine_variant.py \
  --patch hotpath-hc8 --out work/hotpath/hc8-16
SGLANG_Q4_HOTPATH_VOCAB="$PWD/patches/sglang-hotpath-vocab65536.json" \
SGLANG_Q4_HOTPATH_VOCAB_SHA256=6087f2d0b02f0173d64bb8b1dab2f44c6b4c41b91ed4c407876cfe9c5a1a406a \
  python scripts/engine_variant.py --patch hotpath-head --out work/hotpath/head
```

QSA8 开关 `0` 保持原实现。`1` 允许不兼容时回退并打印标记。`strict` 在八行目标验证进入该分支但不满足条件时终止。仅允许单请求、单链、BF16、2 个 KV 头、16 个查询头、每头 256 维、压缩比 4、512 个候选块且待压缩环容量够用。融合内核按行长减去行内偏移恢复共享前缀位置。早于前缀的 KV 按页表读取，本次块内的 KV 直接从输入行读取。压缩索引与 GDN 提交逻辑维持原状。HC8 设为 `0` 或取消词表变量可分别关闭对应实验。

## 草稿词表来源

[已发布词表](../patches/sglang-hotpath-vocab65536.json) 含排序后的所有 ID、按小端 int64 序列计算的 SHA-256，以及训练索引和生成日志哈希。[生成器](../scripts/hotpath_vocab.py) 只统计训练 C 索引指定的 1,778 个唯一回答，逐条核对教师版本、输入散列和长度。598,834 个回答 token 覆盖 42,742 个不同 ID。预留两个停止符后，按回答频次从高到低选取，平频按 ID 升序，剩余位置按原词表 ID 从小到大补齐。训练覆盖率不能预测验证覆盖率。

有原始训练账本时可执行 `python -B -S scripts/hotpath_vocab.py --scale work/scale --verify --out patches/sglang-hotpath-vocab65536.json` 逐字节重建。仅复测时直接使用已发布词表。设置 `SGLANG_EVAL_SOURCE` 指向固定评测源码，执行 `python -B -m unittest discover -s tests -p test_hotpath.py -v` 复核 CPU 逻辑和补丁清单。
