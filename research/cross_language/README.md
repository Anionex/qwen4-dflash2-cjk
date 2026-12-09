# 中英输入和输出语言交叉诊断

独立研究目录。所有请求来自 [48 对原创场景](scenes.tsv)，采用[预先确定的设计](protocol.md)。研究使用已冻结的教师与未微调的 IncoAI，关闭思考。没有调用训练、修改权重或读取验收集的步骤。

## 已保存证据的复算

从本项目根目录运行。已有诊断目录中保存两个采集批次、程序记录、完整位置特征和回放结果。只重算统计时需要每个批次的 JSON 及 JSONL 文件，无需访问 GPU。完整核验还需要 records 和 taps 两个目录。分词使用已校验的教师 tiktoken.model。

```bash
d=.run/analysis/cross-v1
s=research/cross_language
.venv/bin/python -B "$s/design.py" "$d"
.venv/bin/python -B "$s/audit.py" "$d" main01 repeat01
.venv/bin/python -B "$s/analyze.py" "$d"
.venv/bin/python -B "$s/figure.py" "$d/results.json"
```

[records.py](records.py) 验证逐轮位置、前三类错误计数、真实候选、贪心前缀和数据摘要。[statistics_cross.py](statistics_cross.py) 计算等权分组、自助重采样区间与置信度标准化。[analyze.py](analyze.py) 另做相同场景匹配、重复请求比较和语言偏离敏感性分析。绘图保留 SVG，检测到 rsvg-convert 时输出 PNG。

## 隔离复现采集

使用已配置好本项目锁定版本的 Linux 单卡工作区。诊断依赖 scripts/env.sh、src/sglang-eval、src/SpecForge、models/teacher、models/incoai 和 work/bindings.safetensors。固定运行参数见 [runtime.json](runtime.json)。需要先从已验证教师权重导出绑定表。已有文件的 SHA-256 由 [replay.py](replay.py) 校验。

以下命令用于一个新的空目录。已有实验不应原地覆盖。采集时主存固定页存放 PLE 查找表，TP1，BF16 激活与缓存，NVFP4 教师原始量化，宽度 8，完整预填充，按自然结束或 128 个输出 token 停止。引擎内的额外同步只用于记录分数，禁止把其运行时间并入测速。

```bash
set -eo pipefail
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
s=research/cross_language
d=work/cross-language-v1
test ! -e "$d"
mkdir -p "$d"/{logs,src}
cp "$s"/{capture.py,design.py,scenes.tsv,protocol.md,runtime.json,replay.py,selector_order.py} "$d/src/"
python -B "$s/design.py" "$d/src"
export PYTHONPATH="$PWD/$d/src:$PYTHONPATH"
export SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1
for spec in main repeat; do
  timeout --signal=TERM --kill-after=60 5400 python -u "$d/src/capture.py" \
    --server "$d/src/runtime.json" --prompts "$d/src/$spec.jsonl" \
    --out "$d/${spec}01" --cap 128 > "$d/logs/$spec.log" 2>&1
done
timeout 1200 python -u "$d/src/replay.py" "$d/main01" "$d/repeat01"
timeout 1200 python -u "$d/src/selector_order.py" "$d/main01" "$d/repeat01"
```

本次采集使用 [run.sh](run.sh)、[finish.sh](finish.sh) 和 [order.sh](order.sh) 在持久会话中按同样的依赖顺序运行。启动脚本中的 .target-verified.json 是先前同一模型文件的身份缓存，复现时直接使用上述 capture.py 命令即可完成重新校验。复算目录顶层另放置 src 中的 main.jsonl、repeat.jsonl、runtime.json。

### 口径

- 所有量均来自真实验证路径，除非字段明确标记为 uniform 或离线重排。每个验证块有一个已知锚点和七个提议。保留首错及之前的正确位置，完全命中后单独记录教师的第八个输出。按可见长度裁剪，首个预填充词不进入草稿命中统计。
- 教师分数取自实际执行验证的 logits。原始草稿全词表分数由现场草稿隐藏状态和共享词表头重新计算，逐位验证前 16 个分数与实际入围者相符。选择器只在这 16 项上定义条件分布。温度 1 仅用于概率统计。
- draft_rank 为高于正确项的数量加一，rank_end 是并列名次的末位。是否入围直接取自运行中的候选 ID，不从排名推断。selector_overlap 对未入围的词使用零概率。kl 是教师相对于选择器前草稿的全词表 KL，单位为 nat。
- 统计第一提议时，教师在该前缀上选出的真实 ID 决定文字类型。中文检查汉字，英文检查拉丁字母。novel 仅表示提示与此前回答没有出现过同一 ID。输入与输出跨语言时，这一条件会选择不同种类的词，因此另报所有文字、仅按回答判重和首 64 个位置等口径。
- 首位命中率按真实起点计算。单独的 uniform 回放通过 SpecForge 在每个可对齐前缀上预测第一位。离线重排固定实际候选集合并比较调整前后排名，运行中的真实命中与入围始终作为主结果。
- 统计以场景为重采样单位，每次连同四组和两项自然任务一起抽取。自然任务汇总给改写和续写、两种输入语言各一半权重。重复实验重排了 16 个既有场景，不能当成额外的独立题目。按题目场景保留未遵循语言指令的请求，并另做移除相关场景的分析。
