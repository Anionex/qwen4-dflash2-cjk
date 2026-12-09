# 提示数据与复现

正式发布在初始分区之外单独保留 120 个扩展验证输入，并从未使用的题库与公开源组生成独立测试面板。见[划分收据](independent-acceptance.json)、[3,545 条训练记录的来源索引](../evidence/capacity/tiled-sources.jsonl)与[重建步骤](../docs/tiled-reproduction.md)。

本目录记录供教师采样和解码测速使用的提示。文件行数描述候选池，实际训练语言占比按通过审计且进入训练的助手输出 token 统计。应结合具体跑次的审计清单和训练步骤记录判断用量。

## 数据分区

| 分区 | 条数 | Qwen4 输入 token 范围 | 目的 |
| --- | ---: | ---: | --- |
| `train.jsonl` | 10,154 | 27–721 | 中日韩英与代码的短输入候选池 |
| `smoke.jsonl` | 16 | 56–88 | 短训练池子集，覆盖五组 |
| `train_medium.jsonl` | 800 | 6,438–12,150 | 多段记录检索、分析、写作与代码 |
| `train_long.jsonl` | 500 | 18,684–26,606 | 同类任务的长上下文输入 |
| `validation.jsonl` | 50 | 48–1,158 | 原创短验证题 |
| `validation_long.jsonl` | 20 | 6,816–25,527 | 两个长桶，每桶每语言各 2 条 |
| `validation_public.jsonl` | 28 | 50–151 | 公开来源测速验证子集 |
| `test.jsonl` | 100 | 47–1,978 | 原创短测试题，中文 40 题，另四组各 15 题 |
| `test_long.jsonl` | 20 | 6,629–25,534 | 两个长桶，每桶每语言各 2 条 |
| `test_public.jsonl` | 80 | 45–326 | 公开来源测速测试子集，80 个独立题组 |

运行前以测试文件的 SHA-256 固定内容。训练只使用 `train*.jsonl` 和其中的 smoke 子集，选择候选只看验证集，测试集留给冻结后的验收。两个 `probe32k*.jsonl` 用于检查引擎上下文容量，分别是同一个合成目录的两种长度，均不进入训练或验收。`probe32k_safe.jsonl` 的完整输入为 32,636 token，加 128 个输出后还余 4 个位置。

[全量校验记录](verified.json)包括样本数、长度、语言和 SHA-256。共检查 11,754 个不同的输入 token 流，已将 smoke 作为训练子集计一次，两个探针独立计数。使用 [模型锁文件](../configs/models.lock.json)中的教师版本及 [common.prompt_ids](../scripts/common.py)，在单用户消息上调用聊天模板，关闭思考，加入生成前缀。字符串 ID 为 UTF-8 题面 SHA-256 的前 20 个十六进制字符。`prompt_sha256` 为完整输入的有符号小端 int64 序列 SHA-256。

## 一键重建

在项目根目录使用带有教师分词依赖的 Python 3.12 环境。实测分词环境含 transformers 5.19.0、tiktoken 0.14.0 和 xgrammar 0.2.9。数据构建另需 `curl`、PyArrow 和 OpenCC。命令中的 `models/teacher` 指向项目已核验的教师目录。构建只加载分词文件，无需推理 GPU。

```sh
PY=${PY:-env/train/bin/python}
uv pip install --python "$PY" pyarrow==26.0.1 opencc-python-reimplemented==0.1.7
"$PY" scripts/data_reproduce.py --teacher models/teacher --out .run/data/reproduced
"$PY" -m unittest discover -s tests -p 'test_data*.py' -v
```

[重建入口](../scripts/data_reproduce.py)需要发行包中的原创短测试题 `data/test.jsonl` 和公开基准题号 `data/public_ids.json`。开发快照缺少这两份文件时，可用 `--test` 和 `--ids` 指向单独保存的原件。按固定提交和文件 SHA-256 下载或复用缓存后，程序在 `.run/data/reproduced/` 保存训练、验证和探针，在其 `sealed/` 子目录单独保存测试和题号。题面、分词、长度、来源索引和清单全部匹配后才写入 `verified.json`。训练端只需[七份非测试输入](../docs/reproduce.md#4-从固定来源重建提示)。

## 短训练提示的来源

[固定来源](sources.json)记录各文件的提交、路径、字节数、SHA-256 和许可。[构建清单](manifest.json)记录保留与拒收统计。重建后的第三方训练提示中，`source_row` 为对应 Parquet 文件中从 0 开始的行号。仅保留用户提示，剥离首尾空白，中文用 OpenCC `t2s` 转简体，代码提示追加完整实现和仅输出源码的要求。原数据集的参考回答不进入训练。

| 来源和贡献者 | 条数 | 上游标注许可 | 取样规则 |
| --- | ---: | --- | --- |
| [Cohere Labs Aya Dataset，Singh 等](https://huggingface.co/datasets/CohereLabs/aya_dataset/tree/f9ea04583f02a8f86404ff6c58bf75fe637df8a2) | 2,685 | [Apache-2.0](licenses/Apache-2.0.txt) | train 中的 `original-annotations` |
| [OpenAssistant OASST2，LAION 和社区贡献者](https://huggingface.co/datasets/OpenAssistant/oasst2/tree/179dd21fc55192153d94adb0e0ce8f69e222bf75) | 354 | [Apache-2.0](licenses/Apache-2.0.txt) | 通过审核的根提示，按质量、隐私和内容标签筛选 |
| [NVIDIA OpenCodeInstruct，Ahmad 等](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d) | 1,450 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 第一分片，`average_test_score` 为 1，保留常规算法题 |
| [maywell 和 koVast 贡献者](https://huggingface.co/datasets/maywell/koVast/tree/b0704da17669a3f32b5f11bb11c5b27620d27677) | 1,400 | [MIT](licenses/MIT-koVast.txt) | 第一分片，韩语用户首轮 |
| [TWLLM-Data，Yen-Ting Lin、Yun-Nung Chen 等](https://huggingface.co/datasets/yentinglin/twllm-data/tree/027f9f20c0d80d3695e1477c874ca9f102eccb68) | 4,249 | [Apache-2.0](licenses/Apache-2.0.txt) | `20250216` 版本，只取 `twllm-synthetic` 的首轮 |
| [本项目原创 smoke](../scripts/prompts_smoke.py) | 16 | 项目许可 | 固定取样，作为端到端检查输入 |

可参阅 [Aya Dataset](https://arxiv.org/abs/2402.06619)、[OpenAssistant Conversations](https://arxiv.org/abs/2304.07327)、[OpenCodeInstruct](https://arxiv.org/abs/2504.04030) 与 [Taiwan LLM](https://arxiv.org/abs/2311.17487)。各来源保留其自身许可。仓库用锁文件和脚本复原训练池，未随代码另行分发第三方训练题库。

## 隔离与去重

- 原创短验证、测试与 smoke 三套来源先固定，再筛选公开训练提示。短输入先做 NFKC、大小写折叠、连续数字归一化并保留字母和数字。完全相同者拒收。字符四元组 Jaccard 达到 0.60 时视为近重复，较短一侧至少有 16 个四元组时，覆盖率达到 0.86 也拒收。另限制常见前缀，筛除敏感主题、疑似个人信息和语言不符的短训练项。规则见 [prompts_filter.py](../scripts/prompts_filter.py)。
- [长输入生成器](../scripts/data_long.py)使用独立种子、场所、主题、字段格式与任务模板，生成结构化记录、文档和代码日志。对去掉记录编号后的内容做散列，跨分区不允许同一条记录复用。任意两题共享的记录达到较小题库的 20% 时拒收。长输入均为合成文档，适合控制长度和检索位置，不能据此推断自由文本长对话的速度。
- 公开补充集另做同源组隔离。选定后，用原问题、包装后的问题及 MGSM 对应英文文本对所有既有长短分区和探针进行精确与近重复检查。此步骤仅检查污染并在冲突时停止。脚本不依据测试答案或模型表现调整选题。文本规则只能检测部分同义改写，也不能排除教师预训练时接触过公开基准。

## 公开测速子集

[基准锁文件](public_sources.json)固定七个来源共 17 个文件，[清单](public_manifest.json)列出各组数量和题面哈希。[选题脚本](../scripts/data_public.py)按固定种子和题号的 SHA-256 在预定分层内排序，经内容筛查、去重和输入长度检查后取足配额。第三方题面只在本地重建。发行包提供来源、题号、重建代码与计时记录。`work/acceptance/test.jsonl` 是包含改写后 KMMLU 题面的 200 题组合文件，请勿用它替换发行包的 100 题原创文件 `data/test.jsonl`。

| 上游来源 | 上游标注许可 | 验证 | 封存测试 |
| --- | --- | --- | --- |
| [MGSM，Shi 等，juletxara 整理](https://huggingface.co/datasets/juletxara/mgsm) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | train 中 7 中、5 日 | test 中 18 中、10 日 |
| [GSM8K，OpenAI](https://huggingface.co/datasets/openai/gsm8k) | MIT | main/train 中 6 英 | main/test 中 8 英 |
| [MMMLU，OpenAI](https://huggingface.co/datasets/openai/MMMLU) | MIT | 无 | 小学数学 10 中、4 日、8 韩 |
| [KMMLU，HAERAE](https://huggingface.co/datasets/HAERAE-HUB/KMMLU) | [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) | 数学 dev 中 5 韩 | 数学 test 中 6 韩 |
| [MT-Bench，LMSYS，HuggingFaceH4 整理](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) | Apache-2.0 | 无 | 写作首轮 4 英 |
| [MBPP，Google Research](https://huggingface.co/datasets/google-research-datasets/mbpp) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | full/validation 中 5 题 | 无 |
| [HumanEval，OpenAI](https://huggingface.co/datasets/openai/openai_humaneval) | MIT | 无 | test 中 12 题 |

MGSM 按英文原题对应到 GSM8K，选英文题时排除同分区 MGSM 的英文原题。MMMLU 按学科和原题号成组。MGSM 训练示例只有 8 个英文母题，因此验证集有 4 个母题保留了中日两个译本，共 28 题、24 个同源组。测试集的 80 个组互异，均与验证隔离。

数学题额外要求用相应语言简要解释计算并给出答案，编程题要求返回 Python 源码，MT-Bench 只取首轮。计时使用自定义零样本子集，按实际输出长度统计，允许提前 EOS。结果只适用于所测任务与运行配置。该协议不计算官方准确率、通过率或多轮偏好分。

[初步导出](../scripts/bench_report.py)只移除 `input_ids`。正式发布再用[等价类编码](../scripts/export_engine_study.py)处理第三方基准和长文，移除题面，并把原始 `output_ids` 替换为每道题内一致的编号。回答可能复述题面。发布前用 [echo_audit.py](../scripts/echo_audit.py) 的 `--public-only` 检查私有原始记录，按来源许可复核命中片段。默认阈值为连续 16 个 token，短片段和改写可能漏检。

[Mac 预检](../evidence/mac-preflight/)保留[五道预检题](../scripts/mac_pilot.jsonl)的输入和输出 token 序列。[Mac 正式验收包](../scripts/mac_release.md)保留计时、计数、摘要和差异记录，省略输入及输出 token 序列。

## 教师输出审计与抽取

教师原始记录逐条保留 `id,lang,scenario,prompt,prompt_ids,output_ids,text` 等字段，单独保存。完成[首轮生成](../docs/reproduce.md#5-生成审计和采集)后，以下命令从训练回答中选择最多 100,000 个有效监督 token。每个 `--prompts` 指定一份允许进入本次抽取的训练提示，验证和封存文件须分别处理。

```sh
PY=${PY:-env/train/bin/python}
"$PY" scripts/data_audit.py work/pilot/generated/raw.jsonl \
  --prompts work/pilot/prompts/training.jsonl \
  --teacher models/teacher --tokens 100000 --mix 60,10,10,10,10 --bucket-mix 60,25,15 \
  --out work/recheck/audit-c
```

- `--teacher` 使用锁定分词器重算输入 token，核对生成 token 解码文本及记录中的教师版本。省略时使用标准库检查字段、分区、词表和可用的输入指纹。`--audit-only` 只写审计记录与汇总。
- [审计器](../scripts/data_audit.py)分别记录全流、可见回答和已标记思考段的语言。规则结合汉字、假名、谚文、英语常用词及代码语法。无法判定的极短或混合语言输出会标为 `unknown`。它不评判答案正确性。错语种、重复 ID、重复文本、上下文溢出、草稿掩码、未闭合思考和短于下限的样本均不会被选入。
- 语言顺序为 `zh,ja,ko,en,code`。长度按完整 `len(prompt_ids) + len(output_ids)` 计入 1–4,096、4,097–16,384 或 16,385–32,768 三个区间。配额仅按 `len(output_ids)` 计算。指定双配比时以两个边际的乘积确定各格目标，保留整条回答，交错输出。短输入实验可使用 `--bucket-mix 100,0,0`。
- 小预算下优先覆盖所有启用的语言与长度组合。若缺格或预算不足以每格保留一条，命令以非零状态退出。素材不足会收缩共同预算，整条抽样会产生舍入差。检查 `summary.json` 的 `cells`、`available_shortfall`、`realized_mix` 和 `realized_bucket_mix`，同时保留 `audit.jsonl`、`selected.jsonl` 及独立的原始教师记录。训练阶段按实际取样访问次数另计监督 token。
