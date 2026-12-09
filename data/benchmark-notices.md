# 公开测速题的来源与署名

[数据锁](public_sources.json)记录七个 Hugging Face 版本、文件路径、字节数和 SHA-256。下表链接到锁定提交的数据卡。表内仅列本项目使用的部分，题号及[重建脚本](../scripts/data_public.py)决定实际取样。测速使用单轮自定义提示，未使用上游参考答案或裁判评分。

| 固定数据卡 | 署名与权利来源 | 本地处理 |
| --- | --- | --- |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/blob/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/README.md) | OpenAI，Mark Chen 等，[Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)。[原仓库](https://github.com/openai/human-eval)与数据卡标注 MIT，版权及许可见 [MIT-HumanEval.txt](licenses/MIT-HumanEval.txt)。 | 在 Python 函数提示前加仅返回完整源码的要求。 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) | OpenAI，Karl Cobbe 等，[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)。[原仓库](https://github.com/openai/grade-school-math)与数据卡标注 MIT，见 [MIT-GSM8K.txt](licenses/MIT-GSM8K.txt)。 | 取 main 的英文题干，附解题和计算要求。 |
| [MGSM](https://huggingface.co/datasets/juletxara/mgsm/blob/b2f13d426afe3be8d69a7e739b36724db8b66bbc/README.md) | Freda Shi 等，[Language Models are Multilingual Chain-of-Thought Reasoners](https://arxiv.org/abs/2210.03057)，juletxara 整理。Google Research 的 [MGSM 目录许可](https://github.com/google-research/url-nlp/blob/main/mgsm/LICENSE)为 CC BY 4.0。所用镜像标注 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，卡片正文提到的 MIT 针对 GSM8K 原题。 | 中日译本附相应语言的解题要求，按英文母题与 GSM8K 去重。 |
| [MMMLU](https://huggingface.co/datasets/openai/MMMLU/blob/325a01dc3e173cac1578df94120499aaca2e2504/README.md) | OpenAI 委托专业译者翻译 MMLU，数据卡标注 MIT。[原 MMLU 仓库](https://github.com/hendrycks/test)的 [MIT 声明](licenses/MIT-MMLU.txt)署名 Dan Hendrycks。Hendrycks 等在[论文第 3 节](https://arxiv.org/pdf/2009.03300#page=3)说明题目采自公开练习题、课程及图书配套材料。原题逐项再授权范围未核实。 | 取中日韩小学数学，按 A–D 排列选项，附解题要求。按原学科和行号隔离译本。 |
| [KMMLU](https://huggingface.co/datasets/HAERAE-HUB/KMMLU/blob/d61b3f19e552c576bf5960dd24289763edc36a88/README.md) | HAERAE，Guijin Son 等，[KMMLU](https://arxiv.org/abs/2402.11548)。题目来自韩国本土考试，数据卡标注 [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/)。 | 数学题排版后附韩语解题要求。此类改写题面仅在本地构造。 |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/4bb6404fdc6cacfda99d4ac4205087b89d32030c/README.md) | Google Research，Jacob Austin 等，[Program Synthesis with Large Language Models](https://arxiv.org/abs/2108.07732)。[数据来源](https://github.com/google-research/google-research/tree/master/mbpp)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。 | 取 full/validation 的文字要求，另要求 Python 实现和两个断言。 |
| [MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts/blob/e3a795c5e9a82ee40611c416b8a7786c73198991/README.md) | LMSYS，Lianmin Zheng 等，[论文第 2.2 节](https://arxiv.org/pdf/2306.05685#page=3)说明团队人工设计八类共 80 道多轮题。HuggingFaceH4 整理字段。所用镜像与 [FastChat](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) 均标注 [Apache-2.0](licenses/Apache-2.0.txt)。数据卡未逐项列明题内外部引文的权利归属。 | 只取 writing 首轮，未使用 Arena 用户对话、模型答案或人工偏好数据。 |

## FLORES-200 独立续写诊断

Meta AI 的 NLLB 团队发布了 [FLORES-200](https://huggingface.co/datasets/facebook/flores)，沿用 FLORES-101 的工作。[官方语料包](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz)适用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。原始逐句来源在包内的 `metadata_devtest.tsv`。我们按原顺序取前 100 个句子 ID 对应的英文、简体中文、繁体中文、日文与韩文，在本地附上 [ahlag 的续写指令](https://github.com/ahlag/spec-decode-cjk/blob/ad9859b5cf7e2f5a96664ad1714443c7933c4639/accept.py)。输入句子保持原样，任务从翻译改为同语言续写。公开文件仅包含[版本与摘要](../evidence/flores200/commitment.json)、测量、输出语言标签及计数。该面板与训练、选型、最终验收分离。

## 发布范围

发布包通过锁文件、题号和脚本复原第三方输入。完整题面、拼接后的测试 JSONL 及可解码的第三方题目回答留在本地。回答可能长段复述输入，单靠移除输入 token 无法防止复述。[回显审计](../scripts/echo_audit.py)只统计匹配长度和比例。[发布导出器](../scripts/export_engine_study.py)用每题独立的随机符号保留输出间的相等关系，另存原输出摘要、长度及逐请求时延。符号不对应原词表，重复模式和摘要仍可用于核验已知答案。请按每份记录的编码标记解释字段。

若另行分发上游内容，MIT 副本须保留相应版权与许可声明。CC 许可要求署名、链接许可并说明改动，BY-SA 要求共享改编时沿用相同或兼容许可，BY-ND 禁止分发改编材料。Apache-2.0 的再分发条款见第 4 节。各上游声明适用于授权方有权许可的部分，项目代码许可不覆盖外部题目。
