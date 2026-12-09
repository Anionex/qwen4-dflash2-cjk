# Qwen4 DFlash2 CJK

[![Weights](https://img.shields.io/badge/Hugging%20Face-Weights-F4C95D?style=flat-square)](https://huggingface.co/Anionex/Qwen4-35B-A3B-DFlash2-CJK)
[![Technical report](https://img.shields.io/badge/Technical%20Report-PDF-8B283C?style=flat-square)](report/REPORT.pdf)
[![Measurements](https://img.shields.io/badge/Evaluation-Raw%20Results-186865?style=flat-square)](evidence/)
[![License](https://img.shields.io/badge/License-Apache%202.0-34445B?style=flat-square)](LICENSE)

**一个面向中文的 Qwen4 投机解码草稿，以及一套可以单独启用的 Blackwell 推理优化。** 790 MB 的 BF16 草稿一次并行提出七个后续 token，由冻结的 Qwen4-35B-A3B 验证。权重可以独立使用；服务器另附单请求贪心引擎，Apple Silicon 使用现有 Hybrid Q4。

## 研究亮点

- **从真实请求选权重。** 用冻结教师生成五组数据，把中文、日语、韩语、英语和代码按回答 token 配平。比较两套公开初始化和最长 32K 的训练上下文；28 个候选在同一套 98 题验证集上完成实机比较。胜者 MixEarly 结合全词表监督和偏重前两步的训练。[候选排名](evidence/online/selection.json) · [训练与数据](docs/reproduce.md)
- **把引擎收益单独量出来。** 比较四行与八行的动态验证、短请求的真实分支树、草稿词表和 GDN 状态更新。用于正式验收的配置保留线性八行验证，缩小草稿候选搜索，并改进稀疏注意力和残差合并。中文验证子集上，同一权重从 186.05 提高到 208.52 token/s。这里是调参用的 29 题、每题三次。[引擎筛选](evidence/engine/screen.json) · [实现与使用](docs/engine-study.md)
- **公开能复算的分母。** 每次请求保留计时、输出 token、验证次数和结束原因，按语种、任务及上下文分别报告。论文还记录了分块预填充、目标模型数值差异，以及没能提高整机吞吐的尝试。[技术报告 Markdown](report/REPORT.md) · [研究笔记](docs/research-notes.md)

## 运行

在 Linux 单卡 Blackwell 环境，从本仓库或解压后的 `reproduction.zip` 根目录执行。安装命令需要 CUDA 13 与项目指定的 Python 和 uv，完整版本见[复现说明](docs/reproduce.md)。

```bash
env -u SGLANG_SRC bash scripts/setup.sh --inference
HF_HUB_OFFLINE=0 env/train/bin/hf download Anionex/Qwen4-35B-A3B-DFlash2-CJK \
  model.safetensors config.json candidate.lock.json --revision d4ce890a05d102b848d33585e4a2747510a419b1 --local-dir models/cjk
cmp evidence/release/candidate.lock.json models/cjk/candidate.lock.json
bash scripts/infer.sh '请用两句话解释海边为什么会涨潮和退潮。'
```

默认命令使用对照评测的普通引擎。开启[优化引擎](docs/engine-study.md)须使用经过实测的 GPU 与单并发贪心设置。Mac 复测使用[独立的 Hybrid Q4 协议](scripts/mac_protocol.md)。两端的教师量化、内核和题库不同，速度不能直接相除。

## 模型和材料

草稿沿用 [IncoAI 初始权重](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) 的结构。主模型使用 [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)，另行下载。草稿从主模型取得词嵌入、输出头和五层特征，不能独立完成对话。

| 材料 | 入口 |
| --- | --- |
| 权重、配置、校验值 | [Hugging Face](https://huggingface.co/Anionex/Qwen4-35B-A3B-DFlash2-CJK) · [GitHub Release](https://github.com/Anionex/qwen4-dflash2-cjk/releases/tag/v1.0.0) |
| 模型与引擎版本 | [模型锁](configs/models.lock.json) · [核心依赖](configs/requirements-linux.txt) |
| 数据与评测 | [题库、重建与许可](data/README.md) · [比较协议](docs/experiment.md) · [公开对照筛选](docs/comparison.md) |
| 论文与制图 | [LaTeX](report/REPORT.tex) · [图表与构建方法](report/README.md) |
| 归属与许可 | [NOTICE](NOTICE) · [Apache 2.0](LICENSE) |
