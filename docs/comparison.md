# Qwen4-35B-A3B 公开草稿对照范围

## 冻结前的更新

北京时间 2026-12-09 09:35:11，再用[相同的 11 个检索条件](../evidence/comparison/refresh.json)核查公开模型。精确检索命中 70 项，宽检索命中 2,322 项。与上次截止点重叠五分钟，登记 74 个更新的版本，其中 70 个模型名符合 Qwen4 35B 范围。按文件名筛选后，复核了[上传对象](../evidence/comparison/refresh-blobs.json)和[上游说明的版本与摘要](../evidence/comparison/refresh-sources.json)。

- QEngine 包的 `dflash2/model.safetensors` 与已测 RadixArk 原版文件哈希一致。
- 两个近期 DFlash2 命名结果分别是原版的 GGUF 转换和附带原版草稿的 Radiance 包。
- 另一个 MLX 包的 `mtp-drafter/config.json` 声明 `qwen4_exp_mtp` 和两位置块，不能作为同设置的八位置 DFlash2 对照。当前目标本身的 MTP 仍在主表中。

本轮没有发现需要新增的标准 BF16 草稿。可用 `python3 scripts/refresh_comparison.py --previous evidence/comparison/refresh.json --out work/next-scan.json` 重跑增量检索。命名、标签及匿名可见性都会影响覆盖范围。


截至北京时间 2026-12-09 07:11:58，[更新记录](../evidence/comparison/update.json)中的精确检索增至 69 项，宽检索增至 2,298 项。检查上次检索以后变动的 214 项，交叉检索模型名、标签和基础模型。补入两份标准草稿，均来自不同的目标模型。先按提交读取模型卡和文件元数据，再对完整的 BF16 文件做[独立检查](../evidence/comparison/standard-files.json)。两项分别与相同架构的基准逐张量核对了名称、数据类型和形状，且文件长度与哈希一致。

| 代号 | 固定版本 | 本次采用的部分 |
| --- | --- | --- |
| `heretic` | [Heretic DFlash2 ft2](https://huggingface.co/saddestmartiian/Qwen4-35B-A3B-Heretic-DFlash2-ft2/blob/650c7d8f63a7b8429e5cf061b7cf5958ab3a687b/README.md) | 81 个 BF16 张量，配置与 RadixArk 一致。上游采用 Heretic GPTQ NVFP4 的思考轨迹。本次只加载标准草稿，跳过 Basalt 专有打包文件。 |
| `dmtpft` | [Abliterated-v2 DMTP](https://huggingface.co/saddestmartiian/Qwen4-35B-A3B-Abliterated-v2-dmtp/blob/f43e4ad95b618b96ad521691174a220a6aa7699a/README.md) | 121 个 BF16 张量，配置与 Piggy12 DMTP 一致。沿用教师原有 MTP 首提议，跳过单独的 T1 覆盖权重。两个 DMTP 模式都要求原生工作进程记录预填充和验证证据。 |

[KO-DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3/blob/e162873176cdc01d5465987a73f0f0266005a2e6/config.json) 需要专用模型类和不同的 T1 条件配置，无法直接使用本次[兼容补丁](../patches/dmtp-55468.patch)。EuroPolyglot 的新提交只改变模型卡声明的基础模型关系。搜索索引存在延迟，识别范围受名称、标签及目录影响。文中的排名仅覆盖实际运行的模式。

## 首轮检索

北京时间 2026-12-09 01:42 至 01:47 的公开 Hugging Face 快照。精确检索 `Qwen4-35B-A3B-DFlash` 返回 65 个不同仓库，逐一核对了提交和文件清单。另交叉查询 DFlash2 名称返回的 622 项、`dflash2` 标签返回的 902 项、RadixArk 衍生模型和其他解码方法。宽检索 `Qwen4-35B-A3B` 翻完 3 页共 2,219 个仓库，进一步检查了其中 102 个含根目录 `model.safetensors` 或可识别草稿文件路径的仓库。这些集合互有重叠。名称、标签或目录构成与上述规则都不匹配的模型仍可能漏检。

精确检索中包含 1 个原版、7 个有独立训练说明且权重不同的对照、6 个同权重副本、13 个量化或混合精度导出、36 个其他打包格式、1 个仅公告训练和 1 个仅运行时代码的仓库。扩展检索另找到 `frost`、`swift`、`loop3` 三个有独立训练说明的权重。合计 **10 份有训练说明的独立对照**，含项目已锁定的 `incoai` 和 9 份新增对照。`piconv` 另列。

## 筛选与复测

冻结 [RadixArk NVFP4 教师](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)、分词和聊天模板。统一运行时为 SGLang `3d4f0658d19e`。[SGLang 的 Qwen4 配方](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx#L124-L165)列有无草稿、内置 MTP 和 DFlash2。对 DFlash2 固定草稿权重与草稿 KV 为 BF16，验证宽度统一，启用块验证，维持相同硬件、目标精度、上下文、采样、提示、输出限额和并发。其余架构需按各自验证机制单列。

下表描述文件与来源，**未记录本项目的速度或排名**。训练信息来自作者模型卡，未独立复现。所有列出的草稿都从锁定版本读取 Safetensors 头，逐张量验证名称、形状和 BF16 类型。文件总字节数与头中数据范围一致。权重 SHA-256 取自 HF LFS 元数据，完整下载后的哈希校验和实际加载成功须另行记录。模型卡与配置的小文件按 Git blob 校验。

| 代号与上游模型卡 | 层数 | 权重 SHA-256 前 12 位 | 适用范围与限制 |
| --- | ---: | --- | --- |
| [original](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/README.md) · [配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json) | 5 | `50dd263ecee4` | 原始基准。与本次冻结教师仓库一致，上游测速时的教师提交、硬件与并发不同。 |
| [incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/blob/c5a9152602aa9af9165e518f1df3aa09688217fe/README.md) · [配置](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/blob/c5a9152602aa9af9165e518f1df3aa09688217fe/config.json) | 5 | `9b707b7f542b` | 现有长上下文对照。作者说明使用长上下文数据继续训练，给出了 RadixArk NVFP4 的 SGLang 配方，未写明训练教师提交。 |
| [tc](https://huggingface.co/momokokong/Qwen4-35B-A3B-Dflash2-TC-v1/blob/8c944e52b120ba4387e089516abdd798d55b20cb/README.md) · [配置](https://huggingface.co/momokokong/Qwen4-35B-A3B-Dflash2-TC-v1/blob/8c944e52b120ba4387e089516abdd798d55b20cb/config.json) | 5 | `52bd6a963f0a` | 繁中对话、工具调用与代理工作流。使用 dealignai UNCENSORED NVFP4 生成数据并评测，关闭思考。实际训练 9,998 条符合长度限制的对话，937 步。 |
| [onpolicy](https://huggingface.co/shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill/blob/85c302b03cbc4ccfd607fa64af0f0a9691f819a1/README.md) · [配置](https://huggingface.co/shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill/blob/85c302b03cbc4ccfd607fa64af0f0a9691f819a1/config.json) | 5 | `8f0a2e99f477` | 日语、英文、代码和结构化输出。发布运行使用 Unsloth UD-Q4_K_XL 教师，另附的笔记本使用 FP8。量化感知 LoRA、权重混合与末层归一化缩放。原卡的 Strata Q4 置信门控收益不能移作 BF16 结果。 |
| [eight](https://huggingface.co/0xfaskety/Qwen4-35B-A3B-EXL3-2.65bpw-DFlash2-8L-sm89/blob/d767482b11de4e3a40c65cc79eb70065b1e222f9/README.md) · [配置](https://huggingface.co/0xfaskety/Qwen4-35B-A3B-EXL3-2.65bpw-DFlash2-8L-sm89/blob/d767482b11de4e3a40c65cc79eb70065b1e222f9/dflash2-v6-8L-Large-b8/config.json) | 8 | `33afe0539464` | 独立的八层草稿。英中 1,013 条轨迹来自 EXL3 2.65 bpw 与额外覆盖权重。这里只取子目录中的 BF16 草稿，不加载其 EXL3 主模型或定制 CUDA 代码。原卡的 FP8 运行结果不可直接比较。 |
| [loop](https://huggingface.co/Chris0105/Qwen4-35B-A3B-Loop-Dflash2/blob/047225b045277feb375abc33abf2f25edb88d81f/README.md) · [配置](https://huggingface.co/Chris0105/Qwen4-35B-A3B-Loop-Dflash2/blob/047225b045277feb375abc33abf2f25edb88d81f/config.json) | 5 | `14371fc62ede` | Chris0105 的 T=2 Loop 目标。2,133 条轨迹涉及繁中代理、中文散文等，联合训练宽度 4 和 8。以实际评测清单中的运行时宽度为准。 |
| [be](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2/blob/14b71c5b52cdb86c9b292becf24962f246e67927/README.md) · [配置](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2/blob/14b71c5b52cdb86c9b292becf24962f246e67927/config.json) | 5 | `3d235e14ccbd` | BlackwellBoy 以自有 BE NVFP4 生成 19,875 条回复，微调全部 81 个张量。该提交未见独立许可文件或模型卡许可字段，只列来源和独立测量。 |
| [euro](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot/blob/b22f774e70f55385835d01e56c8db874d82edda5/README.md) · [配置](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot/blob/b22f774e70f55385835d01e56c8db874d82edda5/config.json) | 5 | `dc230af491d3` | 基于 EuroPolyglot P2 目标的 12 语种纠错与翻译，更新特征投影、归一化与候选选择器。上游报告的是专用目标的适配结果。 |
| [frost](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2/blob/25e32e51fafed76458fcd12c9581183178f2f0f5/README.md) · [配置](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2/blob/25e32e51fafed76458fcd12c9581183178f2f0f5/config.json) | 5 | `8d34d6f51880` | Cyber-Frost-35B 变体的 23,991 条同策略轨迹，使用 SpecForge 继续训练。依赖其专用目标分布的收益需在冻结教师上重测。 |
| [swift](https://huggingface.co/Safasfly/Swiftfly-2.0-Qwen4-35B-A3B/blob/afe5072d104ffe025e1596a66cfd3a16e437a503/docs/DFLASH2.md) · [配置](https://huggingface.co/Safasfly/Swiftfly-2.0-Qwen4-35B-A3B/blob/afe5072d104ffe025e1596a66cfd3a16e437a503/dflash2/config.json) | 5 | `968eab75c161` | Swiftfly 2.0 包中附带的草稿。详细说明指向 Swiftfly v1 的特征与简短推理回答，微调后与原草稿混合。 |
| [loop3](https://huggingface.co/SargeDev/DFlash2-Looped/blob/b012719c04a36b76700d0704c40c0142455974f1/README.md) · [配置](https://huggingface.co/SargeDev/DFlash2-Looped/blob/b012719c04a36b76700d0704c40c0142455974f1/config.json) | 5 | `ce7d8ec7395b` | SargeDev 基于 T=3 循环目标和 882 条记录继续训练。作者建议原教师使用 RadixArk 原版，本项仅测试跨目标迁移。 |
| [piconv](https://huggingface.co/piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark/blob/2b7de619e63f2c9d82a1977c6c4f9d762a56898a/README.md) · [配置](https://huggingface.co/piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark/blob/2b7de619e63f2c9d82a1977c6c4f9d762a56898a/dflash2/config.json) | 5 | `e2517d467476` | 待核实。作者仅介绍组合包和 64K shortlist，没有单独陈述草稿训练。官方 LFS 摘要有别于原版，且五处各 256 字节的张量抽样有四处不同。只有参数差异证据。 |

五层版本有 395,158,784 个参数、81 个张量，宽度 2,048，词表 248,320，mask ID 248077，辅助层为 19、23、27、31、35，滑动窗口 2,048。`tc`、`frost` 和 `piconv` 配置比原版多一个值为 null 的 `quantization_config`，其余五层候选的配置内容与原版一致。`eight` 有 543,070,208 个参数、126 个 BF16 张量，增加三层与原层同形状的模块，配置只变动草稿层数、层类型列表和窗口层数。[DFlash 草稿层与输入投影](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/models/dflash.py#L1038-L1071)与[显式特征层的解析](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/speculative/dflash_utils.py#L623-L651)分别处理草稿深度和教师特征层数量，因此静态检查支持用 8 层草稿接 5 个特征层。实际加载、图捕获、正确性及性能需逐项验证。

`eight` 的模型目录为 `models/eight/dflash2-v6-8L-Large-b8`，`swift` 和 `piconv` 的目录为 `models/<alias>/dflash2`。其余直接指向 `models/<alias>`。复测只加载模型配置和 Safetensors，无需执行其他仓库附带的程序。

## 未列为独立 BF16 对照的项目

- [OrbitLabsCo](https://huggingface.co/OrbitLabsCo/Qwen4-35B-A3B-Dflash2/blob/645683fa08ed0cc9001fa7a499e59eb6a099fd0e/README.md)、[CanadaApollo6](https://huggingface.co/CanadaApollo6/Qwen4-35B-A3B-Dflash2/blob/7f35bcc175de7a660f01f55d0d74a81d924c8d3d/README.md)、[emee-ai](https://huggingface.co/emee-ai/Qwen4-35B-A3B-Dflash2/blob/4cd86082859596454ff2808e248074dd4fc8822d/README.md)、[staccs](https://huggingface.co/staccs/Qwen4-35B-A3B-Dflash2-Qwencoin/blob/3729baedd0947e75f3f332c7af0c63b95c142527/README.md) 与 SuperLogic 对应的原始 BF16 文件均与 RadixArk 同 SHA-256。[0xfaskety 的 CASTv4 组合包](https://huggingface.co/0xfaskety/Qwen4-35B-A3B-Uncensored-CASTv4-EXL3-2.65bpw-DFlash2-8L-sm89/blob/4d6769a875587e85784020b31d18bf9499fea8b6/README.md)与常规组合包的八层 BF16 文件相同。每种权重仅计一次。
- [dymoo DFlash2](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2/blob/efcd0b7cc252aabdff05ec6b24e0f6063ad0cd24/README.md) 在该提交仅列计划，未发布权重。[DWarp-v2](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2/blob/b6ad31de02739d8923f8011900e7b1da6cf83258/README.md) 是独立 BF16 模型，但需要自有结构和运行时。文件头包含 97 个张量，新增编辑门等 16 个张量，在固定版 [DFlash 入口](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/models/dflash.py#L1835-L1843)中没有对应类。跳过新增张量会改变被测方法。
- [shisuiki DFly2](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2/blob/1d81250a94a26a7013d53e301fc9663939845445/README.md) 与 [dymoo DFly2](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFly2/blob/1d94790e0329c70d95d4a75a367f4b1cc097f6f3/README.md) 都发布了不同的 BF16 权重，并直接复用目标的稀疏注意力 KV。固定版 [DFLY 参数校验](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/arg_groups/speculative_hook.py#L489-L502)要求草稿位于目标检查点内，无法直接传入这两份独立权重。[Qwen4 PLE 的实现](https://github.com/sgl-project/sglang/blob/3d4f0658d19e0db14c20b03f120ba74be814f361/python/sglang/srt/models/qwen4_exp.py#L265-L283)也明确拒绝 NGRAM 投机模式。
- [LookAtMyQuant Eagle-3](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter/blob/cc654f64f01e8d8e2ff16470820b5c7d01fdbd33/README.md) 使用 4 位专属格式，[ChainTuned MTP](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned/blob/30ff672f8a998cc25b56a22bedf280125a090f41/README.md) 提供 Strata 与 GGUF 导出，[HermiHg MTP](https://huggingface.co/HermiHg/Qwen4-35B-optimized-mtp-heads-exl3/blob/3203f6e28d5e9088148c7cd236f3c139ec88513b/README.md) 面向 EXL3。[RASMUS](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor/blob/41ef170ec1b40b9e3838af8f2a052952d41ecfbd/README.md) 预测专家路由，[Mubit](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-MTP-Verifier/blob/cb753745bb4fcf9b668120959ec4f071e986294a/README.md) 侧重错误识别和提前结束。上列方法均无可直接替换本次 BF16 草稿的等价配置。
- [DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp/blob/dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe/README.md) 使用内置 MTP 首提议加条件并行草稿，有独立 BF16 权重。若启用带兼容补丁的引擎，应单列其补丁提交、预检和结果。
- 仅凭其他模型卡上的 AL 或速度无法判定本项目领先。报告应写明实际完成复测的模型、场景和未覆盖项，分别汇总同目标下的实测结果与原作者发布的异构环境结果。
