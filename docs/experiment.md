# 实验约定

## 两条独立的证据链

冻结 [RadixArk 的 NVFP4 教师](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)，使用同一次发布中更新过的 BF16 MTP 头。五组请求都使用原生分词器的单轮对话模板，关闭思考模式。保留生成时的 token ID、原始解码文本、引擎返回文本和结束原因，按字符、代码结构和思考分隔符做二次语言审计。

离线验证观察每个真实位置的草稿预测，适合比较初始化、学习率、时长和长上下文混合。在线推理以完整请求计时，包含预填充、提议、验证和结束处理。离线覆盖率和前缀命中率不能代替引擎测得的 AL 或端到端速度。服务器与 Apple Silicon 各自做同机对照，保留不同引擎的定义。

## 对齐与封存

先将 [RadixArk 草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) 和 [IncoAI 草稿](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) 分别导入 SpecForge 并用官方导出器转回。81 个张量逐位比较，配置按语义比较。序列化时元数据顺序可能改变整个文件的哈希。

依据 [SpecForge 训练说明](https://sgl-project.github.io/SpecForge/draft_training.html) 和 [SGLang 上游 Qwen4 捕获修订](https://github.com/sgl-project/sglang/pull/55681)，采集索引 19、23、27、31、35 对应下一层的混合输入。每个位置保存 5 × 2048 个 BF16 值。采集用整段提示和响应重放，保持原始顺序与绝对位置。逐行核对词表、起点、损失掩码与 token 哈希。模型看到锚点词，特征仅可见锚点之前的前缀。掩码用专用 ID 248077。校验时扰动未来特征，要求当前块输出保持不变。

32K 探针使用 32,636 个输入 token，最多生成 112 个 token，为重放保留 20 个位置。先完整重放，再将同一串 token 分块。每块核对区间、位置和 token，拼接后核对输入及监督边界，再比较五层的余弦相似度和逐元素误差。分块结果独立存放，短上下文样本单独生成和采集。研究数据不得跨教师、精度、前缀或采集配方静默复用。

## 训练候选

| 方案 | 起点 | 总序列长度不超过 4K | 4K 至 16K | 16K 至 32K |
| --- | --- | ---: | ---: | ---: |
| A | RadixArk | 100% | 0% | 0% |
| B | IncoAI | 100% | 0% | 0% |
| C | IncoAI | 60% | 25% | 15% |

每个长度桶按中文、日文、韩文、英文、代码 60/10/10/10/10 配平响应监督量。长度包括提示与响应，配额只计算响应。初筛以有效锚点数对齐，A 和 B 共用顺序、采样位置、学习率、随机种子和数据。每个候选单列输入长度、有效监督量、重复访问、实际锚点、预测位置、GPU 时间和显存。长文档的素材按分割独立生成，长文验证覆盖检索、推理、写作和代码，不能外推至自然长对话。

所有参数选择使用验证集，重点检查中文、长上下文，以及英文与代码回归。冻结权重哈希后才运行封存验收。测试集划分、去重和 SHA-256 记录分列在 [常规题](../data/manifest.json)、[长题](../data/long_manifest.json) 和 [公开基准](../data/public_manifest.json)。

## 在线计量

服务器固定 TP=1、单请求、无前缀复用。所有模式使用同一目标和采样参数。端到端 tok/s 为总输出量除以总请求耗时，排除权重加载和明确标记的预热。AL 为总输出 token 除以验证步数，包括首次预填充发出的 token。无草稿模式不适用 AL。另核对提议数、接受数、完整直方图、末尾截断和异常结束。

公开题取自 MGSM、MMMLU、KMMLU、GSM8K、HumanEval、MBPP 和 MT-Bench。按 [原始数据版本](../data/public_sources.json) 和固定 ID 复建，使用统一的零样本速度协议，不报告官方准确率。相同原题的多语言版本留在同一侧。计时生成与离线代理指标分开统计，按语言、场景及总长度报告，重复轮次分列。采样正确性另用独立前缀做短序列分布检查。有限样本无法证明分布严格相同。

## 初筛指标

[离线模型选择](../scripts/rank_validation.py)固定 98 个验证输入、教师生成流、位置和可见前缀。每条回答从第一个可用锚点向后走，统计匹配草稿前缀后走到结尾所需的步数。每种语言以回答总长度除以总步数，再除以同一批 IncoAI 初始化的结果。五组相对值按 60/10/10/10/10 计算加权几何平均。分数相同时，以所有可用锚点的匹配前缀长度加一的均值作次级排序。该指标只决定哪些候选值得投入更多算力。

同时报告长文本和公开基准子集。区间采用题目配对自助法，每次在语言和题库的交叉分组内有放回地抽取原样本数，保留同一题的共同教师输出。重复 2,000 次，种子为 42。区间只描述验证题的抽样波动，未校正搜索多个检查点带来的选择偏差。正式结论以封存集上的实机计时、验证计数和各对照的逐题差异为准。

## 运行时验证

[30 题子集](../configs/runtime-validation.txt)用于选择统一的服务配置。每种语言或任务组从公开验证题和原创短验证题各取两题，从中、长两桶各取一题。在各组内按题目 ID 的 UTF-8 字节计算 SHA-256，摘要升序取前若干题。子集在第一次八位置线上比较前固定。改变后端时另建目录，保存模型、引擎源码和解析后的参数。正式验收在同一 GPU 上对全部模式应用同一组目标设置。

验证阶段用 [逐位置诊断](../scripts/parity_probe.py)重放贪心分歧。它分别检查打开打分前后的重现性、每个输出 token 是否属于本次目标前向的最高分集合、同一前缀下两侧目标分数的排序和重新预填充的结果。若重放前缀改变，单独记录该样本。诊断请求排除在计时之外。

## 数值路径筛选

同一张 RTX PRO 6000 上用 30 道验证题、单并发、32K 上下文、完整预填充、自然停止、96 token 上限和八位置草稿，各执行一轮。两条路径使用同一份 NVFP4 权重，专家计算的激活精度不同。每行只在同一计算路径内比较。下表中草稿均为未经微调的 IncoAI。

| 专家计算 | 无草稿 token/s | 草稿 token/s | 草稿 AL | 首 token 一致 | 全文一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FlashInfer CUTLASS，W4A4](../evidence/runtime-auto/report-greedy.json) | 109.06 | 160.87 | 3.371 | 26/30 | 1/30 |
| [Marlin，W4A16](../evidence/runtime-marlin/report-greedy.json) | 114.40 | 164.71 | 3.579 | 26/30 | 5/30 |

W4A4 下四个首 token 分歧均出现在超过 4,096 token 的输入。Marlin 的四个分歧有三个落在短题。两组均排除预热，包含预填充和引擎调用开销。这次筛选用于调查数值行为，各只有一轮，未进入封存验收。

以下命令复现两组筛选。另有两个可选的诊断开关。[独立引擎副本](../scripts/patch_marlin.py)只对 NVFP4 专家关闭 Marlin 的原子加法归约。另设 `ROUND_BETA=1` 可在所有模式中请求 Triton GDN 的门控舍入选项。两者均需要新建输出目录。原始源码和结果保持不变。

```bash
for backend in auto marlin; do
  IDS=configs/runtime-validation.txt PHASE=greedy CAP=96 REPEATS=1 \
  WIDTH=8 PREFILL=-1 DRAFT_BACKEND=flashinfer MOE="$backend" \
    bash scripts/compare.sh validation "work/runtime-$backend" \
    work/pilot/prompts/validation.jsonl work/pilot/runs/C/step-000050/serving incoai ar
  python scripts/bench_report.py --root "work/runtime-$backend" \
    --modes ar incoai --candidate incoai --phase greedy --iterations 1000
done
python scripts/patch_marlin.py src/sglang-eval src/sglang-reduce
```

独立副本通过 `SGLANG_SRC="$PWD/src/sglang-reduce"` 选择。改变专家计算、预填充路径或门控舍入后，要另建训练特征库，并用配对的教师配置生成和采集。

## 线上验证选型

在首个微调候选接受在线评测前固定以下规则。离线筛查后，入围草稿与未微调 IncoAI 在同一张卡、同一运行时执行全部 98 道验证题，贪心生成至 EOS 或 128 token，每题至少重复两轮。公开草稿作为对照，选型只在本项目训练候选之间进行。

对每个语言或任务组，分别计算候选相对 IncoAI 的合并端到端速度比和 AL 比。各自按 60/10/10/10/10 取加权几何平均，得到速度比和 AL 比。再取这两者的几何平均作为选型分，速度与接受长度权重相同。得分相同先看速度，再按候选代号升序。长题、中文、英文和代码各自的变化另列。选型分用于确定发布权重，最终性能按封存实测逐项报告。

[选型脚本](../scripts/select_online.py)校验验证题、初始化对照、草稿设置、设备指纹、完整轮次、逐次验证计数与提示哈希。在语言和题库交叉分层内配对重抽样 2,000 次，同题的所有重复放在一起。输出带模型与配置摘要的选择记录供 [冻结脚本](../scripts/freeze.py) 绑定。区间未经多重搜索校正。
