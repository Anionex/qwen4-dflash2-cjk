# DFlash2 的中文提速空间

以下是对 2026 年原始文献的梳理和可在验证集上做的实验。按[主比较协议](experiment.md)，中文提速以同机、单请求、贪心解码下相对未微调 IncoAI 的端到端吞吐变化衡量，计入预填充。若改验证器，应让两套权重各跑新旧两种策略，分开报告权重和引擎的影响。

## 先定位第一个错误

Jian Chen 等的 [DFlash](https://arxiv.org/abs/2602.06036 "DFlash: Block Diffusion for Flash Speculative Decoding") 用目标模型的上下文特征并行起草整块。Inco AI 的技术文章 [DFlash 2](https://inco.ai/blog/dflash2/ "DFlash 2: Keep drafting parallel") 在每个位置保留 16 个候选，用前后相邻候选的配对分数修正排序。可在前缀仍正确的位置，把首错拆为**教师词未入围**和**入围后选错**。单独训练选择器只能挽回后一类。原文表 1 的召回率来自 Qwen3-4B 和 GSM8K，中文空间需重新测量。

## 固定验证预算时，首两位分支值多少

Liran Ringel 和 Yaniv Romano 的 [DDTree](https://arxiv.org/abs/2604.12989 "Accelerating Speculative Decoding with Block Diffusion Draft Trees") 在固定节点数内优先展开高概率路径，用仅可见祖先的注意力验证全树。Zhicheng Zheng 等的 [DForkTree](https://arxiv.org/abs/2611.12356 "DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees") 指出，分叉后沿用原路径的后缀分数会失准，用从目标模型生成的 n-gram 估计的逐点互信息修正。

**可先离线估算两片叶子的净收益。** 保留一个已知锚点，把七节点直链改为五节点主链，另在主链第 1、2 个预测位置各保留第二名作为叶子。用同一批有完整七位后继、无提前终止的贪心锚点作分母。令 $g_j$ 为首错恰在第 $j$ 位且教师词排第二的比例，$s_j$ 为前 $j$ 位全对的比例。若共用前缀的评分和目标状态不变，每步平均多接受的草稿 token 数为

$$
g_1 + g_2 - s_6 - s_7.
$$

这是本项目的单步诊断。每片叶子最多挽回一个 token，代价是舍弃主链末两位。上机还需核对各分支的注意力、循环状态和缓存提交，重新计时才能判断吞吐。

## 何时缩短验证块

Xin Cheng 等的 [DSpark](https://arxiv.org/html/2607.05147v1 "DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation") 结合前缀存活概率和实测引擎成本分配验证长度。可先按上下文长度实测 4 行和 8 行验证的整步耗时 $C(k)$，分别对应 $k=3,7$ 个提议。在非终止步，用校准后的前缀存活概率估算每秒输出量 $(1+\sum_{j=1}^k s_j)/C(k)$。若仍执行八行再截短提交，就没有省下对应的验证计算。[现有计数](../scripts/bench.py)假定定宽，动态策略需逐步记录实际行数。

先测贪心。随机验证若根据第 $j$ 位或更晚已采出的词决定是否纳入第 $j$ 位，可能引入选择偏差，见原文算法 1 和附录 A。原文线上对照为 DeepSeek-V4 的 MTP-1，负载条件与单请求不同。

## 哪些连续接受目标能复用离线特征

- Tianyu Wu 等的 [D-PACE](https://arxiv.org/html/2605.18810v1 "D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting") 用期望连续接受长度代理的梯度给各位置交叉熵加权。[训练入口](../scripts/train.py)已默认启用，可固定起点和锚点与等权损失对照。参考词概率只能代理真实接受率。
- Geonmo Gu 等的 [VAT](https://arxiv.org/html/2608.30135v2 "Verification-Aware Training for Speculative Decoding") 在首错位置及之前保留全权重，之后按距首错的距离衰减。可在相同贪心续写上与[首错后屏蔽](reachable.md)比较。完整 VAT 还联合训练验证判别头，单改权重只检验其中一项。
- Meng Wei 等的 [D-REAL](https://arxiv.org/html/2611.10432v1 "D-REAL: Acceptance-Length Optimization with Unbiased Gradients for Speculative Decoding") 让当前草稿采样，再让教师为实际草稿前缀打分。其无偏梯度结论针对固定上下文、随机验证的单轮目标，固定教师续写缺少分叉后的分布。表 2 的 DFlash2 贪心吞吐提升 9.4% 来自 Qwen3-8B、GSM8K、八卡 Hopper 节点及 32 并发，不能据此预测中文单请求增幅。

## 为什么还要比较窗口内的验证次数

[Acceptance-Aware Draft Model Training](https://arxiv.org/abs/2609.24150) 分开推导贪心验证的预期接受长度和随机验证的加权总变差目标。前者鼓励一次多走几步。我们还观察到，纠正一处首错会改变下一轮从哪个词开始。于是用[递推损失](../scripts/verify_cost.py)计算一个连续窗口内预计要发起多少轮验证。它沿贪心教师续写计算，使用选择器对已记录后继的条件概率。首错之后的另一种前缀没有教师分布。推理时仍然执行普通八槽验证。

[Draft-OPD](https://arxiv.org/abs/2605.29343) 和 [FreDraft](https://arxiv.org/abs/2611.31256) 都让训练看见草稿自己提出的序列。[MDraft](https://arxiv.org/abs/2610.37778) 从同一前缀采多条路径，合并分叉后的教师分布。[SpecOPD](https://arxiv.org/abs/2611.02846) 进一步并行处理不同分支，并为稀疏注意力与线性状态维护正确的分支历史。这几条路线需要保留相应分支上的教师读出。我们的现场库逐行核对原生验证分数，只保留已提交路径的教师末态。复用首错后另一条路径的特征会改变条件分布，因此这批实验只检验固定路径上的代理目标。

[Flatter Tokens are More Valuable](https://arxiv.org/abs/2601.18902) 在 EAGLE 上研究按教师分布平坦程度筛选训练数据。这里的中文失败中也有高置信、未入围的首词。两类目标的交集有限。我们保留完整回答，并比较相同回答和访问次序下，随机窗口与优先覆盖新位置的窗口。这样可以直接检查固定训练预算里重复位置的代价。
