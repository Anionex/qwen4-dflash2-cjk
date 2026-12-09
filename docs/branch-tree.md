# Qwen4 短请求的七节点贪心树验证

这是独立的引擎实验，只接收非封存验证输入。运行时回调仅装在实验调度进程中。原始 SGLang 源树、常规测速入口和[恢复分支实验](branch.md)保持独立。

## 路由与验证

以刚生成的词为锚点，草稿在前两步各取条件第一名或第二名，构成四条路径。每一步都依赖该路径自己选出的前驱。对每个唯一前缀计算沿途选择器条件概率之积，按积从高到低保留七个前缀，平手优先短前缀及原路径次序。这个值只用于分配节点，未校准为真实接受率。具体规则见 [proposal_study.py](../scripts/proposal_study.py) 与 [branch_tree.py](../scripts/branch_tree.py)。

一次目标验证实际计算锚点和七个节点。每个节点的 RoPE 位置等于锚点位置加路径深度。QSA 只看前缀、祖先和自身，GDN 使用 SGLang 原生树卷积与逐父节点 FP32 递归快照，PLE 的三元词组和九步卷积历史也按祖先取值。遇到不匹配，后代全部失去资格。最终沿最深可达路径读取目标 argmax，包括最后的奖励词。提交按实际获胜行号更新 GDN 与 PLE，并把十层目标 KV 及五路草稿输入特征按路径顺序压回连续逻辑位置。

只支持锁定的 Qwen4 教师、常规八位置 DFlash2、16 候选、TP1、PP1、单个纯文本请求、BF16 KV、完整无缓存预填充和纯贪心。拒绝带约束、惩罚、自定义处理器、logprob 或抽样的请求。QSA 预算为 2,048，压缩比为 4。仅在 `prompt_tokens + max_new_tokens + 16 <= 2048` 时，为整个请求选择树图。余量覆盖完整验证窗口和可能多发的一轮。在此范围内所有压缩组都可见，因此直接列出合法词位，无需在解码时维护压缩索引。

长请求从一开始就维护完整的压缩索引。`branch_tree_bench.py` 和 `branch_fast.py` 在长请求上采用线性 eager 解码。`branch_dual.py` 为长请求另捕获使用独立注意力元数据的目标图，草稿图用相同的候选分数计算原始贪心链和树，再按请求级标记选路。双图入口按轮核查两端实际命中 CUDA 图及草稿设备端请求序号，分别用 `tree` 和 `linear_graph` 汇报速度。

## 运行

先按照[复现说明](reproduce.md)准备锁定的评测引擎、模型与验证数据。以下命令从项目根目录执行。各实验使用不同输出目录。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
out=work/tree-check
python scripts/servers.py --out "$out/servers" --candidate models/incoai \
  --width 8 --prefill -1 --draft-backend flashinfer --check-weights incoai
server="$out/servers/incoai.json"
python scripts/branch_tree_bench.py --server "$server" --mode incoai \
  --split validation --phase greedy --out "$out/startup" --policy mass7 --probe-only

run_tree() {
  python "$1" --server "$server" --mode incoai --split validation --phase greedy \
    --out "$out/$2" --policy "$3" --prompts work/pilot/prompts/validation.jsonl \
    --ids @configs/runtime-validation.txt --natural-eos --max-new-tokens 128 \
    --repeats 2 --prewarm-contexts auto
}
run_tree scripts/branch_tree_bench.py chain chain7
run_tree scripts/branch_tree_bench.py mass mass7
python scripts/branch_fast.py --self-test
run_tree scripts/branch_fast.py fast-chain chain7
run_tree scripts/branch_fast.py fast-mass mass7
python scripts/branch_dual.py --server "$server" --mode incoai --split validation \
  --phase greedy --out "$out/dual-probe" --policy mass7 --probe-only \
  --prewarm-contexts 320,2304,768,3500
run_tree scripts/branch_dual.py dual-chain chain7
run_tree scripts/branch_dual.py dual-mass mass7
```

`chain7` 在相同引擎上强制单链，`mass7` 允许分叉。另用 [bench.py](../scripts/bench.py) 在同一服务器配置和测量参数下测原版直链，去掉 `--policy`。同一套权重的原版、树引擎直链、树引擎分叉需分别列出，才能区分实现开销与候选分配收益。加速入口在加载权重前可单独运行 CUDA 自检，在引擎捕获图前也会自动对照 PyTorch 核查 40 条路径。自检覆盖祖先、可见性、选择、原地 KV 重排及计数。

## 逐前缀正确性检查

```bash
python scripts/branch_replay.py --server "$server" \
  --raw "$out/dual-mass/incoai/greedy/raw.jsonl" \
  --out "$out/dual-mass/linear-audit.json" --strict
python -m unittest discover -s tests -p 'test_branch*.py' -v
```

重放加载原版线性教师，复用相同的请求和每轮提交边界，逐位置检查目标 argmax。对照读取完实际预测后才强制写回记录中的词，因此即使发生偏差，后面各位置也有同一个前缀。仅统计用户可见的输出位置，末轮在 EOS 或上限截断。非提交的尾部保留原版线性草稿，量化运算、不同批内词组成和算子顺序都可能造成数值差异。报告包含偏差位置、分组及可获得的原始 logit 差。第一个词单列 `prefill`，每轮首行分为 `anchor` 和上轮搬移后的 `anchor_after_move`，其余按前缀是否含备选边分为 `main_prefix` 和 `alternative_prefix`。可加 `--limit 6` 抽查前六个树路由测量请求。该重放使用教师强制，不报告吞吐。加 `--strict` 后若发现偏差，会先落盘再以非零状态退出。

在每个 `<out>/<mode>/greedy/` 中，`tree.json` 按路由给出端到端吞吐、AL 与计数，`raw.jsonl` 含私有输入和生成 ID。`tree.rounds` 每行依次记录提交长度（含奖励词）、路径编号（00、01、10、11 对应 0 至 3）、获胜物理行、主路径节点数、最大深度及备选节点数。调度器快照在计时结束后读取，核验请求、实际 GDN 父节点、长度、接受直方图和重置序号。`discarded_overlap` 表示已发出但未计入请求的轮次。`alternative_wins` 统计路径确实选中备选边的轮次，`noncontiguous_commits` 统计需搬移 KV 的轮次，两者可能不同。只有端到端实测可以量化速度收益。
