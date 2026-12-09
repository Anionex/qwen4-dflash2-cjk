# 把少算的行数换成可核对的时间

先固定中文验证集的全部 29 道题。保留原先 98 题混排的结果，另按源文件顺序只跑中文。每个权重独用一个进程，预热 9 种上下文，再按相同协议做三轮测量。每个请求最多生成 128 个 token，允许自然终止。各轮聚合取总输出 token 数除以总耗时，包括预填充、验证与返回开销。

## 1. 测量固定宽度

下面的命令接在[离线训练](reproduce.md)和 [MixEarly 导出](../scripts/blend.md)之后。权重 SHA-256 为 `10e4fecdb3b8355d669fb64d0191fdde8ea1404f5ece6c6aae30ce24ba010c44`。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
prompts=work/pilot/prompts/validation.jsonl
draft=work/blends/CE-Early100/serving
mkdir -p work/width4-zh
python - "$prompts" >work/width4-zh/ids.txt <<'PY'
import sys
from pathlib import Path
from common import read_rows
from bench import sha
from select_online import PROMPTS
p = Path(sys.argv[1])
assert sha(p) == PROMPTS
ids = [r["id"] for r in read_rows(p) if r["lang"] == "zh"]
assert len(set(ids)) == len(ids) == 29
print(*ids, sep="\n")
PY
export PHASE=greedy REPEATS=3 CAP=128 PREFILL=-1 DRAFT_BACKEND=flashinfer
export IDS=work/width4-zh/ids.txt MOE=auto DETERMINISTIC=0
WIDTH=4 bash scripts/compare.sh validation work/width4-zh "$prompts" "$draft" MixEarly="$draft"
export WIDTH=8 SGLANG_OPT_DFLASH_AUX_GRAPH=0 SGLANG_OPT_DFLASH_COMMIT_METADATA=0
bash scripts/compare.sh validation work/engine-plain "$prompts" "$draft" incoai MixEarly="$draft"
export SGLANG_OPT_DFLASH_AUX_GRAPH=1 SGLANG_OPT_DFLASH_COMMIT_METADATA=1
bash scripts/compare.sh validation work/engine-optimized "$prompts" "$draft" MixEarly="$draft" incoai
```

两项运行时开关一起切换，试验内只归因于组合。用[配对复算](../scripts/runtime_contrasts.md)分开权重效应、运行时效应和跨批次差异。日志中的 `DFLASH aux CUDA graph captured` 标记可用于检查辅助图是否实际捕获。

## 2. 沿固定续写重新走验证路径

使用相同的 MixEarly 权重、原始未截断前缀、目标特征和条件选择器。在前两个位置分别保留第一和第二候选，按各自真实前驱继续展开。把同前缀节点合并，按路径上每一步的 top-16 条件概率乘积降序保留 7、9 或 11 个节点。概率只用于分配节点，之后才与冻结的原始响应核对。若第一条链前四位的联合概率低于阈值，短块策略只保留前三个提议。每步都加上锚点，按本步实际最长连续命中数加一移动游标。

两个特征库分别来自原始续写的整段重算和未微调 IncoAI 在线生成时的现场采集。它们有各自的输入轨迹，不能把测量值拼在一起。采集和参考链见[回放记录](../evidence/blends)。CUDA 重算会逐锚点对照之前保存的贪心前缀，匹配后才写出结果。

```bash
python scripts/proposal_study.py --draft "$draft" --val work/pilot/indices/val.jsonl \
  --reference work/blends/grid-replayed/MixEarly.trace.json --out work/branch-study/recomputed.json
python scripts/proposal_study.py --draft "$draft" --val work/live-val128/features.jsonl \
  --reference work/blends/grid-live/MixEarly.trace.json --out work/branch-study/captured.json
for bank in recomputed captured; do
  python -BS scripts/proposal_study.py --recheck "evidence/engine/branch-study/$bank.json"
done
```

在两份记录中，固定八行分别需要 1,087 和 1,097 次验证。阈值 0.25 都只需要 6,292 行，但分别增加了 7 和 4 次验证。假设长块成本保持不变，短块一次成本相对长块需低于 98.86% 和 99.36% 才能持平。额外的同步、树分支状态、不同的数据依赖和图切换都可能消耗这部分余量。表中数值是固定续写的计数，不能作为实测提速。

|验证策略|整段重算的验证次数|现场特征的验证次数|
|---|---:|---:|
|八行主链|1,087|1,097|
|四行主链|1,310|1,291|
|四或八行，阈值 0.10|1,087|1,097|
|四或八行，阈值 0.25|1,094|1,101|
|五个主链提议加两个叶子|1,079|1,080|
|七个按概率挑选的树节点|1,009|1,015|
|九个按概率挑选的树节点|984|991|
|十一个按概率挑选的树节点|971|978|

## 3. 分离实机改造

上游的 QSA、GDN 和 PLE 都维护沿序列演进的状态。只能在每个节点看到正确祖先、提交获选分支、回滚未采用写入的情况下使用树形验证。线性验证器里把命中数截短，仍会执行全宽教师。项目把替补分支恢复、真正减少目标行数、草稿短词表和内核优化分开测试。

从 `src/sglang-eval` 开始，`scripts/engine_variant.py` 核对两个基础补丁，为每个进程复制独立源码树，逐文件核查额外改动和依赖哈希。使用 `--prepare-only` 可提前检查。入口只接受登记的验证集，默认跑全部中文题。每次设置环境变量时使用独立子 shell，保留同权重、同硬件的原始结果。所有可选补丁均不改变标准验收入口。
