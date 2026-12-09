# DFlash2 前两位分支恢复实验

这个验证集实验只改变草稿提议。每轮仍由固定的 Qwen4 教师验证一条八位置链，按原规则提交接受前缀和一个目标词。GDN、PLE、QSA 和草稿 KV 的提交路径不变。分支在下一轮才可能影响提议，无法在发生首错的这一轮多接受一个词。

每次完整预填充都会清空候选和历史，写入当前请求的提示及首个目标词。主链前两位分别保留另一个高分候选，各按自己的前词从选择器格展开两个后续词。若教师首次拒绝出现在相应位置，且返回的词正是备选，下一轮用该分支支持新草稿。只有已提交的前缀可以参与匹配。

| `--policy` | 决策规则 |
|---|---|
| `recover` | 上轮恢复分支支持当前条件第二名，且前两名分差不超过 0.5 时改选。 |
| `ngram` | 在本请求提示及已提交输出内，优先找末六词的精确匹配，其次找末三词。长度相同时取最近一处。历史后继支持第二名且分差分别不超过 2.0 或 0.5 时改选。 |
| `both` | 取上述两种建议的并集。两者同时支持改选时计入历史匹配。 |
| `control` | 保留条件第一名，仍计算分支与匹配，用于检查额外开销和路径。未改引擎基线另跑 `scripts/bench.py`。 |

第二位投票要求第一位与该分支或历史续写一致。后续每位都按实际选中的前词重新查条件分数。阈值为本实验的预设选择器分数差，未校准为接受概率。

## 运行

先按[复现说明](reproduce.md)准备锁定的 `src/sglang-eval` 和非封存验证集。脚本通过独立 Engine 的调度进程入口安装运行时回调，不写入 SGLang 源树。以下命令在项目根目录执行。把 `candidate` 改为待测草稿的 serving 目录。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
out=work/branch-check
candidate=models/incoai
python scripts/servers.py --out "$out/servers" --candidate "$candidate" \
  --width 8 --prefill -1 --draft-backend flashinfer --check-weights incoai candidate
python scripts/branch_bench.py --policy both --server "$out/servers/incoai.json" \
  --mode incoai --split validation --phase greedy --out "$out" \
  --prompts work/pilot/prompts/validation.jsonl --ids @configs/runtime-validation.txt \
  --natural-eos --max-new-tokens 128 --repeats 2 --prewarm-contexts auto
```

不同策略使用不同输出目录。单独验证启动时可加 `--probe-only`。只支持 TP1、单请求、贪心、完整无缓存预填充、BF16 KV、八位置及 16 候选。固定版本的 DMTP 扩展提供选择器回调，本实验只加载常规 DFlash2 草稿。

每个请求在 `Engine.generate` 返回后读取调度器计数，核对请求 ID、重置序号和接受长度直方图。读数不计入端到端时间。原始记录内的 `branch` 和同目录 `branch.json` 分别给出逐请求和测量汇总。看 `recovered_first/second` 判断上轮备选是否实际命中，看 `recovered_votes`、`ngram_votes` 判断多少位置发生改选。改选中只有 `reached` 个抵达验证位置，其中 `accepted` 个被接受。`original_would_match` 只统计相同前缀上原第一名恰为拒绝后目标词的次数。计数区分尾部额外发出的 `discarded_overlap` 轮次和全程未用图的 `eager_launched` 轮次。比较收益须同时检查未改路径的实测端到端吞吐、AL 和输出长度。

CPU 合成测试可运行 `python -m unittest discover -s tests -p test_branch.py -v`，覆盖两个分叉位置、历史匹配、逐请求重置、被拒绝的改选、图内和图外选择器入口及全部八种提交长度。
