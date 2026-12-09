# 贪心解码的 2×2 配对实验

用同一台 GPU 做四组评测。每组使用相同的目标模型、32K 上下文上限、单请求、贪心生成、自然 EOS 和最多 128 个输出 token。每题重复 3 次，测试集共 200 题，验证集共 98 题。两个集合单独统计。该实验不评估随机采样或任务正确率。

| 引擎 | IncoAI 原始草稿 | 选定候选 |
| --- | --- | --- |
| 基准引擎 | A · `plain/incoai` | B · `plain/candidate` |
| 优化引擎 | C · `optimized/incoai` | D · `optimized/candidate` |

## 复算

将四组经 `bench_report.public_copy` 导出的脱敏记录放在表中目录下，各自包含 `greedy/{manifest.json,complete.json,raw.jsonl}`。在仓库根目录执行以下命令。脚本只读取公开账本和仓库内的版本、哈希与验证元数据，不需要 GPU、模型或原题。

```bash
python scripts/engine_factorial.py --root evidence/engine/acceptance \
  --out evidence/engine/acceptance/factorial.json
PYTHONPATH="$PWD/scripts:$PWD/tests" python -m unittest -v test_engine_factorial
```

脚本复核文件哈希、脱敏标记、逐请求计数、预热、边界探针、参数、调度顺序和重复次数。每份草稿的权重、配置与服务器 JSON 在引擎间必须一致。每层引擎的源码清单在两份权重间必须一致，层间需要不同的引擎指纹。测试还核对冻结摘要和权重，按固定洗牌种子恢复原顺序，再对照整套及三个来源的 ID 承诺。验证集只与已公开的 98 题账本核对。报告保留汇总和来源哈希，不输出逐题 ID、输入输出 token、会话信息或本机路径。

## 解读

速度取全部可见输出 token 数除以 `Engine.generate` 调用总墙钟时间，含预填充及主机开销。AL 取有验证调用的请求中可见输出总数除以验证总次数。仅预填充即终止的请求计入速度。延迟改善比用对照耗时除以被测耗时。输出长度不同时，速度比和延迟比可能不同。

| `effects` 项 | 对应比值 |
| --- | --- |
| `weights_plain`、`weights_optimized` | B/A、D/C |
| `engine_incoai`、`engine_candidate` | C/A、D/B |
| `joint` | D/A |
| `interaction` | (D/C)/(B/A)，1 表示两种引擎上的相对权重收益相同 |
| `weights_main`、`engine_main` | 各自两个条件比的几何平均，两项乘积等于 D/A |

各组按语言、上下文、公开或自制来源及公开题组划分。长度取 A 的输入长度加三次实际输出长度的中位数，所有重复与四组结果使用同一分桶。中文短文见 `zh/context:le4096`，中文长文见 `zh/context:long`。英文与代码单列在 `regression_checks`，负百分比表示点估计下降。公开题组采用自定义提示，结果只用于解码对照。

默认以题为单位配对重采样 2,000 次，种子为 20261209。每次同时保留四组及每题的全部重复，计算各比值的 95% 百分位区间。单题组不估区间。AL 分母为零时保留空值并列出有效重采样次数。区间按单项报告，未做多重比较校正。三次重跑的均值、极值和样本标准差另列。输出一致性只给出总计、完全相同、首词变化和长度变化的请求数。
