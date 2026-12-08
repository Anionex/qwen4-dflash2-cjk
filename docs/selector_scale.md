# DFlash2 选择器强度消融

本实验检验一个假设。草稿训练后，候选词的独立得分与前后词的转移得分可能失去平衡，改变两者的相对权重有机会延长贪心验证的连续接受长度。实验只使用 98 条固定验证续写。

对每个候选词，SpecForge 的选择器将独立得分加上

\[
\langle E_{\mathrm{prev}}[p]\odot W h,\ E_{\mathrm{next}}[c]\rangle .
\]

这里的 \(p\) 是本条路径刚选中的词，\(c\) 是当前候选。各档从同一 BF16 矩阵 \(W\) 出发，在 CPU 用 FP32 乘以 0.75、0.875、1、1.125 或 1.25，再舍入到 BF16 一次。对应参数为 `candidate_selector.hidden_projection.weight`。每档独立走完七个位置，首个分歧可能改变后续位置的前驱。

## 一次回放五档

从项目根目录运行。示例选择 C 组第 50 步作为来源。若已有该权重的完整 [validation_prefix.py](../scripts/validation_prefix.py) 轨迹，可直接使用第二条命令。

```bash
source scripts/env.sh
src=work/pilot/runs/C/step-000050/serving
val=work/pilot/indices/val.jsonl
bindings=work/bindings.safetensors

python scripts/validation_prefix.py --out work/vprefix --val "$val" \
  --bindings "$bindings" --draft "C50=$src" --caps 128 192 --chunk 32

python scripts/selector_scale.py sweep --source "$src" \
  --reference work/vprefix/C50.trace.json --val "$val" --bindings "$bindings" \
  --out work/selector-C50
```

首轮以短预算筛选后继续训练的 C 第 200 步为起点。[原始五档结果](../evidence/selector-C200/report.json)中，0.75 是两种生成上限下的最高分，也是搜索下界。后续试验给 `sweep` 增加 `--lower`，用另一目录记录 0.5、0.625、0.6875、0.75、0.8125、0.875、0.9375、1 共八档。导出只接受该次运行实际验证过的倍率。

脚本沿用基准轨迹的分块大小，检查源权重、配置、验证索引、逐题 token 流和教师绑定表的哈希。每块仅执行一次骨干、词表投影和 top-16。五档共享隐态、候选 ID、独立得分和两张码表。五层正式草稿额外常驻的四张 256 × 2048 投影矩阵共 4 MiB。特征逐题读取，峰值分配显存和总耗时见 `manifest.json`。

比例 1 直接调用原始选择器。脚本逐题比较全部锚点的七位匹配掩码，并独立核对标签位移。任何差异都会中止。候选档只替换每个三字节记录中的选择器匹配掩码，独立 top-1 和 top-16 覆盖掩码逐项复用。

## 解释结果

在 `report.json` 中查看 `caps["128"]["1.125"]` 等条目。每一档与比例 1 配对。主看 128 上限，同时检查 192 上限、中文和英文及代码回归。

| 字段 | 含义 |
| --- | --- |
| `weighted_ratio` | 各语言 AL 代理比值的加权几何平均，中文占 60%，其余四组各占 10%。 |
| `paired_95_interval` | 各语言内按题配对重采样，默认 2,000 次，未校正多档筛选。 |
| `groups.zh.al_proxy` | 中文可见输出 token 总数除以模拟验证次数。首个 token 来自预填充，最终奖励 token 无需再发起一次验证。 |
| `groups.zh.first_failure` | 在实际走到的块上，各提议位置首次失败的次数。 |
| `coverage_miss`、`ranking_miss` | 首错中真实词未入 top-16、已入 top-16 但选择器选错的次数。换档会改变后续走到的锚点。 |
| `selector_recovered`、`selector_lost_top1` | 选择器纠正独立 top-1 错误或丢失其正确答案的次数。 |

这些指标在固定教师流上计算。线上教师数值、生成内容、随机采样和端到端速度需另外验证。保留 `manifest.json`、`report.json` 与五份 `*.trace.json`。可在无 GPU 的机器上重算其他输出上限，最长受原始续写长度限制。

```bash
python -S scripts/validation_prefix.py --out work/selector-C50 \
  --report-only --reference 1 --caps 96 128 192
```

## 按验证决策导出

以下比例仅演示命令。导出使用 CPU，在新目录写入完整权重，正式模型需约 790 MB 磁盘。工具拒绝覆盖已有目录。

```bash
python scripts/selector_scale.py export --source "$src" --sweep work/selector-C50 \
  --scale 1.125 --out work/C50-s1125
```

导出前核对源文件、五份轨迹、报告和目标投影的哈希。`serving/config.json` 按字节复制。比例 1 连同权重文件原样复制，其余档沿用 SpecForge 的 SGLang 键映射。工具将 `serving/model.safetensors` 重新载入 SpecForge，与只换过投影的源模型逐张量按位比较。核查结果保存在 `roundtrip.json`，`selection.json` 记录源与候选哈希、投影哈希、比例、验证证据和改动元素数。正式冻结前，使用新 `serving/` 与原权重运行配对线上验证。

## 本地测试

```bash
python -m unittest discover -s tests -p test_selector_scale.py
```

测试使用 98 条合成样本和小型 SpecForge 草稿，检查共享存储、骨干调用次数、等比回放、比例改变选择、未改动张量、独立回载后的完整轨迹，以及证据不匹配时的拒绝行为。
