# 从在线采集库构建 C 组训练索引

[live_select.py](../scripts/live_select.py) 只使用一个完整的 [live_capture.py 训练库](../scripts/live_capture.md)。示例复用 pilot 的 1,020 道训练题，贪心生成上限为 192 个 token。第二台机器只需第一台的原始验证索引清单，无需任何验证张量。

## 准备训练索引

在训练机的项目根目录执行。`--prompts` 必须是本次采集的完整输入文件，顺序与采集记录一致。`--out` 指向新目录。`--teacher`、`--draft`、`--bindings` 默认分别指向 `models/teacher`、`models/incoai` 和 `work/bindings.safetensors`。

```bash
source scripts/env.sh
python scripts/live_select.py --bank work/live-train \
  --prompts work/pilot/prompts/training.jsonl --val work/pilot/indices/val.jsonl \
  --out work/live-study/indices --tokens 100000 --anchor-budget 38400
```

脚本检查冻结教师与草稿的版本、草稿权重和配置指纹、教师两张绑定表、采集设置、五层特征、提示模板和原始训练池。它复用实时采集器的回执与导出检查，核对每份特征的文件哈希、位置、完整输入 ID 和损失遮罩。此过程需要顺序读取一次训练库。验证清单只读 `id` 和 `input_sha256`，若有 `prompt_sha256` 也检查。训练库中的任一行与验证清单冲突都会失败，未选中的行也要检查。

筛选沿用 [data_audit.py](../scripts/data_audit.py) 的文字判别和去重。完整回答与实际有特征的回答前缀都要通过语言检查，包括可见回答和整段输出。语言判断依据文字与代码特征，无法判断语义质量。默认要求至少 16 个有特征的回答 token。末尾尚未送回教师的奖励 token、停止后的多余提议和提示都不计入配额。保留原始采集库，不裁剪提示、回答或特征。

按实际送入训练的完整长度划分 ≤4,096、4,097–16,384、16,385–32,768 三档，目标监督比例为 60%、25%、15%。每档内中文、日语、韩语、英文、代码分别占 60%、10%、10%、10%、10%。`--tokens` 约束入选的不重复回答 token 总数。共同预算受最稀缺的格子限制，同时须能给每格保留至少一条完整记录。若缺格或预算连最低覆盖都无法满足，脚本会报错。整条选取造成的余量和实际比例写入报告。

| 文件 | 复核内容 |
| --- | --- |
| `C.jsonl` | 可直接训练的相对特征路径、完整输入与特征文件 SHA-256、提示指纹、采集配方和长度 |
| `audit.jsonl` | 全部题目的原始与对齐后语言判断、长度、拒绝原因与入选状态 |
| `summary.json` | 采集账本、教师与草稿指纹、验证清单摘要、15 格可用量和入选量、排程哈希及预计暴露量 |

`selection.tokens` 是入选回答总量。`planned.groups.all.supervised_tokens` 按预计访问次数累计，可能重复计入同一回答。`unique_response_tokens` 只计排程实际访问的不同回答，`unique_predicted_positions` 只计这些回答里被至少一个锚点监督过的位置。`prediction_slots` 包含重叠和重复的监督位置。`--anchor-budget` 单独限制有效锚点次数。

## 在训练机延后验证

训练命令使用与选样时完全相同的验证清单。`--defer-validation` 保留验证流指纹和隔离检查，导出后再由持有验证特征的机器统一验证。此库只提供 CE 所需的真实特征。示例沿用全回答锚点、种子 42、每次取样 48 个锚点、每批四次取样。若要限定前 128 个锚点，选样和训练命令都加 `--anchor-prefix 128`。

```bash
run=work/live-study/runs/C
python scripts/train.py --base models/original --init models/incoai \
  --bindings work/bindings.safetensors --arm C \
  --train work/live-study/indices/C.jsonl \
  --val work/pilot/indices/val.jsonl --defer-validation \
  --out "$run" --anchor-budget 38400 --anchors 48 --batch 4 \
  --seed 42 --lr 1e-5 --chunk 32 --checkpoint-loss --save-every 100

python scripts/live_select.py check --out work/live-study/indices \
  --run "$run" --report "$run/live-exposure.json"
```

`check` 用 [supervision.py](../scripts/supervision.py) 核对实际训练日志、模型和训练输入指纹、排程及逐步访问量。加 `--step 100` 可只核算已完成的前 100 步。完成整个排程时，实际暴露量还须逐组匹配预演结果。报告使用新的文件名，省略 `--report` 则直接输出 JSON。

仅作日志复核时可把 `indices/`、训练目录里的 `run.json`、`schedule.json`、`audit.json`、`progress.jsonl` 复制到第一台机器。无需特征或 GPU。在训练机加 `--hash-features` 可额外复核入选训练张量的字节哈希。此时要保留 `C.jsonl` 与采集库之间的相对路径。验证清单指向的张量在两种检查中都不会打开。

## 本机合成测试

```bash
PYTHONPATH="$PWD/scripts:$PWD/.run/SpecForge" .venv/bin/python -B \
  -m unittest discover -s tests -p test_live_select.py -v
```

夹具用真实的 10,240 维 BF16 张量和实时采集收据。为节省磁盘，端到端测试缩小了分桶阈值，另测真实边界。验证张量路径指向不存在的文件。
