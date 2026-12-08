# 从 DFlash2 实时生成路径采集教师特征

[live_capture.py](live_capture.py) 只接受已校验的训练或验证题。它使用冻结的 Qwen4 NVFP4 教师、锁定的 IncoAI BF16 草稿、TP 1、单并发、宽度 8、贪心和自然 EOS。脚本在 SGLang 的调度器完成初始化后安装本进程的钩子，复用 [block_parity.Trace](block_parity.py) 的位置校验和张量快照。服务源码、教师与草稿权重均保持不变。同步复制和落盘会改变计时，采集时的速度不能用于正式性能报告。

## 单题探针和批量采集

从项目根目录的 Bash 登录环境运行。使用已校验的评测引擎和已有的完整预填充 IncoAI 服务 JSON。若需新建配置，可运行下面的 `servers.py` 命令。应沿用要复现实验的 MoE 内核、草稿注意力后端及 GDN 设置，保持 `--width 8 --prefill -1`。

```bash
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
python scripts/servers.py --out work/live-servers --candidate models/incoai \
  --context 32768 --prefill -1 --width 8
server=work/live-servers/incoai.json
bank=work/live-probe01
python -u scripts/live_capture.py capture --server "$server" \
  --prompts data/validation.jsonl --split validation --limit 1 \
  --out "$bank" --max-tokens 64 --timeout 180
python scripts/live_capture.py verify --out "$bank"
```

脚本按源文件顺序选题。可加 `--ids a,b` 或 `--ids @work/ids.txt`，每行一个 ID，`--limit` 在筛选后生效。每个问题单独调用一次引擎。训练用 `--split train`，验证用 `--split validation`，不同拆分使用独立的新目录。训练池包含 train、train_medium 和 train_long，验证池包含 validation、validation_long 和 validation_public。允许使用这些池的子集或合集，原始池放在 `--data` 指定的目录，默认为 `data`。脚本按 [verified.json](../data/verified.json) 校验所在原始池，逐一核对 ID、题面、语种、场景、聊天模板和已有 token 哈希。它拒绝封存路径、跨拆分题目、重复题目和放不下原始提示、答案预算及最后八行验证窗口的请求。不会截短提示或重新编码已有回答来拼接输入。

首次运行固定教师、草稿、引擎源码摘要、GPU、服务配置、采集代码、输入文件、题序及采样设置。每一题先核对引擎回执，再原子写出带完整性校验的 `records/` 收据。中断后重跑相同命令，逐题复核已有收据和特征文件，缺失收据的题目重新生成。不同配置或题组选用新目录。对同一目录并发采集会失败。最终以 `verify` 成功及 `summary.json` 中的 `usable` 数量判断可用样本数。若所有回答都过短，仍会保留完整原始记录，空索引无法用于训练。

## 每个位置的含义

完整预填充只接受从零开始的一段真实提示行。每轮验证的实际输入路径为一个锚点和七个候选。接受 h 个候选时，教师提交的输入行是锚点和前 h 个候选，向用户新增的输出则是前 h 个候选和一个教师奖励 token。下一个锚点必须等于上一步的奖励 token。脚本逐轮检查该关系、真实的 `accept_lens`、`new_seq_lens`、实际写出的 token 和连续位置。随后重建回答，按首个 EOS 或长度上限裁定可见范围，与引擎返回的完整 `output_ids`、验证轮数、命中直方图和接受率逐一比对。

* 最后一个奖励 token 可能尚未作为输入送回教师。原始回答保留它，特征索引只覆盖有真实输入行的前缀。若 EOS 在已接受的候选内且可见，它有真实输入行，因而保留。
* 一轮命中可能越过 EOS 或长度上限。QA 保留整轮提议路径和实际命中量，训练张量只写可见且已提交的行。停止后重叠调度额外发射的整轮不计入索引。任何可见 token、位置或计数不符都会失败。
* 真实五组 BF16 特征对应层 19、23、27、31、35 的输出，在层 20、24、28、32、36 的注意力输入处取得。每个位置共 10240 个 BF16 值，约 20 KiB。10 万个提示与监督 token 合计约 1.91 GiB，另外预留元数据、最长单题的工作内存和第二套对照库空间。生成过程中不需要全词表 logits 落盘。

| 文件 | 用途 |
| --- | --- |
| `responses.jsonl` | 每题完整原始提示、输入 ID、输出 ID、解码原文、引擎文本、停止原因和贪心设置，供语言与质量审计 |
| `qa.jsonl` | 逐题事件和 `counts`。`steps[].offset` 从首个回答 token 记为零，`path` 为锚点加七个实际提议，`accepted` 不含锚点，`commit` 含锚点，`bonus` 为本轮教师奖励 token |
| `aligned.jsonl` | 与有特征的前缀逐 token 相同的回答及其独立解码，用于同序列的受控重放。记录 `unfed_tail` 和原始停止原因 |
| `features.jsonl` 和 `taps/*.safetensors` | 可直接给 `train.py --train` 或 `--val` 和 `validation_prefix.py --val`。张量包含实际 `positions`、`input_ids`、`hidden_states`、`loss_mask`，提示不计损失，至少需两个连续回答行 |
| `recipe.json`、`resolved.json`、`summary.json` | 独立采集协议、引擎实配及最终账本哈希。已提交但越过可见终点的行计入 `discarded_after_stop`，未送回教师的末尾 token 计入 `unfed_tail_tokens` |

QA 的语言标记仅作描述。训练配比和筛选另按 [data_audit.py](data_audit.py) 执行。原始回答可直接接受 `continuation_audit.py` 和 `data_audit.py --audit-only` 检查。若用 `pools.py prepare` 和 `partition` 重建索引，给它传 `aligned.jsonl` 或其经过审计的子集。训练和验证必须保持分离。此采集器只提供现有 CE 训练需要的特征，不生成 KL 目标头状态。

## 补充试验可保留全部合格回答

[live_select.py](live_select.py) 默认按 15 格共同预算选样。显式传入 `--all-eligible` 时，保留通过原有回执、特征、拆分、去重、最短长度和语言检查的每条完整回答，沿用采集顺序。15 格都要有样本。这个选项与 `--tokens` 互斥，适合少数格子的稀缺样本会大幅压缩其他格子时使用。C 组的 `controlled_visits` 仍按有监督的回答 token 数调度，长度目标为 60%、25%、15%，每档中、日、韩、英、代码目标为 60%、10%、10%、10%、10%。

```bash
source scripts/env.sh
study=work/live-all
val=work/pilot/indices/val.jsonl
python scripts/live_select.py --bank work/live-train --out "$study/indices" \
  --prompts work/pilot/prompts/training.jsonl --val "$val" --all-eligible --anchor-budget 38400
python scripts/train.py --arm C --base models/original --init models/incoai \
  --bindings work/bindings.safetensors --train "$study/indices/C.jsonl" \
  --val "$val" --defer-validation --out "$study/runs/C" --anchor-budget 38400 \
  --anchors 48 --batch 4 --seed 42 --chunk 32 --lr 1e-5 --checkpoint-loss --save-every 100
python scripts/live_select.py check --out "$study/indices" --run "$study/runs/C" \
  --report "$study/exposure.json"
```

`indices/summary.json` 的 `selection.pool` 统计整个合格池的构成，`planned.usage` 统计排程预计访问量。训练后 `check` 复核选样账本、索引、排程和已执行日志。`exposure.json` 中 `usage.with_reuse` 给出含复用的实际监督比例，`usage.distinct_visited` 按实际访问过的不同回答去重，`usage.cells` 列出每格未访问量、锚点和不同预测位置。上限较小时，合格池中的部分样本可能没有被使用。加 `--step 100` 并更换报告文件名可复核中间检查点。更多用量定义见[在线选样说明](../docs/live-select.md)。

## 在完全相同的监督序列上比较两条路径

先完成上述单题或批量采集。以下命令重算同一份 IncoAI 草稿在实时特征上的 selector 命中掩码，以及相同输入经教师完整重放之后的掩码。重放库和两个 trace 目录都应使用独立新路径。两个离线进程使用相同的绑定、后端、分块和草稿，采集和重放各自卸载教师后再运行离线评估。

```bash
python scripts/continuation_audit.py "live=$bank/responses.jsonl" --out "$bank/language.json"
python scripts/validation_prefix.py --out "$bank/prefix" --val "$bank/features.jsonl" \
  --bindings work/bindings.safetensors --draft incoai=models/incoai --caps 64 128 192
python scripts/live_capture.py compare --out "$bank" --trace "$bank/prefix/incoai.trace.json" \
  --report "$bank/live-only.json"

export SGLANG_SRC="$PWD/src/sglang"
source scripts/env.sh
replay=work/replay-probe01
python scripts/teacher.py --stage capture --server configs/teacher-capture.json \
  --prompts "$bank/aligned.jsonl" --out "$replay" --batch 1
python scripts/validation_prefix.py --out "$replay/prefix" --val "$replay/features.jsonl" \
  --bindings work/bindings.safetensors --draft incoai=models/incoai --caps 64 128 192
python scripts/live_capture.py compare --out "$bank" --trace "$bank/prefix/incoai.trace.json" \
  --replay-index "$replay/features.jsonl" --replay-trace "$replay/prefix/incoai.trace.json"
```

默认输出 `comparison.json`。匹配依据包括每题 ID、顺序、完整输入的 SHA-256、实际监督长度、语言、场景、草稿权重与配置。两次重放应使用全部可训练行，不加 `--ids`。如实时配置指定了非默认 MoE 或 GDN 设置，重放的教师 JSON 也应采用相同设置并记录差异。脚本检查两次 SpecForge 重放的版本、绑定、分块与设备信息。两套教师执行路径仍可能存在内核、归约次序或批形状差异。

* `qa.counts.al` 使用完整可见回答 token 数除以实际验证次数，包括预填充返回的首 token。只有预填充时为 null。
* `live_al_on_aligned_prefix` 和 `offline_al_proxy` 都只统计有真实特征的同一段回答。前者按实际锚点截到有效监督末尾，后者从头模拟固定流的贪心验证步进。分母均排除只剩最后一个 token 的锚点。
* `different_accept_lengths` 和 `first_different_anchor` 仅在实际访问的同一锚点比较连续命中长度。`different_match_bits` 统计每个可比较槽位命中标签与否的变化，含首次未命中之后的槽位。两个不同的错误候选会产生相同的未命中位，无法由掩码还原具体离线候选。逐题差异能定位问题，归因需要进一步做 [同块前向对照](block_parity.md)。

原始题面、输出、路径、特征和收据属于私有材料。对外展示时只导出允许公开的去标识统计。若只需本机 CPU 合成验证，可运行以下命令。

```bash
python -B -m unittest discover -s tests -p test_live_capture.py -v
```
