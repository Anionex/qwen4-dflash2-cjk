# 复现实验

复现正式发布的 Tiled9600 请先看[完整训练与验收入口](tiled-reproduction.md)。本文还保留早期训练实验。

从仓库根目录或解压后的 `qwen4-dflash2-cjk/` 运行以下 Bash 命令。只核查已发布的验证结果，可直接从第一节开始。自行训练从第二节开始。[研究笔记](research-notes.md)记录各轮选择的依据，[实验约定](experiment.md)定义指标和验收条件。

## 直接生成

在单卡 Linux Blackwell 环境上，先按第二节准备 CUDA、Python 和 uv。下列安装模式只拉取主模型，跳过两个训练起点。模型仓只需草稿、配置和冻结收据。初次使用前，请审阅锁定的主模型分词代码和引擎补丁。

```bash
env -u SGLANG_SRC bash scripts/setup.sh --inference
HF_HUB_OFFLINE=0 env/train/bin/hf download Anionex/Qwen4-35B-A3B-DFlash2-CJK \
  model.safetensors config.json candidate.lock.json --revision 227507484d1781b39a6488a7ba32d9c4279d5390 --local-dir models/cjk
cmp evidence/release/candidate.lock.json models/cjk/candidate.lock.json
bash scripts/infer.sh '请用两句话解释为什么海边每天会有涨潮和退潮。'
```

已有三个文件时可以跳过下载，用 `--draft /path/to/draft` 指定目录。入口核验冻结收据、权重、配置及主模型文件，检查实际启用的八位置验证器和接受计数。默认贪心、单并发、关闭思考，最多生成 128 个 token。可用 `--max-new-tokens` 调整上限，提示、回答预算和验证块共用 32,768 个位置。首次启动包含内核编译和模型加载。正式速度以独立预热后的逐次计时为准。

## 1. 用 CPU 复算验证结果

以下三项只用 Python 3.12 标准库和仓库中的 `evidence/`。不需要模型、GPU、题面或网络。计算结果写到 `work/recheck/`，`cmp` 成功时没有输出。建议使用空的复算目录。

```bash
set -euo pipefail
R=work/recheck
mkdir -p "$R/vprefix" "$R/runtime-auto"

# 从实际训练日志和调度表重数监督位置
python3 scripts/supervision.py --run evidence/pilot/runs/C --step 50 \
  --out "$R/exposure.json"
cmp "$R/exposure.json" evidence/pilot/runs/C/step-000050/exposure.json

# 用逐锚点命中记录复算 12 份草稿在三种生成上限下的结果
cp evidence/vprefix/*.trace.json "$R/vprefix/"
python3 scripts/validation_prefix.py --report-only --out "$R/vprefix" \
  --reference incoai --caps 96 128 192 --draws 2000
cmp "$R/vprefix/report-96-128-192.json" evidence/vprefix/report-96-128-192.json

# 用已去除输入 token 序列的逐请求记录复算一次服务端验证
cp -R evidence/runtime-auto/{ar,incoai} "$R/runtime-auto/"
python3 scripts/bench_report.py --root "$R/runtime-auto" --phase greedy \
  --modes ar incoai --candidate incoai --iterations 1000
cmp "$R/runtime-auto/report-greedy.json" evidence/runtime-auto/report-greedy.json
```

第一项应得到 9,600 个锚点、66,421 个预测槽、43,270 个不同的预测位置。[第二项](../evidence/vprefix/README.md)在 98 条固定续写上模拟草稿路径。[第三项](experiment.md#数值路径筛选)重算 30 道验证题的实际计时和接受长度。两种评测口径分开解读。`cmp` 逐字节比较，若失败，先核对 Python 版本、输入文件和命令参数，再比较 JSON 字段及浮点差异。

## 2. 准备训练环境和权重

实测环境见 [runtime.json](../evidence/preflight/runtime.json)。主流程使用 Linux x86-64、单张 RTX PRO 6000 Blackwell、CUDA 13.0、Python 3.12、PyTorch 2.14.1+cu130。主机需先提供兼容的 NVIDIA 驱动、NVML、CUDA 编译工具链、Bash、Git、GNU patch、curl 和 uv。安装和首次下载需要访问 Python 包源、GitHub 和 Hugging Face。

[模型锁](../configs/models.lock.json)固定教师 `teacher` 和两套初始化 `original`、`incoai` 的版本、文件大小及摘要。三套文件合计约 45.2 GiB。首轮[完整前缀采集](../evidence/pilot/capture/summary.json)的五路 BF16 特征按每个位置 5 × 2,048 × 2 字节估算，约占 37 GiB。另留出运行环境、下载缓存、原始记录、冻结投影表、优化器和导出权重的空间。扩大长文池前按实际的输入加回答总长度重算磁盘需求。

```bash
set -euo pipefail
bash scripts/setup.sh
source scripts/env.sh
uv pip install --python env/train/bin/python opencc-python-reimplemented==0.1.7
uv pip check --python env/train/bin/python
```

[安装脚本](../scripts/setup.sh)检出固定提交的 SpecForge 和 SGLang，在 `env/train` 安装 [Linux 依赖](../configs/requirements-linux.txt)，给 `src/sglang` 应用采集补丁，核验 `models/{teacher,original,incoai}`，并写入 `work/runtime.json`。每次重新打开 Bash 都要在根目录执行 `source scripts/env.sh`。这里沿用安装脚本的解释器，数据脚本同样使用 `env/train/bin/python`。依赖清单已包含 PyArrow 26.0.1，OpenCC 需单独补装。安装脚本会检查实际 GPU，不能在纯 CPU 主机上完整通过。

下载器按 SHA-256 或 Git blob 摘要复核文件。[分词器](../scripts/common.py)会加载已锁定的本地自定义代码。先审阅模型代码及[补丁](../patches/)。环境脚本设置 `HF_HUB_OFFLINE=1`，模型与数据下载脚本仍会用 curl 获取本地缺少的文件。依赖清单固定了 Python 包版本，未打包系统驱动、编译器和全部 wheel。对照实验应保留本次运行的 `runtime.json` 与引擎配置。

## 3. 检查权重、对齐和长上下文

```bash
bash scripts/smoke.sh
bash scripts/profile.sh
```

- 核查 `work/roundtrip-{original,incoai}.json` 和 `work/tokenizer.json`。已发布的 [RadixArk](../evidence/roundtrip-original.json) 与 [IncoAI](../evidence/roundtrip-incoai.json) 记录各有 81 个张量逐位一致。
- 查看 `work/smoke/capture_alignment.json`、`work/smoke-train/alignment.json` 和 `work/smoke-train/reloaded.json`。16 条训练样本须完成 10 步更新并回载 `work/smoke-train/step-000010/serving/`。`smoke.sh` 只对该导出启动服务，仓库中的无草稿对照另有记录。
- 查看 `work/compare32.json` 和 `work/train32/profile.json`。[预检记录](../evidence/preflight/README.md)解释了为什么主实验采用完整预填充。预检权重不参与候选选择。常规离线训练依赖第一步生成的 `work/bindings.safetensors`。

## 4. 从固定来源重建提示

[数据说明](../data/README.md)列出训练源、基准、许可、过滤与去重方法。第三方数据遵循各自许可，详见[训练来源锁](../data/sources.json)、[公开基准锁](../data/public_sources.json)和 [NOTICE](../NOTICE)。只在本地复原第三方题面。尤其不要随复现包分发改写过的 KMMLU 提示。

完整重建程序需要发行版中的 `data/test.jsonl` 和 `data/public_ids.json`，用于跨分区去重和校验。缺少这两份文件的开发快照无法从头重建全部分区。此时仍能执行第一节，或使用已核验的七个非测试输入文件。完整重建会在隔离目录生成 `sealed/`，只把下面列出的七份文件复制到训练工作区。独立盲测时应由持有原始分区的一方完成重建，训练端只接收这七份文件。

```bash
test -s data/test.jsonl
test -s data/public_ids.json
D=.run/data/reproduced
python scripts/data_reproduce.py --teacher models/teacher --out "$D" --workers 4
mkdir -p work/prompts
cp "$D"/{train,train_medium,train_long,validation,validation_long,validation_public,smoke}.jsonl work/prompts/
```

[重建程序](../scripts/data_reproduce.py)会比对各项清单、题面与实际分词结果，完成后写出 `$D/verified.json`。预期为 [11,754 个唯一输入序列](../data/verified.json)。此过程只用教师分词器。`work/prompts/` 里的三份验证文件保持分开，供排序脚本逐一核验。

此时即使不重新训练，也可以复算已发布的[首轮排序](../evidence/pilot/ranking.json)。

```bash
python scripts/rank_validation.py --runs evidence/pilot/runs --data work/prompts \
  --matched-pilot --draws 2000 --out work/recheck/ranking.json
cmp work/recheck/ranking.json evidence/pilot/ranking.json
```

## 5. 生成、审计和采集

在同一工作区按顺序执行以下三步。每条命令结束后再启动下一条。中断时保留已完成的文件，使用相同的配置和目录重试。改变教师、采样策略或计算精度时，应分别指定新的 `STUDY` 和 `BANK` 目录。

```bash
DATA=work/prompts bash scripts/collect.sh generate
bash scripts/collect.sh audit
bash scripts/collect.sh capture
```

| 步骤 | 默认行为 | 复核位置 |
| --- | --- | --- |
| 生成 | 排除 16 条预检题，取短、中、长 800、140、80 条。训练用温度 1、top-k 20、top-p 0.95，上限 384。98 道验证题用贪心，上限 192 | `work/pilot/generated/{raw,validation}.jsonl` 保留原始文本、token、采样参数与结束原因。[对照摘要](../evidence/pilot/streams.json) |
| 审计 | 按回答 token 设每池目标 100,000，中文、日文、韩文、英文、代码的目标占比为 60%、10%、10%、10%、10%。按完整输入加实际回答长度分桶 | `work/pilot/audit-{AB,C,val}/`。首轮 [AB](../evidence/pilot/audit-AB/summary.json) 选入 99,693 个回答 token，[C](../evidence/pilot/audit-C/summary.json) 选入 97,546 个。以实际入选量和语言审计为准 |
| 回放 | 对训练和验证序列去重后完整预填充，保存第 19、23、27、31、35 层对应的五路特征。采集进程退出后，优化器只读取离线特征和冻结投影表 | `work/features/taps/` 与 `work/pilot/indices/{AB,C,val}.jsonl`。[采集对齐记录](../evidence/pilot/capture/capture_alignment.json) |

[collect.sh](../scripts/collect.sh) 的 `all` 模式会依次运行以上三步。需要复核截断、思考标记、混排或周期性重复时，可额外运行 `python scripts/continuation_audit.py train=work/pilot/generated/raw.jsonl --out work/pilot/language-signals.json`。这些信号用于定位样本，不能直接当作质量分。

[首轮生成记录](../evidence/pilot/streams.json)中的 `generation_code` 和[训练版本](../evidence/pilot/runs/code.json)分别标明阶段所用的项目提交。`raw_sha256` 覆盖原始 JSONL 字节。`ordered_streams_sha256` 的计算方法是按行拼接提示和回答 ID，用 [token_hash](../scripts/common.py) 对每行的小端 int64 序列取 SHA-256，再按原始顺序将各行的 32 字节摘要送入同一个 SHA-256。公开的[特征索引](../evidence/pilot/indices/)只保存相对路径、摘要和长度，实际训练需要自行采集张量。

## 6. 离线训练和早期验证

```bash
bash scripts/pilot.sh incoai original C B A
python scripts/rank_validation.py --runs work/pilot/runs --data work/prompts \
  --matched-pilot --out work/pilot/ranking.json
python scripts/supervision.py --run work/pilot/runs/C --step 50 \
  --out work/pilot/C50-exposure.json
```

`incoai` 和 `original` 分别只做验证。A 从 RadixArk 开始，B 从 IncoAI 开始，两者共用短输入池与锚点顺序。C 从 IncoAI 开始，按回答监督量将 60%、25%、15% 分给总长 ≤4,096、4,097–16,384、16,385–32,768 的三桶。首轮学习率 1e−5，随机种子 42，每步固定 192 个有效锚点，每条序列最多贡献 48 个。[调度器](../scripts/train_schedule.py)遇到短回答会增加样本。三组各运行 50 步，实际各访问 202 条序列、9,600 个锚点。见[实验配置](../configs/experiment.json)和[首轮证据](../evidence/pilot/README.md)。

[训练入口](../scripts/pilot.sh)把训练参数、调度、逐步日志和完成审计写到 `work/pilot/runs/<组名>/`。第 25 和 50 步各有 `validation.json`、`roundtrip.json` 和 `serving/`。`last.pt` 用于同一运行续训。改变学习率、锚点预算或损失时，指定新的 `RUNS`，避免混用优化器状态。初筛按语言加权后与未微调 IncoAI 比较，保留逐题配对区间。[指标定义](experiment.md#初筛指标)说明了这种固定续写估计的限制。

进一步实验按[学习率、贪心数据和前段锚点对照](reproduction.md#learning-rate-and-generation-controls)、[全词表蒸馏](reproduction.md#controlled-full-vocabulary-distillation)与[教师输出头核验](../scripts/soft_taps.md)操作。发表的 `evidence/` 保留运行参数、摘要、逐题验证分数、调度与审计，原始教师续写单独归档。特征库、优化器状态及中间权重不随发行包分发。重新生成时，采样和 GPU 数值路径可能改变续写。需要复核历史数字时，应优先使用第一节的原始记录和第四节的排序命令。

## 7. 线上对照和验收

- 服务端按[引擎准备与对照命令](reproduction.md#serving-comparisons)、[可比草稿范围](comparison.md)和[线上验证选型](experiment.md#线上验证选型)执行。在线验证读取 `work/pilot/prompts/validation.jsonl`，这是合并后的 98 题。[完整选型复现](reproduction.md#repeating-online-selection)按清单列出 28 份候选及 10 份固定对照。正式八位置对照与预检的四位置路径分开。
- 速度优化另见[引擎实验](engine-study.md)。独立的[权重与引擎四组对照](engine-factorial.md)保留同一调度与硬件，复算需要 NumPy。
- 候选锁定和验收按[冻结协议](freeze.md)进行。私有完整计时记录可用 [echo_audit.py](../scripts/echo_audit.py) 检查回答中的题面回显，再按服务端协议导出公开记录。
- Apple Silicon 单独使用 [Mac Hybrid Q4 协议](../scripts/mac_protocol.md)、[公开基准补充协议](../scripts/mac_public_protocol.md)和[复测与证据核验](../scripts/mac_release.md)。Mac 模型、运行时和构建环境需另行准备。

## 8. 在本地核对发行结果

从完整发行包的根目录运行。以下命令需要 Python 3.12 与 NumPy。第一次复算会读取每种模式的请求日志，并重新执行配对重采样和分布检验。输出单独保存在 `work/recheck-release/`。

```bash
set -euo pipefail
R=work/recheck-release
mkdir -p "$R"
python3 scripts/check_selection.py
python3 research/capacity_design/expanded_validation.py --release
python3 scripts/mac_release.py verify --root evidence/mac
python3 scripts/chinese_speed.py --out "$R/chinese_speed.json"
cmp "$R/chinese_speed.json" evidence/summary/chinese_speed.json
for script in results paired_results; do
  python3 "scripts/$script.py" --server evidence/server --mac evidence/mac --out "$R"
done
```

`scripts/check_selection.py` 从验证请求重算排序，逐个核对导出、权重平均的两端及首轮冻结收据。第二条选择命令复算扩展验证排名与正式发布收据。跨平台计算对数与指数时，数值库可能有末位舍入差异。脚本只在加权几何平均值与对应区间上容许最多两个浮点间距，所有差异均列入 `aggregate_roundoff`。排名、逐语言比值、样本量与哈希严格比较。

`chinese_speed.py` 单独重算[中文主比较](experiment.md#封存集上的主比较)。`results.py` 汇总两端的独立实验，`paired_results.py` 按对照补充逐题配对区间。复算目录不同会改变表内的相对链接，引用的源文件摘要应相同。如果跨平台的 `cmp` 检查未通过，请逐项核查差异和输入摘要，尤其留意区间端点使用的指数运算。
