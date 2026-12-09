# 候选冻结与封存验收

正式发布使用 [Tiled9600 独立分区](tiled-reproduction.md)，封存前已用 `--panel independent` 绑定[新面板](../data/independent-acceptance.json)。下文的 100 步示例与权重平均仅说明早期流程。

先按验证集选定唯一的服务权重、步数和评测配额，再打开测试集。三个命令均从仓库根目录运行，使用 Python 3.11 或以上标准库。离线机器保留同一版本的 `scripts/{freeze,common,prompts_smoke}.py`、[模型锁](../configs/models.lock.json) 和 [数据承诺](../data/verified.json)。两个输出目录都必须是新目录。脚本最后写入完成标记，拒绝覆盖已有目录。

## 1. 依据验证集冻结候选

以下示例假设选中以 IncoAI 初始化的第 100 步。把 `RUN`、步数、初始化别名和配额换成实际选择。完整 Git 检出可省略 `--revision`，在没有 Git 的快照上应传入快照对应的完整 40 位提交号。

```bash
mkdir -p work
RUN=work/train-B
REV=$(git rev-parse HEAD)
(
set -C
python scripts/freeze.py seal \
  --candidate "$RUN/step-000100/serving" --init incoai --step 100 \
  --selection "$RUN/step-000100/validation.json" --revision "$REV" \
  --subset fast=original:4,long:2,public:all \
  --subset sample=original:1,long:1,public:2 \
  --out work/frozen >work/seal.receipt.json
)
LOCK_SHA=$(python -c 'print(__import__("json").load(open("work/seal.receipt.json"))["lock_sha256"])')
```

`seal` 只读取模型、选择证据和预先公布的元数据。它逐字节复制并复核 `model.safetensors` 与 `config.json`，在 `work/frozen` 创建只读副本和 `candidate.lock.json`。在独立位置保存收据及选择证据。收据里的 `lock_sha256` 是整个锁文件的 SHA-256，复制到别的机器时用这份收据核对。清单内的摘要用于一致性检查，没有数字签名。

`--selection` 支持以下三种证据。

- 训练检查点旁的 `validation.json`。脚本同时核对上一级 `run.json` 的初始化和步数范围，以及 `roundtrip.json` 的导出哈希、逐位一致性与配置差异。
- `bench_report.py` 输出的验证报告。至少一个验证模式的草稿权重和配置哈希都要与候选一致。
- 独立的验证决策 JSON。必须包含 `"split": "validation"`、`candidate_sha256` 与 `config_sha256`，可另附评分、取舍及验证结果引用。锁内仅保留证据的哈希和类型。

默认登记 `all`、`original`、`long` 和 `public` 四组。每个额外的 `--subset` 用 `名称=套件:数量,...` 指定。数字是每种语言各取的条数，五组按 `zh/ja/ko/en/code` 计，省略的套件不入选，`all` 保留该套件全部样本。示例中 `fast` 共 110 条，`sample` 共 20 条。每套件每种语言的上限分别为原创 15、长文 4、公开 12，取全量时保留各语言本来的数量。

各语言内部，原创按场景、长文按长度桶、公开按基准分组。用带版本前缀的 SHA-256 排序组名和组内 ID，按语言序号轮换起始组并逐组轮取。输出 ID 保留来源文件中的顺序。相同套件较小的配额始终是较大配额的子集。

## 2. 显式组装测试集

仅在候选和配额已固定后执行。令 `SEALED` 指向本次授权打开的目录。默认从该目录依次读取 `test.jsonl`、`test_long.jsonl` 和 `test_public.jsonl`。若公开集单独存放，追加 `--public-sealed-dir "$PUBLIC"`。

```bash
python scripts/freeze.py assemble --candidate work/frozen \
  --lock-sha256 "$LOCK_SHA" --sealed-dir "$SEALED" --out work/acceptance
python scripts/freeze.py verify --candidate work/frozen \
  --lock-sha256 "$LOCK_SHA" --test-dir work/acceptance
```

`assemble` 先复核收据、候选与已有承诺，然后校验三份源文件的字节、分层计数和题目 ID。它按原创 100、长文 20、公开 80 的顺序为每条记录追加 `suite`，生成 `test.jsonl`、`ids/*.txt` 和最后的 `freeze.json`。迁移后可再次运行 `verify`，直接从组合文件还原三份源文件的字节并重算全部子集，无需访问原始目录。

## 3. 各模式独立验收

每个 `bench.py --split test` 进程启动引擎前都会核验完整 v1 清单、组合文件、三份来源和已登记的选题。候选要匹配冻结权重和配置，各公开草稿分别匹配模型锁内唯一权重及同目录配置。所有模式使用同一份 200 条组合文件。用 `--ids @路径` 选组，采样的 `--sample-ids @路径` 应包含在所选组中。省略两个选项即使用全量。独立的两 token 分布探针使用专用输入。

批量运行时，[compare.sh](../scripts/compare.sh) 自动为两个文件参数添加 `@`，并读取组合文件旁的 `freeze.json`。例如按事前确定的两组配额运行以下命令。

```bash
IDS=work/acceptance/ids/fast.txt SAMPLE_IDS=work/acceptance/ids/sample.txt \
  bash scripts/compare.sh test work/bench-fast work/acceptance/test.jsonl \
  work/frozen ar mtp original incoai candidate
```

仅跑公开套件时用 `IDS=work/acceptance/ids/public.txt` 并取消 `SAMPLE_IDS`。不同配额使用独立结果目录，报告写明实际组名与条数。公开题目是按项目模板构造的解码速度样本，不能将其结果当作各基准的官方准确率。

发布权重时可附带 `candidate.lock.json` 与 `freeze.json`。后者记录冻结时间（UTC+8）、代码与模型版本、初始化、训练步数、验证证据摘要、各来源和组合文件的 SHA-256 以及各组选题摘要，不含私有路径或题目正文。单独保管组合题目、选题文件和完整运行日志。对外日志的导出与复核见[复现说明](reproduction.md)。

### 权重平均的步数

若 `serving/` 的同级目录有 [blend.py](../scripts/blend.py) 生成的 `blend.json`，`--step` 填两端检查点步数的和。未训练的初始化计零步。例子中 CE400 和 Early100 各占一半，总训练开销对应 400 + 100 步，两条学习率日程互相独立。冻结记录的 `validation_selection.endpoints` 分别保存两个步数、系数与模型哈希，`blend_sha256` 绑定完整的算术、输入与回载记录。脚本会检查教师、初始化、导出、配置、步数和系数。
