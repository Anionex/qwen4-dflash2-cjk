# Mac Hybrid Q4 复测协议

本协议于 2026-12-09 北京时间候选冻结前确定。[原始登记](mac_protocol_initial.md) 的 SHA-256 为 `24072d31a0b2906d1c8ac9741e7cc9adfba388e788b7623d91b69cdaa1fbc9df`。登记抽样规则时只依据数据组提供的文件校验值、语言及场景分布，未读取封存题面或输出。Mac 表与云端 NVFP4 表分别报告。

## 预检后修订

初版按 Splash 默认路由和树验证。非测试题显示，部分被拒绝的候选也会通过同批专家路由影响首行数值。修订版 `linear` 固定专家矩阵内核，为 1 至 8 行的解码选择相同的投影及 MoE 计算方案，并让 3 个 DFlash2 草稿都沿一条链提议，关闭历史匹配。每个位置仍用 DFlash2 训练过的选择器，最多 7 个草稿 token。实际计算的逻辑行数和计数不变，AR 无提议，MTP 最多 2 个。各模式的 GDN 由此使用同一种顺序递推。题目、分层方法、计时、6 GiB 专家缓存与三轮设置均保持不变。数值复核及速度代价见[诊断记录](mac_numerics.md)。

## 固定样本与顺序

- 封存文件为 100 条 JSONL，SHA-256 为 `ce05e08abb15e9d533096846f216737268b308302c2fd13eeadcf37e8bbcd90c`。各行有 `id,lang,scenario,prompt`。冻结后用 `--final` 校验文件，强制沿用五种模式和下列设置。
- 从 zh、ja、ko、en、code 各取 12 条，共 60 条。对任一字符串 s 定义排序键为 UTF-8 的 `q4-mac-v1/` 加 s 的 SHA-256。每种语言内按场景键排序，每个场景按 ID 键排序，逐轮从各场景取下一题，跳过已空场景，取满为止。合并后按 ID 键排序。该规则给各语言同等题数，整体指标受各语言实际生成长度影响。
- 3 轮共 900 个计时请求。第一、三轮顺序出题，第二轮倒序。模式第一轮依次为 `ar mtp original incoai cjk`，第二轮倒序，第三轮把第一轮的 ar 移到末尾。每轮每模式用独立进程，先跑一条固定的非测试中文预热题，随后处理 60 条。丢弃预热数据，每题冷启 KV，重置原生 MTP 状态，保留同模式内权重与文件缓存。
- 另用 `mac_pilot.jsonl` 做正确性检查，逐行读取全词表 logits 会影响计时，审计记录与速度结果分开。速度测试不在运行中读取这些分数。

## 运行口径

设备为 Apple M5 Pro、48 GB 统一内存、macOS 26.6。普通版 [Hybrid Q4](https://huggingface.co/anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX) 的 11 个分片须逐一匹配配方中的 `sources/merged-sha256.json`。目标是混合量化，专家 gate/up 4 位、down 5 位，注意力投影和输出头 8 位。主模型、Metal 内核和验证配置在所有模式共用。固定 4096 token 上下文，最多新生成 128 token，允许正常 EOS，单并发，贪心。使用项目 `common.prompt_ids`，单用户消息、`reasoning_effort="off"`、`enable_thinking=False`。输入和输出哈希按小端 int64 计算。KV 用 Int8，GDN 状态用 Float32，专家缓存 6 GiB，PLE 缓存 32 MiB。8 GiB 专家缓存在预演触发系统内存预警，已排除。

- AR 按单行生成，零提议。MTP 由检查点自带的 MLX 头提议，深度 2。两者使用与草稿模式相同的模型目录结构，加载器需要原版草稿文件，但运行时绕过 DFlash2 提议及其特征保存。
- 3 个 DFlash2 目录均读取 BF16 `model.safetensors` 和 `config.json`。Splash 在加载时将投影重新量化为 Q8_0，其余指定张量保留 BF16。三组都沿用 Splash 根据最近 token 在 40525、56505 与全词表之间切换的草稿头。目标端用全词表验证全部候选行。脚本核对各模式提议数、MTP 头耗时、输出长度、接受计数和验证步数，缺少必要模式会失败。
- 端到端速度为输出 token 总数除以引擎总耗时，从 `beginColdRequest` 前计到 `end` 后，含 prefill、首 token、提议、验证及收尾。排除加载、分词、外部 MTP 头清空、预热、HTTP 和文件写入。解码速度为输出总数减去请求数后除以解码总时长。AL 为输出总数除以验证循环总数，含 prefill 首 token。AR 的 AL 留空。另报接受数除以提议数。三轮分开汇总，并按池化计数给出相对原版的变化。波动使用三轮的样本标准差及最小、最大值。
- 统计全体、语言、场景及语言与场景的组合。逐题比对同轮 AR 输出及同模式首轮输出，首个差异为从零开始的输出下标。审计模式对每个解码保留行单独遍历 248320 个目标分数，核对所选 token 是否为最大值，记录次高分、同前缀首处分叉的双侧分差和绝对位置。首 token 来自 prefill，这一步只比对输出 ID。到达生成上限时可有一个已验证但未发出的尾行。每个模式都正确选中自己的最大值，仍可能因不同目标计算路径产生分叉。不得据此声称所有输入都能逐 token 等价。

## 复现

使用 macOS 26.4 或更高版本的 Apple Silicon Mac、Xcode、Metal 工具链和 Python 3.12。项目分词环境实测为 transformers 5.19.0、xgrammar 0.2.9、tiktoken 0.14.0，MLX 子进程实测为 mlx 0.32.5、mlx-vlm 0.8.2。仅在隔离的新目录构建，使用完整 Git 检出，源码压缩包会缺少 `dev/benchmarks`。

```sh
export RECIPE="$PWD/.run/mac/recipe"
git clone https://github.com/Anionex/qwen4-mac-recipes.git "$RECIPE"
git -C "$RECIPE" checkout c63af32d569bd939d978d2099561d096672ef228
git clone https://github.com/incoai/splash.git "$RECIPE/splash-subset"
git -C "$RECIPE/splash-subset" checkout 150a5c52b1a89f6ed398ca2079a477daf7ca993f
make -C "$RECIPE/splash-subset" -j2 build/splash.metallib build/host-step.metallib
git -C "$RECIPE/splash-subset" apply ../splash.patch
git -C "$RECIPE/splash-subset" apply ../nvfp4.patch
uv venv --python 3.12 .run/mac/mlx
export MLXPY="$PWD/.run/mac/mlx/bin/python"
uv pip install --python "$MLXPY" -r "$RECIPE/requirements-mac.txt"
"$MLXPY" "$RECIPE/build_splash.py"
"$MLXPY" scripts/mac_build.py "$RECIPE"
"$MLXPY" scripts/mac_kernel.py "$RECIPE" --profile linear
export RECIPE="$RECIPE/linear"
```

设置 `Q4` 为上述 Hybrid Q4 的目录，`TEACHER` 为锁定的 RadixArk 教师分词目录，`ORIGINAL` 和 `INCOAI` 为各自的 BF16 草稿目录。`CJK` 指向[冻结流程](../docs/freeze.md)生成的候选目录，须含 `model.safetensors`、`config.json` 和 `candidate.lock.json`。沿用冻结流程中的 `SEALED` 源目录与收据中的 `LOCK_SHA`。Mac 主组读取该目录原始的 100 题文件，独立抽样。云端组装的 200 题文件和选题列表仅供服务器使用。项目 Python 负责分词与编排，Metal 和 MLX 使用 `MLXPY`。

直接调用 `mac_bench.py` 时，`--final` 校验题集摘要和运行参数。以下命令先单独核对候选锁、权重和配置。只在冻结完成并获准解封后运行。

```sh
mac_run() {
  .venv/bin/python -B scripts/mac_bench.py --recipe "$RECIPE" --worker-python "$MLXPY" \
    --weights "$Q4" --teacher "$TEACHER" --original "$ORIGINAL" --incoai "$INCOAI" "$@"
}
(
set -eu
PYTHONPATH=scripts .venv/bin/python -B - "$CJK" "$LOCK_SHA" <<'PY'
from pathlib import Path
import freeze
import sys
freeze.read_seal(Path(sys.argv[1]), expected=sys.argv[2])
PY
mac_run --input scripts/mac_pilot.jsonl --candidate "$CJK" --audit --repeats 1 --tokens 128 --out .run/mac/final-audit
mac_run --input "$SEALED/test.jsonl" --candidate "$CJK" --per-lang 12 --final --out .run/mac/final
)
```

进度按轮次与模式分别原子落盘。相同命令续跑时核对运行计划，仅复用已完成的整批。系统内存预警会中止本次独立进程组，正常后可以沿用原命令。

## 公开证据

按[公开补充组协议](mac_public_protocol.md)完成七模式计时。将独立审计、主组和补充组的私有结果分别保存在 `.run/mac/final-audit/`、`.run/mac/final/` 和 `.run/mac/public/`。其中的 `inputs.json` 和原始 `raw.jsonl` 含可逆的输入或输出 token 序列。题面、逐批日志、模型链接和中间导出目录都留在本机。

使用 [mac_release.py](mac_release.py) 从三个私有目录生成脱敏包。输出目录必须尚不存在。核对候选摘要及各组请求数后，**仅发布通过 `verify` 复算的新目录**。包内同名的 `raw.jsonl` 仅含脱敏后的逐请求指标、摘要和差异记录。完整文件清单、复算边界及缺少补充组时的披露方式见[发布与核验说明](mac_release.md)。

```sh
.venv/bin/python -B scripts/mac_release.py pack \
  --root .run/mac --candidate "$CJK" --out .run/mac/publish-v1
.venv/bin/python -B scripts/mac_release.py verify --root .run/mac/publish-v1
```
