# Mac 公开基准补充组

这组独立于 [Mac 主复测](mac_protocol.md)。方案在冻结前登记，未接触公开封存题面。数据组在 [清单](../data/public_manifest.json) 中锁定 80 题的 `test_public.jsonl`，SHA-256 为 `3359be5025f75b1350e311cb39bd0151b44f2782f50944609ea5a7b263951d1c`。脚本在解封后按此核对。

从 zh、ja、ko、en、code 每组各取 4 题，共 20 题。依据同机预检的各模式请求时间、启动及预热开销和交付余量，在读取补充集之前决定题数。若 20 题预计无法按时完成则用每组 3 题，共 15 题。若 15 题也无法完成则报告缺口。本机启动器在启动整个流程时接收该配额，主组仍固定每语言 12 题。选定后不依补充组测量结果变更样本数。

按 `SHA256(UTF-8("q4-mac-public-v1/" + s))` 从小到大生成稳定顺序。各语言内先按基准名轮转。单个基准内按场景轮转，每个场景先取排序靠前的 ID。跳过空分组，合并后按 ID 键排序。每个模式复用相同输入。扩展组在原版及 incoai 之后、CJK 之前依次加入 TC-v1 与 OnPolicy Distill，共 7 模式。20 题、15 题各重复 3 轮，分别为 420、315 次计时请求。两种新增草稿必须成对传入。省略这两个参数可复现五模式版，共 300 或 225 次计时请求，顺序、预热、内存、采样和统计均与主复测相同。额外的 `selection.json` 保存源文件摘要、选中 ID、基准和场景，`by-benchmark.json` 记录各基准分组指标。小样本速度结果仅针对这些输入，未测各基准的任务正确率。

正式打包的补充组要求七模式齐全。五模式版只用于独立复现，需另选输出目录。`PUBLIC_TEST` 指向原始 80 题文件，默认与主组源文件同目录。公开集另存时改用该目录下的 `test_public.jsonl`。

```sh
PUBLIC_TEST="${PUBLIC_TEST:-$SEALED/test_public.jsonl}"
.venv/bin/python -B scripts/mac_public.py \
  --input "$PUBLIC_TEST" --candidate "$CJK" \
  --recipe "$RECIPE" --worker-python "$MLXPY" --weights "$Q4" --teacher "$TEACHER" \
  --original "$ORIGINAL" --incoai "$INCOAI" --tc "$TC" --onpolicy "$ONPOLICY" \
  --out .run/mac/public --per-lang 4
```

`TC` 和 `ONPOLICY` 对应[版本锁](../configs/models.lock.json)中的 `tc` 和 `onpolicy` 目录。其余环境变量及依赖见主复测说明。复用原命令可从已完成的批次继续。

补充组的 `release/` 是本地中间产物。按[发布与核验说明](mac_release.md)合并主组、补充组和独立审计，公开 `mac_release.py pack` 生成并通过 `verify` 复算的新目录。原始题面、可逆的输入输出 token 序列及逐批工作目录留在本机。
