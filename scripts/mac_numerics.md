# Mac 贪心复现检查

下文使用 [5 条独立小样](mac_pilot.jsonl)，每种语言一条。先在 4 种模式间比较，再用 2 份额外公开草稿复核。所有结果都来自候选冻结之前的预检，不能用作 CJK 权重的验收数字。

## 逐步定位

首个输出由 prefill 产生。对 decode 的每个保留行，独立遍历 248320 个目标分数，检查所选 ID 的分数达到本行最大值。逐题保存所有输出 ID，记录第一个分叉的零基下标、绝对位置和分叉前两侧的 top1、top2、分差。8 位有效数字的分数记录用于交叉核对。每次输出上限 128，新请求重置 KV，每轮、每模式独立进程，设备和缓存设置见[主协议](mac_protocol.md)。

| 运行配置 | 核对目标行 | 核对发出 token | 和 AR 输出相同的对数 |
|---|---:|---:|---:|
| 默认 | 1880 | 1872 | 1 / 15 |
| 固定专家矩阵内核 | 1845 | 1841 | 2 / 15 |
| 统一内核，保留树并逐路径重算 GDN | 1823 | 1820 | 11 / 15 |
| 统一内核并使用单链 | 1822 | 1820 | 15 / 15 |
| 单链再加入 TC-v1、OnPolicy | 2734 | 2730 | 25 / 25 |

默认配置 14 个首分叉中有 12 处为 top1 与 top2 互换。各模式都选中了本模式该行最大值。单链配置下和无草稿相比，4 模式审计的 1365 对解码行、6 模式审计的 2275 对解码行，前两名 ID 和导出分数均相同。

### 拒绝候选也会影响行内分数

日文 probe3 的首个解码位置固定为 3 行验证。把后两行都设为 99821 或都设为 110983，两组提议全部被拒绝。首行 top1 均为 15303，分数却分别为 20.102331 和 20.151915。逐层记录同一行的 40 层 × 7 个位置。首差在第 1 层（零起算）MoE FFN 输出的第 522 维，2048 个 BF16 元素中仅该维变化，从 0.005828857421875 到 0.005859375，间隔为 1 ULP。最后一层的 FP32 残差流相对 L2 差约 0.00967。

该版本 [MoE.h](https://github.com/incoai/splash/blob/150a5c52b1a89f6ed398ca2079a477daf7ca993f/runtime/metal/abi/MoE.h#L68-L84) 和 [moe_gguf.metal](https://github.com/incoai/splash/blob/150a5c52b1a89f6ed398ca2079a477daf7ca993f/runtime/metal/kernels/shared/moe_gguf.metal#L27-L33) 依据同一专家所接收的行数切换列向量与矩阵实现。使用上游 [stageExpertTiles](https://github.com/incoai/splash/blob/150a5c52b1a89f6ed398ca2079a477daf7ca993f/runtime/metal/BackendInstrumentation.hpp#L91-L98) 固定专家矩阵内核后，两组拒绝候选的 280 个位置全部相同。单独使用 BF16 KV、停用 int8 激活、同时实施二者均未消除默认内核的后缀敏感性。

### 对齐单行、批量和树形路径

固定专家矩阵内核后，1 行 AR 与 3 行线性验证首次差异在第 0 层 mixer 输出，仍为 1 个 BF16 间隔。仅把解码投影和 MoE 计算方案的选择依据统一为 8 行，实际输入数、逻辑行数、计数和运行顺序保持原值，5 题的 1 行与填入被拒绝候选的 3、8 行路径遂得到相同的 32-token 输出和导出分数。

同一日文样本中，8 行直链和实际 DFlash2 分支树的首行首次在第 38 层线性注意力输出出现差别。[GDN 解码实现](https://github.com/incoai/splash/blob/150a5c52b1a89f6ed398ca2079a477daf7ca993f/runtime/metal/kernels/decode/gdn.metal#L572-L593) 对直链顺序递推，对分支树使用变换后的查询及路径系数。保留 DFlash2 学习式选择器，每个位置只取一个子节点，不再拼接历史匹配候选，使所有模式采用同样的顺序递推。四组控制比较（两种后缀、1 对 3 行、3 对 8 行、8 行对原草稿）各 280 个位置全部相等。全词表最大值和小样本跨模式一致性均应在新的模型或运行时上重新验证。

### 保留分支树的独立实验

在另一份引擎里保留学习式分支树和历史匹配。每个节点从当前块开始前的状态出发，仅对自身的祖先和本节点按因果顺序重算 GDN。实际审计时，1265 个同前缀行对中有 1159 对的前两名 ID 和导出分数一致。原版和 incoai 都在中文 probe1 的输出下标 127 及韩文 probe4 的下标 77 首次选出与 AR 不同的 token。两题均出现前两名互换。中文分叉处 AR 与树的 top1 分差分别为 0.035297 和 0.016419，韩文分别为 0.225097 和 0.278753。全部保留行都选中了各自的最大值。其余数值差异的来源尚未定位，正式复测保留单链配置。

原始试验的内部名称是 `tree_exact`。复现脚本用 `tree_replay` 区分这条实验路径，二者生成的 Metal 源文件 SHA-256 均为 `1e525ee8637545aebc8efdb1a611acf6627a41b5301a7aeadd7208e51e0ca8a9`。用该脚本在新目录重新编译后，20 次请求的完整输出 ID 和所有保留行的前两名记录均与原试验相同，包含上述四处分叉。

## 性能代价

每格为两轮合并的引擎端到端 tok/s，括号为两轮各自吞吐的样本标准差。最后一列按合并速度计算。默认方案的生成序列、长度与单链方案不同，速度变化同时受计算路径和输出影响。

| 方案 | 默认 | 固定专家矩阵 | 保留树并重算 GDN | 单链 | 单链相对默认 |
|---|---:|---:|---:|---:|---:|
| AR | 28.36 (0.57) | 26.11 (2.17) | 25.45 (1.51) | 28.32 (0.10) | −0.15% |
| 原生 MTP | 31.01 (1.53) | 29.44 (1.94) | 31.04 (1.26) | 28.89 (2.99) | −6.83% |
| 原版 DFlash2 | 30.45 (2.51) | 27.05 (0.05) | 28.76 (0.12) | 27.53 (1.05) | −9.60% |
| incoai | 32.05 (1.04) | 31.13 (1.57) | 30.10 (1.47) | 26.61 (1.58) | −16.96% |

单链每种模式两轮均合计 920 个输出 token。30 次跨模式比较和 20 次同模式重复比较均相同。该 Mac 上 6 GiB 专家缓存的独立小样没有显示 DFlash2 吞吐优势。

## 重放检查

先按[主协议](mac_protocol.md)构建基础 `native-mtp-batch`。将 `BASE_RECIPE` 指向初始配方根目录，保留主协议定义的 `mac_run` 函数。审计工作目录含本机权重链接，逐层对照脚本仅允许固定小样的审计输入。其 `controls.json` 保存 ID、全词表核验产生的前两名和接受计数，`layers.json` 仅列出有差异的层与位置。

```sh
for profile in default staged linear; do
  RECIPE="$BASE_RECIPE"
  if [ "$profile" != default ]; then
    "$MLXPY" scripts/mac_kernel.py "$BASE_RECIPE" --profile "$profile"
    RECIPE="$BASE_RECIPE/$profile"
  fi
  OUT=".run/mac/replay-$profile"
  mac_run --input scripts/mac_pilot.jsonl --audit --repeats 1 --tokens 128 --out "$OUT-audit"
  mac_run --input scripts/mac_pilot.jsonl --repeats 2 --tokens 128 --out "$OUT-timing"
  .venv/bin/python -B scripts/mac_diagnose.py --recipe "$RECIPE" --audit "$OUT-audit" --out "$OUT-trace" --trace
done
```

省略 `--trace` 可对五题运行每题 32 token 的拒绝候选对照。构建 `--profile aligned` 可检查已统一计算方案但仍允许分支树的过渡版本。按主协议调用 `mac_run` 时加 `--tc "$TC" --onpolicy "$ONPOLICY"` 可重放 6 模式小样审计。

独立的分支树实验使用新建的输出目录。脚本会核实上游 GDN 和 Metal 后端源码的哈希，单独编译后端和着色器，不改写基础引擎。

```sh
"$MLXPY" scripts/mac_kernel.py "$BASE_RECIPE" --profile aligned
"$MLXPY" scripts/mac_tree.py --recipe "$BASE_RECIPE" --out .run/mac/tree-replay
RECIPE="$PWD/.run/mac/tree-replay/tree"
mac_run --input scripts/mac_pilot.jsonl --audit --repeats 1 --tokens 128 --out .run/mac/tree-replay-audit
mac_run --input scripts/mac_pilot.jsonl --repeats 2 --tokens 128 --out .run/mac/tree-replay-timing
```
