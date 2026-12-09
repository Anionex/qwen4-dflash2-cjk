# 训练词表与短树验证的组合

[组合入口](../scripts/branch_combo.py) 在临时目录中复制锁定的 SGLang 评测源码，复用 [engine_variant.py](../scripts/engine_variant.py) 逐文件检查和应用[草稿头补丁](../patches/sglang-hotpath-head.patch)。源目录和模型权重不变。进程先核对[训练词表](../patches/sglang-hotpath-vocab65536.json)的 SHA-256 与教师版本，再由补丁验证有序 ID。词表来自训练组 C 的 1,778 条回答，构造规则见 [hotpath_vocab.py](../scripts/hotpath_vocab.py)。

短树和长链共用同一张草稿图。草稿对 65,536 行 BF16 权重做投影，恢复全局 ID 后将每个位置的 16 个候选送入原条件选择器。教师仍对 248,320 词取贪心结果。缩词表会改变提议，尤其需检查低频词及分语言接受长度。独立的草稿头副本占 256 MiB，另有索引、图及注意力工作区。

输入长度加输出上限再加 16 不超过 2,048 时走[短树](branch-tree.md)，其余请求从预填充起使用另一张完整线性验证图。两种后端都要求单请求、单卡、贪心、宽 8、完整无缓存文本预填充。

- `dual` 使用独立的树和线性注意力后端。
- `pages` 在短树上进一步共享各节点可见的完整历史页，每个节点分别打包祖先和尾页。长链沿用标准 QSA。

## 验证集运行

先按[复现说明](reproduce.md)准备评测树、权重和验证输入。在新的 Bash 进程中从仓库根目录运行，避免继承上轮实验变量。单独检查补丁不需要 GPU，页共享的 CUDA 探针需要 SM100 或 SM120。

```bash
set -e
export SGLANG_SRC="$PWD/src/sglang-eval"
source scripts/env.sh
out=work/combo
mkdir -p "$out"
python scripts/branch_combo.py --prepare-only > "$out/source.json"
python scripts/servers.py --out "$out/servers" --candidate models/incoai \
  --width 8 --prefill -1 --draft-backend flashinfer --check-weights incoai
server="$out/servers/incoai.json"
python scripts/branch_pages.py --probe-pages "$out/pages.json" --trials 50
for backend in dual pages; do
  python scripts/branch_combo.py --backend "$backend" --server "$server" --mode incoai \
    --split validation --phase greedy --out "$out/$backend-probe" --probe-only \
    --prewarm-contexts 320,2304,768,3500
  python scripts/branch_combo.py --backend "$backend" --server "$server" --mode incoai \
    --split validation --phase greedy --out "$out/$backend" --policy mass7 \
    --prompts work/pilot/prompts/validation.jsonl --ids @configs/runtime-validation.txt \
    --natural-eos --max-new-tokens 128 --repeats 2 --prewarm-contexts auto
  python scripts/branch_replay.py --server "$server" \
    --raw "$out/$backend/incoai/greedy/raw.jsonl" --out "$out/$backend/replay.json" --strict
done
```

页探针对照原版打包与 TRT-LLM 输出，检查 15 种前缀的有效页、末页补零、持久 KV 和可见长度。使用 `pages` 前确认探针通过。对照缩词表单链时使用 `--policy chain7` 和新输出目录。对照相同结构的全词表时用 [branch_dual.py](../scripts/branch_dual.py) 或 [branch_pages.py](../scripts/branch_pages.py)，省略 `--backend`。比较草稿权重时应给每份权重使用相同的引擎和词表。

`manifest.json` 的 `hardware.engine_source` 保留原版目标模型的源码哈希，组合补丁、改动的提议模块、词表与脚本哈希单列于 `tree/`。调度进程检查预热与捕图时确实产生形状为 7 × 65,536 的提议 logits。每次请求结束后核对请求 ID、路由标记、两侧图调用和接受直方图。`tree.json` 中 `shortlist_graphs_launched` 计入重叠调度多发的轮次，`verifies` 仅统计服务端计入的轮次。原版线性教师强制回放只检查走树的可见输出位置，详见[逐前缀检查](branch-tree.md#逐前缀正确性检查)。原始输入及生成 ID 留在私有目录。

## 在独立 Python 进程中推理

先执行上面的环境配置和服务器配置生成命令。将以下代码保存为项目根目录下的脚本运行。每个进程进入一次 `isolated()`，保持临时目录至引擎关闭。使用 `backend="pages"` 前单独核对页探针。

```python
from pathlib import Path
import bench
import branch_combo as combo
from common import prompt_ids, tokenizer


def main():
    cfg = bench.load("work/combo/servers/incoai.json")
    with combo.isolated() as verify:
        import sglang
        from sglang.srt.entrypoints.engine import Engine
        verify(sglang)
        tok = tokenizer(Path(cfg["model_path"]))
        engine = combo.engine_class(Engine, policy="mass7", backend="dual")(**cfg)
        try:
            bench.inspect_engine(engine, cfg, "DFLASH")
            ids = prompt_ids(tok, "为什么海边每天会出现涨潮和退潮？")
            settings = bench.params("greedy", 128, natural=True)
            reply = engine.generate(input_ids=ids, sampling_params=dict(settings))
            audit = engine.audit(reply, len(ids), settings)
            print(tok.decode(reply["output_ids"], skip_special_tokens=True))
            print(audit["tree"]["route"], audit["counts"], audit["head"])
        finally:
            engine.shutdown()


if __name__ == "__main__":
    main()
```

同步生成结束后、开始下一个请求前调用一次 `engine.audit`。它读取当前调度器快照，不计入解码时间。采样、并发、多模态、前缀复用、约束解码和分块预填充需要独立验证。
