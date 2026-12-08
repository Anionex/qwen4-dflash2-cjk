"""Single long-context infrastructure probe. Never train on this synthetic catalogue."""

import argparse
import random
from pathlib import Path

from common import prompt_ids, tokenizer, token_hash
from prompts_smoke import row, serialize


def build(tok, limit=32640):
    rng = random.Random(94822)
    sections = ["版画", "陶器", "雕刻", "织物", "摄影", "书法", "漆器", "装帧", "素描"]
    signals = ["标签完好", "图册缺页", "台座待修", "说明待印", "灯光待调", "位置已核", "音频缺失"]
    halls = ["北廊", "东厅", "回廊", "西厅", "南廊", "一楼", "二楼", "天井"]
    labels = [
        "春晓",
        "竹影",
        "月弧",
        "江岸",
        "晚潮",
        "墨石",
        "林下",
        "燕归",
        "帷幕",
        "清泉",
        "镜中",
        "初夏",
    ]
    records = []
    for i in range(1, 1401):
        records.append(
            f"{i:04d}｜{rng.choice(halls)}-{rng.randrange(1, 36):02d}｜{rng.choice(sections)}《{rng.choice(labels)}·{rng.choice(labels)}》｜{rng.randrange(1, 9)}件｜{rng.choice(signals)}"
        )

    def ask(num):
        return (
            "展馆交接目录如下。每行依次是条目号、展区和位置、作品、件数、交接备注。只以目录为准。\n"
            + "\n".join(records[:num])
            + "\n请分别找到编号 0014、0327、0611 的条目。逐项抄录展区位置、作品名称、件数和备注，再计算三项合计多少件。用中文回答。"
        )

    low, high = 611, len(records)
    while low < high:
        mid = (low + high + 1) // 2
        if len(prompt_ids(tok, ask(mid))) <= limit:
            low = mid
        else:
            high = mid - 1
    prompt = ask(low)
    for suffix in (
        "请保持目录中的原始编号。",
        "不要省略副标题。",
        "注明单位。",
        "按序列出。",
        "分行写。",
        "谢谢。",
    ):
        if len(prompt_ids(tok, prompt + suffix)) <= limit:
            prompt += suffix
    ids = prompt_ids(tok, prompt)
    if not limit - 10 <= len(ids) <= limit:
        raise ValueError(f"unexpected probe size {len(ids)}")
    return dict(
        row("zh", "retrieval", prompt, "original/probe32k"),
        prompt_tokens=len(ids),
        prompt_sha256=token_hash(ids),
        max_new_tokens=128,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/probe32k.jsonl"))
    parser.add_argument("--prompt-limit", type=int, choices=(32640, 32636), default=32640)
    args = parser.parse_args()
    probe = build(tokenizer(args.teacher), args.prompt_limit)
    args.out.write_bytes(serialize([probe]))
    print({k: v for k, v in probe.items() if k != "prompt"})
