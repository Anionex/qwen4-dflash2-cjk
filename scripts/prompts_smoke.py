"""Original, fixed training prompts. No answers or test inputs are loaded here."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = [
    (
        "zh",
        "dialogue",
        "同事开会总说“有空再整理”。我想约个明确的截止时间，又不想让他觉得被催。请给我三种语气自然的说法，各说说适合什么情况。",
    ),
    (
        "zh",
        "reasoning",
        "一条步道长 9 公里，上坡、平路、下坡各占三分之一。小林每小时分别走 3、5、6 公里，中间休息两次，每次 8 分钟。从上午 8 点 20 分出发，他几点到？请列步骤并核对单位。",
    ),
    (
        "zh",
        "writing",
        "用第一人称写一个旧物交换会上的小故事。开头出现一只走慢十分钟的钟，结尾再让读者明白它为什么一直没有被修好。控制在三百字左右。",
    ),
    (
        "ja",
        "explanation",
        "なぜ晴れた日の夕方には影が長くなるのでしょうか。小学生にも伝わるように、机の上の物でできる実験と、観察するときのポイントを説明してください。",
    ),
    (
        "zh",
        "planning",
        "图书馆要办一场九十分钟的旧书修补体验，只有一位老师、十二位读者和三套工具。请排一份能让每个人动手的流程，留出收拾时间。",
    ),
    (
        "ko",
        "dialogue",
        "처음으로 동네 독서 모임을 진행하게 됐어요. 책을 끝까지 못 읽은 사람도 자연스럽게 참여할 수 있는 첫 인사와 질문 다섯 개를 한국어로 써 주세요.",
    ),
    (
        "zh",
        "analysis",
        "咖啡店试行自带杯优惠。上周一共卖了 680 杯，其中自带杯 85 杯。本周卖了 750 杯，其中自带杯 135 杯。请向店长解释数量和占比如何变化，再提出两项下周值得记录的数据。",
    ),
    (
        "code",
        "coding",
        "Write a Python function that coalesces touching or overlapping half-open integer intervals. Return sorted intervals without mutating the input. Reject reversed endpoints, skip empty ranges and include four executable assertions. Output only Python code.",
    ),
    (
        "zh",
        "explanation",
        "给刚开始学摄影的人讲清楚焦距、拍摄距离和画面透视之间的关系。用同一把椅子做示范，设计两组能在家里复现的对照照片。",
    ),
    (
        "en",
        "writing",
        "Draft a short note to the volunteers who catalogued our community theater's costume collection. Mention the missing size labels, thank them for preserving handwritten notes, and suggest how we could make the next session easier.",
    ),
    (
        "zh",
        "structured",
        "把这段口头交接改写成一份待办清单，按负责人分组，明确截止时间和待确认项。原话是“周二前小周定下展架数量，我周三拿到平面图后再问物业能不能进场，胸牌交给阿岚，印刷时间还没定。”",
    ),
    (
        "ja",
        "planning",
        "商店街で月に一度、子ども向けに短い朗読会を開きます。会場は小さな書店で、使える椅子は八脚です。雨の日の対応も含め、準備から片付けまでの手順を日本語でまとめてください。",
    ),
    (
        "zh",
        "reasoning",
        "一个整数除以 5 余 2，除以 7 余 4。请找出 50 到 150 之间所有这样的整数，说明为什么不会漏掉别的答案，再用代入法验证。",
    ),
    (
        "ko",
        "writing",
        "작은 빵집에서 이번 달부터 종이 봉투를 원하는 손님에게만 드리기로 했습니다. 이유를 간단히 밝히고 손님이 어떻게 요청하면 되는지 알려 주는 안내문을 한국어로 두 가지 톤으로 작성해 주세요.",
    ),
    (
        "zh",
        "dialogue",
        "朋友想跟着视频学拉小提琴，练了两周后觉得自己没有天分。我该怎么接话才能让他愿意说出具体的困难？请先写一段对话，再解释为什么这样问。",
    ),
    (
        "code",
        "coding",
        "Implement a JavaScript function groupByDay(events) that groups ISO-8601 timestamps by UTC calendar day and preserves the original order within each group. Return a Map and give tests for an offset crossing midnight and an empty array. Output JavaScript only.",
    ),
]


def row(lang, scenario, prompt, source):
    uid = hashlib.sha256(prompt.encode()).hexdigest()[:20]
    return dict(id=uid, lang=lang, scenario=scenario, prompt=prompt, source=source)


def smoke():
    return [row(*entry, "original/smoke") for entry in SEED]


def serialize(records):
    return "".join(
        json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in records
    ).encode()


if __name__ == "__main__":
    sys.stdout.buffer.write(serialize(smoke()))
