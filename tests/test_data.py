"""Unit and CLI checks. Fake token arrays exercise accounting only, never benchmarks."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from data_audit import (
    LANGS,
    BUCKETS,
    audit,
    bucket_of,
    choose,
    detect,
    languages,
    parse_bucket_mix,
    parse_mix,
    read,
    write_jsonl,
)
from prompts_filter import Dedup
from prompts_smoke import smoke, serialize
from train_groups import bucket, BUCKETS as TRAIN_BUCKETS

ANSWERS = {
    "zh": "接下来先比较每一组的出席率，再解释各组人数为什么不同。",
    "ja": "それぞれの記録を比較して、違いを日本語で簡潔に説明します。",
    "ko": "각 모임의 기록을 비교하고 차이를 한국어로 정리해 보겠습니다.",
    "en": "Here is the requested summary of the three attendance records.",
    "code": "def solve(items):\n    return sum(items)\n",
}


def fake():
    rows = []
    for i, (group, plen) in enumerate(zip((60, 25, 15), (42, 5000, 17000))):
        for lang, weight in zip(LANGS, (60, 10, 10, 10, 10)):
            n = group * weight // 5
            key = f"{i}-{lang}"
            rows.append(
                dict(
                    id=key,
                    lang=lang,
                    scenario="fixture",
                    prompt=f"test {key}",
                    prompt_ids=[5] * plen,
                    output_ids=[6] * n,
                    text=ANSWERS[lang] + f" {i}",
                )
            )
    return rows


class DataTests(unittest.TestCase):
    def test_detect(self):
        for lang, text in ANSWERS.items():
            self.assertEqual(detect(text + "<|im_end|>"), lang)
        self.assertEqual(
            languages("<think>We should identify the participants.</think>それぞれの記録を比較します。")[1],
            "ja",
        )
        self.assertEqual(languages("<think>I need to think about this")[3], "open_think")
        self.assertEqual(detect("123 ..."), "unknown")
        self.assertEqual(detect("「希望」"), "unknown")
        self.assertEqual(detect("normal text without enough stopwords"), "unknown")
        self.assertEqual(detect("```python\ndef g(x):\n    return x\n```"), "code")

    def test_dedup(self):
        seen = Dedup()
        self.assertIsNone(seen.add("Ａ、B 42!"))
        self.assertEqual(seen.add("a b ３. "), "exact")
        self.assertIsNone(seen.add("如何在雨天合理安排一次三小时的亲子绘画活动并为参加者提供必要指导？"))
        self.assertEqual(
            seen.add("如何在雨天合理安排一次三小时的亲子绘画活动并为参加者提供必要指导？请按时间排序。"),
            "near",
        )
        self.assertIsNone(seen.add("Unrelated daily note", check_only=True))
        self.assertIsNone(seen.add("Unrelated daily note", check_only=True))
        seen.add("Unrelated daily note", force=True)
        self.assertEqual(seen.add("Unrelated daily note", check_only=True), "exact")

    def test_public_plan(self):
        from data_public import PLAN, SPEC, gsm_group

        meta = json.loads((ROOT / "data/public_manifest.json").read_text())
        self.assertEqual(meta["sources_sha256"], hashlib.sha256(SPEC.read_bytes()).hexdigest())
        self.assertEqual(gsm_group("A group has 72 seats?"), gsm_group("A group has 91 seats!"))
        for split, plans in PLAN.items():
            record = meta["splits"][split + "_public"]
            self.assertEqual(record["by_language_benchmark"], {f"{k}/{b}": n for k, b, n in plans})
            self.assertEqual(set(record["languages"]), set(LANGS))
            self.assertLessEqual(record["max"], 3500)
            if split == "test":
                self.assertEqual(record["groups"], record["rows"])

    def test_token_alignment(self):
        class Tok:
            vocab_size = 248320

            def apply_chat_template(self, *args, **kwargs):
                return [5] * 42

            def decode(self, seq):
                return ANSWERS["zh"] + " 0"

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            good = fake()[0]
            write_jsonl(d / "allowed", [good])
            write_jsonl(d / "raw", [good])
            report, _ = audit([d / "raw"], d / "allowed", 16, Tok())
            self.assertFalse(report[0]["rejected"])
            write_jsonl(d / "raw", [good | {"text": "changed"}])
            with self.assertRaisesRegex(ValueError, "token alignment"):
                audit([d / "raw"], d / "allowed", 16, Tok())
            write_jsonl(d / "raw", [good | {"output_ids": [248077] * 20}])
            report, _ = audit([d / "raw"], d / "allowed", 16)
            self.assertIn("draft_mask", report[0]["rejected"])

    def test_prompt_invariants(self):
        m = json.loads((ROOT / "data/manifest.json").read_text())
        lm = json.loads((ROOT / "data/long_manifest.json").read_text())
        self.assertEqual((ROOT / "data/smoke.jsonl").read_bytes(), serialize(smoke()))
        seen = set()
        has_train = False
        for name, spec in {**m["splits"], **lm["splits"]}.items():
            if name == "smoke" or name.startswith("test"):
                continue
            path = ROOT / f"data/{name}.jsonl"
            if not path.is_file() and name in {"train", "train_medium", "train_long", "validation_long"}:
                # The release stores hashes and a builder for the generated files.
                spec_check = json.loads((ROOT / "data/verified.json").read_text())["splits"][name]
                self.assertEqual((spec["rows"], spec["sha256"]), (spec_check["rows"], spec_check["sha256"]))
                continue
            if name == "train":
                has_train = True
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), spec["sha256"])
            n = 0
            for r in read(path):
                self.assertNotIn(r["id"], seen)
                self.assertEqual(hashlib.sha256(r["prompt"].encode()).hexdigest()[:20], r["id"])
                seen.add(r["id"])
                n += 1
                if "bucket" in r:
                    self.assertEqual(
                        bucket_of({"prompt_ids": range(r["prompt_tokens"]), "output_ids": range(512)}),
                        r["bucket"],
                    )
            self.assertEqual(n, spec["rows"])
        if has_train:
            self.assertTrue({x["id"] for x in smoke()} <= seen)

    def test_bucket_boundaries(self):
        for n in (1, 4096, 4097, 16384, 16385, 32768):
            obj = dict(prompt_ids=range(n - 1), output_ids=[1])
            self.assertEqual(bucket_of(obj), BUCKETS[TRAIN_BUCKETS.index(bucket(n))])
        self.assertEqual(bucket_of(dict(prompt_ids=range(32768), output_ids=[1])), "overflow")

    def test_small_pilot(self):
        pool = {k: [] for k in LANGS}
        for x in fake():
            x["output_ids"] = [7] * 128
            pool[x["lang"]].append(x)
        mix = parse_mix("zh=60,ja=10,ko=10,en=10,code=10")
        selected, r = choose(pool, mix, 4096, parse_bucket_mix("60,25,15"))
        self.assertEqual(len(selected), 15)
        self.assertEqual(r["selected"], 15)
        self.assertTrue(all(v["records"] == 1 for v in r["cells"].values()))
        self.assertEqual(r["tokens"], 15 * 128)
        _, r = choose(pool, mix, 128, parse_bucket_mix("60,25,15"))
        self.assertEqual(r["selected"], 0)
        selected, r = choose(pool, mix, 4096, parse_bucket_mix("100,0,0"))
        self.assertEqual(len(selected), 5)
        self.assertEqual(r["realized_bucket_mix"]["short"], 1)
        with self.assertRaises(ValueError):
            parse_bucket_mix("0,-5,95")

    def test_language_mismatch_duplicate_and_prompt_gate(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            good = fake()[0]
            bad = good | {"text": ANSWERS["ja"]}
            write_jsonl(d / "allowed", [good])
            write_jsonl(d / "raw", [bad, good, good, good | {"text": "<think>理由是这里没有回答问题。"}])
            report, pools = audit([d / "raw"], d / "allowed", 16)
            self.assertIn("response_language", report[0]["rejected"])
            self.assertIn("duplicate_id", report[2]["rejected"])
            self.assertIn("open_think", report[3]["rejected"])
            self.assertEqual(len(pools["zh"]), 1)
            write_jsonl(d / "raw", [good | {"prompt": "new prompt"}])
            with self.assertRaises(ValueError):
                audit([d / "raw"], d / "allowed", 16)

    def test_joint_cli(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = fake()
            original = serialize(rows)
            (d / "raw").write_bytes(original)
            cmd = [
                sys.executable,
                str(ROOT / "scripts/data_audit.py"),
                str(d / "raw"),
                "--out",
                str(d / "out"),
                "--tokens",
                "2000",
                "--bucket-mix",
                "60,25,15",
            ]
            for i in range(3):
                p = d / f"allowed{i}"
                write_jsonl(
                    p,
                    [
                        {k: r[k] for k in ("id", "lang", "scenario", "prompt")}
                        for r in rows[5 * i : 5 * i + 5]
                    ],
                )
                cmd += ["--prompts", str(p)]
            ok = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=20)
            summary = json.loads(ok.stdout)
            self.assertEqual(summary["realized_mix"], parse_mix("60,10,10,10,10"))
            self.assertEqual(summary["realized_bucket_mix"], parse_bucket_mix("60,25,15"))
            self.assertEqual(summary["tokens"], 2000)
            self.assertEqual(len(summary["cells"]), 15)
            self.assertEqual((d / "raw").read_bytes(), original)
            selection = list(read(d / "out" / "selected.jsonl"))
            self.assertEqual(sorted(selection, key=lambda r: r["id"]), sorted(rows, key=lambda r: r["id"]))
            failure = subprocess.run(cmd + ["--tokens", "5"], capture_output=True, text=True, timeout=20)
            self.assertNotEqual(failure.returncode, 0)
            self.assertEqual((d / "raw").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
