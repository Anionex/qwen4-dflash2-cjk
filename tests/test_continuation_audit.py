"""Local fixtures exercise diagnostics and pairing without loading any evaluation prompts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import continuation_audit as audit


def row(key="sample", *, lang="ja", text="ここでは日本語の文章を簡潔に説明します。", n=40, cap=60,
        plen=50, source="synthetic/train"):
    ids = list(range(100, 100+n))
    if n and n < cap:
        ids[-1] = audit.EOS
    return dict(id=key, lang=lang, prompt="PRIVATE_FIXTURE_PROMPT", scenario="explanation",
                prompt_ids=[25]*plen, output_ids=ids, text=text, source=source, teacher_revision="fixed",
                sampling=dict(temperature=1.0, max_new_tokens=cap),
                finish_reason=dict(type="length" if n == cap else "stop"))


class ContinuationAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, rows):
        path = self.dir / (name + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
        return path

    def test_boundaries_source_and_finish(self):
        rows = [row(str(i), n=n, cap=40, plen=t-n)
                for i, (n, t) in enumerate([(40, 4096), (15, 4097), (40, 16384), (38, 16385), (40, 32768)])]
        rows[-1].pop("source")
        rows[-1]["benchmark"] = "public-benchmark"
        data = audit.analyze([str(self.write("raw", rows))])["runs"]["run1"]
        self.assertEqual({k: v["rows"] for k, v in data["by_bucket"].items()},
                         {"short": 1, "medium": 2, "long": 2})
        self.assertEqual(data["all"]["tokens"], 173)
        self.assertEqual(data["all"]["signals"]["hit_cap"], 3)
        self.assertEqual(data["all"]["signals"]["early_stop"], 2)
        self.assertEqual(data["ids_by_signal"]["under_16_tokens"], ["1"])
        self.assertEqual(data["all"]["signals"]["duplicate_text"], 5)
        self.assertEqual(len(data["cells"]), 4)
        self.assertIn("public-benchmark", {c["source"] for c in data["cells"]})
        self.assertEqual(audit.observe(row(n=40, plen=32729)).bucket, "overflow")
        capped_stop = row(n=40, cap=40)
        capped_stop["finish_reason"] = "stop"
        obs = audit.observe(capped_stop)
        self.assertIn("hit_cap", obs.signals)
        self.assertNotIn("early_stop", obs.signals)

    def test_thought_and_unicode(self):
        mixed = row(text="<think>This is the English reasoning for the task.</think>日本語の説明です。�<|im_end|>")
        obs = audit.observe(mixed)
        self.assertEqual(obs.marker, "delimited")
        self.assertTrue({"fffd_tail", "think_marker", "thought_mismatch"} <= obs.signals)
        self.assertNotIn("fffd_interior", obs.signals)
        self.assertEqual(obs.response, "ja")
        interior = audit.observe(row(text="ここで�説明します。"))
        self.assertIn("fffd_interior", interior.signals)
        self.assertNotIn("fffd_tail", interior.signals)
        self.assertTrue({"fffd_tail", "fffd_interior"} <= audit.observe(row(text="�途中です。��")).signals)
        self.assertIn("open_think", audit.observe(row(text="<think>thinking")).signals)

    def test_script_hints(self):
        mixed = audit.observe(row(text="これはWordです。Natural languageの一部です。"))
        self.assertTrue({"latin_word", "latin_phrase", "latin_touching_cjk"} <= mixed.signals)
        self.assertEqual(mixed.latin_words, 3)
        self.assertIn("other_cjk", audit.observe(row(lang="ko", text="일상 대화에 中文插入語가 있습니다.")).signals)
        self.assertIn("other_script", audit.observe(row(text="これはпримерの文章です。")).signals)
        ignored = audit.observe(row(text="日本語の記録です。 `API` https://example.org/a\n```js\nconst value = 1;"))
        self.assertEqual(ignored.latin_words, 0)
        self.assertIn("unclosed_fence", ignored.signals)
        self.assertFalse(audit.script_hints("code in English here", "code")[0])

    def test_cycles_and_nonoverlapping_span(self):
        r = row(n=21, cap=40)
        r["output_ids"] = [5, 7]*10 + [audit.EOS]
        obs = audit.observe(r)
        self.assertEqual(obs.repeat_tokens, 20)
        self.assertTrue({"short_cycle", "cycle_at_end"} <= obs.signals)
        self.assertEqual(audit.periodic([3, 4]*8), (0, False))
        self.assertEqual(audit.periodic([8]*19+[9]), (19, False))
        self.assertFalse(audit.repeated_span([1]*35))
        self.assertTrue(audit.repeated_span(list(range(12))*3))

    def test_pairing_is_by_identity(self):
        left = self.write("first", [row("a"), row("b"), row("extra", text="他の文章です。")])
        right = self.write("other", [row("b", n=60), row("a", text="日本語に一部Englishが混じる。")])
        runs = [f"warm={left}", f"cold={right}"]
        data = audit.analyze(runs)
        comp = data["comparisons"]["cold"]
        self.assertEqual(comp["shared_rows"], 2)
        self.assertEqual(comp["reference_only_ids"], ["extra"])
        self.assertEqual(comp["equal_output_ids"], 1)
        self.assertEqual(comp["changed_signals"]["hit_cap"]["other_only"], ["b"])
        self.assertEqual(comp["changed_signals"]["latin_touching_cjk"]["other_only"], ["a"])
        with self.assertRaisesRegex(ValueError, "pairing"):
            audit.analyze(runs, True)
        changed = self.write("changed", [row("a", plen=51)])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            audit.analyze([str(left), str(changed)])
        subset = self.write("subset", [row("a")])
        comp = audit.analyze([str(left), str(subset)])["comparisons"]["run2"]
        self.assertNotIn("duplicate_text", comp["changed_signals"])

    def test_invalid_inputs_and_sealed_guard(self):
        bad = self.write("bad", [row("dup"), row("dup")])
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            audit.load_run(bad)
        with patch.object(audit, "read") as reader:
            with self.assertRaisesRegex(ValueError, "held-out path"):
                audit.load_run(self.dir/"sealed"/"raw.jsonl")
            reader.assert_not_called()
        with self.assertRaisesRegex(ValueError, "held-out row"):
            audit.observe(dict(row(), split="test_public"))
        with self.assertRaisesRegex(ValueError, "output budget"):
            audit.observe(row(n=10, cap=9))

    def test_cli_no_text_or_paths_and_immutable_input(self):
        path = self.write("raw", [row(text="PRIVATE_FIXTURE_COMPLETION")])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cmd = [sys.executable, "-B", str(ROOT/"scripts/continuation_audit.py"),
               "base="+str(path), "other="+str(path), "--require-paired"]
        dest = self.dir/"nested"/"report.json"
        subprocess.run([*cmd, "--out", str(dest)], check=True, capture_output=True, timeout=15)
        payload = dest.read_text()
        self.assertNotIn("PRIVATE_FIXTURE", payload)
        self.assertNotIn(str(self.dir), payload)
        self.assertEqual(json.loads(payload)["comparisons"]["other"]["shared_rows"], 1)
        fail = subprocess.run([*cmd, "--out", str(path)], capture_output=True, timeout=15)
        self.assertNotEqual(fail.returncode, 0)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
