"""Synthetic ledgers only. No tokenizer, model or prompt fixtures required."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import echo_audit as echo


def row(uid="a", benchmark="KMMLU", response=(2, 3, 4, 99)):
    prompt = [1, 2, 3, 4, 9, 3, 4, 5]
    return dict(role="measure", benchmark=benchmark, suite="public" if benchmark else "original",
                id=uid * 20, input_ids=prompt, input_tokens=len(prompt), output_ids=list(response),
                prompt_sha256=echo.token_hash(prompt), prompt="PRIVATE FIXTURE", session="PRIVATE SESSION",
                meta={"text": "PRIVATE OUTPUT"}, source_id="PRIVATE INDEX", scenario="PRIVATE LABEL")


def brute(prompt, output, minimum):
    longest, covered = 0, set()
    for i in range(len(prompt)):
        for j in range(len(output)):
            k = 0
            while i+k < len(prompt) and j+k < len(output) and prompt[i+k] == output[j+k]:
                k += 1
            longest = max(longest, k)
            if k >= minimum:
                covered.update(range(j, j+k))
    return longest, len(covered)


class EchoAuditTest(unittest.TestCase):
    def test_overlapping_and_disjoint_spans(self):
        prompt = [1, 2, 3, 4, 9, 3, 4, 5, 6]
        self.assertEqual(echo.overlap(prompt, [1, 2, 3, 4, 5, 6], 4), (4, 6))
        self.assertEqual(echo.overlap(prompt, [1, 2, 3, 4, 0, 3, 4, 5], 3), (4, 7))
        self.assertEqual(echo.overlap(prompt, [2, 3, 4], 4), (3, 0))
        self.assertEqual(echo.overlap(prompt, [11, 12], 1), (0, 0))
        self.assertEqual(echo.overlap([8] * 32768, [8] * 512, 16), (512, 512))
        self.assertEqual(echo.overlap([8] * 4, [8] * 512, 4), (4, 512))

    def test_exact_against_independent_reference(self):
        rng = random.Random(904)
        for _ in range(750):
            a = [rng.randrange(4) for _ in range(rng.randrange(18))]
            b = [rng.randrange(4) for _ in range(rng.randrange(18))]
            k = rng.randrange(1, 8)
            self.assertEqual(echo.overlap(a, b, k), brute(a, b, k), (a, b, k))

    def test_public_source_selection_and_repeated_trials(self):
        rows = [dict(role="warmup"), dict(role="boundary"), row(), row(response=[99]),
                row("b", "MGSM", [1, 2, 3]), row("c", None)]
        report = echo.audit(rows, 3, public_only=True)
        self.assertEqual(report["questions"], 2)
        self.assertEqual(report["long_echo_questions"], 2)
        self.assertEqual(report["total"]["requests"], 3)
        self.assertEqual(report["by_source"]["KMMLU"]["requests"], 2)
        self.assertEqual(report["by_source"]["KMMLU"]["questions"], 1)
        self.assertEqual(report["by_source"]["KMMLU"]["long_echo_questions"], 1)
        self.assertEqual(report["by_id"]["a"*20]["long_echo_request_fraction"], 0.5)
        self.assertEqual(report["total"]["covered_output_fraction"], 6 / 8)
        self.assertEqual(report["total"]["max_match_output_fraction"], 1)
        self.assertEqual(echo.audit(rows, 3)["by_source"]["original"]["longest_match"], 3)
        for secret in ("PRIVATE", "prompt_sha256", "input_ids", "output_ids", "session", "scenario",
                       "source_id", "meta", "c"*20, rows[2]["prompt_sha256"]):
            self.assertNotIn(secret, json.dumps(report))

    def test_invalid_and_inconsistent_inputs_fail_closed(self):
        for change in (dict(input_ids=None), dict(output_ids=[]), dict(output_ids=[True]),
                       dict(output_ids=[248320]), dict(input_tokens=2), dict(prompt_sha256="0"*64),
                       dict(id="exposed title"), dict(benchmark="exposed source"),
                       dict(benchmark=None, suite="public"), dict(role="unknown")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                echo.audit([dict(row(), **change)])
        with self.assertRaises(ValueError):
            echo.audit([row(benchmark=None)], public_only=True)
        with self.assertRaises(ValueError):
            echo.audit([row(), row(benchmark="HumanEval")])
        changed = row()
        changed["input_ids"][-1] = 2
        changed["prompt_sha256"] = echo.token_hash(changed["input_ids"])
        with self.assertRaises(ValueError):
            echo.audit([row(), changed])
        with self.assertRaises(ValueError):
            echo.audit([row()], 0)

    def test_cli_multiple_ledgers_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = []
            for name in ("a", "b"):
                raw = root / name / "greedy" / "raw.jsonl"
                raw.parent.mkdir(parents=True)
                raw.write_text(json.dumps(row(name)) + "\n")
                files.append(raw)
            originals = [f.read_bytes() for f in files]
            out = root / "summary" / "audit.json"
            args = ["--out", str(out), "--min-span", "3", "--public-only"]
            echo.main([str(root), *args])
            result = out.read_bytes()
            self.assertEqual(json.loads(result)["total"]["long_echo_requests"], 2)
            self.assertNotIn(str(root), result.decode())
            echo.main([*map(str, reversed(files)), *args])
            self.assertEqual(result, out.read_bytes())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                echo.main([str(root), str(files[0]), *args])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                echo.main([str(root), "--out", str(files[0])])
            self.assertEqual(originals, [f.read_bytes() for f in files])


if __name__ == "__main__":
    unittest.main()
