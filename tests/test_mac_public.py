"""Hardware-free tests of the independent Mac public benchmark supplement."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mac_public as public


def fixture():
    return [dict(id=f"{lang}-{i}", lang=lang, prompt=str(i), benchmark="abcd"[i % 4], scenario=f"s{i % 3}")
            for lang in ("zh", "ja", "ko", "en", "code") for i in range(15)]


class MacPublicTest(unittest.TestCase):
    def test_choice(self):
        for count in (3, 4):
            selected = public.choose(fixture(), count)
            self.assertEqual(selected, public.choose(fixture()[::-1], count))
            self.assertEqual(len(selected), 5*count)
            for lang in ("zh", "ja", "ko", "en", "code"):
                self.assertEqual(len({r["benchmark"] for r in selected if r["lang"] == lang}), count)
        for rows in (fixture()[:45], fixture() + fixture()[:1], [dict(r, benchmark="") for r in fixture()]):
            with self.assertRaises(ValueError):
                public.choose(rows, 4)

    def test_command_and_report(self):
        def fake_run(cmd, *, check):
            self.assertTrue(check)
            for flag, value in (("--tokens", "128"), ("--expert-memory", "6G"), ("--repeats", "3"), ("--context", "4096")):
                self.assertEqual(cmd[cmd.index(flag)+1], value)
            items = list(public.read_rows(cmd[cmd.index("--input")+1]))
            raw = Path(cmd[cmd.index("--out")+1])/"raw.jsonl"
            modes = ["ar", "mtp", "original", "incoai"] + (["tc", "onpolicy"] if "--tc" in cmd else []) + ["cjk"]
            (raw.parent/"plan.json").write_text(json.dumps(dict(kernel=dict(profile="linear"), modes=modes)))
            records = [dict(r, mode=m, trial=t, prompt=11, input_sha256="seed", output_ids=[5, 7], output=2, cycles=1,
                            proposed=int(m!="ar"), accepted=0, e2e_s=1, decode_s=.5)
                       for r in items for t in (1, 2, 3) for m in modes]
            raw.write_text("".join(json.dumps(r)+"\n" for r in records))
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d)/"test.jsonl", Path(d)/"out"
            source.write_text("".join(json.dumps(r)+"\n" for r in fixture()))
            args = ["mac_public.py", "--runner", "test", "--input", str(source), "--candidate", "candidate",
                    "--out", str(out), "--sha256", public.sha(source)]
            seal = {"sources": {"public": {"sha256": public.sha(source)}}}
            with patch.object(sys, "argv", args), patch.object(public.subprocess, "run", fake_run), \
                    patch("freeze.read_seal", return_value=seal):
                public.main()
            results = json.loads((out/"by-benchmark.json").read_text())
            self.assertEqual(set(results), set("abcd"))
            self.assertEqual(results["a"]["cjk"]["pooled"]["calls"], 15)
            public_row = next(public.read_rows(out/"release/raw.jsonl"))
            self.assertNotIn("output_ids", public_row)
            self.assertNotIn("prompt", public_row)
            self.assertEqual(public_row["prompt_tokens"], 11)
            extra = args + ["--tc", "t", "--onpolicy", "o", "--per-lang", "3", "--out", str(Path(d)/"extended")]
            with patch.object(sys, "argv", extra), patch.object(public.subprocess, "run", fake_run), \
                    patch("freeze.read_seal", return_value=seal):
                public.main()
            rows = list(public.read_rows(Path(d)/"extended/release/raw.jsonl"))
            self.assertEqual(len(rows), 315)
            self.assertEqual({r["mode"] for r in rows}, {"ar", "mtp", "original", "incoai", "tc", "onpolicy", "cjk"})


if __name__ == "__main__":
    unittest.main()
