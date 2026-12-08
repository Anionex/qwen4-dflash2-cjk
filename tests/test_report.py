"""Exercise report builds in a disposable directory with public round-trip evidence."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
DEPS = ("markdown_it", "matplotlib", "reportlab", "pypdf")
AVAILABLE = all(importlib.util.find_spec(mod) for mod in DEPS) and all(
    shutil.which(cmd) for cmd in ("pdftotext", "pdffonts", "pdftoppm", "curl"))


@unittest.skipUnless(AVAILABLE, "use the isolated report environment and Poppler")
class ReportTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".run").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="report-test-", dir=ROOT / ".run")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.evidence = {m: json.loads((ROOT / "evidence" / f"roundtrip-{m}.json").read_text())
                         for m in ("original", "incoai")}

    def command(self, script, *args, fail=False):
        proc = subprocess.run([sys.executable, "-B", str(REPORT / script), *args],
                              capture_output=True, text=True, timeout=220, cwd=ROOT)
        if fail:
            self.assertNotEqual(proc.returncode, 0)
            return proc.stderr
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def assert_files(self, folder, files):
        for name, expected in files.items():
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), expected)

    def test_render_clean_rebuild(self):
        from pypdf import PdfReader
        src = self.work / "report.md"
        original = self.evidence["original"]
        digest = original["input_sha256"]
        src.write_text("# Public evidence\n\n## Abstract\n\n[Reproduction](README.md)\n\n"
                       "## 中文摘要\n\n中文字体嵌入与换行检查。\n\n## Tensor files\n\n"
                       f"```text\n{digest} {digest} {digest}\n```\n\n"
                       "| File | Digest |\n| --- | --- |\n" +
                       "".join(f"| {name} | `{d['input_sha256']}` |\n" for name, d in self.evidence.items()))
        args = ("build.py", "--source", src, "--out", self.work, "--render")
        first = self.command(*args)
        self.assertGreaterEqual(first["pages"], 2)
        self.assertGreater(first["internal_links"], 0)
        self.assertIn("NotoSansSC-Regular", first["embedded_fonts"])
        pdf = PdfReader(self.work / "REPORT.pdf")
        self.assertIn("中文摘要", pdf.pages[0].extract_text())
        self.assertTrue(pdf.outline)
        marker = self.work / "REPORT.build.json"
        files = json.loads(marker.read_text())["files"]
        self.assert_files(self.work, files)
        self.command(*args, "--clean")
        self.assertEqual(list(self.work.iterdir()), [src])
        self.command(*args)
        self.assert_files(self.work, files)
        (self.work / "REPORT.pdf").write_bytes(b"edited")
        self.assertIn("changed output", self.command(*args, "--clean", fail=True))
        self.assertEqual((self.work / "REPORT.pdf").read_bytes(), b"edited")

    def test_data_formats_and_replay(self):
        rows = [dict(lang="all", mode=m, trial=1, tensors=e["tensors"]) for m, e in self.evidence.items()]
        source = self.work / "counts.tsv"
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        stem = self.work / "counts"
        options = ("--metric", "tensors", "--title", "Round-trip tensor counts", "--unit", "tensors")
        args = ("plot.py", source, "--out", stem, *options)
        first = self.command(*args)
        self.assert_files(self.work, first["files"])
        self.assertTrue(ET.parse(stem.with_suffix(".svg")).getroot().tag.endswith("svg"))
        self.assertTrue(stem.with_suffix(".png").read_bytes().startswith(b"\x89PNG"))
        manifest = stem.with_suffix(".values.json")
        record = json.loads(manifest.read_text())
        self.assertEqual(record["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual([c["center"] for c in record["cells"]], [r["tensors"] for r in rows])
        self.command("plot.py", "--replay", manifest, "--out", self.work / "redrawn")
        self.assertEqual(stem.with_suffix(".svg").read_bytes(), (self.work / "redrawn.svg").read_bytes())
        self.command("plot.py", "--clean", "--out", stem)
        self.assertFalse(manifest.exists())
        self.assertTrue(source.exists())
        self.command(*args)
        self.assert_files(self.work, first["files"])
        for variant in (rows, {"groups": {"all": {"metrics": {
                m: dict(tensors=e["tensors"], trials=[dict(tensors=e["tensors"])])
                for m, e in self.evidence.items()}}}}, {"groups": {"all": {
                m: dict(pooled=dict(tensors=e["tensors"]), runs=[dict(tensors=e["tensors"])])
                for m, e in self.evidence.items()}}}):
            data = self.work / "input.json"
            data.write_text(json.dumps(variant))
            self.assertEqual(self.command("plot.py", data, "--out", stem, *options)["points"], len(rows))
            spec = json.loads(manifest.read_text())
            self.assertEqual([c["center"] for c in spec["cells"]], [r["tensors"] for r in rows])

    def test_invalid_chart_input(self):
        data = self.work / "bad.json"
        row = dict(lang="all", mode="original", trial=1, tensors=self.evidence["original"]["tensors"])
        for rows, error in (([row, row], "duplicate"), ([dict(row, tensors=None)], "non-finite"),
                            ([row, dict(row, mode="incoai", trial=2)], "unbalanced")):
            data.write_text(json.dumps(rows))
            self.assertIn(error, self.command("plot.py", data, "--metric", "tensors", "--unit", "tensors",
                                             "--title", "Invalid input", "--out", self.work / "bad", fail=True))
            self.assertFalse((self.work / "bad.svg").exists())


if __name__ == "__main__":
    unittest.main()
