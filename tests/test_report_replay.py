"""Synthetic checks for paired, per-verification feature diagnostics."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import replay


def record(rows):
    fields = ("tokens", "live_verifies", "compared_slots", "different_accept_lengths")
    return dict(rows=rows, totals={k: sum(r[k] for r in rows) for k in fields},
                shared=dict(validation_sha256="1"*64, device="PRIVATE DEVICE"))


def example():
    live, rebuilt = [], []
    for lang, size in (("zh", 29), ("ja", 17), ("ko", 17), ("en", 18), ("code", 17)):
        for j in range(size):
            n = 10 * (1 + j % 4)
            row = dict(id=f"PRIVATE-{lang}-{j}", lang=lang, live_verifies=n,
                       offline_verifies=n+3, tokens=n*3, compared_slots=n*6,
                       different_accept_lengths=j % 3)
            live.append(row)
            rebuilt.append(dict(row, offline_verifies=n+5,
                                different_accept_lengths=row["different_accept_lengths"] + n//10))
    original, other = record(live), record(rebuilt[::-1])
    totals = original["totals"]
    return (dict(live_features=original, replayed_features=other),
            dict(rows=98, usable=98, verified_blocks=totals["live_verifies"] + 8,
                 assistant_tokens=totals["tokens"], unfed_tail_tokens=31, output_tokens=totals["tokens"]+31))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".run").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".run", prefix="report-replay-test-")
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.out = self.source / "plots"

    def write(self, pair):
        for name, obj in zip(("comparison", "summary"), pair):
            (self.source / (name + ".json")).write_text(json.dumps(obj))

    def run_figure(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            replay.main(["--source", str(self.source), "--out", str(self.out), *extra])
        return json.loads(buf.getvalue())

    def test_paired_matching_and_counts_only(self):
        comparison, summary = example()
        self.write((comparison, summary))
        d = replay.data(self.source)
        total = d["overall"]
        self.assertEqual(total["checks"], summary["verified_blocks"] - 8)
        self.assertEqual(total["prompts"], 98)
        self.assertEqual(total["more_on_replay"], 98)
        self.assertEqual(total["difference_pp"], 10)
        self.assertEqual(total["paired_95_pp"], [10, 10])
        self.assertEqual(d["groups"]["zh"]["prompts"], 29)
        self.assertEqual(sum(g["checks"] for g in d["groups"].values()), total["checks"])
        self.assertEqual(set(d["sources"]), {"comparison.json", "summary.json"})
        self.assertNotIn("PRIVATE", json.dumps(d))
        self.assertNotIn(str(self.source), json.dumps(d))
        comparison["replayed_features"]["rows"].reverse()
        self.write((comparison, summary))
        self.assertEqual(total, replay.data(self.source)["overall"])

    def test_rates_are_pooled_and_strata_are_fixed(self):
        total = replay.counts([(10, 2, 1), (80, 1, 12), (10, 1, 1)])
        self.assertEqual(total["live_pct"], 4)
        self.assertEqual(total["replay_pct"], 14)
        self.assertEqual(total["difference_pp"], 10)
        self.assertEqual([total[k] for k in ("more_on_replay", "fewer_on_replay", "equal_counts")],
                         [1, 1, 1])
        # In each draw the fixed second group contributes 100 checks and 10 extra
        # mismatches. The two sampled prompts in the first group add 2 to 4.
        bounds = replay.paired_interval([[(10, 1, 2), (10, 1, 3)], [(100, 5, 15)]])
        self.assertEqual(bounds, [100*12/120, 100*14/120])

    def test_reject_misaligned_and_incomplete_pairs(self):
        def swap_denominators(b):
            x, y = b["rows"][:2]
            x["live_verifies"], y["live_verifies"] = y["live_verifies"], x["live_verifies"]
            x["compared_slots"], y["compared_slots"] = y["compared_slots"], x["compared_slots"]
            x["tokens"], y["tokens"] = y["tokens"], x["tokens"]

        for edit in (lambda b, s: b["rows"][0].update(id="OTHER"),
                     lambda b, s: b["rows"][0].update(id=b["rows"][1]["id"]),
                     lambda b, s: b["rows"][0].update(lang="zh"),
                     lambda b, s: b["totals"].update(different_accept_lengths=0),
                     lambda b, s: b["shared"].update(validation_sha256="2"*64),
                     lambda b, s: swap_denominators(b),
                     lambda b, s: s.update(verified_blocks=1),
                     lambda b, s: s.update(usable=97),
                     lambda b, s: s.update(output_tokens=3)):
            comparison, summary = example()
            edit(comparison["replayed_features"], summary)
            self.write((comparison, summary))
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                replay.data(self.source)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install report/requirements.txt")
    def test_rebuild_edited_output_protection_and_size(self):
        self.write(example())
        self.out.mkdir()
        neighbor = self.out / "screening.png"
        neighbor.write_text("other figure")
        files = self.run_figure()
        self.assertEqual(set(files), {"replay.png", "replay.svg"})
        marker = self.out / "replay.values.json"
        first = marker.read_bytes()
        self.assertEqual(json.loads(first)["files"], files)
        for name, digest in files.items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), digest)
        svg = self.out / "replay.svg"
        self.assertAlmostEqual(float(ET.parse(svg).getroot().get("width").removesuffix("pt")), 3.35*72)
        for label in ("Live capture", "Full replay", "Checks", "Acceptance-length mismatch rate",
                      "Paired 95% bootstrap interval", "Chinese", "Japanese", "Korean", "English", "Code"):
            self.assertIn(label, svg.read_text())
        self.assertNotIn("PRIVATE", svg.read_text())
        self.assertEqual(set(self.run_figure("--clean")), {*files, marker.name})
        self.assertEqual(list(self.out.iterdir()), [neighbor])
        self.assertEqual(files, self.run_figure())
        self.assertEqual(first, marker.read_bytes())
        svg.write_text("manual edit")
        with self.assertRaisesRegex(ValueError, "changed output"):
            self.run_figure("--clean")
        self.assertEqual(svg.read_text(), "manual edit")
        self.assertEqual(neighbor.read_text(), "other figure")


if __name__ == "__main__":
    unittest.main()
