"""Synthetic online validation records. No model, prompt or held-out files."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "report"), str(ROOT / "scripts")]
import finalists
import select_online


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def selection(n=5):
    """Illustrative ratios and distinct intervals for layout and integrity tests."""
    entries = {}
    values = [(1.0090, 1.0060), (1.0040, 1.0084), (1.0054, .9996), (.9977, 1.0049),
              (.9958, .9984), (.9930, .9960), (.9877, .9985)]
    for i, (speed, al) in enumerate(values[:n]):
        alias = f"Draft-{chr(65+i)}"
        score = math.sqrt(speed * al)
        entries[alias] = dict(
            score=score, speed=speed, al=al, weights=digest(alias), config=digest("config"),
            speed_by_language={k: speed for k in select_online.WEIGHTS},
            al_by_language={k: al for k in select_online.WEIGHTS},
            paired_95_intervals=dict(score=[score-.0062, score+.0071],
                                     speed=[speed-.0105, speed+.0084], al=[al-.0059, al+.0072]))
    ranking = sorted(entries, key=lambda k: (-entries[k]["score"], -entries[k]["speed"], k))
    return dict(synthetic=True, split="validation", reference="incoai", prompts_sha256=select_online.PROMPTS,
                prompts=98, repeats=3, weights=select_online.WEIGHTS, draws=2000, seed=42,
                interval="Paired prompt bootstrap within language and suite. No search correction.",
                manifest_sha256={k: digest("manifest-" + k) for k in ["incoai", *entries]},
                ranking=ranking, winner=ranking[0], candidates=entries,
                candidate_sha256=entries[ranking[0]]["weights"], config_sha256=digest("config"))


class FinalistTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".run").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".run", prefix="report-finalists-test-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "selection.json"
        self.out = self.folder / "figures"

    def write(self, raw):
        self.source.write_text(json.dumps(raw) + "\n")
        return self.source

    def call(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            finalists.main([*args, "--out", str(self.out)])
        return json.loads(buf.getvalue())

    def test_paired_estimates_and_custom_labels(self):
        raw = selection()
        d = finalists.data(self.write(raw), ["Draft-A=CE · 400"])
        self.assertEqual(d["winner"], "Draft-A")
        self.assertEqual([r["alias"] for r in d["candidates"]], raw["ranking"])
        self.assertEqual(d["candidates"][0]["label"], "CE · 400")
        m = d["candidates"][0]["metrics"]
        self.assertAlmostEqual(m["speed"]["change_pct"], .90)
        self.assertAlmostEqual(m["al"]["change_pct"], .60)
        self.assertAlmostEqual(m["score"]["change_pct"], 100 * (math.sqrt(1.009 * 1.006) - 1))
        self.assertAlmostEqual(m["speed"]["paired_95_pct"][0], -.15)
        self.assertAlmostEqual(m["score"]["paired_95_pct"][0], m["score"]["change_pct"] - .62)
        self.assertEqual(d["selection_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertNotIn(str(self.folder), json.dumps(d))
        self.assertGreaterEqual(finalists.axis_limit(d["candidates"]), 1.74)

    def test_real_reducer_on_synthetic_paired_prompts(self):
        # Different language ratios exercise the weighted, joint bootstrap formula.
        a, b = {}, {}
        for i, lang in enumerate(select_online.WEIGHTS):
            for j in range(3):
                key = lang, ("long" if j == 0 else "original"), f"{i}-{j}"
                a[key] = (100 + j, 1000 + i, 100 + j, 30 + j)
                b[key] = (100, 1000, 100, 32)
        raw = selection(1)
        result = select_online.resample(a, b, 2000)
        raw["candidates"]["Draft-A"].update(result)
        metrics = finalists.data(self.write(raw))["candidates"][0]["metrics"]
        for key in ("score", "speed", "al"):
            self.assertEqual(metrics[key]["paired_95_ratio"], result["paired_95_intervals"][key])
            self.assertEqual(metrics[key]["ratio"], result[key])

    def test_reject_wrong_split_selection_or_estimates(self):
        operations = (
            lambda r: r.update(split="test"), lambda r: r.update(reference="original"),
            lambda r: r.update(weights={"zh": 100}), lambda r: r.update(prompts=97),
            lambda r: r.update(prompts_sha256="0"*64), lambda r: r.update(repeats=1),
            lambda r: r.update(interval="unpaired"), lambda r: r.update(draws=100),
            lambda r: r.update(seed=1), lambda r: r.update(winner="Draft-C"),
            lambda r: r["ranking"].reverse(), lambda r: r["ranking"].pop(),
            lambda r: r["manifest_sha256"].pop("incoai"),
            lambda r: r.update(candidate_sha256="f"*64),
            lambda r: r["candidates"]["Draft-A"].update(score=1.09),
            lambda r: r["candidates"]["Draft-A"]["speed_by_language"].update(zh=.9),
            lambda r: r["candidates"]["Draft-B"]["al_by_language"].pop("ko"),
            lambda r: r["candidates"]["Draft-B"]["paired_95_intervals"].update(score=[1.2, .9]),
            lambda r: r["candidates"]["Draft-C"]["paired_95_intervals"].update(speed=[.95, float("nan")]),
        )
        for fn in operations:
            raw = selection()
            fn(raw)
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                finalists.data(self.write(raw))
        self.assertFalse(self.out.exists())

    def test_preview_and_display_guards(self):
        path = self.write(selection(2))
        for labels in (["unknown=CE"], ["Draft-A=Draft-B"], ["Draft-A=CE", "Draft-A=B"],
                       ["Draft-A=/private/local"], ["Draft-A=hf_" + "a"*18]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                finalists.data(path, labels)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            finalists.main([str(path)])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install report/requirements.txt")
    def test_build_clean_rebuild_preserves_other_figures(self):
        self.write(selection(7))
        self.out.mkdir()
        neighbor = self.out / "scaling.svg"
        neighbor.write_text("neighbor")
        args = [str(self.source), "--label", "Draft-A=Long blended checkpoint variant"]
        hashes = self.call(*args)
        self.assertEqual(set(hashes), {"finalists.png", "finalists.svg"})
        marker = self.out / finalists.MARKER
        first = marker.read_bytes()
        self.assertEqual(json.loads(first)["files"], hashes)
        for filename, checksum in hashes.items():
            self.assertEqual(hashlib.sha256((self.out / filename).read_bytes()).hexdigest(), checksum)
        svg = self.out / "finalists.svg"
        ET.parse(svg)
        for label in ("SYNTHETIC LAYOUT PREVIEW", "Online validation", "Selection score",
                      "End-to-end speed", "Acceptance length", "Paired 95% bootstrap intervals",
                      "resample prompts 2,000 times", "Intervals are unadjusted for selection", "Draft-G"):
            self.assertIn(label, svg.read_text())
        self.assertEqual(set(self.call("--clean")), {*hashes, marker.name})
        self.assertEqual(list(self.out.iterdir()), [neighbor])
        self.assertEqual(self.call(*args), hashes)
        self.assertEqual(marker.read_bytes(), first)
        svg.write_text("edited")
        with self.assertRaisesRegex(ValueError, "changed output"):
            self.call("--clean")
        self.assertEqual(svg.read_text(), "edited")
        self.assertEqual(neighbor.read_text(), "neighbor")


if __name__ == "__main__":
    unittest.main()
