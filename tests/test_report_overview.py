"""Synthetic release studies, using the production results table reducer."""
import copy
from contextlib import redirect_stderr, redirect_stdout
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
sys.path[:0] = [str(ROOT / "report"), str(ROOT / "scripts")]
import overview
import results


def study(mac=False, suite="main", extras=(), mtp=True):
    focus = "cjk" if mac else "candidate"
    modes = ["ar", *(["mtp"] if mtp else []), "original", "incoai", *extras, focus]
    ns = [12 if suite == "main" else 4] * 5 if mac else [68, 30, 34, 38, 30]
    rates = (dict(ar=15.8, mtp=18.6, original=24.8, incoai=26.47, cjk=26.39, tc=25.9, onpolicy=27.8)
             if mac else dict(ar=107.24, mtp=135.4, original=164.23, incoai=176.76, candidate=178.21,
                              tc=169.57, onpolicy=170.24, be=179.14, dmtp=161.25))
    trials = 3
    groups = {}
    totals = {m: [0, 0] for m in modes}
    for j, (lang, n) in enumerate([*zip(overview.LANGS, ns), ("all", sum(ns))]):
        measurements = {}
        for i, mode in enumerate(modes):
            if lang == "all":
                output, seconds = totals[mode]
            else:
                rate = rates.get(mode, 128.5 + i) * (1 + j/50)
                if mode == focus and j:
                    rate *= [1, .979, 1.037, .983, 1.013][j]
                output = n * trials * (88 + (i + j) % 17)
                seconds = output / rate
                totals[mode][0] += output
                totals[mode][1] += seconds
            fields = (dict(calls=n*trials, output=output, e2e_s=seconds, e2e_tps=output/seconds,
                           e2e_tps_spread={"sd": .51}, al_spread=None, decode_tps=99999) if mac else
                      dict(prompts=n, requests=n*trials, outputs=output, seconds=seconds, tokens_s=output/seconds,
                           repeated_tokens_s={"sd": .63}, repeated_al=None))
            measurements[mode] = dict(**fields, trials=[{}]*trials, al=None)
        vs = {}
        for m in modes[:-1]:
            metric = "e2e_tps" if mac else "tokens_s"
            ratio = measurements[focus][metric] / measurements[m][metric]
            vs[m] = dict(speed_delta_pct=100*(ratio-1), speedup_ci95=[ratio-.021, ratio+.018],
                         latency_delta_pct=0, al_delta_pct=None, mac_al_delta_pct=None)
        key = "lang/" + lang if mac and lang != "all" else lang
        groups[key] = dict(metrics=measurements, candidate_vs=vs)
    s = dict(platform="mac" if mac else "server", package="mac-release" if mac else "gpu-release",
             split="test", phase="greedy", baseline="ar", candidate=focus, modes=modes, draws=2000,
             candidate_sha256="d"*64, hardware="Apple M5 Pro" if mac else "NVIDIA RTX PRO 6000 Blackwell Server Edition",
             target=overview.MAC_TARGET if mac else results.LOCK["teacher"]["revision"], settings_differences={},
             stopping="natural_eos_or_cap", context_limit=4096 if mac else 32768, params=dict(temperature=0, max_new_tokens=128),
             report=dict(href="PRIVATE PATH", sha256="a"*64), raw={"ar": {"href": "PRIVATE LEDGER"}},
             groups=results.tables(groups, "ar", mac, True))
    if mac:
        s["suite"] = suite
    else:
        s["ar_settings"] = {"max_running_requests": 1}
    return s


def fixture():
    server = study(extras=("tc", "onpolicy", "be", "dmtp"))
    return dict(schema="qwen4-dflash2-cjk/results-v1", synthetic=True, studies=[
        server, study(mac=True), study(mac=True, suite="public", extras=("tc", "onpolicy")),
        dict(platform="server", split="test", phase="sample"),
        dict(platform="server", split="test", phase="distribution"),
        dict(platform="server", split="validation", phase="greedy")])


class OverviewTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".run").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".run", prefix="overview-test-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "results.json"
        self.out = self.folder / "plots"

    def write(self, raw):
        self.source.write_text(json.dumps(raw) + "\n")
        return self.source

    def command(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            overview.main([*args, "--out", str(self.out)])
        return json.loads(buf.getvalue())

    def test_all_modes_and_language_counts(self):
        raw = fixture()
        d = overview.data(self.write(raw))
        server, mac = d["panels"]
        self.assertEqual([p["prompts"] for p in d["panels"]], [200, 60])
        self.assertEqual(set(server["order"]), set(raw["studies"][0]["modes"]))
        self.assertEqual(server["order"][:2], ["be", "candidate"])
        self.assertEqual(mac["order"][:2], ["incoai", "cjk"])
        self.assertNotIn("tc", mac["order"])
        self.assertAlmostEqual(mac["groups"]["zh"]["modes"]["cjk"]["tokens_s"], 26.39)
        self.assertEqual(mac["groups"]["zh"]["prompts"], 12)
        self.assertEqual(server["groups"]["zh"]["prompts"], 68)
        self.assertEqual(len(server["groups"]), 5)
        self.assertGreater(server["groups"]["zh"]["change_pct"], 0)
        self.assertLess(server["groups"]["en"]["change_pct"], 0)
        self.assertLess(mac["groups"]["zh"]["change_pct"], 0)
        self.assertAlmostEqual(mac["groups"]["zh"]["paired_95_pct"][0], 100*(26.39/26.47-1)-2.1)
        self.assertNotIn("PRIVATE", json.dumps(d))
        self.assertEqual(overview.axis(179.14), [0, 50, 100, 150, 200])
        self.assertEqual(overview.axis(26.47), [0, 10, 20, 30])

    def test_studies_stay_separate(self):
        raw = fixture()
        raw["studies"].append(dict(study(mtp=False), package="other"))
        self.write(raw)
        with self.assertRaisesRegex(ValueError, "server-package"):
            overview.data(self.source)
        server, mac = overview.data(self.source, "other", "public")["panels"]
        self.assertNotIn("mtp", server["order"])
        self.assertEqual(mac["order"][0], "onpolicy")
        self.assertEqual(mac["groups"]["zh"]["prompts"], 4)
        self.assertEqual(mac["suite"], "public")

    def test_mismatched_results_are_rejected(self):
        original = fixture()
        for op in (lambda s, m: s.update(phase="sample"), lambda s, m: s.update(split="validation"),
                   lambda s, m: s.update(settings_differences={"tc": ["engine"]}),
                   lambda s, m: m.update(candidate_sha256="0"*64),
                   lambda s, m: s["params"].update(temperature=1),
                   lambda s, m: s["ar_settings"].update(max_running_requests=2),
                   lambda s, m: m.update(target="other"),
                   lambda s, m: s["groups"]["zh"]["metrics"].pop("be"),
                   lambda s, m: s["modes"].remove("original"),
                   lambda s, m: s["groups"]["zh"]["metrics"]["ar"].update(trials=1),
                   lambda s, m: s["groups"]["zh"]["metrics"]["candidate"].update(seconds=0),
                   lambda s, m: m["groups"]["lang/en"]["metrics"]["cjk"].update(tokens_s=99999),
                   lambda s, m: s["groups"]["zh"]["candidate_vs"]["incoai"].update(speedup_ci95=[1.2, .9]),
                   lambda s, m: m["groups"]["lang/ko"]["candidate_vs"]["incoai"].update(speed_delta_pct=100)):
            raw = copy.deepcopy(original)
            op(*raw["studies"][:2])
            with self.subTest(op=op), self.assertRaises(ValueError):
                overview.data(self.write(raw))
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install report/requirements.txt")
    def test_build_clean_rebuild(self):
        self.write(fixture())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            overview.main([str(self.source)])
        self.out.mkdir()
        neighbor = self.out / "finalists.png"
        neighbor.write_bytes(b"untouched")
        files = self.command(str(self.source))
        marker = self.out / "overview.values.json"
        first = marker.read_bytes()
        self.assertEqual(json.loads(first)["files"], files)
        self.assertEqual(set(files), {"overview.png", "overview.svg"})
        for name, checksum in files.items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), checksum)
        svg = self.out / "overview.svg"
        bounds = ET.parse(svg).getroot().attrib
        aspect = float(bounds["width"][:-2]) / float(bounds["height"][:-2])
        self.assertTrue(1.8 <= aspect <= 2.1)
        for name in ("SYNTHETIC PREVIEW", "Chinese generation throughput", "NVFP4", "Hybrid Q4",
                     "Independent scales", "Engine.generate", "Cold request", "DFlash2-CJK", "BE",
                     "68 Chinese prompts", "12 Chinese prompts", "Original DFlash2", "Native MTP",
                     "paired 95% CI", "Japanese", "Korean", "English", "Code"):
            self.assertIn(name, svg.read_text())
        self.assertNotIn("PRIVATE", svg.read_text())
        self.assertEqual(set(self.command("--clean")), {*files, marker.name})
        self.assertEqual(list(self.out.iterdir()), [neighbor])
        self.assertEqual(files, self.command(str(self.source)))
        self.assertEqual(first, marker.read_bytes())
        svg.write_text("edited")
        with self.assertRaisesRegex(ValueError, "changed output"):
            self.command("--clean")
        self.assertEqual(svg.read_text(), "edited")
        self.assertEqual(neighbor.read_bytes(), b"untouched")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "install report/requirements.txt")
    def test_mobile_uses_identical_panels_and_cleans_independently(self):
        self.write(fixture())
        wide = self.command(str(self.source))
        mobile = self.command(str(self.source), "--mobile")
        manifest = self.out / "overview-mobile.values.json"
        original = manifest.read_bytes()
        info = json.loads(original)
        self.assertEqual(info["layout"], "stacked")
        self.assertEqual(info["panels"], json.loads((self.out / "overview.values.json").read_bytes())["panels"])
        self.assertEqual(set(mobile), {"overview-mobile.png", "overview-mobile.svg"})
        svg = self.out / "overview-mobile.svg"
        bounds = ET.parse(svg).getroot().attrib
        self.assertLess(float(bounds["width"][:-2]), float(bounds["height"][:-2]))
        self.assertIn("SYNTHETIC PREVIEW", svg.read_text())
        self.assertEqual(set(self.command("--clean", "--mobile")), {*mobile, manifest.name})
        self.assertEqual(set(p.name for p in self.out.iterdir()), {*wide, "overview.values.json"})
        self.assertEqual(mobile, self.command(str(self.source), "--mobile"))
        self.assertEqual(original, manifest.read_bytes())


if __name__ == "__main__":
    unittest.main()
