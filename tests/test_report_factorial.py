"""Synthetic factorial aggregates and direct checks against the production reducer."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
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
import factorial as fig


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sample(split="test"):
    """Synthetic totals. Each edge gets an independent, asymmetric interval."""
    counts = [77, 32, 31, 30, 30] if split == "test" else [29, 16, 16, 19, 18]
    groups = {}
    totals = {cell: dict(outputs=0, seconds=0.) for cell in fig.CELLS}
    for i, (lang, n) in enumerate(zip(fig.LANGUAGES, counts)):
        rates = [180.2, 180.2 * (0.997 + .0035*i), 180.2 * (1.106 + .004*i),
                 180.2 * (1.106 + .004*i) * (1.013 - .003*i)]
        metrics, effects = {}, {}
        for j, (cell, rate) in enumerate(zip(fig.CELLS, rates)):
            outputs = n * 3 * (105 - i) - j
            seconds = outputs / rate
            metrics[cell] = dict(outputs=outputs, seconds=seconds, tokens_s=rate)
            totals[cell]["outputs"] += outputs
            totals[cell]["seconds"] += seconds
        for j, (edge, (a, b)) in enumerate(fig.EDGES.items()):
            ratio = rates[a] / rates[b]
            effects[edge] = dict(speedup=ratio, speed_delta_pct=100 * (ratio - 1),
                                 speedup_ci95=[ratio - .007*(j+1), ratio + .004*(j+1)],
                                 latency_speedup_ci95=[.1, .25], al_ratio_ci95=[1.4, 1.7])
        groups[lang] = dict(prompts=n, requests=3*n, metrics=metrics, effects=effects)
    for rec in totals.values():
        rec["tokens_s"] = rec["outputs"] / rec["seconds"]
    groups["all"] = dict(prompts=sum(counts), requests=sum(counts)*3, metrics=totals)
    return dict(schema="qwen4-engine-factorial/v1", synthetic=True, split=split, phase="greedy",
                repeats=3, output_cap=128, seed=20261209, bootstrap_draws=37, timing=fig.TIMING,
                uncertainty=fig.INTERVAL, evidence=dict(
                    freeze_sha256=digest("freeze") if split == "test" else None,
                    target=digest("target")[:40], config_sha256={k: digest("config") for k in ("incoai", "candidate")},
                    prompts_sha256=digest("prompts"), schedule_sha256=digest("schedule"),
                    environment_sha256=digest("env"),
                    engine_source_sha256={v: digest(v) for v in ("plain", "optimized")},
                    draft_sha256={v: digest(v) for v in ("incoai", "candidate")},
                    ledgers={v: dict(raw_sha256=digest(v)) for v in fig.CELLS}), groups=groups)


class FigureTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".run").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".run", prefix="factorial-figure-test-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "factorial.json"
        self.prefix = self.dir / "figures" / "factorial"

    def put(self, data):
        self.path.write_text(json.dumps(data) + "\n")
        return self.path

    def cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            fig.main([*args, "--out", str(self.prefix)])

    def test_exact_intervals_for_every_edge_and_redaction(self):
        raw = sample()
        raw["private_path"] = "/Users/example/private"
        raw["groups"]["all"]["prompt_ids"] = ["unpublished-example"]
        raw["evidence"]["ledgers"]["plain/incoai"]["prompt"] = "example raw prompt"
        data = fig.data(self.put(raw))
        self.assertEqual(data["factorial_sha256"], fig.sha(self.path))
        self.assertEqual(data["seed"], 20261209)
        self.assertEqual([r["lang"] for r in data["rows"]], ["zh", "ja", "ko", "en", "code"])
        for row in data["rows"]:
            group = raw["groups"][row["lang"]]
            self.assertEqual(len(row["effects"]), 5)
            for edge, point in row["effects"].items():
                initial = group["effects"][edge]
                self.assertEqual(point["ratio"], initial["speedup"])
                self.assertEqual(point["paired_95_ratio"], initial["speedup_ci95"])
                self.assertEqual(point["paired_95_pct"], [100*(x-1) for x in initial["speedup_ci95"]])
            self.assertEqual(data["edges"]["joint"],
                             {"numerator": "optimized/candidate", "denominator": "plain/incoai"})
        payload = json.dumps(data)
        for suppressed in ("private", "unpublished-example", "example raw prompt", "prompt_ids"):
            self.assertNotIn(suppressed, payload)

    def test_percentile_interval_can_exclude_point(self):
        raw = sample()
        raw["groups"]["zh"]["effects"]["weights_plain"]["speedup_ci95"] = [.988, .992]
        data = fig.data(self.put(raw))
        effect = data["rows"][0]["effects"]["weights_plain"]
        self.assertLess(effect["paired_95_pct"][1], effect["change_pct"])
        bounds, ticks = fig.scale(data["rows"])
        self.assertIn(0, ticks)
        for row in data["rows"]:
            for v in row["effects"].values():
                for x in (v["change_pct"], *v["paired_95_pct"]):
                    self.assertLess(bounds[0], x)
                    self.assertGreater(bounds[1], x)

    def test_reject_invalid_interval_grid_or_protocol(self):
        raw = sample()
        alterations = [(("groups", "zh", "effects", "joint", "speedup_ci95"), val)
                       for val in ([1.2, .8], [1.], [None, 1.4], [0, 1], [float("nan"), 1.2], None)]
        alterations += [(("groups", "ko", "effects", "engine_candidate", "speedup"), 1.7),
                        (("groups", "en", "effects", "joint", "speed_delta_pct"), 0),
                        (("groups", "ja", "metrics", "plain/incoai", "seconds"), 70),
                        (("groups", "code", "requests"), 1),
                        (("groups", "all", "prompts"), 30),
                        (("evidence", "freeze_sha256"), None),
                        (("evidence", "engine_source_sha256", "plain"), digest("optimized")),
                        (("evidence", "ledgers", "plain/incoai", "raw_sha256"), digest("optimized/incoai")),
                        (("seed",), 3), (("uncertainty",), "independent")]
        for keys, value in alterations:
            with self.subTest(keys=keys, value=value):
                broken = deepcopy(raw)
                node = broken
                for k in keys[:-1]:
                    node = node[k]
                node[keys[-1]] = value
                with self.assertRaises(ValueError):
                    fig.data(self.put(broken))
        del raw["groups"]["ja"]
        with self.assertRaises(KeyError):
            fig.data(self.put(raw))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "figure dependencies unavailable")
    def test_matches_actual_factorial_estimator(self):
        import engine_factorial as estimator
        import numpy as np

        self.assertEqual(fig.CELLS, estimator.CELLS)
        self.assertEqual(fig.EDGES, estimator.EDGES)
        rng = np.random.default_rng(42)
        counts = rng.integers(79, 120, (7, 3, 4))
        nanos = rng.integers(591000000, 890000000, (7, 3, 4))
        blocks = rng.integers(17, 25, (7, 3, 4))
        tensor = np.stack((counts, nanos, counts, blocks), axis=-1)
        effects = estimator.effects(tensor, 101)
        pooled = counts.sum(axis=(0, 1)) / (nanos.sum(axis=(0, 1)) / 1e9)
        for edge, (a, b) in fig.EDGES.items():
            got = fig.measure(effects[edge], pooled[a]/pooled[b])
            self.assertEqual(got["change_pct"], effects[edge]["speed_delta_pct"])
            self.assertEqual(got["paired_95_pct"], [100*(x-1) for x in effects[edge]["speedup_ci95"]])

    def test_preview_destination(self):
        for split in ("test", "validation"):
            raw = sample(split)
            if split == "validation":
                raw.pop("synthetic")
                self.assertEqual(fig.data(self.put(raw))["prompts"], 98)
            self.put(raw)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fig.main([str(self.path), "--out", str(ROOT / "report/figures/factorial")])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "figure dependencies unavailable")
    def test_build_clean_rebuild(self):
        from PIL import Image

        self.put(sample())
        self.cli(str(self.path))
        folder = self.prefix.parent
        marker = self.prefix.with_suffix(".values.json")
        original = marker.read_bytes()
        manifest = json.loads(original)
        self.assertEqual(sorted(manifest["files"]), ["factorial.png", "factorial.svg"])
        self.assertEqual(len(manifest["rows"]), 5)
        for name, sha in manifest["files"].items():
            self.assertEqual(fig.sha(folder / name), sha)
        svg = self.prefix.with_suffix(".svg")
        self.assertTrue(ET.parse(svg).getroot().tag.endswith("svg"))
        xml = svg.read_text()
        for value in ("SYNTHETIC LAYOUT PREVIEW", "Chinese", "Japanese", "Korean", "English", "Code",
                      "Draft weights", "Combined", "95%", "Inco AI"):
            self.assertIn(value, xml)
        with Image.open(self.prefix.with_suffix(".png")) as png:
            self.assertGreaterEqual(png.width, 7.5*300)
            self.assertGreater(png.width, 1.75*png.height)
        neighbor = folder / "other.svg"
        neighbor.write_text("unrelated")
        saved = svg.read_bytes()
        svg.write_text("edited")
        with self.assertRaisesRegex(ValueError, "changed output"):
            self.cli("--clean")
        svg.write_bytes(saved)
        self.cli("--clean")
        self.assertEqual(list(folder.iterdir()), [neighbor])
        self.cli(str(self.path))
        self.assertEqual(original, marker.read_bytes())


if __name__ == "__main__":
    unittest.main()
