import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import select_online as selection


class TestSelection(unittest.TestCase):
    def grid(self):
        cases = {}
        for lang in selection.WEIGHTS:
            for i in range(3):
                for trial in range(2):
                    cases[(f"{lang}{i}", trial)] = dict(
                        lang=lang, suite="long" if i == 1 else "original", elapsed_ns=200,
                        audit={"verify": 0 if i == 2 else 2}, output_ids=[1] if i == 2 else [1] * 8)
        return cases

    def test_clusters_and_undefined_al(self):
        grid = self.grid()
        groups, n = selection.aggregate(grid)
        self.assertEqual(n, 2)
        self.assertEqual(groups["zh", "original", "zh2"], (2, 400, 0, 0))
        self.assertEqual(groups["en", "long", "en1"], (16, 400, 16, 4))
        del grid["ja1", 1]
        with self.assertRaisesRegex(ValueError, "repeat grid"):
            selection.aggregate(grid)

    def test_known_relative_rates(self):
        grid = self.grid()
        ref, _ = selection.aggregate(grid)
        for r in grid.values():
            if r["lang"] == "zh":
                r["elapsed_ns"] //= 2
                r["audit"]["verify"] //= 2
        own, _ = selection.aggregate(grid)
        result = selection.resample(own, ref, 128)
        for key in ("speed", "al", "score"):
            self.assertAlmostEqual(result[key], 2 ** 0.6)
            self.assertEqual(result["paired_95_intervals"][key], [result[key]] * 2)
        self.assertEqual(result, selection.resample(own, ref, 128))

    def test_decision_and_limits(self):
        root = selection.ROOT / "evidence"
        manifest = json.loads((root / "runtime-auto/incoai/greedy/manifest.json").read_text())
        known = json.loads((root / "pilot/runs/incoai/validation.json").read_text())
        rows = {(r["id"], i): dict(lang=r["lang"], suite="original", scenario=r["scenario"],
                params={"max_new_tokens": 128, "temperature": 0}, elapsed_ns=200, output_ids=[1] * 8,
                audit={"verify": 2}) for r in known["rows"] for i in (0, 1)}
        tuned = copy.deepcopy(rows)
        for row in tuned.values():
            row["elapsed_ns"] = 100
        model = dict(manifest, mode="new", draft_sha256="1" * 64)
        def data(p):
            return (manifest, rows) if p.parent.name == "incoai" else (model, tuned)
        comparison = {"settings_differences": {}, "metadata": {"incoai": manifest, "new": model}}
        with patch.object(selection, "compare", return_value=comparison), \
             patch.object(selection, "completed", side_effect=data), patch.object(selection, "sha", return_value="2"*64):
            decision = selection.choose(root, ["new"], 10)
            self.assertEqual(decision["candidate_sha256"], "1" * 64)
            self.assertAlmostEqual(decision["candidates"]["new"]["score"], 2 ** .5)
            model["resolved"] = dict(manifest["resolved"], random_seed=7)
            with self.assertRaisesRegex(ValueError, "execution settings"):
                selection.choose(root, ["new"], 10)
            manifest["split"] = "test"
            with self.assertRaisesRegex(ValueError, "reference"):
                selection.choose(root, ["new"], 10)

    def test_public_reference_cannot_win(self):
        with self.assertRaisesRegex(ValueError, "tuned"):
            selection.choose(None, ["tc"])
