import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import rank_validation as rv


class TestRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixed = {}
        for name, count in (("original", 50), ("public", 28), ("long", 20)):
            for i in range(count):
                cls.fixed[f"{name}-{i}"] = dict(lang=list(rv.WEIGHTS)[i % 5], suite=name, scenario="fixtures")
        cls.rows = [
            dict(id=k, lang=v["lang"], scenario=v["scenario"], bucket="le4096", tokens=12,
                 input_tokens=40, anchors=11, slots=56, nll=45.7, matched=10, walk_steps=6)
            for k, v in cls.fixed.items()
        ]

    def test_weighting_and_strata(self):
        ref = rv.ordered(self.rows, self.fixed)
        self.assertEqual(len(ref), 98)
        better = [r | {"walk_steps": 3} if r["lang"] == "zh" else r for r in ref]
        stats = rv.compare(better, ref, 150)
        self.assertAlmostEqual(stats["score"], 2 ** 0.6)
        self.assertEqual(stats["groups"]["suite:public"]["prompts"], 28)
        self.assertEqual(stats["groups"]["suite:long"]["prompts"], 20)
        self.assertEqual(stats["paired_95_interval"], [stats["score"]] * 2)

    def test_missing_or_changed_validation(self):
        with self.assertRaisesRegex(ValueError, "validation IDs"):
            rv.ordered(self.rows[1:], self.fixed)
        paired = rv.ordered(self.rows, self.fixed)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            rv.compare([paired[0] | {"input_tokens": 100}] + paired[1:], paired, 100)

    def test_refuse_changed_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in "ABC":
                folder = root/arm
                folder.mkdir()
                schedule = "a" if arm != "C" else "mixed"
                run = dict(control_sha256="hyperparams", validation_sha256="validation",
                           schedule_sha256=schedule, sha256=dict(train=schedule, init="incoai"),
                           options=dict(steps=50, anchor_budget=9600, arm=arm))
                audit = dict(complete=True, step=50, schedule_sha256=schedule,
                             totals=dict(anchors=9600), groups={"all": dict(anchors=9600)})
                (folder/"run.json").write_text(json.dumps(run))
                (folder/"audit.json").write_text(json.dumps(audit))
            self.assertEqual(len(rv.matching_pilot(root)), 3)
            run["control_sha256"] = "different"
            (folder/"run.json").write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, "unmatched"):
                rv.matching_pilot(root)


if __name__ == "__main__":
    unittest.main()
