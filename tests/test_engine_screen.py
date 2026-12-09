"""Exercise the screen with the small, published Chinese validation ledgers."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import engine_screen as es


class EngineScreenTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"engine"
        self.published = es.ROOT/"evidence/engine"
        shutil.copytree(self.published/"plain"/es.MODE, self.root/"plain"/es.MODE)
        self.add("qsa-first")

    def add(self, name, preset_only=False):
        dest = self.root/"variants"/name
        original = self.published/"variants"/name
        if preset_only:
            dest.mkdir(parents=True)
            shutil.copyfile(original/es.PRESET, dest/es.PRESET)
        else:
            shutil.copytree(original, dest)
        return dest

    @staticmethod
    def edit(path, function):
        obj = es.bench.load(path)
        function(obj)
        path.write_text(json.dumps(obj))

    def test_ranking_and_exclusions(self):
        self.add("gdn-first")
        for name in ("plain-sync", "dyn-first", "branch-first", "tree-first", "head-first"):
            self.add(name, preset_only=True)
        result = es.screen(self.root)
        self.assertEqual(result["first_choice"], "gdn-first")
        self.assertEqual([r["name"] for r in result["ranking"]], ["gdn-first", "qsa-first"])
        top = result["ranking"][0]
        self.assertEqual(top["tokens_s"], top["outputs"]/top["seconds"])
        self.assertEqual(top["al"], top["outputs"]/top["verifies"])
        self.assertEqual({r["name"]: r["reason"] for r in result["excluded"]}, {
            "plain-sync": "synchronous scheduler", "dyn-first": "synchronous scheduler",
            "branch-first": "alternative proposal policy", "tree-first": "tree verifier",
            "head-first": "incomplete evidence"})
        self.assertNotIn("input_ids", json.dumps(result))

    def test_tampered_comparison_and_source(self):
        d = self.root/"variants/qsa-first"
        self.edit(d/es.COMPARISON, lambda x: x["candidate_stats"].update(tokens_s=1e9))
        with self.assertRaisesRegex(ValueError, "comparison"):
            es.screen(self.root)
        shutil.copyfile(self.published/"variants/qsa-first"/es.COMPARISON, d/es.COMPARISON)
        self.edit(d/es.PRESET, lambda x: x["source"].update({"variant/flags": "0"*64}))
        with self.assertRaisesRegex(ValueError, "source"):
            es.screen(self.root)

    def test_physical_counts_and_route_evidence(self):
        d = self.add("quad-lag")
        result = es.screen(self.root)
        candidate = next(r for r in result["ranking"] if r["name"] == "quad-lag")
        self.assertGreater(candidate["physical"]["short"], 0)
        self.edit(d/"physical.json", lambda x: x["counts"].update(teacher_rows=0))
        with self.assertRaisesRegex(ValueError, "physical"):
            es.screen(self.root)
        (d/"verify.jsonl").unlink()
        excluded = es.screen(self.root)["excluded"]
        self.assertEqual(excluded[0]["missing"], ["verify.jsonl"])

    def test_heldout_and_broken_receipt(self):
        with self.assertRaisesRegex(ValueError, "held-out"):
            es.screen(self.root/"sealed")
        raw = self.root/"variants/qsa-first"/es.MODE/"greedy/raw.jsonl"
        with raw.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            es.screen(self.root)


if __name__ == "__main__":
    unittest.main()
