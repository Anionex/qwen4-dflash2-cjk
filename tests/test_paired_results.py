"""Synthetic public packages and published validation ledgers only."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"scripts"), str(HERE)]
import bench
from common import atomic_json, read_rows, token_hash
import mac_release
import paired_results as paired
import test_results as bundles
from test_mac_release import fixture, seal


class PairedResultsTest(unittest.TestCase):
    def setUp(self):
        # Reuse the real public exporters and the synthetic engine from test_results.
        self.data = bundles.ResultsTest()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)

    def export(self, *args):
        out = self.data.out
        paired.main([*map(str, args), "--out", str(out)])
        return bench.load(out/"paired_results.json"), (out/"paired_results.md").read_text()

    def test_replay_scopes_all_controls_and_fixed_seed(self):
        self.data.server()
        self.data.package()
        args = ["--server", self.data.gpu, "--mac", self.data.mac]
        result, text = self.export(*args)
        self.assertEqual((result, text), self.export(*args))
        self.assertEqual(result["seed"], 20261209)
        greedy, sample, main, public = result["studies"]
        self.assertEqual([s["phase"] for s in result["studies"]], ["greedy", "sample", "greedy", "greedy"])
        self.assertEqual([s.get("suite") for s in (main, public)], ["main", "public"])
        self.assertEqual([s["draws"] for s in result["studies"]], [7, 7, 10, 10])
        for name in ("all", "cjk", *mac_release.LANGS, "public", "zh/public", "benchmark:Example"):
            self.assertEqual(set(greedy["groups"][name]["candidate_vs"]), {"ar", "tc", "incoai"})
        all_pairs = greedy["groups"]["all"]["candidate_vs"]
        self.assertEqual(all_pairs["tc"]["speedup_ci95"], [3., 3.])
        self.assertEqual(all_pairs["tc"]["al_ratio_ci95"], [1., 1.])
        self.assertIsNone(all_pairs["ar"]["al_ratio_ci95"])
        self.assertIsNone(greedy["groups"]["zh"]["candidate_vs"]["incoai"]["speedup_ci95"])
        self.assertEqual(greedy["groups"]["all"]["metrics"]["tc"]["tokens_s_sd"], 0.)
        self.assertIsNone(sample["groups"]["all"]["metrics"]["tc"]["tokens_s_sd"])
        self.assertEqual(set(public["groups"]["benchmark/fake"]["candidate_vs"]), set(mac_release.PUBLIC[:-1]))
        self.assertIn("en/benchmark/fake", public["groups"])
        self.assertAlmostEqual(main["groups"]["lang/code"]["candidate_vs"]["mtp"]["speed_delta_pct"], -100/11)
        self.assertIn("+200.00% [+200.00%, +200.00%]", text)
        self.assertNotIn("synthetic-", text)
        self.assertNotIn("output_ids", json.dumps(result))

    def test_mac_prefill_only_cluster_uses_registered_al(self):
        root = self.data.root
        frozen = seal(root)
        for name, quota in (("audit", 1), ("main", 12), ("public", 3)):
            fixture(root, name, frozen, quota)
        path = root/"public/raw.jsonl"
        rows = list(read_rows(path))
        for row in rows:
            if row["id"] == "synthetic-zh-0" and row["mode"] == "cjk":
                row.update(output=1, output_ids=[248046], output_sha256=token_hash([248046]),
                           cycles=0, accepted=0, proposed=0, decode_s=0.)
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        atomic_json(path.parent/"summary.json", mac_release.report(rows))
        original = mac_release.package(root, self.data.mac, frozen, draws=200)
        verified = original["public"]["groups"]["lang/zh"]["candidate_vs"]["original"]
        self.assertEqual(verified["verified_al_ratio_ci95"], [1., 1.])
        result, _ = self.export("--mac", self.data.mac)
        group = result["studies"][1]["groups"]["lang/zh"]
        self.assertEqual(group["metrics"]["cjk"]["al"], 4.5)
        self.assertEqual(group["candidate_vs"]["original"]["al_delta_pct"], 12.5)
        self.assertEqual(group["candidate_vs"]["original"]["al_ratio_ci95"], [1., 1.5])
        self.assertIsNone(group["candidate_vs"]["ar"]["al_ratio_ci95"])

    def test_settings_and_redaction_checks_are_preserved(self):
        self.data.server(changed=True)
        result, text = self.export("--server", self.data.gpu)
        self.assertIn("运行设置有差异", text)
        self.assertTrue(all(not g["candidate_vs"] for s in result["studies"] for g in s["groups"].values()))
        with self.assertRaisesRegex(ValueError, "public-out"):
            self.export("--server", self.data.private)
        path = self.data.gpu/"report-greedy.json"
        tampered = bench.load(path)
        tampered["groups"]["all"]["candidate_vs"]["tc"]["al_ratio_ci95"] = [0., 9.]
        atomic_json(path, tampered)
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            self.export("--server", self.data.gpu)
        self.assertEqual((self.data.out/"paired_results.md").read_text(), text)

    def test_trial_balance_and_changed_prompt(self):
        grid = [dict(id=i, trial=t, role="measure", prompt_sha256=i) for t in range(2) for i in ("x", "y")]
        paired.check_trials(grid)
        for bad in (grid[:-1], [*grid, grid[0]], [*grid[:-1], dict(grid[-1], prompt_sha256="z")]):
            with self.assertRaises(ValueError):
                paired.check_trials(bad)

    def test_real_validation_bundles_keep_device_runs_separate(self):
        base = HERE.parent/"evidence"
        result, _ = self.export("--server", base/"runtime-auto", "--server", base/"runtime-reduce")
        self.assertEqual([s["package"] for s in result["studies"]], ["runtime-auto", "runtime-reduce"])
        for study in result["studies"]:
            self.assertEqual(study["split"], "validation")
            self.assertEqual(study["groups"]["all"]["metrics"]["ar"]["prompts"], 30)
            self.assertIn("zh/public", study["groups"])
            self.assertIn("benchmark:MGSM", study["groups"])


if __name__ == "__main__":
    unittest.main()
