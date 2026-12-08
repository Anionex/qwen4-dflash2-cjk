"""Exercise both public exporters with synthetic rows and no model access."""
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"scripts"), str(HERE)]
import bench
import bench_report
import mac_release
import results
from test_bench import FakeEngine, Tokenizer
from test_mac_release import fixture, seal


class ResultsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"summary"
        self.gpu = self.root/"server public"
        self.mac = self.root/"mac"
        self.private = self.root/"private"
        self.enterContext(redirect_stdout(io.StringIO()))

    def server(self, changed=False, modes=("ar", "incoai", "tc", "candidate")):
        prompts = self.root/"synthetic.jsonl"
        prompts.write_text("".join(json.dumps(dict(id=k, lang=k, scenario="qa", prompt="fixture " + k,
            benchmark="Example" if k == "zh" else None)) + "\n" for k in mac_release.LANGS))
        cfg = self.root/"config.json"
        bench.atomic_json(cfg, {})
        for mode in modes:
            a = bench.args_for(["--server", str(cfg), "--out", str(self.private), "--mode", mode,
                                "--split", "validation", "--prompts", str(prompts), "--natural-eos",
                                "--max-new-tokens", "16", "--repeats", "2", "--draws", "4"])
            width = 0 if mode == "ar" else 8
            settings = dict(bench.FIXED, disable_overlap_schedule=changed and mode == "tc")
            meta = dict(width=width, mode=mode, split=a.split, prompts_sha256=bench.sha(prompts),
                        freeze=None, target="revision", hardware={"gpu": "test"}, resolved=settings)
            if mode in bench.LOCK:
                meta["draft_sha256"] = bench.locked_draft(mode)[1]
            elapsed = {"ar": 400, "incoai": 200, "tc": 300, "candidate": 100}[mode]
            with patch.object(bench.time, "perf_counter_ns", side_effect=itertools.count(step=elapsed)):
                for phase in bench.PHASES:
                    bench.run_phase(a, phase, FakeEngine(width, stop_at=8), Tokenizer(), meta)
        bench_report.main(["--root", str(self.private), "--modes", *modes, "--phase", "all",
                           "--iterations", "7", "--public-out", str(self.gpu)])

    def package(self):
        frozen = seal(self.root)
        for name, quota in (("audit", 1), ("main", 12), ("public", 3)):
            fixture(self.root, name, frozen, quota)
        mac_release.package(self.root, self.mac, frozen, draws=10)

    def render(self, *args):
        results.main([*map(str, args), "--out", str(self.out)])
        studies = bench.load(self.out/"results.json")["studies"]
        md = (self.out/"results.md").read_text()
        for s in studies:
            for link in [s["report"], *s["raw"].values()]:
                self.assertIn(link["href"], md)
                self.assertEqual(link["sha256"], bench.sha(self.out/unquote(link["href"])))
        return studies, md

    def test_separate_scopes_and_baselines(self):
        self.server()
        self.package()
        studies, md = self.render("--server", self.gpu, "--mac", self.mac)
        self.assertEqual([(s["platform"], s["phase"], s.get("suite")) for s in studies], [
            ("server", "greedy", None), ("server", "sample", None), ("server", "distribution", None),
            ("mac", "greedy", "main"), ("mac", "greedy", "public")])
        greedy, sample, dist, main, public = studies
        self.assertEqual(dist["draws"], 7)
        self.assertNotIn("groups", dist)
        self.assertEqual(sample["params"]["temperature"], 1)
        for key in [*mac_release.LANGS, "scenario:qa", "benchmark:Example", "context:le4096", "public", "private"]:
            row = greedy["groups"][key]["metrics"]["candidate"]
            self.assertEqual((row["speed_vs_ar_pct"], row["speed_vs_incoai_pct"]), (300, 100))
            self.assertEqual((row["trials"], row["tokens_s_sd"], row["al_sd"]), (2, 0, 0))
        self.assertEqual(set(greedy["groups"]["all"]["candidate_vs"]), {"ar", "tc", "incoai"})
        self.assertEqual(main["groups"]["context:le4096"], main["groups"]["all"])
        self.assertEqual(main["ar_total_tokens"], [46, 46])
        self.assertEqual(main["context_limit"], 4096)
        self.assertNotIn("tc", main["modes"])
        self.assertIn("tc", public["groups"]["benchmark/fake"]["metrics"])
        code = main["groups"]["lang/code"]["metrics"]["cjk"]
        self.assertAlmostEqual(code["speed_vs_incoai_pct"], -100/11)
        self.assertEqual((code["al"], code["al_vs_incoai_pct"]), (4, 0))
        self.assertIn("46–46 token", md)
        self.assertIn("-9.09%", md)
        self.assertIn("± 0.000", md)
        self.assertNotIn("synthetic-", md)
        self.assertNotIn(str(self.root), md)
        self.assertEqual((studies, md), self.render("--server", self.gpu, "--mac", self.mac))

    def test_keep_measurements_but_suppress_comparisons(self):
        self.server(changed=True)
        studies, md = self.render("--server", self.gpu)
        for s in studies:
            self.assertEqual(s["settings_differences"], {"tc": ["disable_overlap_schedule"]})
            self.assertNotIn("differences_vs_ar", s)
            for g in s.get("groups", {}).values():
                self.assertEqual(g["candidate_vs"], {})
                self.assertIn("tokens_s", g["metrics"]["candidate"])
                self.assertNotIn("speed_vs_ar_pct", g["metrics"]["candidate"])
        self.assertIn("disable_overlap_schedule", md)
        self.assertNotIn("速度对 AR", md)
        self.assertIsNone(studies[-1]["flagged"])

    def test_verify_report_and_redaction_before_rendering(self):
        self.server(modes=("ar", "candidate"))
        with self.assertRaisesRegex(ValueError, "public-out"):
            self.render("--server", self.private)
        studies, md = self.render("--server", self.gpu)
        self.assertIsNone(studies[0]["groups"]["all"]["metrics"]["candidate"]["speed_vs_incoai_pct"])
        report = self.gpu/"report-greedy.json"
        changed = bench.load(report)
        changed["groups"]["all"]["metrics"]["candidate"]["tokens_s"] += 10
        bench.atomic_json(report, changed)
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            self.render("--server", self.gpu)
        self.assertEqual(md, (self.out/"results.md").read_text())

    def test_mac_package_hashes(self):
        self.package()
        (self.mac/"main/raw.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "hashes changed"):
            self.render("--mac", self.mac)
        self.assertFalse(self.out.exists())

    def test_published_validation_replay(self):
        evidence = HERE.parent/"evidence"
        for name in ("runtime-auto", "runtime-marlin", "runtime-reduce"):
            study, = results.server_studies(evidence/name, evidence)
            self.assertEqual((study["split"], study["candidate"]), ("validation", "incoai"))
            self.assertEqual(study["groups"]["all"]["metrics"]["ar"]["prompts"], 30)
            self.assertIn("context:16385-32768", study["groups"])
            self.assertEqual(study["groups"]["all"]["metrics"]["incoai"]["al_vs_incoai_pct"], 0)


if __name__ == "__main__":
    unittest.main()
