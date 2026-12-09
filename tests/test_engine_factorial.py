"""Public validation counts and fully synthetic test commitments. No training or inference."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"scripts"), str(HERE)]
import bench
import bench_report
import engine_factorial as f
from test_bench import FakeEngine
import test_freeze


class GridTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = f.ROOT/"evidence/online/incoai/greedy"
        self.reference = bench.load(self.source/"manifest.json")
        self.end = bench.load(self.source/"complete.json")
        self.rows = list(bench.read_rows(self.source/"raw.jsonl"))
        self.weights, self.config = "a"*64, f.INCOAI_CONFIG
        self.enterContext(redirect_stdout(io.StringIO()))

    def synthetic_test(self):
        # Build the entirely synthetic 200-item fixture and its real, internally
        # consistent v1 lock. The fixture patches VERIFIED to its own temporary file.
        fixture = test_freeze.FreezeTest("runTest")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.seal()
        fixture.assemble()
        prompts, lock = fixture.test/"test.jsonl", fixture.test/"freeze.json"
        seal = bench.load(lock)
        self.weights, self.config = seal["candidate_sha256"], seal["config_sha256"]
        a = bench.args_for(["--server", str(fixture.server), "--mode", "incoai", "--split", "test",
                            "--prompts", str(prompts), "--freeze", str(lock), "--out", str(self.root),
                            "--natural-eos", "--repeats", "3", "--context-length", "32768"])
        class Tok:
            vocab_size = 248320

            def apply_chat_template(self, messages, **kwargs):
                return list(messages[0]["content"].encode())
        plan = bench.plan(a, "greedy", Tok())
        self.reference.update(split="test", prompts_sha256=bench.sha(prompts), freeze=seal,
                              requests=len(plan), schedule_sha256=f.digest(plan))
        self.end.update(measured=600, records=len(plan))
        self.rows = []
        engine = FakeEngine(8, stop_at=19)
        for job in plan:
            reply = engine.generate(job.pop("input_ids"), job["params"])
            row = dict(**job, meta=reply["meta_info"], output_ids=reply["output_ids"], session="private-value")
            row["audit"] = bench.check_counts(row, 8)
            self.rows.append(row)

    def write(self):
        for label, cost in zip(f.CELLS, (120, 100, 80, 60), strict=True):
            engine, mode = label.split("/")
            folder = self.root/label/"greedy"
            folder.mkdir(parents=True, exist_ok=True)
            m = dict(self.reference, mode=mode, server_json_sha256=f.digest(mode))
            if mode == "candidate":
                m.update(draft_sha256=self.weights, draft_config_sha256=self.config)
            m["hardware"] = dict(m["hardware"], engine_source=dict(code=f.digest(engine)))
            bench.atomic_json(folder/"manifest.json", m)
            with (folder/"raw.jsonl").open("w") as out:
                for row in self.rows:
                    print(json.dumps(dict(row, elapsed_ns=cost*1000000)), file=out)
            end = dict(self.end, raw_sha256=bench.sha(folder/"raw.jsonl"),
                       manifest_sha256=bench.sha(folder/"manifest.json"))
            end["redaction"] = dict(end["redaction"], source_raw_sha256=f.digest([label, "raw"]))
            bench.atomic_json(folder/"complete.json", end)

    def change(self, key, value, label="optimized/candidate"):
        folder = self.root/label/"greedy"
        meta = bench.load(folder/"manifest.json")
        obj = meta
        for parent in key[:-1]:
            obj = obj[parent]
        obj[key[-1]] = value
        bench.atomic_json(folder/"manifest.json", meta)
        end = bench.load(folder/"complete.json")
        bench.atomic_json(folder/"complete.json", dict(end, manifest_sha256=bench.sha(folder/"manifest.json")))

    def test_full_validation_grid_and_cli(self):
        self.write()
        out = self.root/"factorial.json"
        f.main(["--root", str(self.root), "--out", str(out), "--iterations", "31"])
        result = bench.load(out)
        self.assertEqual(result, f.summarize(self.root, 31))
        self.assertEqual(result["split"], "validation")
        self.assertEqual(result["groups"]["all"]["requests"], 294)
        for group in ("zh", "ja", "ko", "en", "code", "zh/context:le4096", "zh/context:long",
                      "suite:original", "suite:long", "suite:public", "public", "private", "benchmark:MGSM"):
            self.assertIn(group, result["groups"])
        a = result["groups"]["all"]["effects"]
        for name, expected in {"weights_plain": 1.2, "weights_optimized": 4/3, "engine_incoai": 1.5,
                               "engine_candidate": 5/3, "joint": 2, "interaction": 10/9}.items():
            self.assertAlmostEqual(a[name]["speedup"], expected)
            self.assertAlmostEqual(a[name]["speedup_ci95"][1], expected)
            self.assertAlmostEqual(a[name]["al_delta_pct"], 0)
            self.assertAlmostEqual(a[name]["paired_repeat_speedup"]["sd"], 0)
        self.assertAlmostEqual(a["weights_main"]["speedup"] * a["engine_main"]["speedup"], 2)
        self.assertEqual(result["parity"]["joint"]["identical"], 294)
        self.assertEqual(set(result["regression_checks"]), {"en", "code"})
        for marker in (self.rows[5]["id"], "prompt_sha256", "input_ids", "output_ids", "gpu_uuid_hash",
                       self.rows[5]["session"], str(self.root)):
            self.assertNotIn(marker, out.read_text())

    def test_synthetic_freeze_and_full_id_order(self):
        self.synthetic_test()
        self.write()
        result = f.summarize(self.root, 13)
        self.assertEqual(result["groups"]["all"]["requests"], 600)
        self.assertEqual(result["groups"]["suite:public"]["prompts"], 80)
        self.assertEqual(result["evidence"]["freeze_sha256"], self.reference["freeze"]["freeze_sha256"])
        self.assertNotIn("private-value", json.dumps(result))
        for row in self.rows:
            if row["role"] == "measure":
                row["id"] = "uncommitted-"+row["id"]
        self.write()
        with self.assertRaisesRegex(ValueError, "frozen prompt IDs"):
            f.summarize(self.root, 5)
        self.weights = "1"*64
        self.write()
        with self.assertRaisesRegex(ValueError, "differs from freeze"):
            f.summarize(self.root, 5)

    def test_nonidentical_environment_or_wrong_identity(self):
        self.write()
        for path, value, match in [
            (("hardware", "engine_source", "code"), "c"*64, "within engine"),
            (("hardware", "gpu_uuid_hash"), "c"*64, "hardware"),
            (("resolved", "disable_overlap_schedule"), True, "settings"),
            (("resolved", "speculative_draft_attention_backend"), "triton", "settings"),
            (("prewarm", "seed"), 11, "prewarm"),
            (("draft_sha256",), "c"*64, "draft"),
            (("draft_config_sha256",), "c"*64, "config"),
            (("server_json_sha256",), "c"*64, "server JSON"),
            (("freeze",), {"x": 1}, "freeze"),
            (("schedule_sha256",), "b"*64, "schedule"),
        ]:
            with self.subTest(path=path):
                self.change(path, value)
                with self.assertRaisesRegex(ValueError, match):
                    f.read_grid(self.root)
                self.write()
        for mode in f.DRAFTS:
            self.change(("hardware", "engine_source", "code"), f.digest("plain"), "optimized/"+mode)
        with self.assertRaisesRegex(ValueError, "no engine contrast"):
            f.read_grid(self.root)

    def test_bad_or_unredacted_rows(self):
        self.write()
        path = self.root/f.CELLS[0]/"greedy"
        end = bench.load(path/"complete.json")
        end["redaction"]["source_raw_sha256"] = f.digest([f.CELLS[-1], "raw"])
        bench.atomic_json(path/"complete.json", end)
        with self.assertRaisesRegex(ValueError, "distinct measured ledger"):
            f.read_grid(self.root)
        del end["redaction"]
        bench.atomic_json(path/"complete.json", end)
        with self.assertRaisesRegex(ValueError, "public_copy"):
            f.read_grid(self.root)
        self.rows[4]["input_ids"] = [1]
        self.write()
        with self.assertRaisesRegex(ValueError, "invalid record"):
            f.read_grid(self.root)
        del self.rows[4]["input_ids"]
        self.rows[4]["params"]["temperature"] = .5
        self.write()
        with self.assertRaisesRegex(ValueError, "invalid greedy"):
            f.read_grid(self.root)
        self.rows[4]["params"]["temperature"] = 0.
        self.rows[4]["prompt_sha256"] = "c"*64
        self.write()
        with self.assertRaisesRegex(ValueError, "invalid greedy"):
            f.read_grid(self.root)

    def test_bootstrap_matches_existing_paired_reducer(self):
        runs = {}
        for mode in ("incoai", "MixEarly"):
            _, rows = bench_report.completed(f.ROOT/"evidence/online"/mode/"greedy")
            runs[mode] = rows
        keys = [key for key, row in runs["incoai"].items() if row["lang"] == "zh"]
        expected = bench_report.paired(keys, runs["MixEarly"], runs["incoai"], 97)
        grid = {name: runs["MixEarly" if "candidate" in name else "incoai"] for name in f.CELLS}
        result = f.group(grid, [i for i, t in keys if t == 0], 97)["effects"]["weights_plain"]
        for metric in ("speedup", "speed_delta_pct", "latency_speedup", "al_delta_pct",
                       "speedup_ci95", "latency_speedup_ci95", "al_ratio_ci95"):
            np.testing.assert_allclose(result[metric], expected[metric], rtol=1e-12, atol=1e-12)
        # A single prompt has no between-prompt interval. Prefill-only outputs have no AL.
        data = np.tile([1, 10, 0, 0], (1, 3, 4, 1))
        one = f.effects(data, 13)["joint"]
        self.assertIsNone(one["speedup_ci95"])
        self.assertIsNone(one["al_ratio"])
        self.assertIsNone(one["al_ratio_ci95"])


if __name__ == "__main__":
    unittest.main()
