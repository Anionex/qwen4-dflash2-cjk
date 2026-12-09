"""CPU-only ledgers with synthetic timings, token IDs and verification counters."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench
import runtime_contrasts as rc


class RuntimeContrastsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = rc.load(rc.ROOT / "evidence/pilot/runs/incoai/validation.json")["rows"]
        self.proof = rc.load(rc.REGISTRATION)
        for name, latency in (("validation/incoai", 101), ("validation/MixEarly", 91),
                              ("width4/MixEarly", 95), ("plain/incoai", 100), ("plain/MixEarly", 90),
                              ("optimized/incoai", 80), ("optimized/MixEarly", 72)):
            self.fixture(name, latency)
        reg = self.root / "registration.json"
        rc.atomic_json(reg, self.proof)
        self.enterContext(patch.object(rc, "REGISTRATION", reg))

    def fixture(self, name, latency):
        batch, mode = name.split("/")
        width = 4 if batch == "width4" else 8
        folder = self.root / name / "greedy"
        folder.mkdir(parents=True)
        m = rc.load(rc.ROOT / "evidence/runtime-auto/incoai/greedy/manifest.json")
        m.update(mode=mode, width=width, schedule_sha256=("1" if batch == "validation" else "2") * 64)
        if mode == "MixEarly":
            m["draft_sha256"] = self.proof["candidates"][mode]["weights"]
        m["resolved"].update(dict.fromkeys(rc.WIDTH_FIELDS, width))
        rows = []
        for trial in range(3):
            for item in (reversed(self.ids) if batch == "validation" else self.ids):
                if batch != "validation" and item["lang"] != "zh":
                    continue
                meta = dict(finish_reason=dict(type="stop", matched=248046), completion_tokens=7,
                            prompt_tokens=5, spec_verify_ct=3, spec_num_correct_drafts=3,
                            spec_num_proposed_drafts=3*(width-1), spec_correct_drafts_histogram=[1, 1, 1],
                            spec_accept_rate=1/(width-1), spec_accept_length=7/3)
                row = dict(seq=len(rows), id=item["id"], trial=trial, lang=item["lang"],
                           scenario=item["scenario"], suite="example", input_tokens=5,
                           prompt_sha256=hashlib.sha256(item["id"].encode()).hexdigest(),
                           role="measure", params=rc.params("greedy", 128, True), output_ids=[44]*6+[248046],
                           elapsed_ns=latency*(trial+1)*1_000_000, meta=meta)
                row["audit"] = bench.check_counts(row, width)
                rows.append(row)
        m["requests"] = len(rows)
        rc.atomic_json(folder / "manifest.json", m)
        (folder / "raw.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        h = rc.sha(folder / "manifest.json")
        rc.atomic_json(folder / "complete.json", dict(records=len(rows), measured=len(rows),
                       raw_sha256=rc.sha(folder / "raw.jsonl"), manifest_sha256=h,
                       redaction=dict(omitted_fields=["input_ids"], source_raw_sha256="0"*64)))
        if batch == "validation":
            self.proof["manifest_sha256"][mode] = h

    def run_report(self, full=True):
        args = ["--validation", self.root/"validation", "--width4", self.root/"width4",
                "--out", self.root/"report.json", "--draws", "40"]
        if full:
            args.extend(["--plain", self.root/"plain", "--optimized", self.root/"optimized"])
        stream = io.StringIO()
        with redirect_stdout(stream):
            rc.main(list(map(str, args)))
        return rc.load(self.root/"report.json"), stream.getvalue()

    def test_full_and_partial(self):
        report, text = self.run_report()
        self.assertIn("gap to +10/+20", text)
        self.assertNotIn("output_ids", json.dumps(report))
        self.assertEqual(report["runs"]["validation/MixEarly"]["source_prompts"], 98)
        m = report["runs"]["plain/MixEarly"]["metrics"]
        self.assertEqual(m["requests"], 87)
        self.assertEqual(m["al"], 7/3)
        self.assertAlmostEqual(m["e2e_ms_per_verify"], 60)
        self.assertAlmostEqual(m["repeated_e2e_ms_per_verify"]["sd"], 30)
        self.assertEqual(m["zero_or_one_fraction"], 2/3)
        self.assertEqual(m["accepted_histogram"], [87, 87, 87, 0, 0, 0, 0, 0])
        contrasts = report["comparisons"]
        self.assertEqual(len(contrasts), 9)
        self.assertFalse(contrasts[1]["same_chinese_order"])
        self.assertTrue(contrasts[1]["different_batch"])
        for c in contrasts:
            self.assertEqual(c["kind"] == "weights", "targets" in c)
            if c["kind"] == "runtime":
                self.assertEqual(c["speedup_ci95"], [1.25]*2)
                self.assertEqual(c["al_ratio_ci95"], [1.]*2)
                self.assertAlmostEqual(c["e2e_ms_per_verify_delta_pct"], -20)
        self.assertAlmostEqual(contrasts[2]["targets"][0]["gap_pp"], 10-100/9)
        self.assertTrue(contrasts[2]["targets"][0]["lower_ci_reaches_target"])
        self.assertFalse(contrasts[2]["targets"][1]["lower_ci_reaches_target"])
        self.assertEqual(report, self.run_report()[0])
        partial, _ = self.run_report(False)
        self.assertEqual(partial["comparisons"], contrasts[:2])
        self.assertEqual(partial["declared_runtime"], {})

    def test_runtime_cannot_reuse_plain_ledger_or_change_server(self):
        with self.assertRaisesRegex(ValueError, "reused measurement"):
            rc.compare(self.root/"validation", self.root/"width4", self.root/"plain", self.root/"plain", 4)
        root = self.root/"optimized/incoai/greedy"
        rc.atomic_json(root/"manifest.json", dict(rc.load(root/"manifest.json"), server_json_sha256="a"*64))
        rc.atomic_json(root/"complete.json", dict(rc.load(root/"complete.json"),
                                                  manifest_sha256=rc.sha(root/"manifest.json")))
        with self.assertRaisesRegex(ValueError, "changed server"):
            self.run_report()

    def test_changed_prompt_sampling_trials_and_checksum(self):
        root = self.root/"width4/MixEarly/greedy"
        raw = root/"raw.jsonl"
        end = rc.load(root/"complete.json")
        lines = raw.read_text().splitlines()
        for key, bad, error in (("trial", 3, "grid"), ("prompt_sha256", "a"*64, "prompt"),
                                ("params", dict(rc.params("greedy", 128, True), top_k=2), "sampling")):
            raw.write_text("\n".join([json.dumps(dict(json.loads(lines[0]), **{key: bad})), *lines[1:]])+"\n")
            rc.atomic_json(root/"complete.json", dict(end, raw_sha256=rc.sha(raw)))
            with self.assertRaisesRegex(ValueError, error):
                self.run_report(False)
        raw.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_report(False)

    def test_mismatched_manifest_and_private_inputs(self):
        root = self.root/"width4/MixEarly/greedy"
        m, end = (rc.load(root/f) for f in ("manifest.json", "complete.json"))
        for field, value, error in (("draft_sha256", "0"*64, "weights"),
                                    ("draft_config_sha256", "0"*64, "config"),
                                    ("hardware", dict(m["hardware"], gpu_uuid_hash="3"*64), "GPU"),
                                    ("width", 8, "inconsistent|width"),
                                    ("resolved", dict(m["resolved"], random_seed=0), "settings")):
            rc.atomic_json(root/"manifest.json", dict(m, **{field: value}))
            rc.atomic_json(root/"complete.json", dict(end, manifest_sha256=rc.sha(root/"manifest.json")))
            with self.assertRaisesRegex(ValueError, error):
                self.run_report(False)
        with patch.object(rc, "completed", side_effect=AssertionError("must reject before raw access")):
            for invalid, reason in (("test", "validation only"), ("validation", "redacted")):
                rc.atomic_json(root/"manifest.json", dict(m, split=invalid))
                rc.atomic_json(root/"complete.json", {})
                with self.assertRaisesRegex(ValueError, reason):
                    rc.ledger(root, "width4", "MixEarly", self.proof)


if __name__ == "__main__":
    unittest.main()
