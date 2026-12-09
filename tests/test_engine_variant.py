import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import engine_variant as entry
import variant_report


class EngineVariantTest(unittest.TestCase):
    def test_bound_option_paths(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            path = Path(td)/"small.json"
            path.write_text("[]")
            os.environ.update(Q4_DYNAMIC_TRACE=td + "/verify.jsonl",
                              SGLANG_Q4_HOTPATH_VOCAB=str(path),
                              SGLANG_Q4_HOTPATH_VOCAB_SHA256=entry.bench.sha(path))
            settings = entry.options()
            self.assertEqual(settings["Q4_DYNAMIC_TRACE"], "enabled")
            self.assertEqual(settings["SGLANG_Q4_HOTPATH_VOCAB"], path.name)
            self.assertNotIn(td, json.dumps(settings))
            path.write_text("[1]")
            with self.assertRaisesRegex(ValueError, "wrong shortlist"):
                entry.options()

    def test_refuse_unregistered_data_before_engine_setup(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for filename in ("sealed.jsonl", "unregistered.jsonl"):
                (p/filename).write_text("{}\n")
                with patch.object(sys, "argv", ["engine_variant.py", "--out", str(p/"output"),
                                                "--prompts", str(p/filename)]):
                    with self.assertRaises(ValueError):
                        entry.main()
                self.assertFalse((p/"output").exists())

    def test_real_redacted_controls(self):
        source = ROOT/"evidence/engine/plain"
        x, y = source/"MixEarly/greedy", source/"incoai/greedy"
        result = variant_report.compare(x, y, draws=12)
        self.assertEqual(result["scope"], "weights")
        self.assertEqual(result["candidate_stats"]["requests"], 87)
        self.assertAlmostEqual(result["paired"]["speedup"], 1.00773416224)
        with self.assertRaisesRegex(ValueError, "reused"):
            variant_report.compare(x, x)
        with self.assertRaisesRegex(ValueError, "verification"):
            variant_report.compare(ROOT/"evidence/engine/width4/MixEarly/greedy", y)

    def test_attribute_implementation_and_scheduler_separately(self):
        p = ROOT/"evidence/engine/plain/MixEarly/greedy"
        q = ROOT/"evidence/engine/plain/incoai/greedy"
        own, ref = variant_report.checked(p), variant_report.checked(q)
        own[0]["resolved"]["disable_overlap_schedule"] = True
        own[0]["hardware"]["engine_source"]["variant/demo"] = "a"*64
        with patch.object(variant_report, "checked", side_effect=[own, ref]*3):
            with self.assertRaisesRegex(ValueError, "settings"):
                variant_report.compare(p, q)
            self.assertEqual(variant_report.compare(p, q, allow_scheduler=True, draws=5)["scope"],
                             "combined")
            own[0]["hardware"]["gpu_uuid_hash"] = "b"*64
            with self.assertRaisesRegex(ValueError, "accelerator"):
                variant_report.compare(p, q, allow_scheduler=True)


if __name__ == "__main__":
    unittest.main()
