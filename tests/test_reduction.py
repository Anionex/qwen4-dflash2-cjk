"""Pin the two NVFP4 MoE reduction paths and the optional GDN override."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import patch_marlin as marlin
from servers import server


class ReductionTest(unittest.TestCase):
    def test_copy_checks_and_source_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src, out = base / "src", base / "copy"
            path = Path("python/sglang/srt") / marlin.RELATIVE
            original = b"use_atomic_add = (True" + marlin.ORIGINAL
            changed = b"use_atomic_add = (True" + marlin.MODIFIED
            (src / path).parent.mkdir(parents=True)
            (src / path).write_bytes(original)
            with self.assertRaisesRegex(ValueError, "unknown"):
                marlin.prepare(src, out)
            with patch.multiple(marlin, BEFORE=hashlib.sha256(original).hexdigest(),
                                AFTER=hashlib.sha256(changed).hexdigest()):
                marlin.prepare(src, out)
                self.assertEqual((out / path).read_bytes(), changed)
                self.assertEqual((src / path).read_bytes(), original)
                with self.assertRaisesRegex(ValueError, "fresh"):
                    marlin.prepare(src, out)
                with self.assertRaisesRegex(ValueError, "already patched"):
                    marlin.prepare(out, base / "twice")

    def test_gate_precision_applied_to_every_mode(self):
        for mode in ("ar", "mtp", "candidate", "incoai", "dmtp"):
            self.assertNotIn("json_model_override_args", server(mode, "weights"))
            cfg = server(mode, "weights", round_beta=True)
            self.assertEqual(json.loads(cfg["json_model_override_args"]),
                             {"gdn_round_beta_to_input_dtype": True})
