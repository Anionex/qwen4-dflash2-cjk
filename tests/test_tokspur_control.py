from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench
import common
import servers
from tokspur_control import secondary


class LateControlTests(unittest.TestCase):
    def test_supplement_is_isolated_even_on_exception(self):
        primary = common.LOCK.copy()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with secondary():
                self.assertEqual(set(bench.LOCK) - set(primary), {"tokspur"})
                self.assertNotIn("tokspur", common.LOCK)
                self.assertEqual(bench.locked_draft("tokspur")[1],
                                 "4e93d283fbfb702637ba32ad0461fafc34c51957245129fe4e2ac9d49640fee2")
                raise RuntimeError("abort")
        self.assertIs(bench.LOCK, common.LOCK)
        self.assertEqual(bench.LOCK, primary)
        with self.assertRaises(ValueError):
            servers.server("tokspur", None)

    def test_bad_registry_and_config_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            cfg.write_text("{}")
            with self.assertRaisesRegex(ValueError, "wrong public control lock"), secondary(cfg):
                self.fail()
            with secondary():
                (root / "model.safetensors").write_bytes(b"test data")
                server = root / "server.json"
                common.atomic_json(server, servers.server("candidate", root, width=8))
                args = bench.args_for(["--mode", "tokspur", "--server", str(server),
                                       "--split", "validation", "--probe-only", "--out", str(root)])
                with self.assertRaisesRegex(ValueError, "wrong weights"):
                    bench.configure(args, None)
                bench.LOCK["tokspur"]["files"]["model.safetensors"]["sha256"] = bench.sha(root / "model.safetensors")
                with self.assertRaisesRegex(ValueError, "wrong serving config"):
                    bench.configure(args, None)


if __name__ == "__main__":
    unittest.main()
