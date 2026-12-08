"""CPU-only interpolation tests with the miniature SpecForge DFlash2 training model."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"tests")]
import blend
import convert
from test_train import mini
import train


def read(path):
    return json.loads(path.read_bytes())


def edit(path, fn):
    value = read(path)
    fn(value)
    blend.atomic_json(path, value)


class BlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.fixture = Path(tmp.name)
        config = mini()
        cls.enterClassContext(patch.object(convert, "draft_config", return_value=config))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            model = build_draft_model(config, dtype=torch.bfloat16)
        key = "fusion.fc.weight"
        model.state_dict()[key].flatten()[:3] = torch.tensor([1.125, -1, -0.0])
        model.save_pretrained(root/"canonical")
        export_to_sglang(root/"canonical", root/"base")
        init = train.fingerprint(model)
        source = root/"base"/blend.MODEL
        config_bytes = (root/"base"/blend.CONFIG).read_bytes()
        cfg_git = hashlib.sha1(f"blob {len(config_bytes)}\0".encode() + config_bytes).hexdigest()
        lock = {blend.MODEL: dict(bytes=source.stat().st_size, sha256=blend.sha(source)),
                blend.CONFIG: dict(bytes=len(config_bytes), git=cfg_git)}
        cls.enterClassContext(patch.dict(blend.LOCK["incoai"], files=lock))
        for i, values in enumerate(([0.5, 0.25, 0.125], [-0.875, 1.125, 0.0])):
            folder = root/("left", "right")[i]
            folder.mkdir()
            opts = dict(steps=2, arm="C", lr=1e-5, seed=42)
            hashes = dict(base=blend.LOCK["original"]["files"][blend.MODEL]["sha256"],
                          init=blend.sha(source), config=blend.sha(ROOT/"configs/draft.yaml"),
                          bindings="b"*64, train=str(i)*64, val="d"*64)
            plan = [[{"index": i}], [{"index": i+1}]]
            train.dump(folder/"schedule.json", plan)
            train.dump(folder/"run.json", dict(options=opts, sha256=hashes, schedule_sha256=blend.digest(plan),
                       control_sha256=blend.digest({k: v for k, v in opts.items() if k != "arm"}),
                       validation_sha256="e"*64))
            model.state_dict()[key].flatten()[:3] = torch.tensor(values)
            train.save_candidate(SimpleNamespace(out=folder, base=root/"base"), 2, model, None, init)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp = Path(work.name)
        for name in ("base", "left", "right"):
            shutil.copytree(self.fixture/name, self.tmp/name)
        self.base, self.out = self.tmp/"base", self.tmp/"result"
        self.left, self.right = (self.tmp/k/"step-000002" for k in ("left", "right"))

    def mix(self, **kwargs):
        args = dict(base=self.base, right=self.right, alpha=0.3, out=self.out)
        return blend.blend(**(args | kwargs))

    def test_base_roundtrip_and_single_rounding(self):
        info = self.mix()
        self.assertEqual(info, read(self.out/"blend.json"))
        self.assertNotIn(str(self.tmp), json.dumps(info))
        self.assertEqual(info["reload"], read(self.out/"roundtrip.json"))
        self.assertEqual(info["candidate_sha256"], blend.sha(self.out/"serving"/blend.MODEL))
        self.assertEqual(info["config_sha256"], blend.sha(self.base/blend.CONFIG))
        self.assertEqual(info["right"]["run_sha256"], blend.sha(self.right.parent/"run.json"))
        self.assertTrue(info["reload"]["bitwise_equal"] and info["right"]["schedule_verified"])
        a, b, result = [convert.from_serving(p).state_dict() for p in
                        (self.base, self.right/"serving", self.out/"serving")]
        self.assertEqual(a.keys(), result.keys())
        self.assertTrue(any(not torch.equal(result[k], a[k]*0.7 + b[k]*0.3) for k in a))
        for k in a:
            expected = (a[k].float()*0.7 + b[k].float()*0.3).bfloat16()
            self.assertTrue(torch.equal(result[k].view(torch.int16), expected.view(torch.int16)), k)
        self.assertEqual(info, self.mix(out=self.tmp/"repeat"))
        with self.assertRaises(FileExistsError):
            self.mix()

    def test_trained_pair_and_endpoints(self):
        x, y = [load_file(p/"serving"/blend.MODEL) for p in (self.left, self.right)]
        for alpha in (0.0, 0.5, 1.0):
            dest = self.tmp/f"pair-{alpha}"
            info = self.mix(left=self.left, alpha=alpha, out=dest)
            self.assertEqual(info["right_weight"], alpha)
            self.assertNotEqual(info["left"]["inputs_sha256"]["train"], info["right"]["inputs_sha256"]["train"])
            z = load_file(dest/"serving"/blend.MODEL)
            for k in x:
                expected = x[k] if alpha == 0 else y[k] if alpha == 1 else ((x[k].float()+y[k].float())/2).bfloat16()
                self.assertTrue(torch.equal(z[k].view(torch.int16), expected.view(torch.int16)), k)
        base_only = self.mix(alpha=0)
        self.assertEqual(base_only["reload"]["blended_tensor_sha256"], base_only["initialization"]["tensor_sha256"])

    def test_original_only_allowed_for_same_origin_pair(self):
        def original(run):
            run["options"]["arm"] = "A"
            run["sha256"]["base"] = run["sha256"].pop("init")

        for path in (self.left, self.right):
            edit(path.parent/"run.json", original)
        first, second = blend.LOCK["incoai"], blend.LOCK["original"]
        with patch.dict(blend.LOCK, original=first, incoai=second):
            with self.assertRaisesRegex(ValueError, "locked initialization"):
                self.mix()
            info = self.mix(left=self.left)
            self.assertEqual(info["initialization"]["alias"], "original")
            self.assertEqual(info["right"]["arm"], "A")

    def test_rejects_bad_provenance(self):
        run, proof = self.right.parent/"run.json", self.right/"roundtrip.json"
        for path, change, error in (
            (run, lambda r: r["sha256"].update(init="a"*64), "initialization"),
            (run, lambda r: r["sha256"].update(bindings="a"*64), "target bindings"),
            (run, lambda r: r["sha256"].update(config="a"*64), "draft config"),
            (run, lambda r: r["options"].update(steps=1), "step"),
            (run, lambda r: r["options"].update(seed=11), "options digest"),
            (run, lambda r: r["options"].update(arm="A"), "controlled arm"),
            (run, lambda r: r.update(schedule_sha256="a"*64), "schedule digest"),
            (proof, lambda r: r.update(bitwise_equal=False), "roundtrip"),
            (proof, lambda r: r.update(export_sha256="f"*64), "roundtrip"),
            (proof, lambda r: r.update(initial_tensor_sha256="f"*64), "initialization"),
            (proof, lambda r: r.update(trained_tensor_sha256="f"*64), "tensor fingerprint"),
            (proof, lambda r: r.update(elements=1), "tensor fingerprint"),
            (self.right/"serving"/blend.CONFIG, lambda c: c.update(block_size=7), "draft config"),
            (self.base/blend.CONFIG, lambda c: c.update(block_size=7), "locked initialization"),
        ):
            with self.subTest(error=error):
                blob = path.read_bytes()
                edit(path, change)
                with self.assertRaisesRegex(ValueError, error):
                    self.mix(left=self.left)
                path.write_bytes(blob)
                self.assertFalse(self.out.exists())

    def test_shape_dtype_and_nonfinite(self):
        path = self.right/"serving"/blend.MODEL
        for mutation, error in (("nan", "invalid input tensor"), ("inf", "invalid input tensor"),
                                ("shape", "shape"), ("dtype", "dtype"), ("missing", "tensor names")):
            with self.subTest(mutation=mutation):
                state = load_file(self.fixture/"right"/self.right.name/"serving"/blend.MODEL)
                k = "fc.weight"
                if mutation == "missing":
                    del state[k]
                elif mutation == "shape":
                    state[k] = state[k][1:].clone()
                elif mutation == "dtype":
                    state[k] = state[k].float()
                else:
                    state[k] = torch.full_like(state[k], float(mutation))
                save_file(state, path)
                edit(self.right/"roundtrip.json", lambda r: r.update(export_sha256=blend.sha(path)))
                with self.assertRaisesRegex(ValueError, error):
                    self.mix(alpha=0)
                self.assertFalse(self.out.exists())

    def test_failed_reload_leaves_no_artifact(self):
        for alpha in (-0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "alpha"):
                self.mix(alpha=alpha)
        with patch.object(blend, "verify", side_effect=ValueError("reload failure")):
            with self.assertRaisesRegex(ValueError, "reload failure"):
                self.mix()
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.tmp.glob(".blend-*")))


if __name__ == "__main__":
    unittest.main()
