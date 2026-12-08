"""Offline CPU tests for soft-target capture, recovery and the isolated SGLang overlay."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from common import LOCK, TAPS, atomic_json, token_hash
import patch_sglang
import patch_soft
import runtime_check
import soft_taps as soft
import teacher


def row(start, n=3):
    return dict(id=str(start), lang="zh", scenario="synthetic",
                prompt_ids=[start, start+1, start+2], output_ids=list(range(1, n+1)))


class Worker:
    """Pack unequal sequences with extra CUDA-graph-style padding on CPU."""
    def __init__(self, root, weight):
        self.root, self.weight, self.calls, self.fault = root, weight, [], None

    def generate(self, input_ids, **kwargs):
        self.calls.append(input_ids)
        lengths = list(map(len, input_ids))
        ids = torch.tensor(sum(input_ids, []) + [9999, 9999])
        pos = torch.tensor([i for n in lengths for i in range(n)] + [0, 0])
        batch = NS(forward_mode=NS(is_extend=lambda: True),
                   extend_seq_lens_cpu=lengths, extend_prefix_lens_cpu=[0]*len(lengths))
        taps = [(pos[:, None]+i+1).repeat(1, soft.WIDTH).bfloat16() for i in range(5)]
        h = torch.zeros(len(ids), soft.WIDTH, dtype=torch.bfloat16)
        h[:, 0], h[:, 1], h[:, 2] = ids, pos, 1
        if self.fault == "nan":
            h[2, 5] = float("nan")
        if self.fault == "prefix":
            batch.extend_prefix_lens_cpu[0] = 1
        if self.fault == "width":
            h = h.repeat(1, 4)
        soft.store_batch(self.root, [i+1 for i in TAPS], ids, pos, batch, taps, h)
        last = torch.tensor(lengths).cumsum(0)-1
        scores = (h[last] @ self.weight.T).float()
        if self.fault == "logits":
            scores[0, 0] += 1
        output = NS(next_token_logits=scores, last_hidden_states=h.roll(1, 0) if self.fault == "shift" else h)
        proc = NS(logit_scale=None, final_logit_softcapping=None,
                  use_fp32_lm_head=False, use_fp32_lm_head_output=False)
        if self.fault == "transform":
            proc.logit_scale = 2.0
        soft.verify_canary(self.root, output, proc, NS(weight=self.weight), batch)
        result, start = [], 0
        for length, pred in zip(lengths, scores.argmax(-1)):
            reply = dict(prompt_tokens=length, completion_tokens=1, finish_reason=dict(type="length"))
            if kwargs.get("return_hidden_states"):
                reply["hidden_states"] = torch.cat(taps, dim=1)[start:start+length].tolist()
            result.append(dict(output_ids=[int(pred)], meta_info=reply))
            start += length
        return result


class TestSoftTaps(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.bank = Path(folder)
        self.root = self.bank/"taps"
        self.root.mkdir()
        self.enterContext(patch.object(soft, "VOCAB", 24))
        self.enterContext(patch.object(teacher, "BINDING_SHAPE", (soft.VOCAB, soft.WIDTH)))
        self.enterContext(patch.object(teacher, "prompt_ids", return_value=[9, 11, 13]))
        self.enterContext(patch.object(soft, "native_logits",
                          side_effect=lambda p, h, b, x: (x @ h.weight.T).float()))
        weight = torch.zeros(soft.VOCAB, soft.WIDTH, dtype=torch.bfloat16)
        weight[:, 0] = torch.arange(soft.VOCAB) / 16
        weight[:, 1] = torch.arange(soft.VOCAB).flip(0) / 32
        self.bindings = self.bank/"bindings.safetensors"
        self.tables = {"lm_head.weight": weight, "model.language_model.embed_tokens.weight": weight.clone()}
        save_file(self.tables, self.bank/"mock.safetensors")
        atomic_json(self.bank/"model.safetensors.index.json",
                    {"weight_map": {k: "mock.safetensors" for k in self.tables}})
        teacher.extract_bindings(self.bank, self.bindings, reuse=True)
        self.worker = Worker(self.root, weight)
        self.params = {"chunked_prefill_size": -1}
        self.recipe = teacher.pin_recipe(self.bank, self.params, soft_bindings=self.bindings)

    def test_packed_alignment_and_provenance(self):
        rows = [row(17), row(29, 5)]
        index = teacher.replay(self.worker, rows, self.root)
        for item, record in zip(rows, index):
            ids = item["prompt_ids"] + item["output_ids"]
            key = token_hash(ids)
            self.assertEqual(record["head_path"], f"taps/{key}.head.safetensors")
            path = self.bank/record["head_path"]
            self.assertEqual(record["head_sha256"], soft.sha(path))
            h = load_file(path)[soft.TENSOR]
            self.assertEqual(h.shape, (len(ids)-3, 2048))
            self.assertEqual(h.dtype, torch.bfloat16)
            self.assertEqual(h[:, 0].tolist(), ids[2:-1])
            self.assertEqual(h[:, 1].tolist(), list(range(2, len(ids)-1)))
            self.assertEqual(record["recipe"], self.recipe)
            with patch.dict(os.environ, {"SGLANG_SRC": "does-not-exist", "Q4_CJK_TAPS": "other"}):
                self.assertEqual(teacher.check_file(self.root, item), record)
        with self.assertRaisesRegex(ValueError, "different teacher"):
            teacher.pin_recipe(self.bank, self.params)
        with self.assertRaisesRegex(ValueError, "unchunked"):
            teacher.pin_recipe(self.bank, {"chunked_prefill_size": 16}, soft_bindings=self.bindings)

    def test_resume_partial_and_payload_corruption(self):
        rows = [row(15), row(30)]
        run = lambda: teacher.run_capture(self.worker, rows, self.root, self.bank, 8)
        run()
        path = self.bank/teacher.check_file(self.root, rows[0])["head_path"]
        for damage in ("missing", "truncated", "corrupt"):
            with self.subTest(damage=damage):
                if damage == "missing":
                    path.unlink()
                elif damage == "truncated":
                    path.write_bytes(b"bad")
                else:
                    data = bytearray(path.read_bytes())
                    data[-1] ^= 1
                    path.write_bytes(data)
                with self.assertRaises(soft.IncompleteHead):
                    teacher.check_file(self.root, rows[0])
                previous = len(self.worker.calls)
                run()
                run()
                self.assertEqual(len(self.worker.calls), previous+1)
                self.assertEqual(self.worker.calls[-1], [rows[0]["prompt_ids"]+rows[0]["output_ids"]])
                self.assertEqual(teacher.check_file(self.root, rows[0])["head_sha256"], soft.sha(path))

    def test_canary_and_errors(self):
        tok = NS(encode=lambda text, **kwargs: [3, 4, 5])
        probe = lambda: teacher.probe(self.worker, tok, self.root, self.bank, soft_bindings=self.bindings)
        probe()
        report = json.loads((self.bank/"capture_alignment.json").read_bytes())["teacher_projection"]
        self.assertEqual(report["positions"], "P-1..L-2")
        self.assertEqual(report["assistant"]["rows"], 3)
        self.assertEqual(report["actual_next_token"]["rows"], 1)
        self.assertTrue(report["binding_bitwise_equal"] and report["states_bitwise_equal"])
        for key in ("assistant", "actual_next_token"):
            self.assertTrue(report[key]["topk_equal"])
            self.assertEqual(report[key]["max_abs_diff"], 0.0)
            self.assertEqual(report[key]["native_sha256"], report[key]["projected_sha256"])
        for fault, error in (("shift", "positions"), ("logits", "projection disagrees"),
                             ("transform", "transform"), ("width", "HC mix"),
                             ("prefix", "full, uncached"), ("nan", "non-finite")):
            with self.subTest(fault=fault):
                self.worker.fault = fault
                with self.assertRaisesRegex(RuntimeError, error):
                    probe()
                self.assertFalse((self.root/"active.json").exists())
                self.assertFalse(list(self.root.glob(".probe-*")))

    def test_binding_reuse_and_refusal(self):
        original = self.bindings.stat().st_ino
        teacher.extract_bindings(self.bank, self.bindings, reuse=True)
        self.assertEqual(original, self.bindings.stat().st_ino)
        broken = load_file(self.bindings)
        broken["lm_head"] = broken["lm_head"] + 1
        save_file(broken, self.bank/"bad", metadata={"revision": LOCK["teacher"]["revision"]})
        (self.bank/"bad").replace(self.bindings)
        before = soft.sha(self.bindings)
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            teacher.extract_bindings(self.bank, self.bindings, reuse=True)
        self.assertEqual(soft.sha(self.bindings), before)

    def test_old_recipe_and_writer_unchanged(self):
        plain = self.bank/"plain"
        plain.mkdir()
        with patch.dict(os.environ, {"SGLANG_SRC": str(plain)}):
            actual = teacher.pin_recipe(plain, self.params)
        fields = dict(teacher=LOCK["teacher"]["revision"], engine=self.params, tap_ids=TAPS,
                      signal="HC attention inputs at tap_id + 1", position_origin=0,
                      precision="NVFP4 experts / FP8 PLE / BF16 taps",
                      writer="0e036a508648563fedd0e0232b655c9e05874d351c99bbfbb4355795bdd9f3c7",
                      sglang="3d4f0658d19e0db14c20b03f120ba74be814f361",
                      capture_patch="unavailable", torch=str(torch.__version__))
        self.assertEqual(actual, hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())

    def test_isolated_overlay_and_runtime_guard(self):
        source, dest = self.bank/"base", self.bank/"soft"
        local, installed = ROOT/".run/sglang", ROOT/"src/sglang"
        for name in (patch_soft.MODEL, *patch_soft.DEPENDENCIES):
            path = source/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if (installed/name).is_file():
                shutil.copy2(installed/name, path)
            elif (local/".git").exists():
                path.write_bytes(subprocess.check_output(["git", "-C", str(local), "show", "HEAD:"+str(name)]))
            else:
                self.skipTest("requires the pinned local SGLang checkout")
        patch_sglang.patch(source)
        for _ in range(2):
            self.assertEqual(patch_soft.prepare(source, dest), patch_soft.RESULT)
        self.assertEqual(soft.sha(source/patch_soft.MODEL), patch_sglang.RESULT)
        with patch.dict(sys.modules, sglang=NS(__file__=str(dest/"python/sglang/__init__.py"))):
            with patch.dict(os.environ, {"SGLANG_SRC": str(source)}):
                with self.assertRaisesRegex(ValueError, "differs"):
                    runtime_check.verify_engine(soft_targets=True)
            with patch.dict(os.environ, {"SGLANG_SRC": str(dest)}):
                self.assertEqual(runtime_check.verify_engine(soft_targets=True), patch_soft.RESULT)
        (dest/patch_soft.MODEL).write_text("local change")
        with self.assertRaisesRegex(ValueError, "unexpected SGLang source"):
            patch_soft.prepare(source, dest)
        self.assertEqual((dest/patch_soft.MODEL).read_text(), "local change")


if __name__ == "__main__":
    unittest.main()
