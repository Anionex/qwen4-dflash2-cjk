"""Exercise the staged target input from the actual incremental patch, without SGLang or CUDA."""
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace as NS
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dynamic_verify import batch, controller


def helper(spec):
    path = ROOT/"patches/sglang-dynamic-ready.patch"
    lock = json.loads(path.with_suffix(".json").read_text())
    parent = json.loads((ROOT/"patches/sglang-dynamic.json").read_text())
    module, = lock["files"]
    if (hashlib.sha256(path.read_bytes()).hexdigest() != lock["patch_sha256"]
            or parent["files"][module]["after"] != lock["files"][module]["before"]
            or lock["engine"] != parent["engine"]):
        raise ValueError("incorrect incremental patch identity")
    lines = [line[1:] for line in path.read_text().splitlines() if line.startswith("+")]
    start = lines.index("    def _ready_verify(")
    end = lines.index("        return width, forward, prefix", start)
    scope = dict(DFlashVerifyInput=spec, CaptureHiddenMode=NS(FULL="full"))
    exec(dedent("\n".join(lines[start:end+1])), scope)
    return scope["_ready_verify"]


class TestReady(unittest.TestCase):
    def setUp(self):
        d, b = controller(), batch()
        self.d, self.b = d, b
        d.runner.sampling_pipeline = NS(watermark=None)
        self.worker = NS(target_worker=NS(model_runner=d.runner))
        b.seq_lens_cpu, b.seq_lens_sum = b.seq_lens.clone(), 17
        self.draft = NS(nxt_kv_lens_cpu=torch.tensor([25]), nxt_kv_lens_sum=25)
        self.tokens, self.pos, self.cache = torch.arange(8)[None], torch.arange(17, 25), torch.arange(200, 208)
        self.cols = object()
        self.trace = []
        self.graph = True
        self.fail = False
        test = self

        class Spec(NS):
            def prepare_for_verify(self, sb, worker):
                n = self.draft_token_num
                test.assertIs(sb, b)
                test.assertIs(worker, test.worker.target_worker)
                test.assertEqual(n, worker.model_runner.decode_cuda_graph_runner.captured_req_width)
                test.assertEqual(self.iteration_cols, slice(0, 4) if n == 4 else None)
                test.assertIs(self.iteration_ids, test.cols)
                test.assertTrue(torch.equal(test.tokens[0, :n], self.draft_token))
                test.assertTrue(torch.equal(test.pos[:n], self.positions))
                test.assertTrue(torch.equal(test.cache[:n], sb.out_cache_loc))
                test.trace.append((n, sb.seq_lens_sum, sb.seq_lens_cpu.item()))
                if test.fail:
                    raise RuntimeError("load failed")
                sb.input_ids, sb.spec_info = self.draft_token, self
                return NS(spec_info=self), test.graph

        self.preload = helper(Spec)

    def plan(self):
        return self.preload(self.worker, self.d, self.b, self.draft, self.tokens, self.pos,
                            self.cache, self.cols)

    def test_last_width_hints_reset_and_current_decision(self):
        d, b = self.d, self.b
        for actual in [4, 4, 8, 8, 4, 8]:
            d.stage(torch.tensor([.1 if actual == 4 else .5]))
            guess = d.width if d.step else 4
            w, fb, prefix = self.plan()
            self.assertEqual((w, fb.spec_info.draft_token_num), (guess, guess))
            self.assertIs(d.runner.attn_backend, d.full[0])
            self.assertEqual(self.trace[-1], (w, 17+w, 17+w))
            self.assertIsNot(prefix, b.seq_lens)
            self.assertEqual((int(prefix), int(b.seq_lens_cpu), b.seq_lens_sum), (17, 17, 17))
            self.assertEqual(d.select(b), actual)
            d.finish()
            b.reqs[0].spec_verify_ct += 1
        d.reset()
        self.assertEqual(self.plan()[0], 4)

    def test_mirrorless_and_failed_graph_restore(self):
        self.b.seq_lens_cpu = self.b.seq_lens_sum = None
        self.plan()
        self.assertEqual(self.trace[-1], (4, 25, 25))
        self.graph = False
        with self.assertRaisesRegex(RuntimeError, "exact-width"):
            self.plan()
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            self.plan()
        self.assertIsNone(self.b.seq_lens_cpu)
        self.assertIsNone(self.b.seq_lens_sum)
        self.assertIs(self.d.runner.attn_backend, self.d.full[0])
        self.assertIs(self.d.runner.decode_cuda_graph_runner, self.d.full[1])

    def test_no_unsupported_metadata_staged(self):
        for obj, field, bad in [
            (self.d.runner.sampling_pipeline, "watermark", object()),
            (self.b, "return_logprob", True),
            (self.b.sampling_info.facts, "all_greedy", False),
            (self.b.sampling_info.facts, "grammar", True),
        ]:
            old = getattr(obj, field)
            setattr(obj, field, bad)
            with self.assertRaisesRegex(RuntimeError, "plain greedy"):
                self.plan()
            setattr(obj, field, old)
        self.assertEqual(self.trace, [])


if __name__ == "__main__":
    unittest.main()
