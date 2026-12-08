"""CPU tests for the isolated QSA diagnostic. The graph command requires a real GPU."""
import ast
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import bench
import qsa_deterministic as diag


BASE = Path(os.environ.get("SGLANG_SOURCE", ROOT/".run/sglang"))
OVERLAY = Path(os.environ.get("SGLANG_EVAL_SOURCE", ROOT/".run/qsa-upstream/after"))


class TopKTest(unittest.TestCase):
    def test_relative_indices_tie_order_and_padding(self):
        x = torch.tensor([[99., 5., 7., 7., 2., 99.],
                          [99., 99., -float("inf"), 2., 3., 99.],
                          [99., 99., 99., 99., 99., 99.]])
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            actual = diag.stable_topk(x.to(dtype), torch.tensor([1, 2, 6]),
                                      torch.tensor([4, 2, 0]), 5)
            self.assertEqual(actual.dtype, torch.int32)
            self.assertEqual(actual.tolist(), [[1, 2, 0, 3, -1], [1, 0, -1, -1, -1],
                                               [-1, -1, -1, -1, -1]])
        tied = diag.stable_topk(torch.zeros(1, 530), torch.tensor([8]), torch.tensor([522]), 512)
        self.assertEqual(tied[0].tolist(), list(range(512)))

    def test_empty_and_singleton_shapes(self):
        for rows, width, k in ((0, 7, 512), (0, 0, 2), (6, 0, 512), (2, 3, 0), (1, 1, 1)):
            zero = torch.zeros(rows, dtype=torch.int32)
            out = diag.stable_topk(torch.randn(rows, width), zero, zero, k)
            self.assertEqual(tuple(out.shape), (rows, k))
            self.assertTrue(out.eq(-1).all())

    def test_noncontiguous_logits_and_metadata(self):
        torch.manual_seed(13)
        for width, k in ((11, 21), (36, 8), (2049, 512)):
            x = torch.randint(-5, 6, (width, 29)).float().T
            bounds = torch.randint(width + 1, (len(x), 2)).sort(dim=1).values
            starts, ends = bounds.unbind(1)
            out = diag.stable_topk(x, starts, ends - starts, k)
            for row, (s, e) in enumerate(bounds.tolist()):
                values = x[row, s:e].tolist()
                expected = sorted(range(e-s), key=lambda i: (-values[i], i))[:k]
                self.assertEqual(out[row].tolist(), expected + [-1] * (k-len(expected)))

    def test_graph_fixtures_and_tiled_workspace(self):
        for n, w in ((8, 0), (8, 7), (1, 8192), (8, 8192), (136, 8192)):
            results = []
            for variant in (0, 1):
                logits, starts, ends, expected = diag.fixture(n, w, 512, variant)
                with patch.object(torch, "argsort", wraps=torch.argsort) as sort:
                    out = diag.stable_topk(logits, starts, ends - starts, 512)
                    for call in sort.call_args_list:
                        self.assertLessEqual(call.args[0].numel(), 1 << 20)
                    if n == 136:
                        self.assertEqual(sort.call_count, 2)
                self.assertTrue(torch.equal(out, expected))
                results.append(out)
            self.assertEqual(torch.equal(*results), w == 0)

    def test_no_test_or_random_phase(self):
        with tempfile.TemporaryDirectory() as td:
            server = Path(td)/"server.json"
            server.write_text('{"enable_deterministic_inference": true}')
            args = ["--server", str(server), "--mode", "ar", "--out", td,
                    "--prompts", "unused"]
            for extra in (["--split", "validation", "--phase", "sample"],
                          ["--split", "test", "--freeze", "unused"]):
                with self.assertRaisesRegex(ValueError, "greedy validation"):
                    diag.run_bench(Path(td), args + extra)
            server.write_text("{}")
            with self.assertRaisesRegex(ValueError, "deterministic inference"):
                diag.run_bench(Path(td), args + ["--split", "validation"])


@unittest.skipUnless((BASE/diag.KERNEL).is_file(), "set SGLANG_SOURCE to the pinned engine")
class SourceTest(unittest.TestCase):
    def test_rewrite_and_execute_the_pinned_branch(self):
        raw = (BASE/diag.KERNEL).read_bytes()
        changed = diag.rewrite(raw)
        with self.assertRaisesRegex(ValueError, "upstream"):
            diag.rewrite(raw + b" ")
        with self.assertRaisesRegex(ValueError, "upstream"):
            diag.rewrite(changed)
        guard = b"        if is_batch_invariant_mode_enabled() and not is_hip():"
        self.assertEqual(raw.split(guard)[0], changed.split(guard)[0])
        self.assertEqual(raw.split(b"        if topk == 512:")[1],
                         changed.split(b"        if topk == 512:")[1])
        source = changed.decode()
        node, = (n for n in ast.parse(source).body if getattr(n, "name", "") == "qsa_fast_topk")
        # Select the CUDA branch without importing SGLang, Triton or a real device.
        function = ast.get_source_segment(source, node).replace("if logits.is_cuda:", "if True:")
        scope = dict(torch=torch, _is_npu=False, is_hip=lambda: False,
                     is_batch_invariant_mode_enabled=lambda: True)
        exec(function, scope)
        for n, w in ((8, 0), (8, 7), (1, 8192), (8, 8192), (4096, 8192)):
            logits, starts, ends, expected = diag.fixture(n, w, 512, 1)
            actual = scope["qsa_fast_topk"](logits, starts.long(), ends.long(), 512)
            self.assertTrue(torch.equal(actual, expected))


@unittest.skipUnless((BASE/diag.KERNEL).is_file() and (OVERLAY/diag.SRT/"mem_cache/qsa_kv_pool.py").is_file(),
                     "set SGLANG_EVAL_SOURCE to a DMTP + QSA evaluation tree")
class CopyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.dst = Path(tmp.name)/"eval", Path(tmp.name)/"diag"
        for port in (diag.patch_dmtp, diag.patch_qsa):
            for name in port.manifest()["files"]:
                (self.src/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(OVERLAY/name, self.src/name)
        for name in (diag.KERNEL, diag.SRT/diag.patch_marlin.RELATIVE):
            (self.src/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BASE/name, self.src/name)
        (self.src/"python/sglang/__init__.py").touch()
        self.receipt = diag.prepare(self.src, self.dst)

    def test_reject_mixed_engines_and_edited_receipts(self):
        self.assertEqual(diag.identify(self.src, diag.BEFORE), diag.verify(self.dst))
        self.assertFalse((self.src/diag.KERNEL).samefile(self.dst/diag.KERNEL))
        with self.assertRaisesRegex(ValueError, "fresh"):
            diag.prepare(self.src, self.dst)
        with self.assertRaisesRegex(ValueError, "fresh"):
            diag.prepare(self.src, self.src/"copy")
        for name in (diag.KERNEL, diag.RECEIPT, *[next(iter(port.manifest()["files"]))
                                               for port in (diag.patch_dmtp, diag.patch_qsa)]):
            path = self.dst/name
            raw = path.read_bytes()
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                diag.verify(self.dst)
            path.write_bytes(raw)
        self.assertEqual(diag.verify(self.dst), self.receipt)

    def test_launcher_records_real_hash_and_restores_validators(self):
        old_sources, old_inspect = bench.engine_sources, bench.inspect_engine
        server = self.dst/"server.json"
        server.write_text('{"enable_deterministic_inference": true}')
        out = self.dst/"out"
        argv = ["--server", str(server), "--mode", "ar", "--out", str(out),
                "--split", "validation", "--probe-only"]

        def fake_main():
            wrong = SimpleNamespace(__file__=str(self.src/"python/sglang/__init__.py"))
            with self.assertRaisesRegex(ValueError, "different SGLang"):
                bench.engine_sources(wrong)
            pkg = SimpleNamespace(__file__=str(self.dst/"python/sglang/__init__.py"))
            ledger = bench.engine_sources(pkg)
            self.assertEqual(ledger["layers/attention/qsa/kernel.py"], diag.AFTER)
            self.assertIn("mem_cache/qsa_kv_pool.py", ledger)
            self.assertIn("speculative/dmtp_worker.py", ledger)

        with patch.object(bench, "main", fake_main):
            diag.run_bench(self.dst, argv)
        self.assertEqual(json.loads((out/"ar"/diag.RECEIPT).read_bytes()), self.receipt)
        self.assertIs(bench.engine_sources, old_sources)
        self.assertIs(bench.inspect_engine, old_inspect)


if __name__ == "__main__":
    unittest.main()
