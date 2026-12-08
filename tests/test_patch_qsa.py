"""Exercise the pinned QSA ring port on CPU, without importing the CUDA engine."""
import ast
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import patch_qsa as port

SOURCE = Path(os.environ.get("SGLANG_SOURCE", ROOT/".run/sglang"))


def definition(path, name):
    node, = [n for n in ast.walk(ast.parse(path.read_bytes())) if isinstance(n, ast.FunctionDef)
             and n.name == name]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


class ManifestTest(unittest.TestCase):
    def test_independent_of_dmtp(self):
        qsa = port.manifest()
        dmtp = json.loads((ROOT/"patches/dmtp-55468.json").read_bytes())
        self.assertEqual(qsa["engine"], dmtp["engine"])
        self.assertEqual(len(qsa["files"]), 6)
        self.assertTrue(set(qsa["files"]).isdisjoint(dmtp["files"]))
        headers = [s[6:] for s in (ROOT/"patches/qsa-55678.patch").read_text().splitlines()
                   if s.startswith("+++ b/")]
        self.assertEqual(sorted(headers), sorted(qsa["files"]))


@unittest.skipUnless((SOURCE/"python/sglang/srt").is_dir(), "set SGLANG_SOURCE to the pinned checkout")
class QSARingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.stage = Path(tmp.name)/"copy"
        for name in port.manifest()["files"]:
            (cls.stage/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE/name, cls.stage/name)
        port.install(cls.stage, revert=True)
        port.verify(cls.stage, "before")
        port.install(cls.stage, check=True)
        port.verify(cls.stage, "before")
        port.install(cls.stage)
        port.verify(cls.stage)
        cls.srt = cls.stage/"python/sglang/srt"
        cls.attn = cls.srt/"layers/attention"
        cls.size = staticmethod(definition(cls.srt/"mem_cache/qsa_kv_pool.py", "qsa_pending_ring_size"))
        cls.guard = staticmethod(definition(cls.attn/"qwen_sparse_attn_backend.py", "_require_chain_speculation"))
        cls.write_slots = staticmethod(definition(cls.attn/"qsa/metadata.py", "build_pending_ring_slots"))
        cls.read_slots = staticmethod(definition(cls.attn/"qsa/metadata.py", "build_group_ring_slots"))

    def test_reversible_and_refuse_mixed_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/"engine"
            shutil.copytree(self.stage, copy)
            self.assertEqual(port.install(copy), "already verified")
            self.assertEqual(port.install(copy, revert=True), "reverted")
            port.verify(copy, "before")
            self.assertEqual(port.install(copy), "installed")
            victim = copy/next(iter(port.manifest()["files"]))
            victim.write_bytes(b"partial")
            before = {k: port.sha(copy/k) for k in port.manifest()["files"]}
            with self.assertRaisesRegex(ValueError, "unexpected"):
                port.install(copy, revert=True)
            self.assertEqual(before, {k: port.sha(copy/k) for k in port.manifest()["files"]})

    def test_serving_manifest_covers_all_six_files(self):
        import bench
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/"engine"
            shutil.copytree(self.stage, copy)
            pkg = NS(__file__=str(copy/"python/sglang/__init__.py"))
            self.assertEqual(len(bench.engine_sources(pkg, require_qsa=True)), 6)
            port.install(copy, revert=True)
            self.assertEqual(len(bench.engine_sources(pkg)), 6)
            with self.assertRaisesRegex(ValueError, "QSA engine source"):
                bench.engine_sources(pkg, require_qsa=True)
            one = next(iter(port.manifest()["files"]))
            shutil.copyfile(self.stage/one, copy/one)
            with self.assertRaisesRegex(ValueError, "QSA engine source"):
                bench.engine_sources(pkg)

    def test_verify_and_draft_extend_widths(self):
        self.assertEqual([self.size(4, w) for w in (1, 2, 4, 8)], [4, 8, 8, 16])
        for target in (True, False):
            mode = NS(name="TARGET_VERIFY" if target else "DRAFT_EXTEND_V2",
                      is_target_verify=lambda: target, is_draft_extend_v2=lambda: not target)
            spec = NS(draft_token_num=8, topk=1) if target else NS(num_tokens_per_req=8)
            backend = NS(compress_ratio=4, token_to_kv_pool=NS(qsa_ring_size=16))
            self.guard(backend, mode, spec)
            backend.token_to_kv_pool.qsa_ring_size = 10
            with self.assertRaisesRegex(NotImplementedError, "at least 11"):
                self.guard(backend, mode, spec)
            if target:
                spec.topk = 2
                with self.assertRaisesRegex(NotImplementedError, "topk=1"):
                    self.guard(backend, mode, spec)

    def test_boundary_wrap_and_rejected_suffix(self):
        # Batch every alignment at once, interleave request slots and tag a
        # replacement window differently to detect reads of rejected proposals.
        starts = torch.arange(4096, 4112)
        requests = torch.arange(len(starts), 0, -1) * 2
        for width in (1, 2, 4, 8):
            ring = self.size(4, width)
            common = dict(req_pool_indices=requests, compress_ratio=4, ring_size=ring)
            state = torch.full(((int(requests.max()) + 1) * ring,), -1)

            def write(first, n, tag, prefill=False):
                pos = (first[:, None] + torch.arange(n)).flatten()
                rows = torch.arange(len(first)).repeat_interleave(n)
                slots = self.write_slots(**common, token_to_batch_idx=rows, sequence_lengths=first+n,
                                         logical_positions=pos, is_extend=prefill)
                real = slots >= ring
                if prefill:
                    self.assertTrue(torch.equal(real, pos >= (starts[rows]//4)*4))
                else:
                    self.assertTrue(bool(real.all()))
                self.assertEqual(slots[real].unique().numel(), int(real.sum()))
                state[slots[real]] = requests[rows[real]] * 100000 + pos[real] + tag
                return pos, rows

            def read(pos, rows, boundary):
                done = pos % 4 == 3
                ends, seq = pos[done], rows[done]
                slots = self.read_slots(**common, group_end_positions=ends, sequence_ids=seq)
                positions = ends[:, None] - torch.arange(3, -1, -1)
                expected = requests[seq, None] * 100000 + positions
                if boundary is not None:
                    expected += (positions >= boundary[seq, None]) * 10000
                self.assertTrue(torch.equal(state[slots], expected))

            write(starts-8, 8, 0, prefill=True)
            read(*write(starts, width, 0), None)
            saved = state.clone()
            for accepted in range(width+1):
                state.copy_(saved)
                first = starts + accepted
                read(*write(first, width, 10000), first)

    def test_graph_and_eager_paths_use_the_same_ring(self):
        graph = (self.attn/"qsa/graph_metadata.py").read_text()
        for expr in ("req * RING + (current % RING)", "req * RING + (member % RING)",
                     "RING=pool.qsa_ring_size", "tl.static_range(RATIO)"):
            self.assertIn(expr, graph)
        configurator = (self.srt/"mem_cache/kv_cache_configurator.py").read_text()
        self.assertIn("qsa_max_rows_per_request=max_speculative_num_draft_tokens() or 1", configurator)
        calls = []
        for src in (self.attn/"qsa/qsa_indexer.py", self.attn/"qwen_sparse_attn_backend.py"):
            for call in ast.walk(ast.parse(src.read_bytes())):
                if isinstance(call, ast.Call) and getattr(call.func, "id", "") in {
                        "build_pending_ring_slots", "build_group_ring_slots"}:
                    calls.append(call)
                    ring, = [kw.value for kw in call.keywords if kw.arg == "ring_size"]
                    self.assertEqual(ring.attr, "qsa_ring_size")
        self.assertEqual(len(calls), 6)


if __name__ == "__main__":
    unittest.main()
