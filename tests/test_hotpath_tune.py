"""Offline checks for the optional SM120 graph probes. No model or data split is read."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hotpath_gdn as gdn
import hotpath_gemv as gemv
import hotpath_probe as probe
import profile_tables as pdl

try:
    import torch
except ImportError:
    torch = None

BASE = Path(os.getenv("SGLANG_EVAL_SOURCE", ROOT / ".run/hotpath/sglang")).resolve()
KINDS = ("gdn8", "gemv8", "combine8")


def original(name):
    data = json.loads((probe.PATCHES / f"sglang-hotpath-{name}.json").read_bytes())
    return BASE / next(iter(data["files"]))


def definitions(name, names, ns):
    path = original(name)
    with probe.patched_source(name, path) as (src, lock):
        assert src != path and probe.sha(src) == next(iter(lock["files"].values()))["after"]
        tree = ast.parse(src.read_bytes())
    statements = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in names:
            statements.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            statements.append(node)
    if len(statements) != len(names):
        raise ValueError("unexpected number of patched definitions")
    import __future__
    exec(compile(ast.Module(statements, type_ignores=[]), str(src), "exec",
                 flags=__future__.annotations.compiler_flag), ns)
    return ns


class TuneTest(unittest.TestCase):
    def test_evidence_hashes_and_distinct_files(self):
        files = set()
        for name in KINDS:
            path = probe.PATCHES / f"sglang-hotpath-{name}.patch"
            lock = json.loads(path.with_suffix(".json").read_bytes())
            self.assertEqual(lock["patch_sha256"], probe.sha(path))
            [rel] = lock["files"]
            files.add(rel)
            self.assertIn(f"--- a/{rel}\n+++ b/{rel}\n", path.read_text())
            self.assertTrue(lock["dependencies"])
            self.assertNotEqual(lock["files"][rel]["before"], lock["files"][rel]["after"])
        self.assertEqual(len(files), 3)

    def test_no_mismatched_or_ambiguous_winner(self):
        def t(mid, samples=None):
            return dict(median_us=mid, samples_us=samples or [mid]*6)
        table = dict(stock=t(10), noisy=t(8, [8, 8, 8, 8, 11, 11]), slow=t(9.8), unsafe=t(2))
        self.assertEqual(gemv.choose(table, {"unsafe"}), "stock")
        table["fast"] = t(8.5, [8.5]*5 + [13])
        self.assertEqual(gemv.choose(table, {"unsafe"}), "fast")
        evidence = [{"diff": {"4": {}, "8": {}}}, {"diff": {"4": {"u": {"words": 1}}, "8": {}}}]
        table = {"stock": t(30), "4": t(15), "8": t(19), "2f": t(11)}
        self.assertEqual(gdn.fastest(evidence, table), "8")
        self.assertEqual(gdn.fastest([], table), "stock")

    def test_same_stream_overlap_and_padding(self):
        def event(t0, t1, name, grid, stream=1):
            return dict(start=t0, end=t1, streamId=stream, value=name, gridX=grid)
        prod, norm = "fused_sigmoid_gating_delta_rule_update_kernel", "_layer_norm_fwd_1pass_kernel"
        rows = [event(0, 30000, prod, 4), event(500, 33000, "unrelated", 8, 2),
                event(3000, 31500, norm, 256), event(32000, 33000, prod, 4),
                event(32500, 35500, norm, 288)]
        self.assertEqual(pdl.overlap_rows(rows)["gdn_norm"],
                         dict(count=1, duration_us=28.5, overlap_us=27., tail_us=1.5, idle_gap_us=0))
        with self.assertRaises(ValueError):
            pdl.overlap_rows(rows[:2])
        with self.assertRaises(ValueError):
            pdl.overlap_rows(rows[::-1])

    def test_sqlite_projection_and_default_compatibility(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES(1,'_causal_conv1d_update_kernel'),
              (2,'fused_sigmoid_gating_delta_rule_update_kernel'),(3,'_layer_norm_fwd_1pass_kernel'),
              (4,'kernel_mha'),(5,'_fused_sigmoid_mul_kernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,shortName,gridX,gridY,gridZ,
              blockX,blockY,blockZ,staticSharedMemory,dynamicSharedMemory);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
              (0,4000,2,1,1,32,1,128,1,1,0,8192),
              (1000,31000,2,2,4,1,32,32,1,1,0,128),
              (4000,32500,2,3,256,1,1,32,1,1,0,0),
              (51000,60000,2,4,1,1,1,128,1,1,0,0),
              (60300,61500,2,5,8,4,1,128,1,1,0,0);
        """)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"window.csv"
            pdl.export(db, path, pdl.WINDOW)
            pdl.export(db, Path(td)/"launch.csv", pdl.LAUNCH)
            self.assertEqual(pdl.overlap(path), dict(pairs=1, norm_us=28.5, overlap_us=27.,
                                                     norm_outside_predecessor_us=1.5))
            table = pdl.overlap(path, all_pairs=True)
            self.assertEqual(table["conv_gdn"]["tail_us"], 27.)
            self.assertEqual(table["qsa_gate"]["tail_us"], 1.2)
            self.assertEqual(table["qsa_gate"]["idle_gap_us"], .3)

    @unittest.skipUnless(torch, "requires Torch CPU")
    def test_bitwise_comparison_rejects_nonfinite_and_signed_zero(self):
        for dtype in (torch.bfloat16, torch.float32):
            z = torch.zeros((3, 4), dtype=dtype)
            self.assertEqual(gdn.differences(torch, z, z), 0)
            other = z.clone()
            other[2, 1] = -0.
            self.assertEqual(gdn.differences(torch, z, other), dict(words=1, max_abs=0., first=[2, 1]))
            other[0, 0] = float("nan")
            with self.assertRaises(ValueError):
                gdn.differences(torch, z, other)

    @unittest.skipUnless(original("gemv8").exists(), "requires an unmodified eval checkout")
    def test_explicit_shape_plan(self):
        ns = definitions("gemv8", {"_Q4_SHAPES", "_Q4_CONFIGS", "_q4_plan"}, {})
        plan = ns["_q4_plan"]
        self.assertEqual(plan("0"), {})
        self.assertEqual(plan("2048x4096=16x2x2,9216x2048=32x4x3"),
                         {(2048, 4096): (16, 2, 2), (9216, 2048): (32, 4, 3)})
        self.assertEqual({f"{n}x{k}" for n, k in ns["_Q4_SHAPES"]}, set(gemv.SHAPES))
        for n, k in ns["_Q4_SHAPES"]:
            self.assertLess(n*k, 2**31)
            self.assertEqual(k % 256, 0)
            for bn, _, _ in ns["_Q4_CONFIGS"]:
                self.assertEqual(n % bn, 0)
        for bad in ("", "2048x2048=1x2x3", "248320x2048=16x2x2", "2048x512=16x2x2,2048x512=32x4x3"):
            with self.assertRaises(ValueError):
                plan(bad)

    @unittest.skipUnless(original("combine8").exists(), "requires an unmodified eval checkout")
    def test_pinned_cuda_specialization_and_vector_coverage(self):
        make = definitions("combine8", {"_q4_header"}, dict(hashlib=hashlib))["_q4_header"]
        src = (BASE / "python/sglang/kernels/jit/csrc/elementwise/hc_combine.cuh").read_bytes()
        rendered = make(src)
        self.assertEqual(hashlib.sha256(rendered.encode()).hexdigest(),
                         "ba217169d7944b67f7d888e16df32b9c6cf10b41751343099e62175773c40faa")
        self.assertIn("dim3(num_tokens, 4, 1)", rendered)
        self.assertIn("kApplyThreads = 128;", rendered)
        self.assertIn("Q4HcCombineSplitKernel", rendered)
        with self.assertRaises(RuntimeError):
            make(src+b" ")
        branch = [(c, t) for c in range(4) for t in range(256)]
        split = [(s//2, s%2*128+t) for s in range(8) for t in range(128)]
        self.assertEqual(branch, split)
        self.assertEqual([c*2048 + t*8 + l for c, t in branch for l in range(8)], list(range(8192)))

    @unittest.skipUnless(torch and original("gdn8").exists(), "requires Torch CPU and eval checkout")
    def test_gdn_real_wrapper_dispatch_with_mock_kernel(self):
        calls = []
        class Kernel:
            def __getitem__(self, grid):
                return lambda **kwargs: calls.append((grid, kwargs))
        ns = definitions("gdn8", {"_q4_tile", "fused_sigmoid_gating_delta_rule_update"},
                         dict(torch=torch, _is_hip=False, _is_sm90=False, _Q4_HITS=0, _Q4_SM120=True,
                              is_arch_support_pdl=lambda: True, _select_recurrent_launch_config=lambda *a, **k: (32, 1),
                              fused_sigmoid_gating_delta_rule_update_kernel=Kernel(),
                              triton=NS(cdiv=lambda a, b: (a+b-1)//b, next_power_of_2=lambda x: x)))
        bf = torch.bfloat16
        q = torch.empty((1, 8, 16, 128), dtype=bf)
        v = torch.empty((1, 8, 32, 128), dtype=bf)
        gate = torch.empty((8, 32), dtype=bf)
        bank = torch.empty((2, 8, 32, 128))
        args = dict(A_log=torch.empty(32), dt_bias=gate[0], softplus_beta=1., softplus_threshold=20.,
                    q=q, k=q, v=v, a=gate, b=gate, initial_state_source=torch.empty((2, 32, 128, 128)),
                    initial_state_indices=torch.tensor([1]), cu_seqlens=torch.tensor([0, 8]),
                    use_qk_l2norm_in_kernel=True, disable_state_update=True, cache_steps=8,
                    intermediate_state_indices=torch.tensor([1]), u_states_buffer=bank,
                    k_states_buffer=bank, g_states_buffer=torch.empty((2, 8, 32)))
        def launch(tile, **changes):
            ns["_Q4_TILE"] = ns["_q4_tile"](tile)
            with patch("builtins.print"):
                ns["fused_sigmoid_gating_delta_rule_update"](**(args | changes))
            kw = calls[-1][1]
            return (kw["BV"], kw["Q4_FORCE_FMA"])
        for tile in gdn.TILES:
            self.assertEqual(launch(tile), (int(tile.rstrip("f")), tile.endswith("f")))
        self.assertEqual(launch("0"), (32, False))
        for mode in (dict(cache_steps=4), dict(round_beta_to_input_dtype=True),
                     dict(retrieve_parent_token=torch.arange(8)[None]), dict(disable_state_update=False),
                     dict(initial_state_source=args["initial_state_source"].bfloat16()),
                     dict(u_states_buffer=None, k_states_buffer=None, g_states_buffer=None)):
            self.assertEqual(launch("4f", **mode), (32, False))
        with self.assertRaises(ValueError):
            launch("8e")


if __name__ == "__main__":
    unittest.main()
