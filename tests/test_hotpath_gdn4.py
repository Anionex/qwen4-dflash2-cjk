"""Check the staged GDN4 patch and real wrapper without loading CUDA or a model."""
import __future__
import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hotpath_gdn4 as gdn
try:
    import torch
except ImportError:
    torch = None

BASE = Path(os.getenv("SGLANG_EVAL_SOURCE", ROOT / ".run/hotpath/sglang")).resolve()
LOCK = json.loads((gdn.PATCHES / "sglang-hotpath-gdn4.json").read_bytes())
ORIGINAL = BASE / next(iter(LOCK["files"]))


class GDN4Test(unittest.TestCase):
    def test_patch_depends_on_unchanged_gdn8(self):
        eight = json.loads((gdn.PATCHES / "sglang-hotpath-gdn8.json").read_bytes())
        self.assertEqual(LOCK["patch_sha256"], gdn.sha(gdn.PATCHES / "sglang-hotpath-gdn4.patch"))
        self.assertEqual(LOCK["engine"], eight["engine"])
        self.assertEqual(LOCK["files"].keys(), eight["files"].keys())
        for path, spec in LOCK["files"].items():
            self.assertEqual(spec["before"], eight["files"][path]["after"])
            self.assertNotEqual(spec["after"], spec["before"])

    def test_layout_selection_requires_every_check(self):
        layouts = []
        for logical, pitch in ((4, 8), (4, 4), (8, 8)):
            seq = gdn.sequence(pitch)
            self.assertEqual(seq[-1][:2], (4, 4))
            if pitch == 8:
                self.assertEqual([s[0] for s in seq[:3]], [8, 4, 8])
            self.assertTrue({0, 1, 3, 4}.issubset({v for w, v, _ in seq if w == 4}))
            layouts.append(dict(cache_steps=logical, pitch=pitch,
                                timing={"stock": {"median_us": 20}, "2": {"median_us": 8},
                                        "2f": {"median_us": 6 if pitch == 8 else 12}},
                                checks=[{"diff": {"2": {}, "2f": {}}} for _ in seq]))
        self.assertEqual(gdn.winner(layouts, ["2", "2f"]), "2f")
        layouts[1]["checks"][0]["diff"]["2f"] = {"u": 1}
        self.assertEqual(gdn.winner(layouts, ["2", "2f"]), "2")
        with self.assertRaises(ValueError):
            gdn.winner(layouts[:2], ["2"])

    @unittest.skipUnless(ORIGINAL.is_file(), "requires the unchanged eval source")
    def test_two_stages_and_original_integrity(self):
        digest = gdn.sha(ORIGINAL)
        with gdn.staged(ORIGINAL) as (file, locks):
            self.assertEqual(gdn.sha(file), next(iter(locks["gdn4"]["files"].values()))["after"])
            self.assertEqual(list(locks), ["gdn8", "gdn4"])
            compile(file.read_bytes(), str(file), "exec")
        self.assertEqual(gdn.sha(ORIGINAL), digest)
        self.assertFalse(file.exists())

    @unittest.skipUnless(torch and ORIGINAL.is_file(), "requires Torch CPU and the unchanged eval tree")
    def test_real_wrapper_forwards_pool_pitch_and_preserves_long_graph(self):
        launches = []
        class Kernel:
            def __getitem__(self, grid):
                return lambda **kw: launches.append(kw)
        ns = dict(torch=torch, _is_hip=False, _is_sm90=False, _Q4_HITS=0, _Q4_HITS4=set(),
                  _Q4_SM120=True, _Q4_TILE=(2, True), _Q4_TILE4=(4, False), is_arch_support_pdl=lambda: True,
                  _select_recurrent_launch_config=lambda *a, **kw: (32, 1),
                  fused_sigmoid_gating_delta_rule_update_kernel=Kernel(),
                  triton=NS(cdiv=lambda a, b: (a+b-1)//b, next_power_of_2=lambda x: x))
        with gdn.staged(ORIGINAL) as (file, _):
            tree = ast.parse(file.read_bytes())
            body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                    ("_q4_tuple_pitch", "fused_sigmoid_gating_delta_rule_update")]
            exec(compile(ast.Module(body, type_ignores=[]), str(file), "exec",
                         flags=__future__.annotations.compiler_flag), ns)
        def call(width=4, steps=4, pitch=8, **changes):
            qkv = torch.empty((1, width, 8192), dtype=torch.bfloat16)
            q, k, v = [p.view(1, width, -1, 128) for p in qkv.split([2048, 2048, 4096], -1)]
            a = torch.empty(width, 32, dtype=torch.bfloat16)
            bank = torch.empty(3, pitch, 32, 128)
            opts = dict(q=q, k=k, v=v, A_log=torch.empty(32), a=a, b=a, dt_bias=a[0],
                        softplus_beta=1., softplus_threshold=20., cache_steps=steps,
                        initial_state_source=torch.empty(2, 32, 128, 128),
                        initial_state_indices=torch.tensor([1]), intermediate_state_indices=torch.tensor([2]),
                        cu_seqlens=torch.tensor([0, width]), disable_state_update=True,
                        use_qk_l2norm_in_kernel=True, u_states_buffer=bank, k_states_buffer=bank,
                        g_states_buffer=torch.empty(3, pitch, 32))
            with patch("builtins.print"):
                ns["fused_sigmoid_gating_delta_rule_update"](**(opts | changes))
            kw = launches[-1]
            return kw["BV"], kw["Q4_FORCE_FMA"], kw["cache_steps"]
        self.assertEqual(call(8, 8), (2, True, 8))
        self.assertEqual(call(), (4, False, 8))
        self.assertEqual(call(8, 8), (2, True, 8))
        self.assertEqual(call(pitch=4), (4, False, 4))
        self.assertEqual(call(steps=8), (4, False, 8))
        self.assertEqual(ns["_Q4_HITS4"], {(4, 8), (4, 4), (8, 8)})
        self.assertEqual(call(pitch=4, steps=8), (32, False, 4))
        self.assertEqual(call(retrieve_parent_token=torch.arange(4)[None]), (32, False, 8))
        self.assertEqual(call(pitch=4, u_states_buffer=torch.empty(3, 8, 32, 128)[:, :4]),
                         (32, False, 4))
        self.assertEqual(call(g_states_buffer=torch.empty(3, 4, 32)), (32, False, 8))
        ns["_Q4_TILE4"] = (0, False)
        self.assertEqual(call(), (32, False, 8))
        self.assertEqual(call(8, 8), (2, True, 8))


if __name__ == "__main__":
    unittest.main()
