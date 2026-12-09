"""CPU controls for selecting dense-tree kernels and accepting their complete state."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import tree_gdn as gdn


class GDNTests(unittest.TestCase):
    def test_fp32_parent_residency_and_noncontiguous_commits(self):
        rng = torch.Generator().manual_seed(7)
        inputs = torch.randn(8, 5, 7, generator=rng)
        state = torch.randn(5, 7, generator=rng)
        for name, parents in gdn.TREES.items():
            if name == "twins":
                inputs[4:7] = inputs[1:4].clone()
            reference = []
            for i, parent in enumerate(parents):
                source = reference[parent] if i else state
                reference.append(source*.99+inputs[i])
            resident = state
            observed = []
            for i, parent in enumerate(parents):
                if i and parent != i-1:
                    resident = observed[parent].clone()
                resident = resident*.99+inputs[i]
                observed.append(resident.clone())
            self.assertTrue(gdn.identical(torch.stack(reference), torch.stack(observed)))
            if name == "twins":
                self.assertTrue(gdn.identical(torch.stack(observed[1:4]), torch.stack(observed[4:7])))
                self.assertTrue(gdn.identical(observed[6], reference[3]))
            state = observed[6]
        self.assertFalse(gdn.identical(torch.zeros(1), -torch.zeros(1)))

    def test_faster_inexact_tiles_are_ineligible(self):
        timings = {k: {name: {"median_us": v} for name, v in (("stock", 70), ("2", 5), ("2keep", 40))}
                   for k in gdn.TREES}
        checks = [{"exact": {"2": True, "2keep": True}}, {"exact": {"2": False, "2keep": True}}]
        choice = gdn.select(checks, timings)
        self.assertEqual(choice["best"], "2keep")
        self.assertEqual(choice["mean_saving_us"], 30)
        timings["twins"]["2keep"]["median_us"] = 141
        self.assertEqual(gdn.select(checks, timings)["best"], "stock")
        with self.assertRaises(ValueError):
            gdn.select(checks, {"chain": timings["chain"]})

    def test_geometry_and_rejection(self):
        def arr(*shape, dtype=torch.bfloat16):
            return torch.empty(*shape, dtype=dtype, device="meta")
        d = dict(q=arr(1, 8, 16, 128), k=arr(1, 8, 16, 128), v=arr(1, 8, 32, 128),
                 initial_state_source=arr(2, 32, 128, 128, dtype=torch.float32),
                 intermediate_states_buffer=arr(2, 8, 32, 128, 128, dtype=torch.float32),
                 retrieve_parent_token=arr(1, 8, dtype=torch.int32), cu_seqlens=arr(2, dtype=torch.int32),
                 intermediate_state_indices=arr(1, dtype=torch.int32), cache_steps=8,
                 disable_state_update=True, use_qk_l2norm_in_kernel=True)
        gdn.geometry(d)
        for key, value in (("retrieve_parent_token", None), ("cache_steps", 4),
                           ("intermediate_states_buffer", None), ("u_states_buffer", arr(1))):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "dense FP32"):
                gdn.geometry(dict(d, **{key: value}))

    def test_generated_source_keeps_the_pinned_parent_update(self):
        path = Path(__file__).resolve().parents[1]/".run/sglang/python"/Path(*gdn.PACKAGE.split(".")).with_suffix(".py")
        if not path.is_file():
            self.skipTest("local fixed SGLang checkout unavailable")
        raw = path.read_bytes()
        for name in gdn.NAMES:
            generated = gdn.variant(raw, name)
            compile(generated, str(path), "exec")
            self.assertEqual("if parent_step_idx != step_idx - 1:" in generated, name.endswith("keep"))
            self.assertIn("tl.store(cache_ptr, b_h.to(cache_ptr.dtype.element_ty), mask=mask_h)", generated)
        with self.assertRaisesRegex(ValueError, "wrong kernel"):
            gdn.variant(raw+b"\n", "2")


if __name__ == "__main__":
    unittest.main()
