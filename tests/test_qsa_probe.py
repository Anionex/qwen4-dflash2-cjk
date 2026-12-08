"""CPU tests for the comparison logic and input layouts. CUDA runs are separate."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import qsa_probe as probe


class QSAProbeTest(unittest.TestCase):
    def test_decode_and_verify_boundaries(self):
        for case in probe.cases():
            if case.starts is not None:
                continue
            (q, k, table, lengths, width), mask = probe.inputs(case, "cpu", 42)
            self.assertEqual(q.shape, (len(case.lengths), 4, 128))
            self.assertEqual(k.shape[1:], (16, 1, 128))
            self.assertEqual(table.shape[1]*16, width)
            self.assertEqual(mask.sum(1).tolist(), [n if n > 512 else 0 for n in case.lengths])
            self.assertTrue(mask.any())
            self.assertEqual(lengths.tolist(), list(case.lengths))
            if case.rows_per_request > 1:
                self.assertTrue(torch.equal(table, table[0].expand_as(table)))
                self.assertEqual(set(case.lengths) & {512, 513}, {512, 513})

    def test_prefill_request_boundaries_and_padding(self):
        mixed = next(c for c in probe.cases() if c.name == "prefill-packed")
        args, valid = probe.inputs(mixed, "cpu", 23)
        q, k, starts, ends, width = args
        self.assertGreater(len(set(starts[:32].tolist())), 1)
        self.assertNotEqual(len(q) % 32, 0)
        self.assertEqual(k.shape[0], int(ends.max()))
        self.assertEqual(width, max(mixed.lengths))
        self.assertTrue(torch.equal(valid.sum(1), ends-starts))
        repeat, _ = probe.inputs(mixed, "cpu", 23)
        self.assertTrue(torch.equal(q, repeat[0]))
        self.assertTrue(torch.equal(k, repeat[1]))

    def test_skip_uninitialized_storage_and_detect_nonfinite_scores(self):
        mask = probe.valid_mask(torch.tensor([512, 513]), 528, paged=True)
        ref = torch.ones_like(mask, dtype=torch.float32)
        out = ref.masked_fill(~mask, float("nan"))
        result = probe.compare(ref, lambda: out, mask, 3)
        self.assertTrue(result["passed"])
        self.assertEqual(result["valid_positions"], 513)
        out[1, 512] = float("inf")
        result = probe.compare(ref, lambda: out, mask, 2)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reference_mismatches"], 2)
        self.assertEqual(result["first_mismatch"]["column"], 512)
        self.assertEqual(result["first_mismatch"]["actual"], "nonfinite")

    def test_roundoff_and_repeat_drift_are_separate_checks(self):
        mask = probe.valid_mask(torch.tensor([0, 1, 5]), 9, paged=False)
        ref = torch.ones_like(mask, dtype=torch.float32)
        changed = ref.clone()
        changed[2, 4] += 1e-6
        run = iter((ref, changed, ref))
        result = probe.compare(ref, lambda: next(run), mask, 3)
        self.assertFalse(result["passed"])
        self.assertEqual(result["bitwise_repeat_mismatches"], 1)
        self.assertEqual(result["reference_mismatches"], 0)
        self.assertEqual(result["first_mismatch"]["run"], 1)
        changed[2, 4] = 0
        wrong = probe.compare(ref, lambda: changed, mask, 2)
        self.assertFalse(wrong["passed"])
        self.assertEqual(wrong["bitwise_repeat_mismatches"], 0)
        self.assertEqual(wrong["reference_mismatches"], 2)
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            probe.compare(ref, lambda: ref[:, :2], mask, 2)
        with self.assertRaisesRegex(ValueError, "no valid"):
            probe.compare(ref, lambda: ref, mask & False, 2)


if __name__ == "__main__":
    unittest.main()
