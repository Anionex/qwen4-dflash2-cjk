from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/flores200"))
import greedy_drift
import survival


class FloresDecompositionTests(unittest.TestCase):
    def test_equal_prefixes_and_pair_multiplicities(self):
        seq = [(1, 2), (1,), (1, 2), (3, 2), (3, 2), (3, 2)]
        self.assertEqual(greedy_drift.partition(s[:1] for s in seq), "AAABBB")
        self.assertEqual(greedy_drift.partition(seq), "ABACCC")
        x = np.array([[list("ABACCC")]])
        self.assertEqual(greedy_drift.pairs(x, 0, 0).item(), 2)
        self.assertEqual(greedy_drift.pairs(x, 1, 1).item(), 0)
        self.assertEqual(greedy_drift.pairs(x, 0, 1).item(), 9)

    def test_boundary_can_be_negative(self):
        def row(n, tail):
            return dict(trial=n, histogram=[3, 0, 1], verifies=4, accepted=2, proposed=28,
                        output_tokens=7-tail, elapsed_ns=50000, tail=tail)
        values = survival.tally([row(i, 2) for i in range(3)])
        stats = survival.terms(np.array([values] * 2))
        self.assertEqual(stats["edge"][0], -.25)
        self.assertEqual(stats["al"][0], 1.25)
        broken = [row(i, 1) for i in range(3)]
        broken[0]["tail"] = 0
        with self.assertRaises(AssertionError):
            survival.tally(broken)

    def test_change_only_first_factor(self):
        # Both groups accept either zero or exactly two proposals.
        def group(h):
            return survival.terms(np.array([[4-h, 0, h, 0, 0, 0, 0, 0, 4+2*h, 900, 0]] * 4))
        result = survival.contrast(group(1), group(2))
        self.assertEqual(result["al_difference"][0], .5)
        self.assertAlmostEqual(result["first"][0], .5)
        for key in ("conditional_second", "after_two", "boundary"):
            self.assertEqual(result[key][0], 0)


if __name__ == "__main__":
    unittest.main()
