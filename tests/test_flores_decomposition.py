from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/flores200"))
import greedy_drift
import survival
import first_verify_audit
import opening


class FloresDecompositionTests(unittest.TestCase):
    def test_trimmed_first_hits_bound_every_possible_order(self):
        from itertools import permutations
        for hist in ([2, 1, 2], [5], [0, 3], [1, 0, 1]):
            states = [int(i > 0) for i, n in enumerate(hist) for _ in range(n)]
            for cut in range(len(states) + 2):
                options = [sum(x[cut:]) for x in permutations(states)]
                self.assertEqual(opening.trimmed(hist, cut),
                                 (min(options), max(options), len(states[cut:])))
        for hist in ([], [0, 0], [-1, 2]):
            with self.assertRaises(ValueError):
                opening.trimmed(hist, 1)

    def test_first_check_retains_bare_disagreement_and_changed_prefill(self):
        rows = [dict(id=f"{lang}-{i}", lang=lang, mode=mode, trial=t, scored=[0, 1],
                     bare=[0, 1], historical=[0, 1], bare_hit=1, scored_hit=1, logprob=-.01,
                     nonmax=[], margin=1.0, deficit=0.0)
                for lang in ("zh-Hans", "en") for i in range(100)
                for mode, t in first_verify_audit.SLOTS]
        rows[0]["bare"] = [2, 1]
        rows[12]["bare"] = [0, 3]
        report = first_verify_audit.summarize(rows)["zh-Hans"]
        self.assertEqual(report["groups"]["common_prefill"]["prompts"], 99)
        self.assertEqual(report["groups"]["same_untraced_second"]["prompts"], 98)
        self.assertEqual(report["disagreement"]["bare"]["ar_vs_ar"], dict(different=2, pairs=297))
        with self.assertRaises(AssertionError):
            first_verify_audit.summarize(rows[:-1])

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
