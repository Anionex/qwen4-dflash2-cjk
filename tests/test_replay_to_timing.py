import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research/capacity_design'))
from analyze_cross_followup import metrics
from replay_to_timing import replay
from timing_factors import factors, measure


class MatchedTimingTests(unittest.TestCase):
    def test_fixed_overhead_changes_amortized_time(self):
        data = {}
        for name, calls in [('original', 50), ('incoai', 50), ('other', 40)]:
            data[name] = {(i, t): dict(n=128, verify=calls, elapsed_ns=(100 + calls*10)*10**6)
                          for i in ['a', 'b'] for t in (0, 1)}
        result = measure(data, ['a', 'b'], draws=50)['modes']['other']['pct_vs_original']
        self.assertAlmostEqual(result['output_per_check'][0], 25.)
        self.assertAlmostEqual(result['tps'][0], 20.)
        self.assertAlmostEqual(result['amortized_ms'][0], 100 * (12.5 / 12 - 1))
        with self.assertRaises(ValueError):
            factors(np.array([[128, 0, 500_000_000]]))

    def test_replay_compares_equal_horizons(self):
        masks = dict(original={'a': [192, 60, 128, 40], 'b': [96, 40, 96, 40]},
                     other={'a': [192, 50, 128, 40], 'b': [96, 40, 96, 40]})
        scores = replay(masks, ['a', 'b'])['other']
        self.assertAlmostEqual(scores['full_pct'][0], 100 / 9)
        self.assertEqual(scores['cap128_pct'], [0.] * 3)
        masks['other']['b'][2] = 95
        with self.assertRaises(AssertionError):
            replay(masks, ['a', 'b'])

    def test_two_proposals_require_two_remaining_tokens(self):
        x = np.zeros((4, 8))
        x[:, 0] = [2, 0, 0, 1]
        y = x.copy()
        y[:, 0] = [1, 2, 0, 0]
        draws = np.ones((4, 96))
        draws[1, :2] = [2, 0]
        draws[2, :2] = [0, 2]
        report, _ = metrics(dict(original=x, incoai=y), np.ones(4, bool), np.array([1, 1, 1, 0], bool),
                            np.array([0, 0, 1, 1]), draws)
        self.assertEqual(report['two_available'], 3)
        self.assertAlmostEqual(report['modes']['incoai']['levels']['hit2'], 1 / 3)
        delta = report['modes']['incoai']['vs_original']
        self.assertEqual((delta['gains'], delta['losses']), (1, 1))
        self.assertEqual(delta['difference']['hit'][0], 0.)
        self.assertLess(delta['difference']['hit'][1], 0.)
        self.assertGreater(delta['difference']['hit'][2], 0.)


if __name__ == '__main__':
    unittest.main()
