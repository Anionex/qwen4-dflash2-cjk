import math
import unittest

from research.conditional_sampling import compare
from research.analyze_sampling_scores import marginal


class ConditionalSamplingTests(unittest.TestCase):
    def test_coarsening_retains_the_tail_and_uses_mean_probabilities(self):
        def score(p, other):
            return dict(top=[[1, math.log(p)], [other, math.log(0.1)]],
                        chosen=1, logprob=math.log(p))
        result = marginal({"a": [score(0.1, 2), score(0.7, 2)], "b": [score(0.5, 3)]})
        self.assertEqual(result["common_ids"], [1])
        contrast = result["contrasts"]["a__b"]
        self.assertAlmostEqual(contrast["coarse_tv"], 0.1)
        self.assertAlmostEqual(contrast["mean_left"], 0.4)
        self.assertAlmostEqual(contrast["mean_right"], 0.5)

    def test_first_token_frequency_alone_does_not_imply_conditional_drift(self):
        a = [(1, 7)] * 8 + [(2, 9)] * 2
        b = [(1, 7)] * 2 + [(2, 9)] * 8
        result = compare(a, b, 100)
        self.assertEqual(result["overlap"], 4)
        self.assertEqual(result["conditional_tv"], 0)
        self.assertEqual(result["permutation_p"], 1)

    def test_changed_second_token_with_unchanged_marginals(self):
        a = [(1, 7), (2, 9)] * 20
        b = [(1, 9), (2, 7)] * 20
        result = compare(a, b, 499)
        self.assertEqual(result["conditional_tv"], 1)
        self.assertLess(result["permutation_p"], 0.01)
        self.assertEqual(result, compare(a, b, 499))

    def test_unequal_conditional_counts(self):
        a = [(1, 7), (1, 7), (1, 8), (2, 8)]
        b = [(1, 7), (1, 8), (2, 9), (2, 9)]
        self.assertAlmostEqual(compare(a, b, 20)["conditional_tv"], (2/6+1)/3)
        for invalid in ([], [(3, 2)] * len(a)):
            with self.assertRaises(ValueError):
                compare(a, invalid)
