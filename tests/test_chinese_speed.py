"""No held-out prompts or downloaded models are needed for the inference tests."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import bench
import chinese_speed as speed


class ChineseSpeed(unittest.TestCase):
    def test_hand_computed_constant_ratios_and_tie(self):
        # Pooled throughput weights each request by its duration.
        cells = {"a": [[2, 2, 1, 2, 2, 2]], "b": [[8, 3, 4, 3, 8, 3]]}
        result = speed.estimate(cells, ("slow", "equal"), 100)
        self.assertEqual(result["candidate_tokens_s"], 2e9)
        self.assertEqual(result["candidate_vs"]["slow"]["simultaneous_95"], [2., 2.])
        self.assertFalse(result["strictly_fastest"])
        self.assertFalse(result["all_lower_bounds_above_one"])
        self.assertEqual(result["fastest_control"], "equal")

    def test_lead_reverses_when_resampling(self):
        sample = {"orig": [[10, 9, 10, 10, 10, 5], [10, 10, 10, 10, 10, 20]]}
        a = speed.estimate(sample, ("close", "noisy"), 200)
        self.assertEqual(a, speed.estimate(sample, ("close", "noisy"), 200))
        self.assertTrue(a["strictly_fastest"])
        self.assertFalse(a["all_lower_bounds_above_one"])
        self.assertLess(a["candidate_vs"]["close"]["simultaneous_95"][0], 1)
        self.assertGreater(a["log_radius"], speed.estimate(
            {"orig": [v[:4] for v in sample["orig"]]}, ("close",), 200)["log_radius"])

    def test_stratification_and_shared_draws(self):
        cells = {"short": [[2, 1, 1, 1], [6, 3, 3, 3]], "long": [[4, 4, 2, 4]]}
        result = speed.estimate(cells, ("slow",), 100)
        self.assertTrue(result["all_lower_bounds_above_one"])
        self.assertEqual(result["log_radius"], 0)
        self.assertEqual(result["prompts"], {"short": 2, "long": 1})
        singles = speed.estimate({"a": [[10, 1, 8, 1]], "b": [[10, 5, 8, 1]]}, ("a",), 50)
        self.assertEqual(singles["log_radius"], 0)
        self.assertFalse(singles["strictly_fastest"])

    def test_prompt_integrity_and_repetitions(self):
        runs = {m: {(g, i): dict(suite="example", lang=g, prompt_sha256=g,
                                  params=bench.params("greedy", 128, True), output_ids=[0, 2],
                                  elapsed_ns=10 + i)
                    for g in ("zh", "ja") for i in range(3)} for m in speed.MODES}
        expected = {("example", "zh"): 1, ("example", "ja"): 1}
        self.assertEqual(speed.clusters(runs, expected), {"example": [[6, 33] * len(speed.MODES)]})
        with self.assertRaisesRegex(ValueError, "counts"):
            speed.clusters(runs, {})
        runs["candidate"]["zh", 2]["prompt_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "changed prompt"):
            speed.clusters(runs, expected)
        del runs["ar"]["ja", 0]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            speed.clusters(runs, expected)


if __name__ == "__main__":
    unittest.main()
