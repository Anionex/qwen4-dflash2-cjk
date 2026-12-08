"""Cross-platform floating-point drift must never change a release decision."""
from copy import deepcopy
from math import inf, nextafter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from check_selection import compare_decisions


class SelectionPortability(unittest.TestCase):
    def setUp(self):
        self.ref = {"ranking": ["x", "y"], "winner": "x", "draws": 2000,
                    "candidates": {"y": {"weights": "hash", "al": 0.9939783271051145,
                                         "speed_by_language": {"zh": 1.01},
                                         "paired_95_intervals": {"score": [0.95, 1.1]}}}}

    def test_observed_apple_and_linux_difference(self):
        self.assertEqual(compare_decisions(self.ref, self.ref), [])
        other = deepcopy(self.ref)
        other["candidates"]["y"]["al"] = 0.9939783271051144
        other["candidates"]["y"]["paired_95_intervals"]["score"][1] = nextafter(1.1, inf)
        self.assertEqual([d["field"] for d in compare_decisions(other, self.ref)],
                         ["candidates.y.al", "candidates.y.paired_95_intervals.score.1"])

    def test_rank_proof_integer_ratios_and_large_errors_are_strict(self):
        for path, value in [(("winner",), "y"), (("ranking", 0), "y"), (("draws",), 2000.0),
                            (("candidates", "y", "weights"), "changed"),
                            (("candidates", "y", "speed_by_language", "zh"), nextafter(1.01, inf)),
                            (("candidates", "y", "al"), 0.9939783271051141),
                            (("candidates", "y", "al"), inf)]:
            other = deepcopy(self.ref)
            target = other
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ValueError):
                compare_decisions(other, self.ref)
