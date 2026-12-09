import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from proposal_study import anchor_stats, summarize


class ForkTest(unittest.TestCase):
    def setUp(self):
        self.paths = [[1, 2, 3, 4, 5, 6, 7], [1, 22, 33, 44, 55, 66, 77],
                      [11, 12, 13, 14, 15, 16, 17], [11, 21, 31, 41, 51, 61, 71]]
        self.masses = [[.6, .45, .36, .20, .10, .04, .02], [.6, .12, .06, .03, .02, .01, .005],
                       [.3, .22, .13, .08, .04, .02, .01], [.3, .06, .03, .02, .01, .005, .002]]

    def test_first_miss_and_branch_ancestry(self):
        def probe(sequence):
            return anchor_stats(self.paths, self.masses, sequence)
        self.assertEqual(probe(self.paths[0])[:3], [7, 5, 7])
        self.assertEqual(probe(self.paths[1])[:3], [1, 2, 2])
        self.assertEqual(probe(self.paths[2])[:4], [0, 1, 1, 3])
        self.assertEqual(probe([11, 2, 3, 4, 5, 6, 7])[:6], [0, 1, 1, 1, 1, 1])
        self.assertEqual(probe([1])[:6], [1] * 6)
        self.assertEqual(probe([99])[:6], [0] * 6)
        self.assertEqual(probe(self.paths[1])[-1], .20)

    def test_same_draw_but_changed_next_anchor(self):
        # With ten output tokens, full verification visits anchors 0 and 8,
        # short verification visits 0, 4, 8. A bonus ends the walk at 9.
        rows = [dict(tokens=10, anchors=[[min(i, 7)]*6 + [.08] for i in range(9, 0, -1)])]
        result = summarize(rows)
        self.assertEqual((result["chain8"]["calls"], result["chain4"]["calls"]), (2, 3))
        self.assertEqual(result["adaptive-0.10"], result["chain4"])
        self.assertEqual(result["adaptive-0.05"], result["chain8"])
        self.assertAlmostEqual(result["chain4"]["break_even_short_call_ratio"], 2/3)
        self.assertEqual(summarize(rows, cap=5)["chain4"]["calls"], 1)
        with self.assertRaises(ValueError):
            summarize([dict(tokens=10, anchors=[])])

    def test_reject_disconnected_or_invalid_tree(self):
        self.masses[2][1] = .95
        with self.assertRaisesRegex(ValueError, "disconnected"):
            anchor_stats(self.paths, self.masses, [1, 2])
        self.masses[2][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "confidence"):
            anchor_stats(self.paths, self.masses, [1, 2])
