"""Tiny exact trees and both published Chinese validation traces."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import refine_bounds as rb


def row(*pairs):
    return dict(tokens=len(pairs)+1, masks=bytes(c for a, b in pairs for c in (a, 0, b)).hex())


class Bounds(unittest.TestCase):
    def test_shifted_walk_and_nil_tail(self):
        # Original walk uses 0,1,2. Correcting at 0 skips 1, even if 1 could be repaired too.
        r = row((0, 1), (0, 1), (0, 1))
        self.assertEqual(rb.calls(r, 0), 3)
        self.assertEqual(rb.calls(r, .5), 2.25)
        self.assertEqual(rb.calls(r, 1), 2)
        self.assertEqual(rb.calls(r, None), 2)
        self.assertEqual(rb.calls(row((0, 1)), None), 1)
        self.assertEqual(rb.calls(row((0, 0), (0, 1)), 1), 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            rb.calls(row((1, 0)), 0)

    def test_oracle_can_decline_a_harmful_correction(self):
        r = row((0, 1), (7, 7), (0, 0), (0, 0), (0, 0))
        self.assertEqual(rb.calls(r, 0), 2)
        self.assertEqual(rb.calls(r, 1), 4)
        self.assertEqual(rb.calls(r, None), 2)

    def test_public_fixed_streams(self):
        for name, expected in (("grid-replayed", (1087, 918, 913)), ("grid-live", (1097, 942, 937))):
            data = json.loads((ROOT/"evidence/blends"/name/"MixEarly.trace.json").read_text())
            result = rb.summarize(data)["sensitivity"]
            self.assertEqual(tuple(result[k]["expected_calls"] for k in ("0.0", "1.0", "oracle")), expected)
            data["rows"][0]["tokens"] += 1
            with self.assertRaisesRegex(ValueError, "unaltered"):
                rb.summarize(data)


if __name__ == "__main__":
    unittest.main()
