from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from supervision import exposure


class SupervisionTest(unittest.TestCase):
    row = dict(id="zh1", ids_sha256="abc", lang="zh", bucket="le4096", input_tokens=15,
               prompt_tokens=5, supervised_tokens=10, anchors=[5, 6], visit=0, prediction_slots=14)

    def test_overlapping_labels_and_repeated_visits(self):
        tail = dict(self.row, anchors=[6, 13], visit=1, prediction_slots=8)
        other = dict(self.row, id="ja1", lang="ja", ids_sha256="def")
        result = exposure([[self.row, other], [tail]])
        self.assertEqual(result["all"]["unique_samples"], 2)
        self.assertEqual(result["zh"]["unique_response_tokens"], 10)
        self.assertEqual(result["zh"]["supervised_tokens"], 20)
        self.assertEqual(result["zh"]["unique_predicted_positions"], 9)
        self.assertEqual(result["le4096/zh"]["unique_anchors"], 3)
        self.assertEqual(result["all"]["unique_predicted_positions"], 17)

    def test_reject_bad_rows(self):
        for change in (dict(visit=2), dict(prediction_slots=15), dict(anchors=[4, 5]),
                       dict(anchors=[5, 5]), dict(bucket="4097-16384")):
            with self.assertRaises(ValueError):
                exposure([[dict(self.row, **change)]])
        with self.assertRaises(ValueError):
            exposure([[self.row], [dict(self.row, visit=1, ids_sha256="different")]])


if __name__ == "__main__":
    unittest.main()
