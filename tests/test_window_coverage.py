from research.capacity_design.anchor_coverage import Coverage
import unittest
from math import ceil

class CoverageTest(unittest.TestCase):
    def test_each_cycle_covers_every_legal_anchor(self):
        for length in (25,26,47,48,49,50,91,192,512,2048):
            ref=Coverage(719)
            draw=Coverage(719)
            for _ in range(2):
                seen=set()
                for _ in range(ceil((length-1)/24)):
                    positions=draw.draw("one",65,length,24)
                    self.assertEqual(positions,list(range(positions[0],positions[0]+24)))
                    self.assertEqual(positions,ref.draw("one",65,length,24))
                    draw.draw("another",23,89,24)
                    seen.update(positions)
                self.assertEqual(seen,set(range(65,65+length-1)))
        with self.assertRaises(ValueError):draw.draw("short",1,24,24)
