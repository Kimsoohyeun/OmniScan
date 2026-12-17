import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from incline import geometry


class InclineTest(unittest.TestCase):
    def test_signed_gravity_and_height(self):
        for deg in (0, 2.7, -2.7):
            result = geometry(dict(length=450, downhill_deg=deg), 60)
            gx, _, gz = result["gravity"]
            self.assertAlmostEqual(math.hypot(gx, gz), 1)
            self.assertAlmostEqual(result["drop_mm"], 450 * gx)
            self.assertAlmostEqual(math.degrees(math.atan2(gx, -gz)), deg)
            self.assertAlmostEqual(result["thickness_mm"], 60 - 225 * abs(gx / gz))
        with self.assertRaises(ValueError):
            geometry(dict(length=450, downhill_deg=20), 60)
