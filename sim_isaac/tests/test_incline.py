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

    def test_desk_clearance_and_shifted_origin(self):
        from incline import belt_center, desk_z, resting_z
        belt = dict(length=450, start_x=110, downhill_deg=2.7)
        self.assertEqual(belt_center(belt), 335)
        self.assertAlmostEqual(desk_z({"belt": belt}, 560), 60 - geometry(belt, 60)["thickness_mm"])
        for deg in (2.7, -2.7):
            cfg = {"cameras": {"inspect": {}}, "belt": dict(length=450, center_x=0, downhill_deg=deg)}
            self.assertLess(max(desk_z(cfg, x) for x in (200, 360)), 0)
            for x in (300, 360, 650, 690):
                bottom = resting_z(cfg, x, 40) - 20
                self.assertGreater(bottom, max(desk_z(cfg, x + dx) for dx in (-20, 20)))
