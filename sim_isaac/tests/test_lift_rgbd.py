"""Isaac, 정답 ID 없이 측면 RGB-D 들림 판정을 시험한다."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_logic import Box
from lift_rgbd import check_lift, side_boxes


class SideLiftTest(unittest.TestCase):
    def setUp(self):
        self.cam = {
            "eye": np.array([0, -100, 100]),
            "R": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
            "fx": 100, "fy": 100, "cx": 160, "cy": 120, "res": (320, 240),
        }
        self.target = Box("planned", 0, np.array([0., 20., 120.]), np.eye(3), (50, 40, 40))
        self.before = self.observe([(0, 80, 70), (0, 120, 50)])

    def observe(self, faces, *, omit_depth=False):
        depth = np.zeros((240, 320), np.float32)
        masks = np.zeros((len(faces), 240, 320), bool)
        for mask, (x, z, width) in zip(masks, faces):
            u, v = round(160 + x), round(220 - z)
            mask[v - 19:v + 19, u - width // 2:u + width // 2] = True
            if not omit_depth:
                depth[mask] = 100
        return side_boxes(self.cam, depth, masks, self.target)

    def test_single_lift_with_stationary_support(self):
        after = self.observe([(0, 80, 70), (0, 149, 50)])
        result = check_lift(self.before, after, self.target, 30, neighbor_expected=True)
        self.assertEqual(result, {"result": "single", "rise_mm": 29.0, "other_rises_mm": [0.0]})

    def test_duplicate_masks_of_one_lifted_box_count_once(self):
        before = self.observe([(0, 120, 50)])
        after = self.observe([(0, 149, 50), (0, 149, 50)])
        self.assertEqual(check_lift(before, after, self.target, 30)["result"], "single")

    def test_double_lift_with_common_xy(self):
        after = self.observe([(0, 109, 70), (0, 149, 50)])[::-1]
        result = check_lift(self.before, after, self.target, 30, neighbor_expected=True)
        self.assertEqual(result, {"result": "double", "observed_rises_mm": [29.0, 29.0]})

    def test_two_observed_rises_stop_even_when_the_planned_box_is_ambiguous(self):
        after = self.observe([(0, 109, 70), (0, 149, 50)])
        merged_target = Box("merged", 0, np.array([0., 20., 100.]), np.eye(3), (50, 40, 80))
        result = check_lift(self.before, after, merged_target, 30)
        self.assertEqual(result["result"], "double")

    def test_other_box_lift_is_not_counted_as_success(self):
        before = self.observe([(-28, 80, 20), (0, 120, 50)])
        after = self.observe([(-28, 109, 20), (0, 120, 50)])
        self.assertEqual(check_lift(before, after, self.target, 30)["result"], "other_lift")

    def test_occlusion_and_missing_depth_prevent_confirmation(self):
        after = self.observe([(0, 149, 50)])
        self.assertEqual(check_lift(self.before, after, self.target, 30)["result"], "uncertain")
        self.assertEqual(check_lift(after, after, self.target, 30, neighbor_expected=True)["result"], "uncertain")
        missing = self.observe([(0, 149, 50)], omit_depth=True)
        self.assertEqual(check_lift(self.before, missing, self.target, 30)["result"], "uncertain")

    def test_ambiguous_match_prevents_confirmation(self):
        after = self.observe([(0, 109, 70), (0, 149, 50)])
        inconsistent = [after[0], after[0]]
        self.assertEqual(check_lift(self.before, inconsistent, self.target, 30)["result"], "uncertain")


if __name__ == "__main__":
    unittest.main()
