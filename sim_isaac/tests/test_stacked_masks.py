"""상부 카메라에 투영한 합성 상자로 마스크 분리와 벨트 인지를 확인한다."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import perception
from config import load_config


def rotation(yaw=0, roll=0):
    cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    cr, sr = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    return np.array([[cy, -sy * cr, sy * sr], [sy, cy * cr, -cy * sr], [0, sr, cr]])


def box_depth(cam, center, size, rot):
    """영상 안의 각 광선이 상자에 처음 닿는 깊이."""
    half = np.asarray(size) / 2
    corners = np.asarray(list(itertools.product((-1, 1), repeat=3))) * half @ rot.T + center
    uv = perception.project(cam, corners)
    w, h = cam["res"]
    x0, y0 = np.maximum(0, np.floor(uv.min(0)).astype(int))
    x1, y1 = np.minimum((w, h), np.ceil(uv.max(0)).astype(int))
    v, u = np.mgrid[y0:y1, x0:x1]
    rays = np.stack([(u + 0.5 - cam["cx"]) / cam["fx"],
                     (v + 0.5 - cam["cy"]) / cam["fy"], np.ones_like(u)], -1)
    rays = rays @ cam["R"] @ rot
    eye = (cam["eye"] - center) @ rot
    with np.errstate(divide="ignore"):
        a, b = (-half - eye) / rays, (half - eye) / rays
    near = np.minimum(a, b).max(-1)
    far = np.maximum(a, b).min(-1)
    depth = np.full((h, w), np.inf, np.float32)
    depth[y0:y1, x0:x1] = np.where((near > 0) & (near <= far), near, np.inf)
    return depth


class StackedMasksTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("workcell_line.yaml")
        self.cam = perception.camera(self.cfg)
        self.z0 = self.cfg["plane_height"]

    def scene(self, *boxes):
        depths = [box_depth(self.cam, np.asarray(center) + [0, 0, self.z0], size, rot)
                  for center, size, rot in boxes]
        depths.insert(0, np.full(depths[0].shape, self.cam["eye"][2] - self.z0))
        labels = np.argmin(depths, axis=0)
        depth = perception.astra_noise(np.min(depths, axis=0), np.random.default_rng(0))
        return depth, [labels == i for i in range(1, len(depths))]

    def centered_stack(self):
        # mid_stack01의 중앙 적층. tiny는 옆으로 눕혀 30mm 높이로 둔다.
        return self.scene(((-80.9, 47.0, 20), (80, 40, 40), rotation(-2.3)),
                          ((-80.9, 47.0, 55), (40, 25, 30), rotation(-26.3)))

    def test_recovers_upper_box_left_out_of_model_masks(self):
        depth, (lower, upper) = self.centered_stack()
        recovered = perception.recover_unmasked_tops(self.cfg, self.cam, depth, [lower])
        self.assertEqual(len(recovered), 1)
        self.assertFalse(np.any(recovered[0] & lower))
        self.assertGreater(np.count_nonzero(recovered[0] & upper) / upper.sum(), 0.7)
        found = perception.perceive_belt(self.cfg, depth, [lower, *recovered])
        self.assertEqual([(b["type"], b["layer"]) for b in found], [("standard", 0), ("tiny", 1)])

    def test_does_not_duplicate_complete_masks(self):
        depth, masks = self.centered_stack()
        self.assertEqual(perception.recover_unmasked_tops(self.cfg, self.cam, depth, masks), [])

    def test_does_not_recover_exposed_vertical_side(self):
        depth, (mask,) = self.scene(((-170, -45, 20), (80, 40, 40), rotation()))
        points = perception.to_world(self.cam, depth, mask)
        valid = mask & (depth > 0)
        top = mask.copy()
        top[valid] = points[:, 2] >= self.z0 + 35
        self.assertGreater(np.count_nonzero(mask & ~top), 100)
        self.assertEqual(perception.recover_unmasked_tops(self.cfg, self.cam, depth, [top]), [])

    def test_does_not_recover_a_strip_from_an_existing_top(self):
        depth, (lower, upper) = self.centered_stack()
        clipped = upper.copy()
        cutoff = int(np.median(np.nonzero(upper)[1]))
        clipped[:, cutoff:] = False
        self.assertEqual(perception.recover_unmasked_tops(self.cfg, self.cam, depth, [lower, clipped]), [])

    def test_ignores_outside_belt_fixtures_and_high_hand(self):
        self.cfg["flip_plate"] = {"center_xy": (125, -70), "size": (80, 40)}
        depth, _ = self.scene(((125, -62, 12.5), (40, 30, 25), rotation()),
                              ((-100, 76, 16), (150, 8, 32), rotation()),
                              ((255, 0, 20), (40, 40, 40), rotation()),
                              ((-80, 10, 115), (45, 30, 30), rotation()))
        self.assertEqual(perception.recover_unmasked_tops(self.cfg, self.cam, depth, []), [])

    def test_recovers_45_degree_box_once(self):
        size, rot = (80, 40, 40), rotation(10, 45)
        center = np.array([-30, 10, np.abs(rot[2]) @ size / 2])
        depth, (mask,) = self.scene((center, size, rot))
        recovered = perception.recover_unmasked_tops(self.cfg, self.cam, depth, [])
        self.assertEqual(len(recovered), 1)
        found, = perception.perceive_belt(self.cfg, depth, recovered)
        self.assertEqual(found["type"], "standard")
        self.assertAlmostEqual(found["tilt"], 45, delta=3)
        self.assertEqual(perception.recover_unmasked_tops(self.cfg, self.cam, depth, [mask]), [])
        # 모델이 카메라에 함께 보이는 두 면 중 하나만 덮어도 같은 박스를 또 만들지 않는다.
        valid = mask & (depth > 0)
        local = (perception.to_world(self.cam, depth, valid) - center - [0, 0, self.z0]) @ rot
        for axis in (1, 2):
            with self.subTest(axis=axis):
                face = valid.copy()
                face[valid] = local[:, axis] >= size[axis] / 2 - 2
                self.assertGreater(np.count_nonzero(face), 500)
                self.assertEqual(perception.recover_unmasked_tops(self.cfg, self.cam, depth, [face]), [])

    def test_centered_stack_preserves_lower_box_measurement(self):
        depth, (lower, upper) = self.centered_stack()
        merged = lower | upper
        masks, sources = perception.split_stacked_masks(self.cam, depth, [merged], self.z0)
        self.assertEqual(sources, [0, 0])
        np.testing.assert_array_equal(merged, lower | upper)
        self.assertFalse(np.any(masks[0] & masks[1]))
        found_lower, found_upper = perception.perceive_belt(self.cfg, depth, masks)
        self.assertEqual((found_lower["type"], found_lower["layer"], found_lower["mask_index"]), ("standard", 0, 0))
        self.assertEqual((found_upper["type"], found_upper["layer"], found_upper["mask_index"]), ("tiny", 1, 1))
        np.testing.assert_allclose(found_lower["top"], (80, 40), atol=4)
        np.testing.assert_allclose(found_lower["xy"], (-80.9, 47.0), atol=2)
        yaw = perception.yaw_error(found_lower["yaw"], rotation(-2.3), (80, 40), (80, 40, 40))
        self.assertLess(yaw, 3)

    def test_existing_upper_mask_is_reused(self):
        depth, (lower, upper) = self.centered_stack()
        masks, sources = perception.split_stacked_masks(self.cam, depth, [lower | upper, upper], self.z0)
        self.assertEqual(sources, [0, 1])
        self.assertIs(masks[1], upper)
        found = perception.perceive_belt(self.cfg, depth, masks)
        self.assertEqual([(b["type"], b["layer"]) for b in found], [("standard", 0), ("tiny", 1)])
        np.testing.assert_allclose(found[0]["top"], (80, 40), atol=4)

    def test_recovers_upper_face_when_model_mask_covers_only_part(self):
        depth, (lower, upper) = self.centered_stack()
        partial = upper.copy()
        cutoff = int(np.median(np.nonzero(upper)[1]))
        partial[:, cutoff:] = False
        masks, sources = perception.split_stacked_masks(self.cam, depth, [lower | partial], self.z0)
        self.assertEqual(sources, [0, 0])
        self.assertGreater(np.count_nonzero(masks[1] & upper) / np.count_nonzero(masks[1] | upper), 0.8)

    def test_appended_upper_mask_keeps_original_indices_and_source(self):
        depth, (lower, upper) = self.centered_stack()
        empty = np.zeros_like(lower)
        masks, sources = perception.split_stacked_masks(self.cam, depth, [empty, lower | upper, empty], self.z0)
        found = perception.perceive_belt(self.cfg, depth, masks)
        self.assertEqual(sources, [0, 1, 2, 1])
        self.assertEqual([box["mask_index"] for box in found], [1, 3])

    def test_adjacent_tops_with_different_heights_are_not_split(self):
        depth, (a, b) = self.scene(((-40, 47, 12.5), (80, 40, 25), rotation()),
                                  ((20, 47, 25), (40, 40, 50), rotation()))
        merged = a | b
        masks, sources = perception.split_stacked_masks(self.cam, depth, [merged], self.z0)
        self.assertEqual(sources, [0])
        self.assertIs(masks[0], merged)

    def test_upper_box_resting_at_the_edge_is_not_split(self):
        depth, (a, b) = self.scene(((0, 47, 20), (80, 40, 40), rotation()),
                                  ((36, 47, 55), (40, 25, 30), rotation()))
        merged = a | b
        masks, sources = perception.split_stacked_masks(self.cam, depth, [merged], self.z0)
        self.assertEqual(sources, [0])
        self.assertIs(masks[0], merged)

    def test_single_tilted_box_is_not_split(self):
        for size, roll in itertools.product(((150, 40, 40), (40, 150, 40)), (5, 10, 15, 25, 35, 45)):
            with self.subTest(size=size, roll=roll):
                rot = rotation(-26.3, roll)
                height = np.abs(rot[2]) @ size / 2
                depth, (mask,) = self.scene(((44.1, 47.0, height), size, rot))
                masks, sources = perception.split_stacked_masks(self.cam, depth, [mask], self.z0)
                self.assertEqual(sources, [0])
                self.assertIs(masks[0], mask)
