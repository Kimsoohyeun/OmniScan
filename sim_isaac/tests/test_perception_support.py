"""지지면을 못 찾은 RGB-D 입력. Isaac과 정답 박스 ID 없이 깊이와 마스크만 쓴다."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import perception
from config import load_config


class SupportTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("workcell_line.yaml")
        self.cfg["cameras"]["top"].update(eye=[0, 0, 600], target=[0, 0, 0])
        self.depth = np.full((480, 640), 600.0, np.float32)
        self.mask = np.zeros_like(self.depth, bool)

    def observe(self, width):
        self.mask[219:261, 320 - width // 2:320 + width // 2] = True
        self.depth[self.mask] = 520.0  # 꼭대기는 벨트 위 80mm
        depth = perception.astra_noise(self.depth, np.random.default_rng(0))
        found, = perception.perceive_belt(self.cfg, depth, [self.mask])
        return found["type"], found["layer"], found["height"]

    def test_lower_box_missing_from_segmentation(self):
        self.depth[220:260, 270:350] = 560.0  # 분할에 없는 아래 박스의 윗면이 일부 보임
        self.assertEqual(self.observe(54), ("small", 1, 40))

    def test_single_box_standing_on_end(self):
        self.assertEqual(self.observe(42), ("standard", 0, 80))

    def test_small_noise_patch_cannot_support_box(self):
        self.depth[220:224, 290:298] = 560.0
        self.assertEqual(self.observe(54), ("standard", 0, 80))

    def test_standing_box_next_to_low_surface(self):
        self.depth[220:260, 270:295] = 560.0
        self.assertEqual(self.observe(42), ("standard", 0, 80))

    def test_layer_labels_use_vertical_extent(self):
        flat = {"rot": np.eye(3), "size": [60, 40, 25], "height": 37.5}
        self.assertEqual(perception.gt_layer(flat), 1)
        self.assertEqual(perception.gt_layer(flat | {"height": 12.5}), 0)
        self.assertEqual(perception.gt_layer(flat | {"rot": np.eye(3)[::-1], "height": 30}), 0)

    def test_top_plane_rejects_near_vertical_svd_refit(self):
        # 수직 벽면과 소수의 수평 점이 섞여도 50도를 넘는 수직 면은 윗면으로 채택하지 않는다.
        ys, zs = np.meshgrid(np.linspace(-20, 20, 15), np.linspace(0, 40, 15))
        wall = np.column_stack([np.zeros(ys.size), ys.ravel(), zs.ravel()])
        xs, ys2 = np.meshgrid(np.linspace(0, 6, 4), np.linspace(-20, 20, 10))
        lip = np.column_stack([xs.ravel(), ys2.ravel(), np.full(xs.size, 40.0)])
        pts = np.vstack([wall, lip])
        plane = perception.top_plane(pts, np.random.default_rng(0), max_tilt_deg=50.0)
        if plane is not None:
            self.assertGreaterEqual(plane[0][2], np.cos(np.deg2rad(50.0)))
