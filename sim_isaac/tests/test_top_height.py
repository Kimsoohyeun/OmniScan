"""위에서 본 윗면의 높이·치수와, 종류가 하나로 정해지는지를 시험한다."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_SIM = str(Path(__file__).resolve().parents[1])
if _SIM not in sys.path:
    sys.path.insert(0, _SIM)

import perception as perc
from config import load_config


class TopMedianTests(unittest.TestCase):
    """윗면 가운데값으로 재는 방법. 기본 방법은 그대로다."""

    def setUp(self):
        self.cfg = load_config("workcell_line.yaml")
        self.cam = perc.camera(self.cfg)
        self.z0 = float(self.cfg["plane_height"])

    def _scene(self, xy, size, seed):
        """축에 나란한 상자 하나를 그린 깊이와 마스크. 카메라에서 먼 상자는 옆면도 보인다."""
        h, w = self.cam["res"][::-1] if "res" in self.cam else (480, 640)
        v, u = np.mgrid[0:h, 0:w]
        ray = np.stack([(u + 0.5 - self.cam["cx"]) / self.cam["fx"], (v + 0.5 - self.cam["cy"]) / self.cam["fy"],
                        np.ones((h, w))], -1) @ self.cam["R"]
        eye = np.asarray(self.cam["eye"], float)
        floor = (self.z0 - eye[2]) / ray[..., 2]
        lo = np.array([xy[0] - size[0] / 2, xy[1] - size[1] / 2, self.z0])
        hi = lo + size
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lo - eye) / ray, (hi - eye) / ray
        near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        mask = near < far
        depth = np.where(mask, near, floor).astype(np.float32)
        return perc.astra_noise(depth, np.random.default_rng(seed)), mask

    def test_height_and_size_have_no_bias_even_when_sides_show(self):
        for xy in ((0, 0), (150, 40), (262, 115), (-262, 115)):
            for size in ((40, 40, 40), (80, 40, 40), (60, 40, 25)):
                with self.subTest(xy=xy, size=size):
                    got = [perc.measure(self.cam, *self._scene(xy, size, s), self.z0, top_median=True) for s in range(5)]
                    self.assertLess(abs(np.mean([g["top_h"] for g in got]) - size[2]), 0.6)
                    for k in range(2):
                        # 옆면이 섞이면 치수가 커져 다른 종류가 된다. 작게 나오는 쪽은 화소 하나를 깎은 만큼이다.
                        self.assertLess(abs(np.mean([g["top"][k] for g in got]) - size[k] + perc.FACE_BIAS), 1.7)

    def test_default_height_is_unchanged(self):
        depth, mask = self._scene((0, 0), (80, 40, 40), 0)
        self.assertGreater(perc.measure(self.cam, depth, mask, self.z0)["top_h"], 42.0)

    def test_height_that_fits_no_box_is_not_sure(self):
        """25mm 상자 두 장(50mm)을 높이 40mm나 50mm 상자로 단정하지 않는다."""
        up = np.array([0.0, 0.0, 1.0])
        for size, sure in (((60, 40, 25), True), ((60, 40, 50), False), ((80, 40, 40), True), ((80, 40, 46), False)):
            with self.subTest(size=size):
                depth, mask = self._scene((0, 0), size, 1)
                f = perc.measure(self.cam, depth, mask, self.z0, top_median=True)
                f["mask_index"] = 0
                perc.identify([f], self.cfg, [[(np.array([0.0, 0.0, self.z0]), up)]], cam=self.cam, depth=depth, masks=[mask])
                self.assertEqual(f["sure"], sure)


if __name__ == "__main__":
    unittest.main()
