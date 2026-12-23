"""손목 카메라 손가락 가림 마스크 추정·캐시·CLI를 시험한다."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from sim_isaac import flow_line
from sim_isaac.real.wrist_mask import (
    estimate_wrist_mask,
    load_wrist_mask,
    main as wrist_mask_main,
    save_wrist_mask,
    wrist_mask_key,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _synthetic_frames(
    n: int = 8,
    h: int = 162,
    w: int = 216,
    *,
    seed: int = 0,
    bright_delta: float = 0.0,
    noise_sigma: float = 0.0,
    flat_corner: bool = False,
    all_flat: bool = False,
    two_tone_finger: bool = False,
) -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    gt = np.zeros((h, w), dtype=bool)
    # 위쪽 경계에서 내려오는 손가락 두 짝 모양
    gt[:52, 40:176] = True
    gt[52:74, 58:84] = True
    gt[52:74, 132:158] = True

    scales = np.linspace(1.0 - bright_delta, 1.0 + bright_delta, n) if bright_delta > 0 else np.ones(n)
    rng.shuffle(scales)
    imgs = []
    for k in range(n):
        if all_flat:
            bg = np.full((h, w, 3), (205, 210, 218), dtype=np.float32)
        else:
            # 자세마다 위치·색이 바뀌는 배경 (큰 블록 + 그라데이션)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            angle = k * (math.pi / n)
            wave = 0.5 + 0.5 * np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * 0.06 + k * 1.1)
            c0 = rng.uniform(30, 220, size=3)
            c1 = rng.uniform(30, 220, size=3)
            while np.linalg.norm(c0 - c1) < 80:
                c1 = rng.uniform(30, 220, size=3)
            bg = c0 * (1.0 - wave[..., None]) + c1 * wave[..., None]
        if flat_corner:
            # 오른쪽 아래 구석은 모든 프레임에서 밋밋한 벽, 그 옆 띠는 일부 프레임에서 벽
            bg[100:, -36:] = (202, 200, 194)
            if k < max(2, n - 2):
                bg[100:, -72:-36] = (202, 200, 194)

        img = bg.copy()
        img[gt] = (56.0, 59.0, 65.0)
        if two_tone_finger:
            # 손가락 끝단 TPU 패드처럼 다른 색 재질이 붙은 경우
            pad = np.zeros((h, w), dtype=bool)
            pad[56:74, 60:82] = True
            pad[56:74, 134:156] = True
            img[pad] = (210.0, 120.0, 45.0)
        img = img * scales[k]
        if noise_sigma > 0:
            img = img + rng.normal(0.0, noise_sigma, img.shape)
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    return imgs, gt


class WristMaskKeyTests(unittest.TestCase):
    def test_key_changes_when_camera_or_gripper_changes(self) -> None:
        base = {
            "eye": [2.5, 73.4, 6.6],
            "target": [2.5, 9.8, -129.3],
            "up": [0, 0, 1],
            "hfov": 66,
            "resolution": [2592, 1944],
        }
        k0 = wrist_mask_key(base, math.radians(-20), (0.0, None))
        self.assertIn("2592x1944", k0)
        self.assertIn("fov66", k0)
        self.assertIn("grip-20", k0)
        variants = [
            {**base, "eye": [3.5, 73.4, 6.6]},
            {**base, "target": [2.5, 10.8, -129.3]},
            {**base, "up": [0, 1, 0]},
            {**base, "hfov": 70},
            {**base, "resolution": [1280, 960]},
        ]
        for v in variants:
            self.assertNotEqual(k0, wrist_mask_key(v, math.radians(-20), (0.0, None)))
        self.assertNotEqual(k0, wrist_mask_key(base, math.radians(-10), (0.0, None)))
        self.assertNotEqual(k0, wrist_mask_key(base, math.radians(-20), (0.0, 5.0)))


class WristMaskEstimationTests(unittest.TestCase):
    def test_clean_and_lighting_noise_and_two_tone(self) -> None:
        cases = [
            ("clean", dict(bright_delta=0.0, noise_sigma=0.0)),
            ("bright10_noise5", dict(bright_delta=0.10, noise_sigma=5.0, seed=1)),
            ("two_tone", dict(bright_delta=0.10, noise_sigma=4.0, two_tone_finger=True, seed=2)),
        ]
        for label, kw in cases:
            with self.subTest(label=label):
                imgs, gt = _synthetic_frames(8, **kw)
                res = estimate_wrist_mask(imgs)
                cov = (res.mask & gt).sum() / gt.sum()
                area_ratio = res.mask.sum() / gt.sum()
                self.assertTrue(res.stats["reliable"], res.stats)
                self.assertGreaterEqual(cov, 0.99)
                self.assertLessEqual(area_ratio, 1.5)

    def test_grayscale_frames_supported(self) -> None:
        imgs, gt = _synthetic_frames(8, bright_delta=0.10, noise_sigma=4.0, seed=3)
        grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in imgs]
        res = estimate_wrist_mask(grays)
        self.assertTrue(res.stats["reliable"], res.stats)
        self.assertGreaterEqual((res.mask & gt).sum() / gt.sum(), 0.99)
        self.assertLessEqual(res.mask.sum() / gt.sum(), 1.5)

    def test_flat_background_separated_as_uncertain(self) -> None:
        imgs, gt = _synthetic_frames(8, flat_corner=True, bright_delta=0.08, noise_sigma=3.0, seed=4)
        res = estimate_wrist_mask(imgs)
        cov = (res.mask & gt).sum() / gt.sum()
        area_ratio = res.mask.sum() / gt.sum()
        self.assertGreaterEqual(cov, 0.99)
        self.assertLessEqual(area_ratio, 1.5)
        # 오른쪽 아래 밋밋한 벽 화소는 손가락이 아니라 판정 불가로 따로 센다
        wall = np.zeros_like(gt)
        wall[100:, -36:] = True
        self.assertLess((res.raw_mask & wall).mean(), 0.01)
        self.assertGreater((res.uncertain_mask & wall).sum(), wall.sum() * 0.7)

    def test_all_flat_background_marks_unreliable_and_uncertain(self) -> None:
        imgs, _ = _synthetic_frames(6, all_flat=True)
        res = estimate_wrist_mask(imgs)
        self.assertFalse(res.stats["reliable"])
        self.assertEqual(res.stats["reason"], "insufficient_background_variation")
        self.assertEqual(res.raw_mask.sum(), 0)
        self.assertGreater(res.uncertain_mask.mean(), 0.99)

    def test_cli_reads_folder_and_saves_mask(self) -> None:
        imgs, gt = _synthetic_frames(6, bright_delta=0.08, noise_sigma=3.0, seed=5)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos = root / "photos"
            photos.mkdir()
            for i, im in enumerate(imgs):
                cv2.imwrite(str(photos / f"pose_{i:02d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            out_mask = root / "out" / "wrist.png"
            out_stats = root / "out" / "stats.json"
            rc = wrist_mask_main([str(photos), "--out", str(out_mask), "--stats-json", str(out_stats)])
            self.assertEqual(rc, 0)
            loaded = load_wrist_mask(out_mask)
            self.assertEqual(loaded.shape, gt.shape)
            self.assertGreaterEqual((loaded & gt).sum() / gt.sum(), 0.99)
            stats = json.loads(out_stats.read_text(encoding="utf-8"))
            self.assertTrue(stats["reliable"])


class LineFlowHiddenCacheTests(unittest.TestCase):
    def _make_line(self, cache_path: Path, seg_value) -> flow_line.LineFlow:
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        line._hidden = None
        line.wrist = {
            "eye": [2.5, 73.4, 6.6],
            "target": [2.5, 9.8, -129.3],
            "up": [0, 0, 1],
            "hfov": 66,
            "resolution": [2592, 1944],
        }
        line.wrist_mask_path = lambda: cache_path
        arm2 = SimpleNamespace(gripper=Mock(), wait=Mock())
        shot = {"rgb": np.zeros((486, 648, 3), dtype=np.uint8)}
        if seg_value is not None:
            shot["seg"] = seg_value
        line.cell = SimpleNamespace(arms={"arm2": arm2}, shoot=Mock(return_value=shot))
        return line

    def test_hidden_loads_saved_mask_without_shooting_or_moving(self) -> None:
        with TemporaryDirectory() as tmp, patch.object(flow_line, "save"), patch.object(flow_line, "log"):
            cache = Path(tmp) / "mask.png"
            expected = np.zeros((486, 648), dtype=bool)
            expected[:100, 100:500] = True
            save_wrist_mask(cache, expected)
            line = self._make_line(cache, seg_value=None)
            got = line.hidden()
            np.testing.assert_array_equal(got, expected)
            line.cell.shoot.assert_not_called()
            line.cell.arms["arm2"].gripper.assert_not_called()

    def test_hidden_computes_from_seg_and_saves_cache(self) -> None:
        with TemporaryDirectory() as tmp, patch.object(flow_line, "save"), patch.object(flow_line, "log"):
            cache = Path(tmp) / "mask.png"
            ids = np.zeros((486, 648), dtype=np.uint32)
            ids[:90, 120:520] = 7
            labels = {7: "/World/arm2/gripper_link/Mesh"}
            line = self._make_line(cache, seg_value=(ids, labels))
            got = line.hidden()
            self.assertTrue(cache.exists())
            np.testing.assert_array_equal(load_wrist_mask(cache), got)

    def test_hidden_without_cache_or_seg_raises_actionable_error(self) -> None:
        with TemporaryDirectory() as tmp, patch.object(flow_line, "save"), patch.object(flow_line, "log"):
            cache = Path(tmp) / "missing_mask.png"
            line = self._make_line(cache, seg_value=None)
            with self.assertRaisesRegex(RuntimeError, "real\\.wrist_mask"):
                line.hidden()

    def test_mock_cell_multi_pose_mask_meets_coverage_and_area_target(self) -> None:
        if not (FIXTURES / "so101_new_calib.urdf").exists():
            self.skipTest("SO101 테스트 픽스처가 없습니다")
        from sim_isaac.config import load_config
        from sim_isaac.mock_cell import MockCell

        poses_deg = [
            [-90, -25, 25, 60, 0],
            [-40, -15, 35, 50, -30],
            [-10, -20, 45, 55, 20],
            [20, -10, 40, 45, -45],
            [45, -25, 50, 40, 45],
            [15, 5, 20, 65, -20],
            [-30, 10, 15, 70, 35],
            [60, -15, 30, 55, -60],
        ]
        with patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}):
            cfg = load_config("workcell_line.yaml")
            cell = MockCell(cfg)
            arm = cell.arms["arm2"]
            arm.gripper(flow_line.CLOSED, 0.4)
            arm.wait(0.3)
            imgs, gt = [], None
            for deg in poses_deg:
                q = np.clip(np.radians(deg), arm.kin.lower + 0.05, arm.kin.upper - 0.05)
                arm.move(q, 1.0)
                arm.gripper(flow_line.CLOSED, 0.1)
                sh = cell.shoot("wrist", segment=True, res=(648, 486))
                imgs.append(sh["rgb"])
                if gt is None:
                    ids, labels = sh["seg"]
                    gt = np.isin(ids, [k for k, v in labels.items() if "/arm2/" in v and ("gripper_link" in v or "moving_jaw" in v)])
        res = estimate_wrist_mask(imgs)
        self.assertTrue(res.stats["reliable"], res.stats)
        self.assertGreaterEqual((res.mask & gt).sum() / gt.sum(), 0.99)
        self.assertLessEqual(res.mask.sum() / gt.sum(), 1.5)


if __name__ == "__main__":
    unittest.main()
