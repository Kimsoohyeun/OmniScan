"""실물 카메라 보정 도구(sim_isaac/real/calibrate_cameras.py) 끝에서 끝까지 단위 테스트.

알고 있는 카메라 모델(왜곡+잡음 포함)로 ChArUco 판을 실제 투영 렌더링한 합성 영상만 사용한다.
`/dev/video*`나 실제 OpenNI2 장치는 열지 않는다.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import warnings

import cv2
import numpy as np
from PIL import Image
import yaml

SIM_ISAAC = Path(__file__).resolve().parents[1]
if str(SIM_ISAAC) not in sys.path:
    sys.path.insert(0, str(SIM_ISAAC))

from arm_stands import stand_blocks
from config import load_config
from incline import flip_edge_y, side_guides, side_rails
from real import calibrate_cameras as cc
from real import cameras as rc


# ---- 합성 ChArUco 영상 렌더러 (물리 투영 + 렌즈 왜곡 + 센서 잡음) ----


def _a4_from_pattern() -> tuple[np.ndarray, np.ndarray]:
    """ChArUco 무늬 중심에서 본 A4 중심과 네 귀퉁이."""
    w, h = cc.A4_MM
    center = np.array([0.0, h / 2 - (cc.A4_PATTERN_TOP_MM + cc.A4_PATTERN_AREA_HEIGHT_MM / 2), 0.0])
    return center, center + np.array([[x, y, 0.0] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)])


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


def _build_board_texture(spec: cc.BoardSpec, sq_px: int = 320, margin_mm: float = 12.0) -> tuple[np.ndarray, float, float]:
    board, _ = cc.build_charuco(spec)
    bw, bh = spec.cols * sq_px, spec.rows * sq_px
    pat = board.generateImage((bw, bh), marginSize=0, borderBits=1)
    ppm = sq_px / spec.square_mm
    mpx = int(round(margin_mm * ppm))
    tex = np.full((bh + 2 * mpx, bw + 2 * mpx), 245, dtype=np.uint8)
    tex[mpx : mpx + bh, mpx : mpx + bw] = pat
    return tex, ppm, float(mpx)


def _render_board_image(
    tex_info: tuple[np.ndarray, float, float],
    res: tuple[int, int],
    k: np.ndarray,
    dist: np.ndarray,
    r_b2c: np.ndarray,
    t_b2c: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_sigma: float = 2.5,
    blur_sigma: float = 0.4,
    supersample: int = 2,
) -> np.ndarray:
    """보드(z=0) 평면을 왜곡 카메라(k, dist)로 픽셀 면적 적분(슈퍼샘플링) 투영해 RGB 영상을 만든다."""
    tex, ppm, mpx = tex_info
    w, h = res
    ss = max(1, int(supersample))
    # 각 픽셀(u, v)의 [-0.5, +0.5] 면적을 ss x ss 하위 점으로 샘플링해 평균낸다
    offs = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
    us = (np.arange(w, dtype=np.float64)[:, None] + offs[None, :]).ravel()
    vs = (np.arange(h, dtype=np.float64)[:, None] + offs[None, :]).ravel()
    u, v = np.meshgrid(us, vs)
    hs, ws = h * ss, w * ss
    pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    norm_xy = cv2.undistortPoints(pts, k, dist).reshape(hs, ws, 2)
    rays = np.concatenate([norm_xy, np.ones((hs, ws, 1), dtype=np.float64)], axis=2)

    n_c = r_b2c[:, 2]
    t_vec = np.asarray(t_b2c, dtype=np.float64).reshape(3)
    d_plane = float(n_c @ t_vec)
    denom = rays[:, :, 0] * n_c[0] + rays[:, :, 1] * n_c[1] + n_c[2]
    s = np.where(np.abs(denom) > 1e-6, d_plane / np.where(np.abs(denom) > 1e-6, denom, 1.0), -1.0)
    p_c = rays * s[:, :, None]
    diff = p_c - t_vec[None, None, :]
    xb = diff[:, :, 0] * r_b2c[0, 0] + diff[:, :, 1] * r_b2c[1, 0] + diff[:, :, 2] * r_b2c[2, 0]
    yb = diff[:, :, 0] * r_b2c[0, 1] + diff[:, :, 1] * r_b2c[1, 1] + diff[:, :, 2] * r_b2c[2, 1]

    map_x = np.where(s > 0, xb * ppm + mpx - 0.5, -10.0).astype(np.float32)
    map_y = np.where(s > 0, yb * ppm + mpx - 0.5, -10.0).astype(np.float32)
    hi = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=140)
    gray = hi if ss == 1 else cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        gray = cv2.GaussianBlur(gray, (3, 3), blur_sigma)
    if noise_sigma > 0:
        noisy = gray.astype(np.float32) + rng.normal(0.0, noise_sigma, gray.shape).astype(np.float32)
        gray = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _cam_rot_from_look_up(look: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = look / np.linalg.norm(look)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return np.column_stack([right, down, fwd])


def _rot_err_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(r1.T @ r2) - 1.0) / 2.0, -1.0, 1.0))))


class SequenceBackend:
    """미리 렌더링한 프레임 시퀀스를 순서대로 내보내는 테스트용 가짜 백엔드."""

    def __init__(self, frames: list[tuple[np.ndarray, np.ndarray | None]]) -> None:
        self.frames = frames
        self.idx = 0

    def open(self) -> dict:
        h, w = self.frames[0][0].shape[:2]
        return {"resolution": (w, h), "controls": {}}

    def read(self, depth: bool = False, timeout_s: float = 2.0) -> rc.RawFrame:
        rgb, d = self.frames[min(self.idx, len(self.frames) - 1)]
        self.idx += 1
        return rc.RawFrame(rgb=rgb.copy(), depth=d.copy() if (depth and d is not None) else None, color_order="RGB")

    def close(self) -> None:
        return None


# ---- 테스트 스위트 ----


class RealCalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        warnings.simplefilter("ignore", UserWarning)

    def test_cameras_shoot_rectify_false_returns_raw_even_when_calibrated(self) -> None:
        # 이미 보정값이 채워져 있고 해상도가 달라도 rectify=False면 원본 영상을 그대로 돌려준다
        raw = np.zeros((120, 160, 3), dtype=np.uint8)
        raw[10:20, 10:20] = (200, 100, 50)
        cfg = {
            "cameras": {
                "top": {
                    "kind": "astra",
                    "resolution": [640, 480],
                    "warmup_frames": 0,
                    "flush_frames": 0,
                    "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "dist": [-0.3, 0.1, 0.0, 0.0, 0.0]},
                }
            }
        }
        with rc.CameraManager(cfg, backends={"top": SequenceBackend([(raw, None)])}) as mgr:
            with self.assertRaises(rc.CameraError):
                mgr.shoot("top", rectify=True)
            shot = mgr.shoot("top", rectify=False)
        self.assertFalse(shot["rectified"])
        self.assertEqual(shot["res"], (160, 120))
        np.testing.assert_array_equal(shot["rgb"], raw)

    def test_board_generation_scale_bar_and_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = cc.save_board_files(["large", "small"], td, fmt="both", dpi=254)
            self.assertEqual(len(paths), 4)
            for p in paths:
                self.assertTrue(p.is_file() and p.stat().st_size > 1000)

            for name in ("large", "small"):
                spec = cc.effective_board(name)
                page = cc.render_board_page(spec, dpi=254)
                self.assertEqual(page.shape[:2], (2970, 2100))  # 254 DPI A4 = 10 px/mm
                det = cc.detect_board(page, spec)
                self.assertIsNotNone(det)
                self.assertEqual(len(det["ids"]), (spec.cols - 1) * (spec.rows - 1))

                # 하단 100mm 확인 막대의 실제 검은 픽셀 폭이 정확히 1000px(=100.0mm)인지 검증
                bar_row = page[2970 - 185, :, 0]
                dark = np.nonzero(bar_row < 50)[0]
                measured_px = int(dark[-1] - dark[0] + 1)
                self.assertEqual(measured_px, 1000)

        # 배율 보정 규칙 및 예외 확인
        scaled = cc.effective_board("large", measured_bar_mm=98.0)
        self.assertAlmostEqual(scaled.square_mm, 32.0 * 0.98, places=6)
        self.assertAlmostEqual(scaled.marker_mm, 24.0 * 0.98, places=6)
        with self.assertRaises(ValueError):
            cc.effective_board("large", measured_bar_mm=98.0, measured_square_mm=31.0)
        with self.assertRaises(ValueError):
            cc.effective_board("large", measured_bar_mm=50.0)

    def test_lens_calibration_end_to_end_with_distortion_noise_and_rectify_false(self) -> None:
        rng = np.random.default_rng(42)
        res = (640, 480)
        k_true = np.array([[615.0, 0.0, 326.0], [0.0, 612.0, 233.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.22, 0.09, 0.0015, -0.0012, -0.02], dtype=np.float64)
        spec = cc.effective_board("large")
        tex_info = _build_board_texture(spec)
        cb = spec.center_board_mm

        # 9구역 + 다양한 상하/좌우 기울기(20~35도) 18장 렌더링
        poses = [
            (-160, -100, 560, 22, -24, 8),
            (0, -105, 550, 26, 5, -6),
            (160, -100, 560, 20, 25, 10),
            (-165, 0, 540, -6, -28, -8),
            (0, 0, 520, 12, -14, 15),
            (165, 0, 540, 8, 28, 7),
            (-160, 100, 560, -24, -22, -12),
            (0, 105, 550, -28, 4, 6),
            (160, 100, 560, -22, 24, -9),
            (-110, -70, 480, 30, 18, 20),
            (110, -70, 490, 28, -20, -18),
            (-110, 70, 490, -30, 20, 14),
            (110, 70, 480, -26, -22, -16),
            (0, 0, 620, 0, 0, 0),
            (-90, 0, 470, 18, -32, 5),
            (90, 0, 470, -18, 32, -5),
            (0, -60, 460, 34, 0, 90),
            (0, 60, 460, -34, 0, -90),
        ]
        frames: list[tuple[np.ndarray, np.ndarray | None]] = []
        for cx, cy, cz, rx, ry, rz in poses:
            r_b2c = _rot_xyz(rx, ry, rz)
            t_b2c = np.array([cx, cy, cz], dtype=np.float64) - r_b2c @ cb
            img = _render_board_image(tex_info, res, k_true, dist_true, r_b2c, t_b2c, rng, noise_sigma=2.5)
            frames.append((img, None))

        # 이미 잘못된 이전 보정값이 들어 있는 cameras.yaml에서도 원본(rectify=False)으로 재보정되는지 확인
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cameras.yaml"
            shutil.copy(SIM_ISAAC / "real" / "cameras.example.yaml", cfg_path)
            cc.update_camera_yaml(
                cfg_path,
                "top",
                {
                    "resolution": [320, 240],  # 일부러 다른 해상도의 옛 보정값 배치
                    "warmup_frames": 0,
                    "flush_frames": 0,
                    "intrinsics": {"fx": 400.0, "fy": 400.0, "cx": 160.0, "cy": 120.0, "dist": [-0.5, 0.2, 0.0, 0.0, 0.0]},
                },
            )
            backend = SequenceBackend(frames)
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_code = cc.main(
                    ["lens", "top", "--config", str(cfg_path), "--board", "large", "--count", str(len(frames)), "--photos", str(Path(td) / "photos")],
                    backends={"top": backend},
                    prompt_fn=lambda _: "",
                )
            self.assertEqual(rc_code, 0, out_buf.getvalue())
            self.assertEqual(len(list((Path(td) / "photos").glob("*.png"))), len(frames))
            # 덮어쓰기 전에 이전 값이 출력되었는지 확인
            self.assertIn("이전:", out_buf.getvalue())
            self.assertIn("400.0", out_buf.getvalue())

            saved = rc.load_camera_config(cfg_path)["cameras"]["top"]
            self.assertEqual(saved["resolution"], [640, 480])
            intr = saved["intrinsics"]
            fx_err_pct = abs(intr["fx"] - k_true[0, 0]) / k_true[0, 0] * 100.0
            fy_err_pct = abs(intr["fy"] - k_true[1, 1]) / k_true[1, 1] * 100.0
            self.assertLess(fx_err_pct, 0.5, f"fx 오차 {fx_err_pct:.3f}% >= 0.5%")
            self.assertLess(fy_err_pct, 0.5, f"fy 오차 {fy_err_pct:.3f}% >= 0.5%")

    def test_lens_rejects_one_side_and_all_fronto_parallel(self) -> None:
        rng = np.random.default_rng(7)
        res = (640, 480)
        k_true = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.15, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
        spec = cc.effective_board("small")
        tex_info = _build_board_texture(spec)
        cb = spec.center_board_mm

        # 1) 왼쪽 구역에만 몰린 12장 -> 거절
        left_imgs = []
        for i in range(12):
            r_b2c = _rot_xyz(-25 + (i % 4) * 16, -22 + (i % 3) * 18, 0)
            t_b2c = np.array([-90 + (i % 3) * 15, -40 + (i % 4) * 25, 290], dtype=np.float64) - r_b2c @ cb
            left_imgs.append(_render_board_image(tex_info, res, k_true, dist_true, r_b2c, t_b2c, rng))
        res_left = cc.calibrate_lens(left_imgs, spec)
        self.assertFalse(res_left["ok"])
        self.assertTrue(any("구역" in r or "한쪽" in r for r in res_left["reasons"]), res_left["reasons"])

        # 2) 9구역 골고루지만 모두 정면(기울기 0~3도) 12장 -> 거절
        front_imgs = []
        for cx in (-110, 0, 110):
            for cy in (-80, 0, 80):
                r_b2c = _rot_xyz(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-5, 5))
                t_b2c = np.array([cx, cy, 310], dtype=np.float64) - r_b2c @ cb
                front_imgs.append(_render_board_image(tex_info, res, k_true, dist_true, r_b2c, t_b2c, rng))
        for cx in (-60, 0, 60):
            r_b2c = _rot_xyz(1.0, -1.0, 0.0)
            t_b2c = np.array([cx, 0, 280], dtype=np.float64) - r_b2c @ cb
            front_imgs.append(_render_board_image(tex_info, res, k_true, dist_true, r_b2c, t_b2c, rng))
        res_front = cc.calibrate_lens(front_imgs, spec)
        self.assertFalse(res_front["ok"])
        self.assertTrue(any("기울" in r or "정면" in r for r in res_front["reasons"]), res_front["reasons"])

    def test_fixed_pose_top_and_inspect_and_camera_model_projection(self) -> None:
        rng = np.random.default_rng(101)
        res = (640, 480)
        k_true = np.array([[560.0, 0.0, 314.0], [0.0, 562.0, 245.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.18, 0.06, 0.001, -0.001, 0.0], dtype=np.float64)
        intr = {"fx": 560.0, "fy": 562.0, "cx": 314.0, "cy": 245.0, "dist": dist_true.tolist()}

        # 케이스 A: 상부 카메라 (벨트 위 약 600mm, 약간 기운 실물 설치 가정)
        eye_top = np.array([12.5, 54.0, 592.0], dtype=np.float64)
        target_top = np.array([4.0, 62.0, 0.0], dtype=np.float64)
        up_top = np.array([0.02, 0.9998, 0.0], dtype=np.float64)
        r_c2w_top = _cam_rot_from_look_up(target_top - eye_top, up_top)
        spec_large = cc.effective_board("large")
        tex_large = _build_board_texture(spec_large)

        def shoot_from(cam_r: np.ndarray, cam_eye: np.ndarray, spec: cc.BoardSpec, tex, place: cc.BoardPlacement) -> np.ndarray:
            r_b2w, t_b2w = cc.board_to_cell_transform(spec, place)
            r_b2c = cam_r.T @ r_b2w
            t_b2c = cam_r.T @ (t_b2w - cam_eye)
            return _render_board_image(tex, res, k_true, dist_true, r_b2c, t_b2c, rng, noise_sigma=2.0)

        fit_places = [
            cc.BoardPlacement((-90.0, 0.0, 0.0), yaw_deg=0.0, facing="up"),
            cc.BoardPlacement((90.0, 15.0, 40.0), yaw_deg=15.0, facing="up"),
        ]
        check_place = cc.BoardPlacement((10.0, -10.0, 0.0), yaw_deg=-10.0, facing="up")
        fit_samples = [(shoot_from(r_c2w_top, eye_top, spec_large, tex_large, p), p) for p in fit_places]
        check_samples = [(shoot_from(r_c2w_top, eye_top, spec_large, tex_large, check_place), check_place)]

        pose_res = cc.calibrate_fixed_pose(fit_samples, check_samples, spec_large, intr)
        self.assertTrue(pose_res["ok"], pose_res["reasons"])
        est_eye = np.asarray(pose_res["pose"]["eye"], float)
        est_r = _cam_rot_from_look_up(
            np.asarray(pose_res["pose"]["target"], float) - est_eye,
            np.asarray(pose_res["pose"]["up"], float),
        )
        pos_err_mm = float(np.linalg.norm(est_eye - eye_top))
        ang_err_deg = _rot_err_deg(est_r, r_c2w_top)
        self.assertLess(pos_err_mm, 5.0, f"상부 카메라 위치 오차 {pos_err_mm:.3f}mm >= 5mm")
        self.assertLess(ang_err_deg, 0.5, f"상부 카메라 각도 오차 {ang_err_deg:.3f}도 >= 0.5도")
        # 팔이 쓰는 것은 카메라 자리가 아니라 벨트 위 좌표다. 진짜 카메라로 본 점을 구한 위치로 되짚어 비교한다
        area = np.stack(np.meshgrid([-200.0, 0.0, 200.0], [-40.0, 40.0], [0.0, 80.0]), -1).reshape(-1, 3)
        back = (area - eye_top) @ r_c2w_top @ np.asarray(pose_res["R_c2w"]).T + est_eye
        self.assertLess(float(np.linalg.norm(back - area, axis=1).max()), 2.0)
        self.assertLess(pose_res["check_max_mm"], 2.0)

        # 같은 위치를 검증으로 주면 거절되는지 확인
        with self.assertRaises(ValueError):
            cc.calibrate_fixed_pose(fit_samples, [fit_samples[0]], spec_large, intr)

        # 케이스 B: 하단 검사 카메라 (위를 올려다봄, facing="down", 거리 ~185mm)
        eye_ins = np.array([282.0, 28.5, -44.0], dtype=np.float64)
        target_ins = np.array([279.0, 31.0, 140.0], dtype=np.float64)
        r_c2w_ins = _cam_rot_from_look_up(target_ins - eye_ins, np.array([0.0, 1.0, 0.0]))
        spec_small = cc.effective_board("small")
        tex_small = _build_board_texture(spec_small)
        ins_fit = [
            cc.BoardPlacement((280.0, 30.0, 140.0), yaw_deg=0.0, facing="down"),
            cc.BoardPlacement((270.0, 22.0, 175.0), yaw_deg=12.0, facing="down"),
        ]
        ins_chk = cc.BoardPlacement((290.0, 38.0, 155.0), yaw_deg=-8.0, facing="down")
        ins_res = cc.calibrate_fixed_pose(
            [(shoot_from(r_c2w_ins, eye_ins, spec_small, tex_small, p), p) for p in ins_fit],
            [(shoot_from(r_c2w_ins, eye_ins, spec_small, tex_small, ins_chk), ins_chk)],
            spec_small,
            intr,
        )
        self.assertTrue(ins_res["ok"], ins_res["reasons"])
        ins_eye_est = np.asarray(ins_res["pose"]["eye"], float)
        ins_r_est = _cam_rot_from_look_up(
            np.asarray(ins_res["pose"]["target"], float) - ins_eye_est,
            np.asarray(ins_res["pose"]["up"], float),
        )
        self.assertLess(float(np.linalg.norm(ins_eye_est - eye_ins)), 2.0)
        self.assertLess(_rot_err_deg(ins_r_est, r_c2w_ins), 0.3)

        # 저장한 설정을 CameraManager.camera_model()로 읽어 셀의 알려진 점이 맞는 화소에 떨어지는지 확인
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cameras.yaml"
            shutil.copy(SIM_ISAAC / "real" / "cameras.example.yaml", cfg_path)
            cc.update_camera_yaml(cfg_path, "top", {"resolution": list(res), "intrinsics": intr, "pose": pose_res["pose"]})

            # 셀의 알려진 3D 점들을 진짜 왜곡 카메라로 그린 영상 준비
            known_cell_pts = np.array([
                [0.0, 0.0, 0.0],
                [-120.0, -25.0, 0.0],
                [125.0, 30.0, 40.0],
                [0.0, 120.0, 20.0],
            ], dtype=np.float64)
            pts_cam_true = (known_cell_pts - eye_top) @ r_c2w_top
            raw_px, _ = cv2.projectPoints(pts_cam_true, np.zeros(3), np.zeros(3), k_true, dist_true)
            raw_px = raw_px.reshape(-1, 2)
            raw_img = np.zeros((res[1], res[0], 3), dtype=np.uint8)
            for u, v in raw_px:
                cv2.circle(raw_img, (int(round(u)), int(round(v))), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)

            with rc.CameraManager(cfg_path, backends={"top": SequenceBackend([(raw_img, None)])}) as mgr:
                shot = mgr.shoot("top")
                model = mgr.camera_model("top")

            self.assertTrue(shot["rectified"])
            w, h = model["res"]
            f_ideal = (w / 2.0) / math.tan(math.radians(model["hfov"] / 2.0))
            r_model = _cam_rot_from_look_up(model["look"], model["up"])
            gray = shot["rgb"][:, :, 0].astype(np.float64)
            for pt in known_cell_pts:
                pc = r_model.T @ (pt - model["eye"])
                u_pred = f_ideal * (pc[0] / pc[2]) + (w - 1) / 2.0
                v_pred = f_ideal * (pc[1] / pc[2]) + (h - 1) / 2.0
                u0, v0 = int(round(u_pred)), int(round(v_pred))
                patch = gray[v0 - 6 : v0 + 7, u0 - 6 : u0 + 7]
                self.assertGreater(patch.sum(), 0.0)
                yy, xx = np.mgrid[v0 - 6 : v0 + 7, u0 - 6 : u0 + 7]
                u_obs = float((xx * patch).sum() / patch.sum())
                v_obs = float((yy * patch).sum() / patch.sum())
                self.assertLess(math.hypot(u_obs - u_pred, v_obs - v_pred), 1.5)

    def test_fixed_pose_survives_ruler_error_and_rejects_wrong_place(self) -> None:
        """판을 자로 놓으면 1mm쯤 틀린다. 그 오차가 카메라 기울기로 번지지 않아야 한다."""
        res = (640, 480)
        k_true = np.array([[554.0, 0.0, 319.5], [0.0, 554.0, 239.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.12, 0.04, 0.0, 0.0, 0.0], dtype=np.float64)
        intr = {"fx": 554.0, "fy": 554.0, "cx": 319.5, "cy": 239.5, "dist": dist_true.tolist()}
        cfg = load_config("workcell_real_setup.yaml")
        top = cfg["cameras"]["top"]
        eye = np.asarray(top["eye"], float)
        r_c2w = _cam_rot_from_look_up(np.subtract(top["target"], eye), np.asarray(top["up"], float))
        spec = cc.effective_board("large")
        tex = _build_board_texture(spec)
        places = [cc.BoardPlacement(c, y, "up") for c, y in (
            ((-118.0, -51.0, 43.0), 90.0), ((80.0, -51.0, 73.0), 90.0),
            ((-118.0, -51.0, 73.0), 87.0), ((-20.0, -51.0, 43.0), 90.0),
        )]
        page_center, page = _a4_from_pattern()
        z0 = cfg["plane_height"]
        stands = stand_blocks(cfg, "arm1") + stand_blocks(cfg, "arm2")
        guides_and_rails = side_guides(cfg["belt"], z0) + side_rails(cfg["belt"], z0)
        plate = cfg["flip_plate"]
        run = flip_edge_y(cfg) - (plate["center_xy"][1] - plate["size"][1] / 2)
        max_belt_obstacle = max(z0 + run * math.tan(math.radians(plate["incline"])),
                                *(c[2] + size[2] / 2 for c, size in guides_and_rails))
        for place in places:
            r_b2w, _ = cc.board_to_cell_transform(spec, place)
            corners = page @ r_b2w.T + place.center_mm
            # 판 전체가 가이드·강재 턱·뒤집기 받침 위, 두 합판 받침의 앞쪽에 있어야 한다.
            self.assertGreater(z0 + place.center_mm[2] - 3, max_belt_obstacle)
            self.assertGreater(min(b.y[0] for b in stands) - corners[:, 1].max(), 6)
            x, y, _ = place.center_mm
            support = np.array([[x - 65, 0], [x + 130, 0], [min(x, 10), -115]], dtype=np.float32)
            actual_center = np.asarray(place.center_mm) + r_b2w @ page_center
            self.assertGreater(cv2.pointPolygonTest(support, tuple(actual_center[:2]), True), 0)
            for index, sxy in enumerate(support):
                for sx, sy in (sxy + [dx, dy] for dx in (-10, 10) for dy in (-10, 10)):
                    local = ((np.array([sx - x, sy - y, 0.0]) @ r_b2w) - page_center)[:2]
                    self.assertTrue(np.all(np.abs(local) < (105, 148.5)), (place, local))
                    if index < 2:
                        self.assertLess(abs(sx - cfg["belt"]["center_x"]), cfg["belt"]["length"] / 2)
                        self.assertLess(abs(sy), cfg["belt"]["width"] / 2)
                    else:
                        self.assertLess(sx, plate["center_xy"][0] - plate["size"][0] / 2)
                        self.assertLess(sy, -cfg["belt"]["width"] / 2 - cfg["belt"]["side_rail_mm"][0])
            # 보정한 뒤에도 A4 네 귀퉁이가 화면 안에 남는다.
            px, _ = cv2.projectPoints((corners - eye) @ r_c2w, np.zeros(3), np.zeros(3), k_true, np.zeros(5))
            self.assertTrue(np.all((px > 2) & (px < np.array(res) - 2)), px)

        def shoot(place: cc.BoardPlacement, off, rng) -> np.ndarray:
            real = cc.BoardPlacement(tuple(np.asarray(place.center_mm) + off), place.yaw_deg + float(rng.normal(0, 0.5)), "up")
            r_b2w, t_b2w = cc.board_to_cell_transform(spec, real)
            return _render_board_image(tex, res, k_true, dist_true, r_c2w.T @ r_b2w, r_c2w.T @ (t_b2w - eye), rng, noise_sigma=2.0)

        for seed in range(3):
            rng = np.random.default_rng(seed)
            shots = [(shoot(p, rng.normal(0, 1.0, 3), rng), p) for p in places]
            for image, _ in shots:
                detected = cc.detect_board(image, spec)
                self.assertIsNotNone(detected)
                self.assertEqual(len(detected["ids"]), (spec.cols - 1) * (spec.rows - 1))
            out = cc.calibrate_fixed_pose(shots[:3], shots[3:], spec, intr)
            self.assertTrue(out["ok"], out["reasons"])
            self.assertLess(float(np.linalg.norm(np.asarray(out["pose"]["eye"]) - eye)), 6.0)
            self.assertLess(_rot_err_deg(np.asarray(out["R_c2w"]), r_c2w), 1.0)
        # 한 자리를 12mm 잘못 적으면 저장하지 않는다
        shots[1] = (shoot(places[1], np.array([0.0, 12.0, 0.0]), rng), places[1])
        self.assertFalse(cc.calibrate_fixed_pose(shots[:3], shots[3:], spec, intr)["ok"])

    def test_assist_example_keeps_the_entire_board_in_view(self) -> None:
        cfg = load_config("workcell_real_setup.yaml")
        assist = cfg["cameras"]["assist"]
        stands = stand_blocks(cfg, "arm1")
        res = tuple(n // 2 for n in assist["resolution"])
        w, h = res
        focal = w / 2 / math.tan(math.radians(assist["hfov"] / 2))
        k = np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1]], dtype=float)
        dist = np.zeros(5)
        eye = np.array(assist["eye"], float)
        r_c2w = _cam_rot_from_look_up(np.subtract(assist["target"], eye), np.array([0, 0, 1]))
        spec = cc.effective_board("large")
        texture = _build_board_texture(spec)
        _, page = _a4_from_pattern()
        rng = np.random.default_rng(13)
        shots = []
        for center, yaw in (((-118, -51, 43), 90), ((-118, -51, 73), 87), ((-145, -51, 63), 93), ((-112, -51, 53), 90)):
            place = cc.BoardPlacement(center, yaw, "up")
            r_b2w, t_b2w = cc.board_to_cell_transform(spec, place)
            world = page @ r_b2w.T + center
            self.assertGreater(min(b.y[0] for b in stands) - world[:, 1].max(), 5.8)
            corners = (world - eye) @ r_c2w
            px, _ = cv2.projectPoints(corners, np.zeros(3), np.zeros(3), k, dist)
            self.assertTrue(np.all((px > 2) & (px < np.array(res) - 2)), px)
            pixels = _render_board_image(texture, res, k, dist, r_c2w.T @ r_b2w, r_c2w.T @ (t_b2w - eye), rng, noise_sigma=2.0)
            found = cc.detect_board(pixels, spec)
            self.assertIsNotNone(found)
            self.assertEqual(len(found["ids"]), 24)
            shots.append((pixels, place))
        intr = {"fx": focal, "fy": focal, "cx": k[0, 2], "cy": k[1, 2], "dist": dist.tolist()}
        result = cc.calibrate_fixed_pose(shots[:3], shots[3:], spec, intr)
        self.assertTrue(result["ok"], result["reasons"])

    def test_live_capture_keeps_photos_and_asks_again(self) -> None:
        """장수를 채워도 조건이 남으면 더 찍고, 찍은 사진은 거절돼도 남는다. 판이 안 보이면 같은 자리를 다시 찍는다."""
        rng = np.random.default_rng(3)
        res = (640, 480)
        k_true = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        spec = cc.effective_board("large")
        tex = _build_board_texture(spec)
        r_b2c = _rot_xyz(4, -3, 0)
        front = _render_board_image(tex, res, k_true, np.zeros(5), r_b2c, np.array([0.0, 0.0, 560.0]) - r_b2c @ spec.center_board_mm, rng)
        blank = np.full((res[1], res[0], 3), 128, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            cfg_path, photos = Path(td) / "cameras.yaml", Path(td) / "photos"
            shutil.copy(SIM_ISAAC / "real" / "cameras.example.yaml", cfg_path)
            cc.update_camera_yaml(cfg_path, "top", {"warmup_frames": 0, "flush_frames": 0})
            before = cfg_path.read_text(encoding="utf-8")

            def run(argv: list[str], frames: list, answers: list[str]) -> tuple[int, str, int]:
                left, buf = list(answers), io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    code = cc.main([*argv, "--config", str(cfg_path), "--board", "large", "--photos", str(photos), "--measured-bar-mm", "100"],
                                   backends={"top": SequenceBackend([(f, np.full((res[1], res[0]), 0.56, np.float32)) for f in frames])}, prompt_fn=lambda _: left.pop(0))
                return code, buf.getvalue(), len(left)

            # 정면 사진만 3장: 장수(2)를 채워도 끝내지 않고, q로 그만두면 사진을 남기고 거절한다
            code, text, left = run(["lens", "top", "--count", "2"], [front], ["", "", "", "q"])
            self.assertEqual((code, left), (1, 0), text)
            self.assertIn("조건이 남았습니다", text)
            self.assertIn("--images", text)
            self.assertEqual(len(list(photos.glob("*.png"))), 3)
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), before)

            # 렌즈 보정이 없으면 찍기 전에 멈춘다
            pose_cmd = ["pose", "top", "--fit", "live@0,0,0,0,up", "--check", "live@80,0,0,0,up"]
            code, text, left = run(pose_cmd, [front], ["never"])
            self.assertEqual((code, left), (2, 1), text)
            self.assertIn("먼저 lens top", text)

            # 판이 안 보인 사진은 버리고 같은 자리를 다시 묻는다
            cc.update_camera_yaml(cfg_path, "top", {"resolution": list(res), "intrinsics": {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0, "dist": [0.0] * 5}})
            code, text, left = run(pose_cmd, [blank, front, front], ["", "", "q"])
            self.assertEqual((code, left), (2, 0), text)
            self.assertIn("판이 보이지 않습니다", text)
            self.assertTrue((photos / "fit1.png").exists())

            # 자리 적기를 틀리면 영어 오류 더미가 아니라 이유 한 줄로 끝난다
            code, text, _ = run(["pose", "top", "--fit", "live@0,0,가,0,up", "--check", "live@80,0,0,0,up"], [front], [])
            self.assertEqual(code, 2)
            self.assertIn("숫자가 아닙니다", text)

    def test_print_scale_98_percent_restores_true_distance(self) -> None:
        rng = np.random.default_rng(98)
        res = (640, 480)
        k_true = np.array([[580.0, 0.0, 320.0], [0.0, 580.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.15, 0.04, 0.0, 0.0, 0.0], dtype=np.float64)
        intr = {"fx": 580.0, "fy": 580.0, "cx": 320.0, "cy": 240.0, "dist": dist_true.tolist()}

        # 실제로는 98% 크기로 인쇄된 판을 촬영
        actual_spec = cc.effective_board("large", measured_bar_mm=98.0)
        tex_98 = _build_board_texture(actual_spec)
        eye_true = np.array([0.0, 60.0, 600.0], dtype=np.float64)
        r_c2w = _cam_rot_from_look_up(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))

        def shoot_98(place: cc.BoardPlacement) -> np.ndarray:
            r_b2w, t_b2w = cc.board_to_cell_transform(actual_spec, place)
            return _render_board_image(tex_98, res, k_true, dist_true, r_c2w.T @ r_b2w, r_c2w.T @ (t_b2w - eye_true), rng, noise_sigma=1.5)

        fit_p1 = cc.BoardPlacement((-75.0, 0.0, 0.0), yaw_deg=0.0, facing="up")
        fit_p2 = cc.BoardPlacement((75.0, 10.0, 35.0), yaw_deg=10.0, facing="up")
        chk_p = cc.BoardPlacement((0.0, -10.0, 0.0), yaw_deg=-8.0, facing="up")
        fit_pair = [(shoot_98(fit_p1), fit_p1), (shoot_98(fit_p2), fit_p2)]
        chk_pair = [(shoot_98(chk_p), chk_p)]

        # 배율 보정 없이(100% 가정) 계산하면 카메라 높이가 크게 틀어지는데 검증 자리에서는 거의 드러나지 않는다.
        res_unscaled = cc.calibrate_fixed_pose(fit_pair, chk_pair, cc.effective_board("large"), intr, max_check_mm=50.0)
        self.assertGreater(abs(res_unscaled["pose"]["eye"][2] - 600.0), 4.0)
        # 그래서 명령에서는 막대를 잰 값이 없으면 시작하지 않는다
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cameras.yaml"
            shutil.copy(SIM_ISAAC / "real" / "cameras.example.yaml", cfg_path)
            cc.update_camera_yaml(cfg_path, "top", {"resolution": list(res), "intrinsics": intr})
            buf = io.StringIO()
            with redirect_stderr(buf):
                code = cc.main(["pose", "top", "--config", str(cfg_path), "--board", "large", "--fit", "a.png@0,0,0", "--check", "b.png@80,0,0"])
            self.assertEqual(code, 2)
            self.assertIn("--measured-bar-mm", buf.getvalue())

        # 자로 잰 98.0mm를 넣으면 원래 거리 600mm가 2mm 안으로 복원됨
        res_scaled = cc.calibrate_fixed_pose(fit_pair, chk_pair, cc.effective_board("large", measured_bar_mm=98.0), intr)
        self.assertTrue(res_scaled["ok"], res_scaled["reasons"])
        self.assertLess(float(np.linalg.norm(np.asarray(res_scaled["pose"]["eye"]) - eye_true)), 2.0)
        self.assertLess(res_scaled["check_max_mm"], 2.0)

    def test_rgbd_depth_bias_and_noise_reported_without_modifying_config(self) -> None:
        rng = np.random.default_rng(55)
        res = (640, 480)
        k_true = np.array([[560.0, 0.0, 320.0], [0.0, 560.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.12, 0.03, 0.0, 0.0, 0.0], dtype=np.float64)
        intr = {"fx": 560.0, "fy": 560.0, "cx": 320.0, "cy": 240.0, "dist": dist_true.tolist()}
        spec = cc.effective_board("large")
        tex = _build_board_texture(spec)
        r_b2c = _rot_xyz(8.0, -6.0, 0.0)
        t_b2c = np.array([0.0, 0.0, 600.0], dtype=np.float64) - r_b2c @ spec.center_board_mm
        rgb = _render_board_image(tex, res, k_true, dist_true, r_b2c, t_b2c, rng, noise_sigma=1.5)

        # 평면 이론 깊이 + 치우침(+6.5mm) + 흔들림(2.0mm) + 일부 NaN/0 무효 화소
        w, h = res
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        norm_xy = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2), k_true, dist_true).reshape(h, w, 2)
        n_c = r_b2c[:, 2]
        z_true_mm = float(n_c @ t_b2c) / (norm_xy[:, :, 0] * n_c[0] + norm_xy[:, :, 1] * n_c[1] + n_c[2])
        depth_m = ((z_true_mm + 6.5 + rng.normal(0.0, 2.0, (h, w))) / 1000.0).astype(np.float32)
        depth_m[::11, ::11] = np.nan

        report = cc.check_rgbd_depth(rgb, depth_m, spec, intr)
        self.assertGreater(report["valid_pixels"], 500)
        self.assertAlmostEqual(report["bias_mean_mm"], 6.5, delta=1.2)
        self.assertAlmostEqual(report["std_mm"], 2.0, delta=0.4)

        # pose --depth CLI에서 깊이 치우침/흔들림을 보고하되 YAML에는 깊이 보정을 쓰지 않음 확인
        eye_true = np.array([0.0, 60.0, 600.0], dtype=np.float64)
        r_c2w = _cam_rot_from_look_up(np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]))
        p_fit = cc.BoardPlacement((0.0, 0.0, 0.0), 0.0, "up")
        p_chk = cc.BoardPlacement((80.0, 0.0, 0.0), 0.0, "up")
        r_b2w_f, t_b2w_f = cc.board_to_cell_transform(spec, p_fit)
        r_b2w_c, t_b2w_c = cc.board_to_cell_transform(spec, p_chk)
        rgb_f = _render_board_image(tex, res, k_true, dist_true, r_c2w.T @ r_b2w_f, r_c2w.T @ (t_b2w_f - eye_true), rng, noise_sigma=1.5)
        rgb_c = _render_board_image(tex, res, k_true, dist_true, r_c2w.T @ r_b2w_c, r_c2w.T @ (t_b2w_c - eye_true), rng, noise_sigma=1.5)
        depth_f = np.full((h, w), (600.0 + 4.5) / 1000.0, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cameras.yaml"
            shutil.copy(SIM_ISAAC / "real" / "cameras.example.yaml", cfg_path)
            cc.update_camera_yaml(cfg_path, "top", {"resolution": list(res), "warmup_frames": 0, "flush_frames": 0, "intrinsics": intr})
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                code = cc.main(
                    ["pose", "top", "--config", str(cfg_path), "--board", "large", "--fit", "live@0,0,0,0,up", "--check", "live@80,0,0,0,up", "--depth", "--measured-bar-mm", "100", "--photos", str(Path(td) / "photos")],
                    backends={"top": SequenceBackend([(rgb_f, depth_f), (rgb_c, depth_f)])},
                    prompt_fn=lambda _: "",
                )
            self.assertEqual(code, 0, out_buf.getvalue())
            self.assertIn("RGB-D 깊이 점검 - 수정 안 함", out_buf.getvalue())
            after_top = rc.load_camera_config(cfg_path)["cameras"]["top"]
            self.assertNotIn("depth_bias_mm", after_top)
            self.assertNotIn("depth_offset", after_top.get("astra", {}))

    def test_wrist_hand_eye_end_to_end_within_1mm_and_0_3_deg(self) -> None:
        rng = np.random.default_rng(2026)
        res = (800, 600)
        k_true = np.array([[740.0, 0.0, 404.0], [0.0, 738.0, 296.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_true = np.array([-0.16, 0.05, 0.001, -0.0008, 0.0], dtype=np.float64)
        intr = {"fx": 740.0, "fy": 738.0, "cx": 404.0, "cy": 296.0, "dist": dist_true.tolist()}

        # workcell_line.yaml의 wrist 배치([2.5, 73.4, 6.6] -> [2.5, 9.8, -129.3], up=[0,0,1]) 기준 참값
        eye_l = np.array([2.5, 73.4, 6.6], dtype=np.float64)
        target_l = np.array([2.5, 9.8, -129.3], dtype=np.float64)
        r_c2g_true = _cam_rot_from_look_up(target_l - eye_l, np.array([0.0, 0.0, 1.0]))
        x_true = cc._make_T(r_c2g_true, eye_l)

        # 벨트 위 고정 작은 판 (z=0)
        spec = cc.effective_board("small")
        tex = _build_board_texture(spec)
        r_b2w, t_b2w = cc.board_to_cell_transform(spec, cc.BoardPlacement((125.0, 0.0, 0.0), yaw_deg=0.0, facing="up"))
        z_true = cc._make_T(r_b2w, t_b2w)
        board_center_w = np.array([125.0, 0.0, 0.0], dtype=np.float64)

        # 12개의 다양한 3D 회전+이동 그리퍼 자세에서 판을 바라보며 촬영
        cam_views = [
            (125, -40, 195, 0), (155, -20, 190, 25), (95, -25, 195, -28),
            (125, 45, 190, 15), (165, 35, 185, -35), (85, 35, 185, 40),
            (145, -55, 175, 55), (105, -50, 180, -50), (135, 15, 210, 75),
            (115, -10, 175, -75), (160, -5, 195, 18), (90, 10, 195, -22),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg_path = td_path / "cameras.yaml"
            shutil.copy(SIM_ISAAC / "real" / "cameras.example.yaml", cfg_path)
            cc.update_camera_yaml(cfg_path, "wrist", {"resolution": list(res), "intrinsics": intr})

            json_samples = []
            for idx, (ex, ey, ez, roll_deg) in enumerate(cam_views):
                cam_eye = np.array([ex, ey, ez], dtype=np.float64)
                aim = board_center_w + np.array([rng.uniform(-8, 8), rng.uniform(-8, 8), 0.0])
                up_hint = _rot_xyz(0, 0, roll_deg) @ np.array([0.0, 1.0, 0.0])
                r_c2w = _cam_rot_from_look_up(aim - cam_eye, up_hint)
                t_w2c = cc._make_T(r_c2w, cam_eye)
                t_b2g = t_w2c @ cc._inv_T(x_true)  # T_base_from_gripper
                t_c_b = cc._inv_T(t_w2c) @ z_true
                img = _render_board_image(tex, res, k_true, dist_true, t_c_b[:3, :3], t_c_b[:3, 3], rng, noise_sigma=2.0)
                img_name = f"wrist_{idx:02d}.png"
                Image.fromarray(img).save(td_path / img_name)
                json_samples.append({"image": img_name, "gripper_pose": t_b2g.tolist()})

            ds_path = td_path / "wrist_dataset.json"
            ds_path.write_text(
                json.dumps({"mount": "arm2", "frame": "gripper_link", "units": "mm", "board": "small", "samples": json_samples}),
                encoding="utf-8",
            )

            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                code = cc.main(["wrist", "wrist", "--config", str(cfg_path), "--dataset", str(ds_path), "--measured-bar-mm", "100"])
            self.assertEqual(code, 0, out_buf.getvalue())

            saved = rc.load_camera_config(cfg_path)["cameras"]["wrist"]
            self.assertEqual(saved["mount"], "arm2")
            est_eye = np.asarray(saved["pose"]["eye"], float)
            est_r = _cam_rot_from_look_up(
                np.asarray(saved["pose"]["target"], float) - est_eye,
                np.asarray(saved["pose"]["up"], float),
            )
            pos_err = float(np.linalg.norm(est_eye - eye_l))
            ang_err = _rot_err_deg(est_r, r_c2g_true)
            self.assertLess(pos_err, 1.0, f"손목 위치 오차 {pos_err:.3f}mm >= 1mm")
            self.assertLess(ang_err, 0.3, f"손목 각도 오차 {ang_err:.3f}도 >= 0.3도")

            # CameraManager.camera_model("wrist")로 읽은 로컬 모델 확인
            with rc.CameraManager(cfg_path) as mgr:
                m = mgr.camera_model("wrist")
            self.assertTrue(m["rectified"])
            self.assertLess(float(np.linalg.norm(m["eye"] - eye_l)), 1.0)

            # 회전이 1축(모두 동일 방향)뿐인 퇴화 입력은 거절되는지 확인
            _, _, loaded = cc.load_wrist_dataset(ds_path)
            degenerate = [cc.WristSample(gripper_pose=loaded[0].gripper_pose, image=s.image) for s in loaded]
            deg_res = cc.calibrate_wrist_hand_eye(degenerate, spec, intr)
            self.assertFalse(deg_res["ok"])
            self.assertIn("회전 방향", deg_res["reasons"][0])

            def shaken(deg: float, mm: float) -> list:
                """관절 유격처럼 팔 자세 기록만 조금씩 틀린 자료."""
                r = np.random.default_rng(5)
                return [cc.WristSample(s.gripper_pose @ cc._make_T(cv2.Rodrigues(np.radians(r.normal(0, deg, 3)))[0], r.normal(0, mm, 3)), s.image) for s in loaded]

            # 실제 팔만큼 흔들려도 답을 내고, 그 오차는 스스로 추정한 값의 세 배 안이다
            real = cc.calibrate_wrist_hand_eye(shaken(0.3, 1.0), spec, intr)
            self.assertTrue(real["ok"], real["reasons"])
            err = float(np.linalg.norm(np.asarray(real["T_gripper_from_cam"])[:3, 3] - eye_l))
            self.assertLess(err, 3.0)
            self.assertLess(err, 3.0 * real["sigma_mm"])
            # 자세 기록이 크게 틀리면 저장하지 않는다
            self.assertFalse(cc.calibrate_wrist_hand_eye(shaken(4.0, 15.0), spec, intr)["ok"])

    def test_yaml_preserves_comments_and_other_cameras_and_shows_previous(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cameras.yaml"
            orig_path = SIM_ISAAC / "real" / "cameras.example.yaml"
            shutil.copy(orig_path, cfg_path)
            orig_cfg = rc.load_camera_config(orig_path)

            first = cc.update_camera_yaml(
                cfg_path,
                "top",
                {
                    "resolution": [640, 480],
                    "intrinsics": {"fx": 555.5, "fy": 556.0, "cx": 320.1, "cy": 240.2, "dist": [-0.1, 0.02, 0.0, 0.0, 0.0]},
                    "pose": {"eye": [1.0, 60.0, 600.0], "target": [1.0, 60.0, 0.0], "up": [0.0, 1.0, 0.0]},
                },
            )
            self.assertIsNone(first["previous"]["intrinsics"]["fx"])

            second = cc.update_camera_yaml(
                cfg_path,
                "top",
                {"pose": {"eye": [2.0, 58.0, 598.0], "target": [2.0, 58.0, 0.0], "up": [0.0, 1.0, 0.0]}},
            )
            self.assertEqual(second["previous"]["pose"]["eye"], [1.0, 60.0, 600.0])

            updated_text = cfg_path.read_text(encoding="utf-8")
            # 원본 주석과 인라인 주석이 모두 남아 있는지 확인
            self.assertIn("# 실제 카메라 설정 예시 (OmniScan 스캔 셀)", updated_text)
            self.assertIn("# [k1, k2, p1, p2, k3]", updated_text)
            self.assertIn("# 체커보드 내부 보정값", updated_text)
            self.assertIn("# 턴테이블 12방향 촬영 중 밝기 고정 필수", updated_text)

            # 다른 카메라 설정은 한 항목도 바뀌지 않았는지 확인
            after_cfg = rc.load_camera_config(cfg_path)
            for other in ("wrist", "assist", "inspect", "table"):
                self.assertEqual(after_cfg["cameras"][other], orig_cfg["cameras"][other])


if __name__ == "__main__":
    unittest.main()
