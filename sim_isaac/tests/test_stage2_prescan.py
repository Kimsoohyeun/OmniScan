"""Stage 2 사전 스캔(prescan) 순수 판독·거울 뒤집기 및 find_barcode 순서 논리 시험 (Isaac Sim 불필요)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from box_model import MODULE_MM, _draw_face, barcode_scale, ean13  # noqa: E402
from cell_logic import Box, camera_view, face_frame, project  # noqa: E402
from config import load_config  # noqa: E402
from prescan import (  # noqa: E402
    PrescanFaceResult,
    PrescanROI,
    decode_ean13,
    face_toward,
    reliable_seen,
    run_prescan,
    valid_ean13,
)
from stage2_logic import LOOK, run_find_barcode  # noqa: E402


def _rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _make_barcode_patch(product: int, size_mm=(80.0, 40.0), has_barcode: bool = True) -> tuple[np.ndarray, str]:
    """box_model._draw_face로 합성 바코드 면 RGB 영상을 만든다."""
    code, _ = ean13(product)
    im = _draw_face(product, size_mm[0], size_mm[1], with_barcode=has_barcode)
    return np.asarray(im.convert("RGB")), code


# 먼저 읽기는 거울을 설치할 수 없어 어느 설정에서도 켜지 않는다. 코드만 시험하도록 카메라 배치를 여기에 둔다.
PRESCAN_MIN_PX_PER_BAR = 2.0
PRESCAN_CAMERAS = {
    "prescan": {"eye": [125, 45, 460], "target": [125, 45, 20], "up": [0, 1, 0], "hfov": 27.0, "resolution": [2048, 1536]},
    "prescan_mirror": {"eye": [125, 540, -35], "target": [125, 100, -35], "up": [0, 0, 1], "hfov": 27.0, "resolution": [2048, 1536]},
}


def _prescan_cfg() -> dict:
    cfg = load_config("workcell_stage2_fast.yaml")
    return {**cfg, "cameras": {**cfg["cameras"], **PRESCAN_CAMERAS}}


def _camera_model(cfg: dict, name: str) -> dict:
    c = cfg["cameras"][name]
    z0 = cfg["plane_height"]
    eye = np.array(c["eye"], float) + [0, 0, z0]
    target = np.array(c["target"], float) + [0, 0, z0]
    look = (target - eye) / np.linalg.norm(target - eye)
    return {"eye": eye, "look": look, "up": np.asarray(c.get("up", (0, 0, 1)), float), "hfov": c["hfov"], "res": c["resolution"]}


def _render_face_into_camera(tex_rgb: np.ndarray, box: Box, face: str, cam: dict) -> np.ndarray:
    """3D 박스 면 텍스처를 cam 영상 위에 원근 투영해 합성 카메라 영상을 만든다."""
    w, h = cam["res"]
    canvas = np.full((h, w, 3), 200, dtype=np.uint8)
    c, n, u, (fw, fh) = face_frame(face, box.size)
    v = np.cross(n, u)
    wc, wu, wv = box.rot @ c + box.center, box.rot @ u, box.rot @ v
    corners = np.array([
        wc - wu * fw / 2 - wv * fh / 2,
        wc + wu * fw / 2 - wv * fh / 2,
        wc + wu * fw / 2 + wv * fh / 2,
        wc - wu * fw / 2 + wv * fh / 2,
    ])
    dst = project(cam["eye"], cam["look"], cam["up"], corners, cam["hfov"], cam["res"]).astype(np.float32)
    th, tw = tex_rgb.shape[:2]
    src = np.float32([[0, th], [tw, th], [tw, 0], [0, 0]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(tex_rgb, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 200, 200))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 1)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


class FakeStage2Cell:
    """find_barcode 순서 논리 검증용 가짜 셀 (면 배치, 3D 회전/굴림, 손목/사전스캔 판독 모사)."""

    def __init__(
        self,
        *,
        barcode_face: str | None,
        code: str = "2000000000008",
        size: tuple[float, float, float] = (80.0, 40.0, 40.0),
        prescan_reliable_top: bool = True,
        prescan_reliable_near: bool = True,
        wrist_can_see: tuple[str, ...] = ("far",),
        roll_limit_deg: float = 66.0,
        tracked: str | None = None,
        scan_can_read: bool = True,
    ) -> None:
        self.barcode_face = barcode_face
        self.code = code
        self.prescan_reliable_top = prescan_reliable_top
        self.prescan_reliable_near = prescan_reliable_near
        self.wrist_can_see = set(wrist_can_see)
        self.roll_limit_deg = roll_limit_deg
        self.tracked = tracked
        self.scan_can_read = scan_can_read
        # workcell_line.yaml 기본 자세: top=+z, side=-y(far), side2=+y(near), bottom=-z, front=+x, back=-x
        self._box = Box("pile0", 0, np.array([125.0, 0.0, 60.0 + size[2] / 2.0]), np.eye(3), size, barcode=barcode_face or "none")
        self.scan_calls = 0
        self.wrist_side_calls = 0
        self.inspect_far_calls = 0
        self.turn_around_calls = 0
        self.turn_quarter_calls = 0
        self.roll_calls = 0
        self.prescan_calls = 0
        self.first_pass: list[str | None] = []
        self.seen_flats_faces: list[str] = []
        self.stats = {"end_reads": 0, "unrollable": 0}
        self.logs: list[str] = []

    def reset_seen_flats(self, name: str) -> None:
        self.seen_flats_faces = []

    def box(self, name: str) -> Box:
        return self._box

    def placed_pose(self) -> Box:
        return self._box

    def prescan(self, name: str) -> dict[str, PrescanFaceResult]:
        self.prescan_calls += 1
        up = face_toward(self._box, (0, 0, 1))
        near = face_toward(self._box, (0, 1, 0))
        top_code = self.code if (self.prescan_reliable_top and up == self.barcode_face) else None
        near_code = self.code if (self.prescan_reliable_near and near == self.barcode_face) else None
        return {
            up: PrescanFaceResult(up, top_code, self.prescan_reliable_top, 3.3 if self.prescan_reliable_top else 1.2, 0.0, "top"),
            near: PrescanFaceResult(near, near_code, self.prescan_reliable_near, 2.7 if self.prescan_reliable_near else 1.1, 6.0, "mirror"),
        }

    def scan(self, name: str):
        self.scan_calls += 1
        up = face_toward(self._box, (0, 0, 1))
        self.seen_flats_faces.append(up)
        got = self.code if (self.scan_can_read and up == self.barcode_face) else None
        return got, np.array([1.0, 0.0, 0.0])

    def record_first_pass(self, name: str, read_code: str | None) -> None:
        self.first_pass.append(read_code)

    def inspect_far(self, name: str, code: str) -> None:
        far = face_toward(self._box, LOOK["far"])
        if far not in self.seen_flats_faces:
            self.inspect_far_calls += 1
            self.seen_flats_faces.append(far)

    def is_tracked(self, name: str) -> bool:
        return self.tracked is not None

    def tracked_code(self, name: str) -> str:
        return self.tracked or ""

    def wrist_read(self, name: str, which: str):
        face = face_toward(self._box, LOOK[which])
        if which not in self.wrist_can_see:
            return None, None, face
        self.wrist_side_calls += 1
        self.seen_flats_faces.append(face)
        got = self.code if face == self.barcode_face else None
        return got, np.zeros((16, 16, 3), dtype=np.uint8), face

    def inc_stat(self, key: str) -> None:
        self.stats[key] = self.stats.get(key, 0) + 1

    def log_stage2(self, name: str, text: str, **kw) -> None:
        self.logs.append(text)

    def turn_around(self, name: str) -> bool:
        self.turn_around_calls += 1
        self._box = Box(self._box.id, self._box.product, self._box.center, _rot_z(180.0) @ self._box.rot, self._box.size, self._box.barcode)
        return True

    def turn_quarter(self, name: str) -> bool:
        self.turn_quarter_calls += 1
        self._box = Box(self._box.id, self._box.product, self._box.center, _rot_z(90.0) @ self._box.rot, self._box.size, self._box.barcode)
        return True

    def roll_limit(self, h: float, w: float) -> float:
        return self.roll_limit_deg

    def roll_up(self, name: str, far: str) -> bool:
        # 먼 쪽(-y) 면을 자기 쪽(+y)으로 90도 굴려 위로(+z) 올린다: x축 둘레 -90도 회전 (-y -> +z, +z -> +y, +y -> -z, -z -> -y)
        self.roll_calls += 1
        self._box = Box(self._box.id, self._box.product, self._box.center, _rot_x(-90.0) @ self._box.rot, self._box.size, self._box.barcode)
        return face_toward(self._box, (0, 0, 1)) == far


class TestPrescanModule(unittest.TestCase):
    def test_valid_ean13_and_mirror_flip_synthetic(self) -> None:
        patch, code = _make_barcode_patch(0, (80.0, 40.0), has_barcode=True)
        self.assertTrue(valid_ean13(code))
        self.assertFalse(valid_ean13(code[:-1] + str((int(code[-1]) + 1) % 10)))
        self.assertEqual(decode_ean13([patch]), code)

        # 거울 상(좌우 뒤집힘): 1D EAN-13 스캔라인은 OpenCV가 역방향으로도 읽을 수 있으므로,
        # 비대칭 위치의 거울 영역(왼쪽 절반에만 바코드)으로 flip_x가 실제로 좌우 반전 뒤 영역을 읽는지 확인한다
        h_p, w_p = patch.shape[:2]
        wide = np.full((h_p + 40, w_p * 2 + 80, 3), 230, dtype=np.uint8)
        wide[20 : 20 + h_p, 20 : 20 + w_p] = patch  # 정상 상에서는 왼쪽 영역
        mirrored_wide = cv2.flip(wide, 1)  # 거울 상에서는 오른쪽으로 뒤집힘
        box = Box("b0", 0, np.array([125.0, 0.0, 80.0]), np.eye(3), (80.0, 40.0, 40.0))
        blank = np.full_like(patch, 230)
        left_bbox = (10, 10, w_p + 30, h_p + 30)

        # 거울 상의 오른쪽 영역을 잘라 flip_x=True로 뒤집으면 바코드가 정상 방향으로 복원되어 읽힌다
        right_bbox = (wide.shape[1] - (w_p + 30), 10, wide.shape[1] - 10, h_p + 30)
        res_wrong_side = run_prescan(
            blank, box,
            PrescanROI(px_per_bar=3.3),
            PrescanROI(bbox=left_bbox, flip_x=False, image=mirrored_wide, px_per_bar=2.7),
        )
        self.assertIsNone(res_wrong_side["side"].code)

        res_flip = run_prescan(
            blank, box,
            PrescanROI(px_per_bar=3.3),
            PrescanROI(bbox=right_bbox, flip_x=True, image=mirrored_wide, px_per_bar=2.7),
        )
        self.assertEqual(res_flip["side"].code, code)
        self.assertTrue(res_flip["side"].reliable)
        self.assertIsNone(res_flip["top"].code)
        self.assertTrue(res_flip["top"].reliable)

    def test_single_frame_two_regions_top_and_mirror(self) -> None:
        top_tex, code_top = _make_barcode_patch(1, (80.0, 40.0), has_barcode=True)
        near_tex, code_near = _make_barcode_patch(2, (80.0, 40.0), has_barcode=True)
        near_mirrored = cv2.flip(near_tex, 1)
        th, tw = top_tex.shape[:2]
        frame = np.full((th * 2 + 80, tw + 80, 3), 220, dtype=np.uint8)
        # 위쪽: 거울 영역(좌우 뒤집힘), 아래쪽: 윗면 영역
        frame[20 : 20 + th, 40 : 40 + tw] = near_mirrored
        frame[th + 50 : 2 * th + 50, 40 : 40 + tw] = top_tex
        box = Box("b1", 1, np.array([125.0, 0.0, 80.0]), np.eye(3), (80.0, 40.0, 40.0))

        results = run_prescan(
            frame,
            box,
            top_region={"bbox": (30, th + 40, tw + 50, 2 * th + 60), "flip_x": False, "px_per_bar": 3.3},
            mirror_region={"bbox": (30, 10, tw + 50, th + 30), "flip_x": True, "px_per_bar": 2.7},
        )
        self.assertEqual(results["top"].code, code_top)
        self.assertEqual(results["side"].code, code_near)

    def test_low_resolution_excluded_from_reliable_seen(self) -> None:
        blank = np.full((200, 300, 3), 220, dtype=np.uint8)
        box = Box("b2", 0, np.array([125.0, 0.0, 80.0]), np.eye(3), (80.0, 40.0, 40.0))
        results = run_prescan(
            blank,
            box,
            top_region=PrescanROI(px_per_bar=3.2),
            mirror_region=PrescanROI(flip_x=True, px_per_bar=1.4),
            min_px_per_bar=2.0,
        )
        seen = reliable_seen(results)
        self.assertIn("top", seen)
        self.assertIsNone(seen["top"])
        self.assertNotIn("side", seen)  # 화질 미달로 못 읽은 면은 보지 않은 것으로 남긴다

    def test_virtual_mirror_camera_projection_and_flip(self) -> None:
        cfg = _prescan_cfg()
        z0 = cfg["plane_height"]
        sx, sy = cfg["scan_slot_xy"]
        box = Box("b3", 3, np.array([sx, sy, z0 + 20.0]), np.eye(3), (80.0, 40.0, 40.0))
        top_cam = _camera_model(cfg, "prescan")
        mirror_cam = _camera_model(cfg, "prescan_mirror")
        top_tex, _ = _make_barcode_patch(3, (80.0, 40.0), has_barcode=False)
        near_tex, code = _make_barcode_patch(3, (80.0, 40.0), has_barcode=True)

        top_rgb = _render_face_into_camera(top_tex, box, "top", top_cam)
        raw_mirror = _render_face_into_camera(near_tex, box, "side", mirror_cam)
        # 시뮬레이션과 동일하게 가상 거울 영상을 좌우 뒤집어 저장한 뒤 prescan에 전달
        mirrored_rgb = np.ascontiguousarray(raw_mirror[:, ::-1])

        results = run_prescan(
            top_rgb,
            box,
            PrescanROI(flip_x=False, cam=top_cam),
            PrescanROI(flip_x=True, cam=mirror_cam, image=mirrored_rgb),
            min_px_per_bar=2.0,
        )
        self.assertTrue(results["top"].reliable)
        self.assertIsNone(results["top"].code)
        self.assertTrue(results["side"].reliable)
        self.assertGreaterEqual(results["side"].px_per_bar, 2.5)
        # 상자가 중심에서 살짝(+35mm) 치우쳐 있을 때 flip_x=False면 투영 좌표가 반대로 틀어져 못 읽고, flip_x=True면 읽는다
        shifted_box = Box("b3s", 3, np.array([sx + 35.0, sy, z0 + 20.0]), np.eye(3), (50.0, 40.0, 40.0))
        small_tex, code_s = _make_barcode_patch(3, (50.0, 40.0), has_barcode=True)
        raw_shift = _render_face_into_camera(small_tex, shifted_box, "side", mirror_cam)
        mir_shift = np.ascontiguousarray(raw_shift[:, ::-1])
        res_no_flip = run_prescan(
            top_rgb, shifted_box, PrescanROI(flip_x=False, cam=top_cam),
            PrescanROI(flip_x=False, cam=mirror_cam, image=mir_shift), min_px_per_bar=2.0,
        )
        res_with_flip = run_prescan(
            top_rgb, shifted_box, PrescanROI(flip_x=False, cam=top_cam),
            PrescanROI(flip_x=True, cam=mirror_cam, image=mir_shift), min_px_per_bar=2.0,
        )
        self.assertIsNone(res_no_flip["side"].code)
        self.assertEqual(res_with_flip["side"].code, code_s)


class TestFindBarcodeWithPrescan(unittest.TestCase):
    def test_all_six_faces_and_none_compare_prescan_off_vs_on(self) -> None:
        # 기본 자세(eye): top=+z, side=-y(far), side2=+y(near), bottom=-z, front=+x(끝면), back=-x(끝면)
        for face in ("top", "side", "side2", "bottom", "front", "back", None):
            with self.subTest(barcode_face=face):
                off = FakeStage2Cell(barcode_face=face)
                on = FakeStage2Cell(barcode_face=face)
                c_off, f_off, _, top_off = run_find_barcode(off, "pile0", prescan_enabled=False)
                c_on, f_on, _, top_on = run_find_barcode(on, "pile0", prescan_enabled=True)

                # 최종 판정 입력(바코드, 윗면 여부, 외관 특징)은 항상 동일해야 한다
                self.assertEqual(c_on, c_off)
                self.assertEqual(top_on, top_off)
                self.assertIsNotNone(f_on)
                self.assertIsNotNone(f_off)
                # 초기 윗면 사진은 파손 검사·외관 특징 의존을 위해 계속 찍는다
                self.assertIn("top", on.seen_flats_faces)

                if face == "top":
                    # 윗면에서 이미 읽었으면 옆면 탐색/돌리기/굴리기 없이 외관·파손용 1장(+inspect_far)만
                    self.assertEqual(on.wrist_side_calls, 0)
                    self.assertEqual(on.turn_around_calls, 0)
                    self.assertEqual(on.roll_calls, 0)
                    self.assertEqual(on.scan_calls, 1)
                elif face == "side2":  # far(-y)
                    self.assertEqual(on.turn_around_calls, 0)
                    self.assertEqual(on.roll_calls, 1)
                    self.assertEqual(on.wrist_side_calls, 1)
                elif face == "side":  # near(+y)
                    # prescan이 가까운 옆면에서 바로 읽어 옆면 손목 촬영(far 2회)을 전부 생략
                    self.assertEqual(off.wrist_side_calls, 2)
                    self.assertEqual(on.wrist_side_calls, 0)
                    self.assertEqual(on.turn_around_calls, 1)  # 굴리려면 먼 쪽으로 보내야 하므로 1회
                    self.assertEqual(on.roll_calls, 1)
                    self.assertEqual(on.scan_calls, 2)  # 초기 윗면(파손) + 최종 윗면(외관·파손)
                elif face == "bottom":
                    # 가까운 옆면을 이미 봤으므로 확인용 180도 돌리기를 하지 않고 바로 굴린다
                    self.assertEqual(off.turn_around_calls, 1)
                    self.assertEqual(on.turn_around_calls, 0)
                    self.assertLess(on.scan_calls + on.wrist_side_calls, off.scan_calls + off.wrist_side_calls)
                    self.assertEqual(on.roll_calls, 2)
                else:  # front, back, None
                    self.assertEqual(off.turn_around_calls, 1)
                    self.assertEqual(on.turn_around_calls, 0)
                    self.assertLess(on.scan_calls + on.wrist_side_calls, off.scan_calls + off.wrist_side_calls)

    def test_low_quality_prescan_falls_back_to_existing_search(self) -> None:
        # 거울 화질 미달이면 가까운 옆면을 보지 않은 것으로 남겨 기존처럼 180도 돌려 확인한다
        for face in ("side", "bottom"):
            with self.subTest(barcode_face=face):
                off = FakeStage2Cell(barcode_face=face)
                low_q = FakeStage2Cell(barcode_face=face, prescan_reliable_near=False)
                c_off, _, _, top_off = run_find_barcode(off, "pile0", prescan_enabled=False)
                c_low, _, _, top_low = run_find_barcode(low_q, "pile0", prescan_enabled=True)
                self.assertEqual(c_low, c_off)
                self.assertEqual(top_low, top_off)
                self.assertEqual(low_q.turn_around_calls, off.turn_around_calls)
                self.assertEqual(low_q.wrist_side_calls, off.wrist_side_calls)

    def test_prescan_top_hit_still_succeeds_if_wrist_barcode_decode_misses(self) -> None:
        cell = FakeStage2Cell(barcode_face="top", scan_can_read=False)
        code, feature, _, on_top = run_find_barcode(cell, "pile0", prescan_enabled=True)
        self.assertEqual(code, cell.code)
        self.assertTrue(on_top)
        self.assertIsNotNone(feature)
        self.assertEqual(cell.scan_calls, 1)
        self.assertEqual(cell.wrist_side_calls, 0)

    def test_cube_end_face_and_unrollable_flat_box(self) -> None:
        # rot_z(+90) 후 back(-x)은 -y(far)로 가므로 180도 돌리기 없이 바로 읽어 올린다
        cube = FakeStage2Cell(barcode_face="back", size=(40.0, 40.0, 40.0))
        code, _, _, on_top = run_find_barcode(cube, "pile0", prescan_enabled=True)
        self.assertEqual(code, cube.code)
        self.assertTrue(on_top)
        self.assertEqual(cube.turn_around_calls, 0)
        self.assertEqual(cube.turn_quarter_calls, 1)

        flat = FakeStage2Cell(barcode_face="side", size=(60.0, 40.0, 25.0), roll_limit_deg=57.0)
        code_f, feat_f, _, on_top_f = run_find_barcode(flat, "pile0", prescan_enabled=True)
        self.assertEqual(code_f, flat.code)
        self.assertFalse(on_top_f)
        self.assertIsNotNone(feat_f)
        self.assertEqual(flat.roll_calls, 0)


class TestStage2FastConfigAndOptics(unittest.TestCase):
    def test_config_defaults_and_fast_override(self) -> None:
        base_cfg = load_config("workcell_line.yaml")
        fast_cfg = load_config("workcell_stage2_fast.yaml")
        self.assertFalse((base_cfg.get("stage2") or {}).get("one_grip", False))
        self.assertFalse((base_cfg.get("stage2") or {}).get("prescan", False))
        self.assertTrue(fast_cfg["stage2"]["one_grip"])
        # 거울을 설치할 수 없으므로 먼저 읽기는 꺼져 있고 전용 카메라도 없다
        self.assertFalse(fast_cfg["stage2"]["prescan"])
        self.assertEqual(set(fast_cfg["cameras"]), {"top", "wrist", "table", "assist", "inspect"})

    def test_all_box_types_meet_px_per_bar_with_prescan_cameras(self) -> None:
        cfg = _prescan_cfg()
        z0 = cfg["plane_height"]
        sx, sy = cfg["scan_slot_xy"]
        top_cam = _camera_model(cfg, "prescan")
        mirror_cam = _camera_model(cfg, "prescan_mirror")
        min_px = PRESCAN_MIN_PX_PER_BAR

        for btype, (L, W, H) in cfg["box_types"].items():
            sc = barcode_scale(W, H) or 1.0
            bar_mm = MODULE_MM * sc
            tv = camera_view(top_cam["eye"], top_cam["look"], top_cam["up"], [sx, sy, z0 + H], [0, 0, 1], top_cam["hfov"], top_cam["res"], bar_mm)
            nv = camera_view(mirror_cam["eye"], mirror_cam["look"], mirror_cam["up"], [sx, sy + W / 2, z0 + H / 2], [0, 1, 0], mirror_cam["hfov"], mirror_cam["res"], bar_mm)
            self.assertIsNotNone(tv, f"{btype} top out of view")
            self.assertIsNotNone(nv, f"{btype} near out of view")
            self.assertGreaterEqual(tv[2], min_px, f"{btype} top px_per_bar={tv[2]:.2f}")
            self.assertGreaterEqual(nv[2], min_px, f"{btype} near px_per_bar={nv[2]:.2f}")


if __name__ == "__main__":
    unittest.main()
