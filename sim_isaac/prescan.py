"""Arm 2가 움직이기 전에 고정 카메라(+45도 거울)로 윗면과 가까운 옆면(+y) 바코드를 먼저 읽는 순수 모듈.

장비·Isaac Sim에 묶이지 않고 numpy, OpenCV, box_model, cell_logic만 쓴다.
입력: 영상, 영역(윗면 영역, 거울 영역), 상자 자세(Box)
출력: {면 이름: PrescanFaceResult(바코드 또는 None, 화질 충족 여부, 막대당 픽셀)}
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from box_model import FACES, MODULE_MM, barcode_scale
from cell_logic import Box, camera_view, face_frame, project

DEFAULT_MIN_PX_PER_BAR = 2.0
DEFAULT_MAX_ANGLE = 65.0

_DETECTOR = cv2.barcode.BarcodeDetector()


@dataclass(frozen=True)
class PrescanROI:
    """사전 스캔 영역 설정.

    bbox: (x0, y0, x1, y1) 픽셀 사각형. None이면 전체 영상 또는 cam 투영을 사용한다.
    flip_x: 거울 상처럼 좌우가 뒤집힌 영역이면 True. 판독 전에 좌우를 뒤집는다.
    cam: 선택적 카메라 모델 dict(eye, look, up, hfov, res). 주어지면 camera_view로 막대당 픽셀과
         시야 포함 여부를 계산하고 정면 투영(flatten)으로 판독한다.
    image: 별도 카메라(예: 시뮬레이션 가상 거울 카메라)의 RGB 영상. None이면 run_prescan의 공통 image를 쓴다.
    px_per_bar: cam이 없을 때 외부에서 계산해 넘기는 막대당 픽셀. None이면 화질 충분으로 간주한다.
    angle: cam이 없을 때 면을 비스듬히 보는 각(도).
    """

    bbox: tuple[int, int, int, int] | None = None
    flip_x: bool = False
    cam: dict | None = None
    image: np.ndarray | None = None
    px_per_bar: float | None = None
    angle: float = 0.0


@dataclass(frozen=True)
class PrescanFaceResult:
    """면 하나의 사전 스캔 판독 결과."""

    face: str
    code: str | None
    reliable: bool
    px_per_bar: float
    angle: float
    source: str  # "top" 또는 "mirror"


def valid_ean13(text: str) -> bool:
    """EAN-13 형식과 체크 숫자를 확인한다 (flow.valid_ean13과 같은 식)."""
    return (
        len(text) == 13
        and text.isdigit()
        and (10 - sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(text[:12])) % 10) % 10 == int(text[12])
    )


def decode_all_ean13(rgb: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """기존 flow.decode / LineFlow._decode_all_barcodes 방식(scales 1, 2, 0.5, EAN-13 체크 숫자)으로 모든 바코드를 읽는다."""
    found: list[tuple[str, np.ndarray]] = []
    if rgb is None or rgb.size == 0:
        return found
    for scale in (1, 2, 0.5):
        if scale == 1:
            x = rgb
        else:
            h, w = rgb.shape[:2]
            if int(h * scale) < 8 or int(w * scale) < 8:
                continue
            x = cv2.resize(
                rgb,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
            )
        bgr = cv2.cvtColor(x, cv2.COLOR_RGB2BGR) if x.ndim == 3 else x
        _, texts, kinds, pts = _DETECTOR.detectAndDecodeWithType(bgr)
        if not texts:
            continue
        for idx, (text, kind) in enumerate(zip(texts, kinds or ())):
            if kind != "EAN_13" or not valid_ean13(text):
                continue
            quad = np.asarray(pts[idx], float) / scale if pts is not None and idx < len(pts) else np.zeros((4, 2))
            center = quad.mean(axis=0)
            if any(t == text and np.linalg.norm(q.mean(axis=0) - center) < 30.0 for t, q in found):
                continue
            found.append((text, quad))
    return found


def decode_ean13(images: list[np.ndarray]) -> str | None:
    """영상 목록에서 첫 번째 유효한 EAN-13 바코드를 읽는다 (flow.decode와 같은 규칙)."""
    for im in images:
        hits = decode_all_ean13(im)
        if hits:
            return hits[0][0]
    return None


def face_toward(box: Box, direction) -> str:
    """작업 셀의 direction을 가장 똑바로 보는 박스 면 이름."""
    d = np.asarray(direction, float)
    return max(FACES, key=lambda f: float((box.rot @ np.cross(*FACES[f])) @ d))


def flatten_face_rgb(rgb: np.ndarray, cam: dict, center, u, v, size_uv, px_per_mm: int = 8) -> np.ndarray:
    """알고 있는 면의 자세로 카메라 영상의 그 면을 정면으로 편다 (flow.flatten_face와 같은 식)."""
    w, h = size_uv[0] / 2.0 + 6.0, size_uv[1] / 2.0 + 6.0
    corners = np.array([
        center - u * w - v * h,
        center + u * w - v * h,
        center + u * w + v * h,
        center - u * w + v * h,
    ])
    src = project(cam["eye"], cam["look"], cam["up"], corners, cam["hfov"], cam["res"]).astype(np.float32)
    W, H = max(8, int(2 * w * px_per_mm)), max(8, int(2 * h * px_per_mm))
    dst = np.float32([[0, H], [W, H], [W, 0], [0, 0]])
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_CUBIC)


def _as_roi(region: dict | PrescanROI) -> PrescanROI:
    if isinstance(region, PrescanROI):
        return region
    return PrescanROI(
        bbox=tuple(region["bbox"]) if region.get("bbox") is not None else None,
        flip_x=bool(region.get("flip_x", False)),
        cam=region.get("cam"),
        image=region.get("image"),
        px_per_bar=region.get("px_per_bar"),
        angle=float(region.get("angle", 0.0)),
    )


def _crop_bbox(img: np.ndarray, bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    if bbox is None:
        return img
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in bbox)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 0, 3), dtype=img.dtype)
    return img[y0:y1, x0:x1]


def _read_one_face(
    common_image: np.ndarray,
    box: Box,
    face: str,
    roi: PrescanROI,
    *,
    source: str,
    min_px_per_bar: float,
    bar_mm: float | None,
    max_angle: float,
) -> PrescanFaceResult:
    src = roi.image if roi.image is not None else common_image
    c, n, u, size_uv = face_frame(face, box.size)
    if bar_mm is None:
        sc = barcode_scale(size_uv[0], size_uv[1])
        eff_bar_mm = MODULE_MM * (sc if sc is not None else 1.0)
    else:
        eff_bar_mm = float(bar_mm)

    if roi.cam is not None:
        cam = roi.cam
        # 거울 영상은 카메라 투영과 맞추기 위해 전체 프레임을 좌우 뒤집어 정상 상으로 복원한다.
        rectified = cv2.flip(src, 1) if roi.flip_x else src
        world_c = box.rot @ c + box.center
        world_n = box.rot @ n
        view = camera_view(cam["eye"], cam["look"], cam["up"], world_c, world_n, cam["hfov"], cam["res"], bar_mm=eff_bar_mm)
        if view is None:
            return PrescanFaceResult(face=face, code=None, reliable=False, px_per_bar=0.0, angle=90.0, source=source)
        u_px, v_px, px_per_bar, angle, _ = view
        w_img, h_img = cam["res"]
        # 면의 네 꼭짓점이 화면 안에 들어오는지 함께 확인한다.
        v_axis = np.cross(n, u)
        wu, wv = box.rot @ u, box.rot @ v_axis
        corners = np.array([
            world_c + wu * sx * size_uv[0] / 2.0 + wv * sy * size_uv[1] / 2.0
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
        ])
        px = project(cam["eye"], cam["look"], cam["up"], corners, cam["hfov"], cam["res"])
        in_frame = bool(
            0.0 <= u_px <= w_img
            and 0.0 <= v_px <= h_img
            and px[:, 0].min() >= 0.0
            and px[:, 0].max() <= w_img
            and px[:, 1].min() >= 0.0
            and px[:, 1].max() <= h_img
        )
        reliable = in_frame and px_per_bar >= min_px_per_bar and angle <= max_angle
        candidates: list[np.ndarray] = []
        if in_frame:
            flat = flatten_face_rgb(rectified, cam, world_c, wu, wv, size_uv)
            candidates.append(flat)
            if roi.bbox is not None:
                crop = _crop_bbox(rectified, roi.bbox)
                if crop.size:
                    candidates.append(crop)
            else:
                x0 = max(0, int(math.floor(px[:, 0].min())) - 12)
                y0 = max(0, int(math.floor(px[:, 1].min())) - 12)
                x1 = min(rectified.shape[1], int(math.ceil(px[:, 0].max())) + 12)
                y1 = min(rectified.shape[0], int(math.ceil(px[:, 1].max())) + 12)
                if x1 > x0 and y1 > y0:
                    candidates.append(rectified[y0:y1, x0:x1])
        code = decode_ean13(candidates) if candidates else None
        return PrescanFaceResult(
            face=face,
            code=code,
            reliable=reliable,
            px_per_bar=float(px_per_bar),
            angle=float(angle),
            source=source,
        )

    # cam 모델 없이 영역(bbox)만으로 판독하는 경로 (실물 단일 카메라 + 거울 ROI, 합성 영상 시험)
    crop = _crop_bbox(src, roi.bbox)
    if crop.size == 0:
        return PrescanFaceResult(face=face, code=None, reliable=False, px_per_bar=0.0, angle=roi.angle, source=source)
    if roi.flip_x:
        crop = cv2.flip(crop, 1)
    if roi.px_per_bar is not None:
        px_per_bar = float(roi.px_per_bar)
        reliable = px_per_bar >= min_px_per_bar and roi.angle <= max_angle
    else:
        px_per_bar = float(min_px_per_bar)
        reliable = roi.angle <= max_angle
    code = decode_ean13([crop, np.rot90(crop)])
    return PrescanFaceResult(
        face=face,
        code=code,
        reliable=reliable,
        px_per_bar=px_per_bar,
        angle=float(roi.angle),
        source=source,
    )


def run_prescan(
    image: np.ndarray,
    box: Box,
    top_region: dict | PrescanROI,
    mirror_region: dict | PrescanROI | None = None,
    *,
    min_px_per_bar: float = DEFAULT_MIN_PX_PER_BAR,
    bar_mm: float | None = None,
    near_direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
    max_angle: float = DEFAULT_MAX_ANGLE,
) -> dict[str, PrescanFaceResult]:
    """고정 카메라 영상과 영역(윗면, 거울), 상자 자세로 윗면과 가까운 옆면(+y) 바코드를 읽는다.

    반환: {면 이름: PrescanFaceResult}
    """
    out: dict[str, PrescanFaceResult] = {}
    up_face = face_toward(box, (0.0, 0.0, 1.0))
    out[up_face] = _read_one_face(
        image,
        box,
        up_face,
        _as_roi(top_region),
        source="top",
        min_px_per_bar=min_px_per_bar,
        bar_mm=bar_mm,
        max_angle=max_angle,
    )
    if mirror_region is not None:
        near_face = face_toward(box, near_direction)
        if near_face != up_face:
            out[near_face] = _read_one_face(
                image,
                box,
                near_face,
                _as_roi(mirror_region),
                source="mirror",
                min_px_per_bar=min_px_per_bar,
                bar_mm=bar_mm,
                max_angle=max_angle,
            )
    return out


def reliable_seen(results: dict[str, PrescanFaceResult]) -> dict[str, str | None]:
    """화질 기준을 충족했거나 바코드를 실제로 읽은 면만 {면: 바코드 또는 None}으로 추린다.

    화질 미달로 못 읽은 면은 포함하지 않아 기존 손목 탐색이 이어지게 한다.
    """
    return {
        face: res.code
        for face, res in results.items()
        if res.code is not None or res.reliable
    }
