"""스캔 카메라 영상에서 박스 윗면을 편다."""

from __future__ import annotations

import math

import cv2
import numpy as np

PX_PER_MM = 8  # 편 영상의 해상도. 원본(1mm에 약 6.6픽셀)보다 조금 높게
HALF_MM = 55  # 슬롯 중심에서 펼 범위. 80x40 박스가 어떤 각도로 놓여도 들어온다


def flatten_top(image: np.ndarray, distance: float, elevation: float, hfov: float) -> np.ndarray:
    """스캔 카메라 영상(BGR)에서 박스 윗면을 바로 위에서 본 정사각형 영상으로 편다. 길이 mm, 각도 deg."""
    h, w = image.shape[:2]
    focal = w / 2 / math.tan(math.radians(hfov / 2))
    c, s = math.cos(math.radians(elevation)), math.sin(math.radians(elevation))
    eye = np.array([distance * c, 0, distance * s])  # 원점은 박스 윗면 중심
    forward, right = np.array([-c, 0, -s]), np.array([0, 1, 0])
    up = np.cross(right, forward)
    corners = [(-HALF_MM, -HALF_MM), (HALF_MM, -HALF_MM), (HALF_MM, HALF_MM), (-HALF_MM, HALF_MM)]
    src = []
    for x, y in corners:
        ray = np.array([x, y, 0]) - eye
        depth = ray @ forward
        src.append((w / 2 + focal * (ray @ right) / depth, h / 2 - focal * (ray @ up) / depth))
    dst = [((y + HALF_MM) * PX_PER_MM, (x + HALF_MM) * PX_PER_MM) for x, y in corners]
    side = 2 * HALF_MM * PX_PER_MM
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)), (side, side), flags=cv2.INTER_CUBIC)
