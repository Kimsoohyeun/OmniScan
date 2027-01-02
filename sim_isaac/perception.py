"""상부 RGB-D 카메라로 박스를 찾는다: 분할 마스크(seg_train.py의 모델 또는 정답) + 깊이 → 박스마다 위치, 방향, 크기, 층, 종류.
Isaac Sim 없이 numpy와 OpenCV만 쓴다. 지금 흐름(flow_line.py)이 쓰는 정답 박스 자세를 대신할 인지 단계다.

실행: python sim_isaac/perception.py                 (정답 마스크로 깊이 계산만 시험)
      python sim_isaac/perception.py --model         (학습한 분할 모델로 끝까지 시험)
결과: 검증 장면에서 정답 자세와의 차이 (위치, 방향, 층, 종류 맞춤)

계산
  1. 마스크 안의 깊이 픽셀을 3차원 점으로 바꾼다 (카메라 위치와 화각은 설정값).
  2. 가장 높은 면(윗면 높이에서 4mm 안의 점)을 윗면으로 보고, 그 점들의 최소 넓이 사각형으로 윗면 가운데, 방향, 가로세로를 잰다.
     RANSAC으로 맞춘 윗면 평면이 5도 넘게 기울었고 수평 띠보다 점을 1.3배 넘게 담으면 (다른 박스에 기댄 박스) 평면 좌표로 재고,
     박스 가운데를 법선 방향으로 높이의 반만큼 내린다.
  3. 종류: 박스 종류 표(box_types)의 모든 종류와 눕는 방향 중 윗면 가로세로와 높이가 가장 잘 맞는 것.
     높이는 윗면 높이 그대로(1층)이거나, 아래에 다른 박스가 있으면 그 박스의 윗면 높이를 뺀 것(2층)으로 본다.
     아래 박스를 분할하지 못한 경우에는 마스크 주위에 드러난 수평면의 깊이도 후보로 쓴다.
  4. 깊이에는 Astra S를 흉내 낸 잡음(거리 제곱에 비례하는 표준편차, 모서리 근처 빈 픽셀)을 얹어 시험한다.

가정
  - 카메라 위치와 방향은 설정값 그대로다. 실물에서는 벨트 위 표식으로 보정해야 한다
  - 박스 종류 표 안의 크기만 알아본다. 표에 없는 크기는 가장 가까운 것으로 잘못 붙는다 (신상품의 크기는 등록 때 잰다)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from incline import input_area

HERE = Path(__file__).resolve().parent
TOP_BAND = 4.0  # 윗면으로 볼 높이 폭 (mm)
PLANE_TOL = 3.0  # 윗면 평면에서 이만큼 안의 점을 윗면으로 본다 (mm). Astra S 잡음은 600mm에서 표준편차 약 2mm
TOP_HALF = 6.0  # 가운데값으로 윗면을 잴 때 윗면으로 볼 위아래 폭 (mm). 600mm에서 잡음 표준편차 2.2mm의 약 3배
TILT_MIN = 5.0  # 윗면 평면이 이보다 더 기울면 기운 박스로 계산한다 (도)
TILTED_MORE = 1.3  # 기운 평면에 놓인 점이 수평 띠(TOP_BAND)의 점보다 이 배수 넘게 많아야 기운 박스로 본다
MIN_FACE = 22.0  # 기운 윗면의 짧은 변이 이보다 짧으면 (가장 작은 면 25mm) 옆면 조각으로 보고 쓰지 않는다

# identify의 문턱값. 저장된 Isaac 장면에서 top_median으로 잰 오차(5~95%)에서 정했다: 윗면 높이 -0.1~0.0mm,
# 가로세로 -2.8~+1.4mm(침식한 마스크와 화소 가운데 때문에 조금 작다). 높이는 받침과의 틈 1mm와 보정 뒤 남는 오차까지 넣어 넓힌다.
HEIGHT_SIGMA = 1.2  # 상자 높이로 설명되지 않는 높이 차이의 크기 (mm)
FACE_SIGMA = 1.0  # 치우침을 뺀 윗면 한 변의 오차 크기 (mm). 같은 장면에서 표준편차 0.8mm
FACE_BIAS = 1.5  # 마스크를 한 화소 깎고 화소 가운데로 재어 윗면 한 변이 작게 나오는 만큼. Isaac 장면 1,526개에서 1~99%가 0~3mm (mm)
TOP_EDGE = 2.5  # 둘레 5화소를 평균한 높이가 윗면에서 이만큼 벗어나면 비스듬히 보인 옆면이다 (mm). 평균한 잡음(0.5mm)의 5배
TILTED_SIGMA = 1.5  # 기운 윗면은 깎인 만큼과 옆면이 섞인 만큼이 비겨 치우침이 없고 더 흩어진다. 60개에서 5~95%가 -2.3~2.9mm (mm)
FIT_MAX = 3.0  # 오차 크기의 이 배수를 넘게 어긋나면 그 종류로 설명되지 않는다
FIT_MARGIN = 1.0  # 두 번째 설명이 이보다 덜 나쁘면 어느 쪽인지 모른다. 상자들의 치수 차이는 가장 작은 것이 5mm(약 3배)다
STAND_COST = 1.0  # 끝면으로 선 상자보다 누운 상자가 쌓인 것으로 먼저 본다. 자세를 고를 때만 쓰고 확실한지는 정하지 않는다
HIDE_MM, HIDE_PIXELS = 12.0, 5  # 옆 화소가 윗면보다 이만큼 높으면 가리는 물체로 본다. 깊이 잡음(2.2mm)의 5배가 넘는다

# 놓을 자리 빈자리 확인(깊이) 문턱값 근거:
# 상부 카메라는 벨트 위 600mm(z0=60, eye_z=660)에 있고 640x480(hfov 60도)에서 벨트면 픽셀 크기는 약 1.08mm/px다.
# Astra S 잡음 모델은 거리 600mm에서 σ = 1.5 × (600/500)² = 2.16mm(1mm 양자화), 모서리 근처 빈 값 20%다.
# 빈 벨트에서 벨트면보다 5mm 넘게 높은 점(양자화 후 5.5mm = 2.55σ)은 픽셀당 약 0.54~0.58% 발생한다.
# 가장 큰 박스 발자국(long 150x40 + 사방 5mm 여유 → 약 6,800px)에서 빈 벨트 잡음 점은 평균 39개(최대 약 65개, ~1%)다.
# 반면 분할이 못 찾은 가장 작은 박스(tiny 40x30x25 → 약 1,024px, 모서리 20%가 비어도 800px 이상)는 발자국에 15~25%만
# 걸쳐도 150~800개 이상이 z0+5mm를 넘는다. 따라서 유효 깊이 픽셀의 3%(최소 80개) 이상이면 미검출 박스가 있는 것으로 본다.
SLOT_DEPTH_HEIGHT = 5.0  # 벨트면보다 이만큼(mm) 넘게 높으면 물체 점으로 본다
SLOT_DEPTH_MIN_PTS = 80  # 최소 점 개수 (작은 박스 발자국에서 잡음 오검출 차단)
SLOT_DEPTH_FRAC = 0.03   # 발자국 유효 깊이 픽셀 대비 비율 문턱 (공간 필터 적용 전 기준)
SLOT_DEPTH_MARGIN = 5.0  # 놓을 박스 발자국 사방에 더하는 여유 (mm, LINE_GAP_TIGHT=10mm의 절반)


def camera(cfg: dict, name: str = "top") -> dict:
    """설정의 고정 카메라. 실물 재생은 정합 영상의 내부 보정값을 받을 수 있다."""
    c = cfg["cameras"][name]
    z0 = cfg["plane_height"]
    eye = np.array(c["eye"], float) + [0, 0, z0]
    target = np.array(c["target"], float) + [0, 0, z0]
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, np.asarray(c.get("up", (0, 0, 1)), float))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    w, h = c["resolution"]
    if "intrinsics" in c:
        intrinsic = c["intrinsics"]
        if not isinstance(intrinsic, dict) or intrinsic.keys() != {"fx", "fy", "cx", "cy"}:
            raise ValueError("intrinsics에는 fx, fy, cx, cy를 픽셀 단위로 지정하세요.")
        try:
            fx, fy, cx, cy = (float(intrinsic[k]) for k in ("fx", "fy", "cx", "cy"))
        except (TypeError, ValueError) as exc:
            raise ValueError("카메라 내부 보정값은 숫자로 지정하세요.") from exc
        if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
            raise ValueError("카메라 내부 보정값은 유한해야 하며 초점거리는 양수여야 합니다.")
        # OpenCV의 정수 픽셀 중심을 기존 영상 경계 기준 좌표로 옮긴다.
        cx, cy = cx + 0.5, cy + 0.5
    else:
        fx = fy = (w / 2) / math.tan(math.radians(c["hfov"] / 2))
        cx, cy = w / 2, h / 2
    return {"eye": eye, "R": np.stack([right, down, fwd]), "fx": fx, "fy": fy,
            "cx": cx, "cy": cy, "res": (w, h)}


def to_world(cam: dict, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """마스크 안의 픽셀을 월드 좌표 점으로 (mm). depth는 영상 평면까지의 거리 (mm)."""
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(float)
    pc = np.stack([(u + 0.5 - cam["cx"]) / cam["fx"] * z, (v + 0.5 - cam["cy"]) / cam["fy"] * z, z], 1)
    return pc @ cam["R"] + cam["eye"]


def project(cam: dict, pts: np.ndarray) -> np.ndarray:
    pc = (np.asarray(pts, float) - cam["eye"]) @ cam["R"].T
    return np.stack([cam["fx"] * pc[:, 0] / pc[:, 2] + cam["cx"], cam["fy"] * pc[:, 1] / pc[:, 2] + cam["cy"]], 1)


def astra_noise(depth: np.ndarray, rng: np.random.Generator, sigma_scale: float = 1.0) -> np.ndarray:
    """Astra S 비슷한 깊이 잡음: 표준편차 = 1.5mm × (거리/500mm)², 1mm 단위로 끊음, 깊이가 크게 바뀌는 모서리 근처 20%는 빈 값(0)."""
    if not math.isfinite(sigma_scale) or sigma_scale < 0:
        raise ValueError("깊이 잡음 배율은 유한한 0 이상의 값이어야 한다")
    d = depth.astype(np.float32)
    noisy = d + rng.normal(0, 1, d.shape) * (1.5 * sigma_scale) * (d / 500) ** 2
    noisy = np.round(noisy)
    edge = cv2.morphologyEx(d, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 8
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    noisy[edge & (rng.random(d.shape) < 0.2)] = 0
    return noisy


def shapes(cfg: dict) -> list[tuple[str, tuple[float, float], float]]:
    """(종류, 윗면 가로세로(긴 것부터), 높이) 후보: 종류마다 세 방향으로 눕힌 것."""
    out = []
    for kind, (l, w, h) in cfg["box_types"].items():
        for top, height in (((l, w), h), ((l, h), w), ((w, h), l)):
            entry = (kind, tuple(sorted(top, reverse=True)), height)
            if entry not in out:
                out.append(entry)
    return out


def top_plane(pts: np.ndarray, rng: np.random.Generator, iters: int = 80, *,
              max_tilt_deg: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """기울기 한도 안에서 점을 가장 많이 담는 평면을 RANSAC으로 찾는다."""
    min_up = math.cos(math.radians(max_tilt_deg))
    best = None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n = n / np.linalg.norm(n) * (1 if n[2] >= 0 else -1)
        if n[2] < min_up:
            continue
        near = np.abs((pts - a) @ n) < PLANE_TOL
        score = (int(near.sum()), float(pts[near, 2].mean()))  # 같은 개수면 높은 면
        if best is None or score > best[0]:
            best = (score, near)
    if best is None or best[0][0] < 10:
        return None
    q = pts[best[1]]
    c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][2]
    n = n if n[2] >= 0 else -n
    if n[2] < min_up:
        return None
    return n, c, np.abs((pts - c) @ n) < PLANE_TOL


def _flat_top(cam: dict, depth: np.ndarray, mask: np.ndarray, high_z: float) -> tuple[np.ndarray, float]:
    """반듯한 윗면에 속한 점과 그 높이의 가운데값. 점은 잡음이 섞인 깊이 대신 시선이 그 높이의 평면과 만나는 자리로 옮긴다.

    카메라에서 먼 상자는 옆면도 보인다. 화소 하나로는 잡음과 옆면의 처음 몇 mm를 구별할 수 없어 둘레를 평균한 높이로 가른다."""
    pixels = mask & np.isfinite(depth) & (depth > 0)
    pts = to_world(cam, depth, pixels)
    z = high_z
    for _ in range(4):
        near = np.abs(pts[:, 2] - z) <= TOP_HALF
        if not near.any():
            return pts[near], z
        z = float(np.median(pts[near, 2]))
    height = np.zeros(depth.shape, np.float32)
    height[pixels] = pts[:, 2] - z
    weight = cv2.blur(pixels.astype(np.float32), (5, 5))[pixels]
    smooth = cv2.blur(height, (5, 5))[pixels] / weight
    flat = np.c_[pts[:, :2] - pts[near, :2].mean(axis=0), np.ones(len(pts))]
    on = near
    for _ in range(3):  # 조금 기운 윗면의 양 끝을 잃지 않게 맞춘 면에서 벗어난 만큼으로 본다
        fit = np.linalg.lstsq(flat[on], pts[on, 2] - z, rcond=None)[0]
        kept = np.abs(smooth - flat @ fit) <= TOP_EDGE
        if kept.sum() < 10:
            break
        on = kept
    z = float(np.median(pts[on, 2]))
    ray = pts[on] - cam["eye"]
    return cam["eye"] + ray * ((z - cam["eye"][2]) / ray[:, 2:]), z


def measure(cam: dict, depth: np.ndarray, mask: np.ndarray, z0: float, rng: np.random.Generator | None = None,
            *, top_median: bool = False) -> dict | None:
    """마스크 하나의 윗면 (가운데, 방향, 가로세로, 높이). 윗면이 TILT_MIN보다 기울었으면 (다른 박스에 기댄 박스)
    평면 좌표로 윗면을 재고 기울기와 법선을 함께 돌려준다.
    top_median: 반듯한 윗면의 높이를 95퍼센타일(깊이 잡음만큼 약 3mm 높다) 대신 윗면 점의 가운데값으로 잰다."""
    m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    pts = to_world(cam, depth, m if m.sum() > 20 else mask)
    if len(pts) < 15:
        return None
    top_z = float(np.percentile(pts[:, 2], 95))
    band = int((pts[:, 2] > top_z - TOP_BAND).sum())
    plane = top_plane(pts, rng if rng is not None else np.random.default_rng(0))
    # 기운 평면이 수평 띠보다 점을 확실히 더 많이 담을 때만 기운 박스로 본다. 많이 가려진 박스에서는 옆면 조각을 기운 윗면으로
    # 잡곤 했다 (검증 장면에서 반듯한 박스 19개의 종류가 틀어짐)
    if plane is not None and math.degrees(math.acos(min(1.0, plane[0][2]))) > TILT_MIN and plane[2].sum() > TILTED_MORE * band:
        n, c, on = plane
        top = pts[on]
        u = np.cross(n, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)  # 평면 안의 수평 방향
        v = np.cross(n, u)
        (cx, cy), (a, b), ang = cv2.minAreaRect(np.c_[(top - c) @ u, (top - c) @ v].astype(np.float32))
        center = c + u * cx + v * cy
        t = math.radians(ang if a >= b else ang + 90)
        long_axis = u * math.cos(t) + v * math.sin(t)
        if min(a, b) >= MIN_FACE and abs(float(center[2]) - float(np.median(top[:, 2]))) <= 5.0:
            return {"xy": center[:2], "top": (max(a, b), min(a, b)), "yaw": math.atan2(long_axis[1], long_axis[0]),
                    "top_h": float(center[2] - z0), "points": top, "normal": n, "tilt": math.degrees(math.acos(min(1.0, n[2])))}
    if top_median:
        top, top_z = _flat_top(cam, depth, m if m.sum() > 20 else mask, top_z)
    else:
        top = pts[pts[:, 2] > top_z - TOP_BAND]
    if len(top) < 10:
        return None
    (cx, cy), (a, b), ang = cv2.minAreaRect(top[:, :2].astype(np.float32))
    yaw = math.radians(ang) if a >= b else math.radians(ang + 90)
    return {"xy": np.array([cx, cy]), "top": (max(a, b), min(a, b)), "yaw": yaw, "top_h": top_z - z0, "points": top,
            "normal": np.array([0.0, 0.0, 1.0]), "tilt": 0.0}


def _support_height(cam: dict, depth: np.ndarray, mask: np.ndarray, z0: float, top_h: float, heights: set) -> float | None:
    """가려진 아래 박스의 노출된 윗면을 찾는다. 옆 박스일 수도 있으므로 분류 후보로만 쓴다."""
    # 마스크 둘레 약 15mm에서 알려진 박스 높이와 맞는 수평면을 찾는다.
    distance = cam["eye"][2] - z0 - top_h
    if distance < 15:  # 카메라 바로 앞의 잘못된 깊이
        return None
    rx, ry = (max(1, round(15 * cam[k] / distance)) for k in ("fx", "fy"))
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((2 * ry + 1, 2 * rx + 1), np.uint8)).astype(bool) & ~mask
    z = to_world(cam, depth, ring)[:, 2] - z0
    candidates = [h for h in heights if h + min(heights) <= top_h + TOP_BAND]
    if not candidates:
        return None
    count, h = max((np.count_nonzero(np.abs(z - h) <= TOP_BAND), h) for h in candidates)
    if count < SLOT_DEPTH_MIN_PTS:
        return None
    return float(np.percentile(z[np.abs(z - h) <= TOP_BAND], 95))  # measure와 같은 기준


def classify(found: list[dict], cfg: dict, *, cam=None, depth=None, masks=None) -> None:
    """종류, 높이, 층을 고른다. 높은 것부터: 아래에 있는(윗면이 더 낮고 겹치는) 박스의 윗면 높이를 받침으로 본다."""
    cands = shapes(cfg)
    heights = {h for _, _, h in cands}
    for f in found:
        supports = [0.0]
        for o in found:
            if o is not f and o["top_h"] < f["top_h"] - 10:
                d = np.linalg.norm(o["xy"] - f["xy"])
                if d < (max(o["top"]) + max(f["top"])) / 2:
                    supports.append(o["top_h"])
        inferred = None
        if depth is not None and len(supports) == 1 and f["tilt"] < TILT_MIN and f["top_h"] >= 2 * min(heights) - TOP_BAND:
            inferred = _support_height(cam, depth, masks[f["mask_index"]], cfg["plane_height"], f["top_h"], heights)
            if inferred is not None:
                supports.append(inferred)
        best = None
        # 기운 박스는 윗면 가운데 높이가 기댄 자세에 따라 달라 높이는 약하게 본다 (윗면 크기는 평면 좌표로 바로 잰다)
        h_weight = 1.5 if f["tilt"] < TILT_MIN else 0.3
        for kind, (tl, tw), h in cands:
            for s in supports:
                # 위에서 보이는 윗면은 가려진 만큼 작게 재므로 큰 쪽으로 어긋나는 것만 크게 벌한다
                err = abs(f["top_h"] - s - h * f["normal"][2]) * h_weight + max(0, f["top"][0] - tl) + max(0, f["top"][1] - tw) \
                    + 0.4 * max(0, tl - f["top"][0]) + 0.4 * max(0, tw - f["top"][1])
                if s == inferred:
                    err += h_weight * TOP_BAND  # 주변 면이 있어도 1층보다 오차가 확실히 작을 때만 채택
                if best is None or err < best[0]:
                    best = (err, kind, h, s)
        top_center = np.array([*f["xy"], f["top_h"]])
        f.update(type=best[1], height=best[2], layer=int(best[3] > 0), center=top_center - f["normal"] * best[2] / 2, fit_err=best[0])


def _occluded(cam: dict, depth: np.ndarray, mask: np.ndarray, points: np.ndarray, top_z: float) -> bool:
    """윗면 바로 바깥에 윗면보다 높은 물체나 영상 끝이 닿아 있어 윗면이 잘려 보일 수 있는가. 옆면만 가린 것은 세지 않는다."""
    top = np.zeros(mask.shape, np.uint8)
    u, v = np.floor(project(cam, points)).astype(int).T
    top[v.clip(0, mask.shape[0] - 1), u.clip(0, mask.shape[1] - 1)] = 1
    grown = cv2.dilate(top, np.ones((9, 9), np.uint8)).astype(bool)  # 윗면 점은 마스크를 한 화소 깎고 쟀다
    if grown[[0, -1]].any() or grown[:, [0, -1]].any():
        return True
    return np.count_nonzero(to_world(cam, depth, grown & ~mask)[:, 2] > top_z + HIDE_MM) >= HIDE_PIXELS


def identify(found: list[dict], cfg: dict, floors: list[list], *, cam: dict, depth: np.ndarray, masks: list[np.ndarray]) -> None:
    """관측에 들어맞는 (종류, 눕힌 방향, 받침)을 모두 찾아, 하나뿐이고 알려진 받침에 놓였을 때만 종류를 확실하다(sure)고 적는다.

    classify는 어긋남이 커도 가장 가까운 종류를 고른다. 그래서 겹쳐 하나로 보이는 두 상자를 벨트 위에 떠 있는 다른 종류로 본 적이 있다.
    floors: 검출마다 바닥이 될 수 있는 면 [(한 점, 법선)]. 보이지 않는 상자 위에 놓였다는 설명은 자세 계산에만 쓰고 확실하다고 하지 않는다.
    """
    classify(found, cfg, cam=cam, depth=depth, masks=masks)
    cands = shapes(cfg)
    heights = {h for _, _, h in cands}
    for f, planes in zip(found, floors):
        top = np.array([*f["xy"], cfg["plane_height"] + f["top_h"]])
        gaps = [float((top - p) @ n) for p, n in planes if f["normal"] @ n >= math.cos(math.radians(TILT_MIN))]
        known = [(g, 0.0) for g in gaps]
        known += [(f["top_h"] - o["top_h"], o["top_h"]) for o in found if o["top_h"] < f["top_h"] - 10 and f["tilt"] < TILT_MIN
                  and np.linalg.norm(o["xy"] - f["xy"]) < (max(o["top"]) + max(f["top"])) / 2]
        hidden = [(g - h, h) for g in gaps for h in heights]
        cut = _occluded(cam, depth, masks[f["mask_index"]], f["points"], top[2])
        bias, sigma = (FACE_BIAS, FACE_SIGMA) if f["tilt"] == 0 else (0.0, TILTED_SIGMA)
        fits: dict = {}
        for (gap, support), seen in [(k, True) for k in known] + [(u, False) for u in hidden]:
            for kind, face, h in cands:
                off = [(measured - side + bias) / sigma for measured, side in zip(f["top"], face)]
                # 잘려 보일 수 있으면 더 큰 상자도 들어맞는다. 그래도 자세를 정할 때는 덜 잘린 쪽을 고른다.
                err = math.hypot((gap - h) / HEIGHT_SIGMA, *(max(v, 0.0) if cut else v for v in off))
                rank = err + (0.3 * sum(max(-v, 0.0) for v in off) if cut else 0.0) + (STAND_COST if h > face[0] else 0.0)
                if err <= FIT_MAX and rank < fits.get((kind, h), (math.inf,))[0]:
                    fits[kind, h] = rank, not seen or math.hypot(*off) > FIT_MAX, support, err
        f["sure"] = False
        if not fits:
            continue
        ranked = sorted((*fit, kind, h) for (kind, h), fit in fits.items())
        _, unproven, support, err, kind, h = ranked[0]
        f["sure"] = not unproven and (len(ranked) == 1 or not cut and min(r[3] for r in ranked[1:]) > err + FIT_MARGIN)
        f.update(type=kind, height=h, layer=int(support > 0), fit_err=err,
                 center=np.array([*f["xy"], f["top_h"]]) - f["normal"] * h / 2)


def perceive(cfg: dict, depth: np.ndarray, masks: list[np.ndarray]) -> list[dict]:
    cam = camera(cfg)
    z0 = cfg["plane_height"]
    found = []
    for i, m in enumerate(masks):
        r = measure(cam, depth, m, z0)
        if r is not None:
            r["mask_index"] = i
            found.append(r)
    classify(found, cfg, cam=cam, depth=depth, masks=masks)
    return found


def perceive_belt(cfg: dict, depth: np.ndarray, masks: list[np.ndarray], margin: float = 20.0) -> list[dict]:
    """상부 카메라에서 벨트 구역 안의 박스만 측정하고 종류·층을 분류한다 (턴테이블·트레이 위 박스는 제외)."""
    cam = camera(cfg)
    z0 = cfg["plane_height"]
    belt = input_area(cfg)
    cx, half_l, half_w = float(belt["center_x"]), belt["length"] / 2 + margin, belt["width"] / 2 + margin
    found = []
    for i, m in enumerate(masks):
        r = measure(cam, depth, m, z0)
        if r is not None and abs(float(r["xy"][0]) - cx) <= half_l and abs(float(r["xy"][1])) <= half_w:
            r["mask_index"] = i
            found.append(r)
    classify(found, cfg, cam=cam, depth=depth, masks=masks)
    return found


def insufficient_depth(cfg, cam, depth, masks):
    """벨트와 그 위 80mm 공간을 투영해 측정 대상인 마스크만 확인한다."""
    belt = input_area(cfg)
    corners = [[belt["center_x"] + sx * (belt["length"] / 2 + 20),
                sy * (belt["width"] / 2 + 20), cfg["plane_height"] + z]
               for sx in (-1, 1) for sy in (-1, 1) for z in (0, 80)]
    hull = cv2.convexHull(np.rint(project(cam, corners)).astype(np.int32))
    roi = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(roi, hull, 1)
    valid = np.isfinite(depth) & (depth > 0)
    for mask in masks:
        region = mask & roi
        area = np.count_nonzero(region)
        if area >= 15 and np.count_nonzero(valid & region) < max(15, area * 0.5):
            return True
    return False


def mask_top_levels(cam, depth, mask, z0) -> list[float]:
    """한 마스크에서 서로 높이가 다른 두 윗면을 확인한다."""
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    points = to_world(cam, depth, interior)
    points = points[points[:, 2] >= z0 + 10]  # 벨트 깊이와 가장자리 잡음 제외
    min_points = max(80, len(points) * 0.10)
    rng = np.random.default_rng(0)
    levels = []
    max_tilt_deg = 12.0
    for _ in range(2):
        if len(points) < min_points:
            return []
        # 층을 잇는 경사면이 윗면 후보를 이기지 못하도록 평면 선택부터 제한한다.
        plane = top_plane(points, rng, max_tilt_deg=max_tilt_deg)
        if plane is None:
            return []
        normal, center, on_plane = plane
        if normal[2] < math.cos(math.radians(max_tilt_deg)) or on_plane.sum() < min_points:
            return []
        _, size, _ = cv2.minAreaRect(points[on_plane, :2].astype(np.float32))
        if min(size) < 8:
            return []
        levels.append(float(center[2] - z0))
        points = points[~on_plane]
    return sorted(round(z, 1) for z in levels) if abs(levels[0] - levels[1]) >= 15 else []


def upper_mask(cam, depth, merged_mask, top_z):
    """합쳐진 마스크와 겹치는 상단 깊이 영역을 윗상자 후보로 찾는다."""
    valid = np.isfinite(depth) & (depth > 0)
    z = np.full(depth.shape, -np.inf, np.float32)
    z[valid] = to_world(cam, depth, valid)[:, 2]
    band = ((z >= top_z - 6) & (z <= top_z + 15)).astype(np.uint8)
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels = cv2.connectedComponents(band)
    if n < 2:
        return None
    counts = np.bincount(labels[merged_mask], minlength=n)
    label = 1 + int(counts[1:].argmax())
    return (labels == label) if counts[label] >= 20 else None


def split_stacked_masks(cam: dict, depth: np.ndarray, masks: list[np.ndarray],
                        z0: float) -> tuple[list[np.ndarray], list[int]]:
    """합쳐진 모델 마스크를 나누고, 각 결과의 원래 모델 마스크 번호를 돌려준다."""
    split = list(masks)
    sources = list(range(len(masks)))
    valid_depth = np.isfinite(depth) & (depth > 0)
    for i, merged in enumerate(masks):
        levels = mask_top_levels(cam, depth, merged, z0)
        if not levels or round(levels[1] - levels[0], 1) <= 15:
            continue
        lower_z, upper_z = (z0 + level for level in levels)
        upper = upper_mask(cam, depth, merged, upper_z)
        if upper is None:
            continue
        valid = merged & valid_depth
        points = to_world(cam, depth, valid)
        lower_band = np.zeros_like(merged)
        lower_band[valid] = np.abs(points[:, 2] - lower_z) <= 6
        # 깊이 띠에 끝만 걸친 옆면은 가늘다. 발자국을 맞추기 전에 이 띠를 침식한다.
        interior = cv2.erode(lower_band.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        lower_top = to_world(cam, depth, interior)[:, :2].astype(np.float32)
        upper_points = to_world(cam, depth, upper)
        upper_top = upper_points[np.abs(upper_points[:, 2] - upper_z) <= 6, :2].astype(np.float32)
        if min(len(lower_top), len(upper_top)) < SLOT_DEPTH_MIN_PTS:
            continue

        # 아래 윗면의 바깥 윤곽은 가운데가 가려져도 남는다. 위 윗면의 80% 이상이
        # 이 발자국 안에 있어야 나란히 붙은 상자와 가장자리만 겹치는 상자를 제외한다.
        footprint = cv2.boxPoints(cv2.minAreaRect(lower_top))
        outline = cv2.convexHull(upper_top)
        area = cv2.contourArea(outline)
        overlap, _ = cv2.intersectConvexConvex(footprint, outline)
        if area <= 0 or overlap < 0.8 * area:
            continue
        upper_area = np.count_nonzero(upper)
        # 모델에서 윗상자의 일부만 덮었으면 같은 깊이로 이어진 나머지 윗면도 쓴다.
        if np.count_nonzero(upper & merged) < SLOT_DEPTH_MIN_PTS:
            continue

        lower = merged & ~upper
        # 위 상자의 옆면이 남아 있으면 measure가 아래 윗면의 높이를 높게 잰다.
        lower[valid] &= points[:, 2] <= lower_z + 6
        split[i] = lower
        for j, other in enumerate(split):
            if j != i and np.count_nonzero(upper & other) > 0.5 * max(upper_area, np.count_nonzero(other)):
                break
        else:
            split.append(upper)
            sources.append(i)
    return split, sources


def recover_unmasked_tops(cfg: dict, cam: dict, depth: np.ndarray,
                          masks: list[np.ndarray]) -> list[np.ndarray]:
    """분할이 빠뜨린 벨트 위 박스의 윗면을 깊이에서 보완한다."""
    z0 = cfg["plane_height"]
    belt = input_area(cfg)
    valid = np.isfinite(depth) & (depth > 0)
    points = to_world(cam, depth, valid)
    x, y, z = points.T
    high = ((z > z0 + 2 * SLOT_DEPTH_HEIGHT)
            & (np.abs(x - belt["center_x"]) <= belt["length"] / 2)
            & (np.abs(y) <= belt["width"] / 2))
    if plate := cfg.get("flip_plate"):
        px, py = plate["center_xy"]
        plate_l, plate_w = plate["size"]
        high &= (np.abs(x - px) > plate_l / 2) | (np.abs(y - py) > plate_w / 2)
    covered_pixels = np.zeros(depth.shape, bool)
    for mask in masks:
        covered_pixels |= mask
    residual = np.zeros(depth.shape, bool)
    residual[valid] = high
    residual &= ~covered_pixels
    kernel = np.ones((3, 3), np.uint8)
    seeds = cv2.morphologyEx(residual.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)

    faces = []
    rng = np.random.default_rng(0)
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < SLOT_DEPTH_MIN_PTS:
            continue
        component = labels == label
        pts = to_world(cam, depth, component)
        plane = top_plane(pts, rng)
        if plane is None:
            continue
        normal, center, on_plane = plane
        if normal[2] < math.cos(math.radians(50)) or on_plane.sum() < SLOT_DEPTH_MIN_PTS:
            continue
        # 세로 면은 제외하고, 마스크가 살짝 작게 나와 같은 면이 이어진 경우도 제외한다.
        edge = cv2.dilate(component.astype(np.uint8), kernel).astype(bool) & covered_pixels
        edge_pts = to_world(cam, depth, edge)
        if np.count_nonzero(np.abs((edge_pts - center) @ normal) < PLANE_TOL) >= 20:
            continue
        face = np.zeros(depth.shape, bool)
        face[component] = np.abs((pts - center) @ normal) <= 2 * PLANE_TOL
        measured = measure(cam, depth, face, z0)
        if measured is None:
            continue
        faces.append((face, measured))
    if not faces:
        return []

    observed = perceive_belt(cfg, depth, masks)
    candidates = [f for _, f in faces]
    classify(observed + candidates, cfg)
    recovered = []
    for face, f in faces:
        # 기존 분류가 고른 자세에서 예상하는 면 크기와 실제 깊이 면적이 모두 맞아야 한다.
        box = perceived_box(f, "", cfg, z0)
        length, width = box.dims[:2]
        if not np.allclose(f["top"], (length, width), atol=3, rtol=0.05):
            continue
        expected_top = project(cam, _box_top_corners(box)).astype(np.float32)
        # 점 몇 개만 사각형 끝까지 남는 띠나 로봇 부품은 윗면 면적을 채우지 못한다.
        if face.sum() < 0.75 * cv2.contourArea(expected_top):
            continue
        support = [z0]
        footprint = cv2.convexHull(box.footprint().astype(np.float32))
        footprint_area = cv2.contourArea(footprint)
        for lower in observed:
            if lower["top_h"] >= f["top_h"] - 2 * SLOT_DEPTH_HEIGHT:
                continue
            rect = (tuple(lower["xy"]), lower["top"], math.degrees(lower["yaw"]))
            overlap, _ = cv2.intersectConvexConvex(cv2.boxPoints(rect), footprint)
            if overlap >= 0.5 * footprint_area:
                support.append(z0 + lower["top_h"])
        if any(abs(box.bottom - h) <= 2 * PLANE_TOL for h in support):
            recovered.append(face)
    return recovered


def side_support(cfg, depth, boxes):
    """측면에서 윗물체와 받침의 점 수를 센다. 본 적 없는 상자의 자세를 만들지 않는다."""
    cam = camera(cfg, "support")
    w, h = cam["res"]
    if depth is None or depth.shape != (h, w):
        raise ValueError("측면 카메라 해상도에 맞는 깊이 프레임이 필요합니다.")
    points = to_world(cam, depth, np.ones(depth.shape, bool))
    if len(points) == 0:
        raise ValueError("측면 카메라의 유효한 깊이 프레임이 필요합니다.")
    z0 = cfg["plane_height"]
    below_margin = 6 if cfg.get("stack_recovery") else 2
    result = {}
    for box in boxes:
        poly = box.footprint()
        low, high = poly.min(axis=0), poly.max(axis=0)
        xy, z = points[:, :2], points[:, 2]
        near_below = np.all((xy >= low - below_margin) & (xy <= high + below_margin), axis=1)
        near_above = np.all((xy >= low - 2) & (xy <= high + 2), axis=1)
        bottom = float(box.bottom)
        result[box.id] = dict(elevated=bottom >= z0 + 10,
                              below=int((near_below & (z >= z0 + 6) & (z <= bottom - 4)).sum()),
                              above=int((near_above & (z >= box.top + 12) & (z <= box.top + 110)).sum()))
    return result


def slot_occupied(cam: dict, depth: np.ndarray, z0: float, center_xy, size_xy,
                  margin: float = SLOT_DEPTH_MARGIN, exclude_mask: np.ndarray | None = None) -> tuple[bool, int, int]:
    """놓을 자리 발자국(size_xy + 사방 margin) 안에 벨트면(z0)보다 SLOT_DEPTH_HEIGHT 넘게 높은 깊이 점이
    문턱값 이상 있거나 깊이가 부족하면 후보에서 제외한다. 반환: (제외 여부, 높은 점 수, 발자국 유효 점 수)."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hx, hy = float(size_xy[0]) / 2 + margin, float(size_xy[1]) / 2 + margin
    # 시차(parallax)를 고려해 바닥(z0)과 최대 높이(z0+80)의 8개 꼭짓점을 투영해 픽셀 ROI를 잡는다
    corners = np.array([[cx + sx * hx, cy + sy * hy, z]
                        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for z in (z0, z0 + 80.0)])
    px = project(cam, corners)
    h, w = depth.shape[:2]
    u0 = max(0, int(math.floor(float(px[:, 0].min()))) - 2)
    u1 = min(w, int(math.ceil(float(px[:, 0].max()))) + 2)
    v0 = max(0, int(math.floor(float(px[:, 1].min()))) - 2)
    v1 = min(h, int(math.ceil(float(px[:, 1].max()))) + 2)
    if u0 >= u1 or v0 >= v1:
        return True, 0, 0
    # 벨트 바닥에 투영한 영역의 절반 이상이 관측돼야 빈자리로 판단한다.
    polygon = cv2.convexHull(np.rint(px[::2]).astype(np.int32))
    region = np.zeros((v1 - v0, u1 - u0), np.uint8)
    cv2.fillConvexPoly(region, polygon - np.array([u0, v0], np.int32), 1)
    roi = np.zeros((h, w), bool)
    roi[v0:v1, u0:u1] = True
    if exclude_mask is not None:
        # 옮기려는 박스 자신의 마스크와 경계(3px)는 제외한다
        excl = cv2.dilate(exclude_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        roi &= ~excl
    patch = depth[v0:v1, u0:u1]
    visible = region & roi[v0:v1, u0:u1]
    support = np.count_nonzero(visible & np.isfinite(patch) & (patch > 0))
    if support < max(SLOT_DEPTH_MIN_PTS, cv2.contourArea(polygon) * 0.5):
        return True, 0, 0
    pts = to_world(cam, depth, roi)
    in_fp = (np.abs(pts[:, 0] - cx) <= hx) & (np.abs(pts[:, 1] - cy) <= hy)
    n_valid = int(in_fp.sum())
    if n_valid < SLOT_DEPTH_MIN_PTS:
        return True, 0, 0
    # 5mm 바로 위의 산발적인 잡음은 3×3 이웃 과반이 높을 때만 센다.
    # 15mm 이상 돌출한 점은 이웃 유무와 무관하게 유지한다.
    height = pts[:, 2] - z0
    high = in_fp & (height > SLOT_DEPTH_HEIGHT)
    v, u = np.nonzero(roi & np.isfinite(depth) & (depth > 0))
    local = np.zeros(region.shape, np.uint8)
    local[v - v0, u - u0] = high
    votes = cv2.boxFilter(local, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    supported = votes[v - v0, u - u0] >= 5
    n_high = int(np.count_nonzero(high & (supported | (height >= 15))))
    thr = max(SLOT_DEPTH_MIN_PTS, int(SLOT_DEPTH_FRAC * n_valid))
    return n_high >= thr, n_high, n_valid


def perceived_box(f: dict, name: str, cfg: dict, z0: float):
    """perceive 결과 하나를 cell_logic.Box로 바꾼다 (계획에는 이 인지 값만 쓴다)."""
    from cell_logic import Box

    size = tuple(float(v) for v in cfg["box_types"][f["type"]])
    up_idx = min((2, 1, 0), key=lambda i: abs(size[i] - float(f["height"])))
    rem = [i for i in range(3) if i != up_idx]
    a_idx, b_idx = (rem[0], rem[1]) if size[rem[0]] >= size[rem[1]] else (rem[1], rem[0])
    z_dir = np.asarray(f["normal"], float)
    z_dir = z_dir / max(float(np.linalg.norm(z_dir)), 1e-9)
    if z_dir[2] < 0:
        z_dir = -z_dir
    cy, sy = math.cos(float(f["yaw"])), math.sin(float(f["yaw"]))
    vz = -(z_dir[0] * cy + z_dir[1] * sy) / max(float(z_dir[2]), 1e-6)
    x_dir = np.array([cy, sy, vz], float)
    x_dir /= np.linalg.norm(x_dir)
    y_dir = np.cross(z_dir, x_dir)
    y_dir /= np.linalg.norm(y_dir)
    rot = np.zeros((3, 3), float)
    rot[:, a_idx] = x_dir
    rot[:, b_idx] = y_dir
    rot[:, up_idx] = z_dir
    if np.linalg.det(rot) < 0:
        rot[:, b_idx] = -rot[:, b_idx]
    center = np.array([float(f["center"][0]), float(f["center"][1]), float(z0 + f["center"][2])], float)
    return Box(name, -1, center, rot, size, "")


def match_detections(found: list[dict], pred_masks: list[np.ndarray], gt_boxes: list, gt_masks: list[np.ndarray],
                     iou_thr: float = 0.3, dist_thr: float = 30.0) -> tuple[list[tuple[int, int, str, float]], list[int]]:
    """인지 결과를 정답 박스와 1:1 짝짓는다 (기록용 이름 붙이기). IoU >= iou_thr 우선, 나머지는 가운데 거리 <= dist_thr(mm).
    반환: ([(found_idx, gt_idx, 방식, 점수)], [짝이 없는 유령 found_idx])."""
    iou_pairs = []
    for fi, f in enumerate(found):
        pm = pred_masks[f["mask_index"]]
        for gi, gm in enumerate(gt_masks):
            inter = int(np.logical_and(pm, gm).sum())
            if inter:
                iou = inter / int(np.logical_or(pm, gm).sum())
                if iou >= iou_thr:
                    iou_pairs.append((iou, fi, gi))
    used_f, used_g, matched = set(), set(), []
    for iou, fi, gi in sorted(iou_pairs, reverse=True):
        if fi not in used_f and gi not in used_g:
            used_f.add(fi)
            used_g.add(gi)
            matched.append((fi, gi, "iou", float(iou)))
    dist_pairs = []
    for fi, f in enumerate(found):
        if fi in used_f:
            continue
        xy = np.asarray(f["center"][:2], float)
        for gi, gb in enumerate(gt_boxes):
            if gi in used_g:
                continue
            d = float(np.linalg.norm(xy - np.asarray(gb.center[:2], float)))
            if d <= dist_thr:
                dist_pairs.append((d, fi, gi))
    for d, fi, gi in sorted(dist_pairs):
        if fi not in used_f and gi not in used_g:
            used_f.add(fi)
            used_g.add(gi)
            matched.append((fi, gi, "dist", float(d)))
    ghosts = [fi for fi in range(len(found)) if fi not in used_f]
    return matched, ghosts


def _box_top_corners(b) -> np.ndarray:
    a, c_ax, up = b.lying
    u = b.rot[:, a] * (b.dims[0] / 2)
    v = b.rot[:, c_ax] * (b.dims[1] / 2)
    n = b.rot[:, up] * (1.0 if b.rot[2, up] >= 0 else -1.0) * (b.dims[2] / 2)
    top_c = b.center + n
    return np.array([top_c - u - v, top_c + u - v, top_c + u + v, top_c - u + v])


def draw_overlay(rgb: np.ndarray, cam: dict, found: list[dict], masks: list[np.ndarray], cfg: dict, z0: float,
                 gt_boxes: list | None = None, matched_names: dict[int, str] | None = None) -> np.ndarray:
    """상부 RGB 영상 위에 분할 마스크, 인지한 박스 윗면 사각형·종류·층을 겹쳐 그린다 (gt_boxes가 있으면 정답 사각형도 초록색으로 표시)."""
    palette = [(255, 90, 90), (80, 180, 255), (255, 190, 50), (190, 110, 255), (70, 225, 190), (255, 130, 190)]
    out = rgb.copy()
    for fi, f in enumerate(found):
        col = np.array(palette[fi % len(palette)], float)
        m = masks[f["mask_index"]]
        out[m] = np.clip(0.62 * out[m] + 0.38 * col, 0, 255).astype(np.uint8)
    if gt_boxes is not None:
        for gb in gt_boxes:
            pts = np.round(project(cam, _box_top_corners(gb))).astype(np.int32)
            cv2.polylines(out, [pts], True, (60, 235, 90), 1, cv2.LINE_AA)
    for fi, f in enumerate(found):
        col = palette[fi % len(palette)]
        name = (matched_names or {}).get(fi, "ghost")
        est_b = perceived_box(f, name, cfg, z0)
        pts = np.round(project(cam, _box_top_corners(est_b))).astype(np.int32)
        cv2.polylines(out, [pts], True, col, 2, cv2.LINE_AA)
        c_px = np.round(project(cam, np.array([[*f["xy"], z0 + f["top_h"]]]))[0]).astype(int)
        tag = f"{f['type']} L{f['layer']}" if name != "ghost" else f"ghost:{f['type']}"
        if f.get("source") == "depth":
            tag = f"D {tag}"
        tx, ty = int(np.clip(c_px[0] - 32, 4, out.shape[1] - 90)), int(np.clip(c_px[1] - 4, 14, out.shape[0] - 6))
        cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return out


def yaw_error(est: float, rot: np.ndarray, top_dims, size=None) -> float:
    """윗면의 긴 쪽 방향 차이 (도, 180도 대칭. 정사각형 윗면은 90도 대칭)."""
    R = np.asarray(rot)
    if size is not None:
        up = int(np.argmax(np.abs(R[2, :])))
        a, b = (i for i in range(3) if i != up)
        long_axis = R[:, a] if size[a] >= size[b] else R[:, b]
    else:
        axes = [R[:, i] for i in range(3)]
        horiz = [a for a in axes if abs(a[2]) < 0.7]
        long_axis = max(horiz, key=lambda a: np.hypot(a[0], a[1])) if horiz else axes[0]
    gt = math.atan2(long_axis[1], long_axis[0])
    period = math.pi / 2 if abs(top_dims[0] - top_dims[1]) < 3 else math.pi
    d = (est - gt) % period
    return math.degrees(min(d, period - d))


def gt_layer(box: dict) -> int:
    """평가 전용. 벨트에서 박스 최저점까지 5mm 미만이면 바닥층이다 (LineFlow.lined_up과 동일)."""
    vertical_half = float(np.abs(box["rot"][2]) @ np.asarray(box["size"]) / 2)
    return int(box["height"] - vertical_half >= 5.0)


def gt_top_dims(box: dict) -> tuple[float, float]:
    R = np.asarray(box["rot"])
    vertical = int(np.argmax(np.abs(R[2, :])))
    dims = [box["size"][i] for i in range(3) if i != vertical]
    return tuple(sorted(dims, reverse=True))


def covered(b: dict, boxes: list[dict]) -> bool:
    """정답 자세로 보아 위에 다른 박스가 얹혀 있는가."""
    for o in boxes:
        if o is not b and o["center"][2] > b["center"][2] + 10 and \
                np.linalg.norm(np.subtract(o["center"][:2], b["center"][:2])) < (max(o["size"]) + max(b["size"])) / 2 * 0.8:
            return True
    return False


def evaluate(cfg: dict, folders: list[Path], model=None, noise: bool = True, limit: int = 0, only: set | None = None) -> dict:
    """only: 이 장면(파일 앞부분 경로)만 본다. 학습에 쓰지 않은 검증 장면만 재려고 쓴다."""
    import seg_train
    rng = np.random.default_rng(0)
    stats = {"gt": 0, "found": 0, "pos": [], "yaw": [], "layer_ok": 0, "type_ok": 0, "visible_gt": 0, "false": 0,
             "open_pos": [], "open_yaw": [], "open_type": [], "confusion": {}}
    before_type = before_layer = scene_count = 0
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        for scene in meta[: limit or None]:
            stem = folder / f"{scene['sample']:05d}"
            if only is not None and stem.resolve() not in only:
                continue
            scene_count += 1
            depth = np.load(f"{stem}_top_depth.npy").astype(np.float32)
            if noise:
                depth = astra_noise(depth, rng)
            gt_mask = cv2.imread(f"{stem}_top_mask.png", cv2.IMREAD_UNCHANGED)
            if model is None:
                masks = [gt_mask == i for i in range(1, len(scene["boxes"]) + 1)]
            else:
                rgb = cv2.imread(f"{stem}_top.png")[..., ::-1].copy()
                masks = [p["mask"] for p in seg_train.predict(model, rgb)]
            found = perceive(cfg, depth, masks)
            # 같은 마스크와 깊이에서 지지면 보정 하나만 빼서 비교한다.
            before = [dict(f) for f in found]
            classify(before, cfg)
            gts = [gt_mask == i for i in range(1, len(scene["boxes"]) + 1)]
            pairs = seg_train.match([masks[f["mask_index"]] for f in found], gts, 0.3)
            stats["gt"] += len(scene["boxes"])
            stats["visible_gt"] += sum(g.sum() >= seg_train.MIN_AREA for g in gts)
            stats["found"] += len(pairs)
            stats["false"] += len(found) - len(pairs)
            for i, j, _ in pairs:
                f, b = found[i], scene["boxes"][j]
                stats["pos"].append(float(np.linalg.norm(f["center"][:2] - np.array(b["center"][:2]))))
                stats["yaw"].append(yaw_error(f["yaw"], b["rot"], gt_top_dims(b), b["size"]))
                layer = gt_layer(b)
                before_layer += before[i]["layer"] == layer
                before_type += before[i]["type"] == b["type"]
                stats["layer_ok"] += f["layer"] == layer
                stats["type_ok"] += f["type"] == b["type"]
                key = f"{b['type']}->{f['type']}"
                if f["type"] != b["type"]:
                    stats["confusion"][key] = stats["confusion"].get(key, 0) + 1
                if not covered(b, scene["boxes"]):  # 위에 다른 박스가 없는 것: Arm 1이 먼저 다루는 박스
                    stats["open_pos"].append(stats["pos"][-1])
                    stats["open_yaw"].append(stats["yaw"][-1])
                    stats["open_type"].append(f["type"] == b["type"])
    n = max(stats["found"], 1)
    return {"support_comparison": {"scenes": scene_count, "matched": stats["found"],
                                   "without": {"type_correct": before_type, "layer_correct": before_layer},
                                   "with": {"type_correct": stats["type_ok"], "layer_correct": stats["layer_ok"]}},
            "scenes_boxes": stats["gt"], "visible": stats["visible_gt"], "found": stats["found"], "false": stats["false"],
            "pos_mm_median": float(np.median(stats["pos"])) if stats["pos"] else None,
            "pos_mm_p95": float(np.percentile(stats["pos"], 95)) if stats["pos"] else None,
            "yaw_deg_median": float(np.median(stats["yaw"])) if stats["yaw"] else None,
            "yaw_deg_p95": float(np.percentile(stats["yaw"], 95)) if stats["yaw"] else None,
            "layer_acc": stats["layer_ok"] / n, "type_acc": stats["type_ok"] / n,
            "open_boxes": len(stats["open_pos"]),
            "open_pos_mm_median": float(np.median(stats["open_pos"])), "open_pos_mm_p95": float(np.percentile(stats["open_pos"], 95)),
            "open_yaw_deg_median": float(np.median(stats["open_yaw"])), "open_yaw_deg_p95": float(np.percentile(stats["open_yaw"], 95)),
            "open_type_acc": float(np.mean(stats["open_type"])), "confusion": stats["confusion"]}


def main() -> None:
    import sys
    sys.path.insert(0, str(HERE))
    from config import load_config
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--weights", default="", help="분할 모델 파일 (기본 out/seg/model.pt)")
    parser.add_argument("--data", default="out/perception")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--val-only", action="store_true", help="seg_train.py가 검증용으로 뗀 장면(마지막 10%)만 본다")
    args = parser.parse_args()
    cfg = load_config("workcell_line.yaml")
    folders = [p for p in sorted((HERE / args.data).iterdir()) if (p / "meta.json").exists()]
    model = None
    if args.model:
        import seg_train
        model = seg_train.load_model(Path(args.weights)) if args.weights else seg_train.load_model()
    only = None
    if args.val_only:
        import seg_train
        stems = sorted({s for s, _ in seg_train.samples(HERE / args.data)})
        only = {s.resolve() for s in stems[-max(1, len(stems) // 10):]}
    res = evaluate(cfg, folders, model, noise=not args.no_noise, limit=args.limit, only=only)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
