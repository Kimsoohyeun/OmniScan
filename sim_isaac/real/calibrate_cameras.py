"""실물 카메라 렌즈·위치·손목 보정 도구 (ChArUco, A4 인쇄판 + 자 기준).

실행 예시 (`sim_isaac` 디렉터리에서):
    python -m real.calibrate_cameras board --out out/boards
    python -m real.calibrate_cameras lens top --config real/cameras.yaml --board large
    python -m real.calibrate_cameras pose top --config real/cameras.yaml --board large \\
        --fit live@0,0,0,0,up --check live@80,0,0,0,up --depth
    python -m real.calibrate_cameras wrist wrist --config real/cameras.yaml --dataset out/wrist.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import yaml

from real.cameras import CameraConfigError, CameraManager, has_complete_intrinsics, load_camera_config

A4_MM = (210.0, 297.0)
SCALE_BAR_MM = 100.0
MIN_CORNERS = 6
DEFAULT_DPI = 254  # 10 px/mm (mm 정수 치수에 반올림 오차 0)
ZONE_NAMES = (
    "왼쪽 위", "가운데 위", "오른쪽 위",
    "왼쪽 가운데", "정가운데", "오른쪽 가운데",
    "왼쪽 아래", "가운데 아래", "오른쪽 아래",
)


@dataclass(frozen=True)
class BoardSpec:
    """ChArUco 인쇄판 규격 (mm)."""

    name: str
    cols: int
    rows: int
    square_mm: float
    marker_mm: float
    dict_name: str = "DICT_4X4_50"
    scale: float = 1.0

    @property
    def width_mm(self) -> float:
        return self.cols * self.square_mm

    @property
    def height_mm(self) -> float:
        return self.rows * self.square_mm

    @property
    def center_board_mm(self) -> np.ndarray:
        return np.array([self.width_mm / 2.0, self.height_mm / 2.0, 0.0], dtype=np.float64)


# large(160x224mm): top(600mm, 640x480, 60도 -> 1.08mm/px)에서 24mm 마커가 ~22px로 안정 검출.
# small(70x98mm): inspect(170~230mm, 66~76도)·wrist(100~200mm)·85mm 벨트·120mm 턴테이블 안에 맞음.
BOARD_PRESETS: dict[str, BoardSpec] = {
    "large": BoardSpec("large", cols=5, rows=7, square_mm=32.0, marker_mm=24.0),
    "small": BoardSpec("small", cols=5, rows=7, square_mm=14.0, marker_mm=10.5),
}


def effective_board(
    name: str, *, measured_bar_mm: float | None = None, measured_square_mm: float | None = None
) -> BoardSpec:
    """인쇄 배율 실측값(100mm 막대 또는 칸 크기)을 반영한 판 규격을 돌려준다."""
    if name not in BOARD_PRESETS:
        raise ValueError(f"알 수 없는 판 크기입니다: {name!r} (가능: {', '.join(BOARD_PRESETS)})")
    if measured_bar_mm is not None and measured_square_mm is not None:
        raise ValueError("100mm 막대 길이와 칸 크기는 하나만 지정하세요.")
    base = BOARD_PRESETS[name]
    scale = 1.0
    if measured_bar_mm is not None:
        if not math.isfinite(measured_bar_mm) or measured_bar_mm <= 0:
            raise ValueError("막대 실측 길이는 양수(mm)여야 합니다.")
        scale = float(measured_bar_mm) / SCALE_BAR_MM
    elif measured_square_mm is not None:
        if not math.isfinite(measured_square_mm) or measured_square_mm <= 0:
            raise ValueError("칸 실측 크기는 양수(mm)여야 합니다.")
        scale = float(measured_square_mm) / base.square_mm
    if not (0.85 <= scale <= 1.15):
        raise ValueError(f"인쇄 배율({scale:.3f})이 정상 범위(0.85~1.15) 밖입니다. 자 눈금을 다시 확인하세요.")
    return BoardSpec(base.name, base.cols, base.rows, base.square_mm * scale, base.marker_mm * scale, base.dict_name, scale)


def build_charuco(spec: BoardSpec) -> tuple[Any, Any]:
    """OpenCV CharucoBoard와 서브픽셀 정밀화가 켜진 CharucoDetector를 만든다."""
    aruco = cv2.aruco
    board = aruco.CharucoBoard(
        (spec.cols, spec.rows), float(spec.square_mm), float(spec.marker_mm),
        aruco.getPredefinedDictionary(getattr(aruco, spec.dict_name)),
    )
    dp = aruco.DetectorParameters()
    dp.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    dp.cornerRefinementWinSize = 5
    dp.cornerRefinementMaxIterations = 50
    return board, aruco.CharucoDetector(board, aruco.CharucoParameters(), dp)


def render_board_page(spec: BoardSpec, dpi: int = DEFAULT_DPI) -> np.ndarray:
    """A4(210x297mm) 인쇄용 ChArUco 페이지(원점·축 표기, 하단 100mm 확인 막대)를 그린다."""
    if dpi < 100:
        raise ValueError("인쇄 해상도(dpi)는 100 이상이어야 합니다.")
    ppm = dpi / 25.4
    pw, ph = int(round(A4_MM[0] * ppm)), int(round(A4_MM[1] * ppm))
    bw, bh = int(round(spec.width_mm * ppm)), int(round(spec.height_mm * ppm))
    page = np.full((ph, pw, 3), 255, dtype=np.uint8)

    board, _ = build_charuco(spec)
    sq_px = max(40, int(math.ceil(spec.square_mm * ppm)))
    raw_pat = board.generateImage((spec.cols * sq_px, spec.rows * sq_px), marginSize=0, borderBits=1)
    pattern = raw_pat if raw_pat.shape[:2] == (bh, bw) else cv2.resize(raw_pat, (bw, bh), interpolation=cv2.INTER_AREA)
    ox = (pw - bw) // 2
    oy = int(round(24.0 * ppm)) + max(0, (int(round(228.0 * ppm)) - bh) // 2)
    page[oy : oy + bh, ox : ox + bw] = cv2.cvtColor(pattern, cv2.COLOR_GRAY2RGB)

    # 외곽 안내선, 원점 O/+X/+Y 화살표, 중심 눈금선 (패턴 밖 여백에 그려 검출 방해 방지)
    cv2.rectangle(page, (ox - 1, oy - 1), (ox + bw, oy + bh), (180, 180, 180), 1)
    font, ts, th = cv2.FONT_HERSHEY_SIMPLEX, max(0.45, ppm / 18.0), max(1, int(round(ppm / 6.0)))
    ax, gap, tick = int(round(16.0 * ppm)), int(round(4.0 * ppm)), int(round(5.0 * ppm))
    cv2.arrowedLine(page, (ox, oy - gap), (ox + ax, oy - gap), (0, 0, 0), th, tipLength=0.25)
    cv2.putText(page, "+X", (ox + ax + gap // 2, oy - gap + th * 2), font, ts, (0, 0, 0), th, cv2.LINE_AA)
    cv2.arrowedLine(page, (ox - gap, oy), (ox - gap, oy + ax), (0, 0, 0), th, tipLength=0.25)
    cv2.putText(page, "+Y", (ox - int(round(14.0 * ppm)), oy + ax + int(round(5.0 * ppm))), font, ts, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(page, "O", (ox - int(round(8.0 * ppm)), oy - gap), font, ts, (0, 0, 0), th, cv2.LINE_AA)
    cx, cy = ox + bw // 2, oy + bh // 2
    for p1, p2 in (
        ((cx, oy - gap - tick), (cx, oy - gap)), ((cx, oy + bh + gap), (cx, oy + bh + gap + tick)),
        ((ox - gap - tick, cy), (ox - gap, cy)), ((ox + bw + gap, cy), (ox + bw + gap + tick, cy)),
    ):
        cv2.line(page, p1, p2, (90, 90, 90), max(1, th - 1))

    header = f"OmniScan ChArUco [{spec.name}] {spec.cols}x{spec.rows} sq={spec.square_mm:.1f}mm mk={spec.marker_mm:.1f}mm {spec.dict_name} | Print 100% A4"
    cv2.putText(page, header, (int(round(12.0 * ppm)), int(round(12.0 * ppm))), font, ts * 0.9, (0, 0, 0), th, cv2.LINE_AA)

    # 하단 100.0 mm 인쇄 배율 확인 막대 (막대 본체 양 끝이 정확히 100.0 mm)
    bar_w, bar_h = int(round(SCALE_BAR_MM * ppm)), int(round(3.0 * ppm))
    bx, by = (pw - bar_w) // 2, ph - int(round(20.0 * ppm))
    page[by : by + bar_h, bx : bx + bar_w] = 0
    for frac, label in ((0.0, "0"), (0.5, "50"), (1.0, "100 mm")):
        tx = bx + int(round((bar_w - 1) * frac))
        cv2.line(page, (tx, by + bar_h), (tx, by + bar_h + int(round(2.5 * ppm))), (0, 0, 0), 1)
        cv2.putText(page, label, (tx - int(round(3.0 * ppm)), by + bar_h + int(round(8.0 * ppm))), font, ts * 0.85, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(page, "Measure this bar with a ruler (nominal 100.0 mm) -> --measured-bar-mm",
                (bx - int(round(18.0 * ppm)), by - int(round(5.0 * ppm))), font, ts * 0.85, (0, 0, 0), th, cv2.LINE_AA)
    return page


def save_board_files(names: list[str] | tuple[str, ...], out_dir: str | Path, *, fmt: str = "both", dpi: int = DEFAULT_DPI) -> list[Path]:
    """지정한 크기의 ChArUco A4 인쇄 파일을 PDF/PNG로 저장한다."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name in names:
        spec = effective_board(name)
        img = Image.fromarray(render_board_page(spec, dpi=dpi))
        stem = f"charuco_{spec.name}_{spec.cols}x{spec.rows}_{spec.square_mm:.0f}mm_a4"
        if fmt in ("pdf", "both"):
            p = out_path / f"{stem}.pdf"
            img.save(p, "PDF", resolution=float(dpi))
            saved.append(p)
        if fmt in ("png", "both"):
            p = out_path / f"{stem}.png"
            img.save(p, "PNG", dpi=(dpi, dpi))
            saved.append(p)
    return saved


# ---- ChArUco 검출 및 구역·기울기 분석 ----


def _to_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
    raise ValueError(f"지원하지 않는 영상 모양입니다: {arr.shape}")


def _k_dist_from_dict(intr: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if not has_complete_intrinsics(intr):
        raise ValueError("내부 보정값(fx, fy, cx, cy, dist)이 먼저 채워져 있어야 합니다.")
    k = np.array([[float(intr["fx"]), 0.0, float(intr["cx"])], [0.0, float(intr["fy"]), float(intr["cy"])], [0.0, 0.0, 1.0]])
    return k, np.asarray([float(v) for v in intr["dist"]], dtype=np.float64)


def _solve_board_pnp(obj_pts: np.ndarray, img_pts: np.ndarray, k: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """평면 보드(z=0)의 카메라 기준 자세 (rvec, tvec)를 IPPE + LM으로 구한다."""
    obj = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    flag = cv2.SOLVEPNP_IPPE if len(obj) >= 4 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj, img, k, dist, flags=flag)
    if not ok or float(tvec[2, 0]) <= 0:
        ok, rvec, tvec = cv2.solvePnP(obj, img, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or float(tvec[2, 0]) <= 0:
        raise ValueError("보드 자세 계산(solvePnP)에 실패했습니다.")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, k, dist, rvec, tvec)
    return rvec.reshape(3, 1), tvec.reshape(3, 1)


def detect_board(image: np.ndarray, spec: BoardSpec) -> dict[str, Any] | None:
    """영상에서 ChArUco 코너를 찾고 서브픽셀 정밀화·구역 분포·추정 기울기(도)를 계산한다."""
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    board, detector = build_charuco(spec)
    corners, ids, _, _ = detector.detectBoard(gray)
    if corners is None or ids is None or len(ids) < MIN_CORNERS:
        return None
    ids_flat = ids.reshape(-1)
    # 창 반지름을 인접 코너 간격의 ~10%(2~5px)로 제한해 옆 ArUco 마커 테두리에 끌리지 않게 정밀화
    raw_pts = corners.reshape(-1, 2).astype(np.float64)
    dists = np.linalg.norm(raw_pts[:, None, :] - raw_pts[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    win = max(2, min(5, int(float(np.median(dists.min(axis=1))) * 0.10))) if len(raw_pts) >= 2 else 3
    refined = corners.astype(np.float32).copy()
    cv2.cornerSubPix(gray, refined, (win, win), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4))
    img_pts = refined.reshape(-1, 2).astype(np.float64)
    obj_pts = board.getChessboardCorners()[ids_flat].astype(np.float64)

    zones = np.zeros((3, 3), dtype=int)
    for r, c in zip(np.clip((img_pts[:, 1] / max(h, 1) * 3.0).astype(int), 0, 2),
                    np.clip((img_pts[:, 0] / max(w, 1) * 3.0).astype(int), 0, 2)):
        zones[r, c] += 1

    f_est = float(max(w, h))
    k_est = np.array([[f_est, 0.0, (w - 1) / 2.0], [0.0, f_est, (h - 1) / 2.0], [0.0, 0.0, 1.0]])
    tilt_deg, normal = 0.0, np.array([0.0, 0.0, 1.0])
    try:
        rvec, _ = _solve_board_pnp(obj_pts, img_pts, k_est, np.zeros(5))
        n = cv2.Rodrigues(rvec)[0][:, 2]
        normal = -n if n[2] < 0 else n
        tilt_deg = math.degrees(math.acos(float(np.clip(abs(normal[2]), 0.0, 1.0))))
    except ValueError:
        pass
    return {"res": (w, h), "ids": ids_flat, "obj_pts": obj_pts, "img_pts": img_pts, "zones": zones, "tilt_deg": tilt_deg, "normal": normal}


def coverage_guidance(
    detections: list[dict[str, Any]], res: tuple[int, int], *,
    min_frames: int = 8, min_zones: int = 7, min_tilt_deg: float = 15.0, min_tilted: int = 4,
) -> dict[str, Any]:
    """모은 보정 사진의 구역·기울기 충족 여부를 판정하고 한국어 안내 문장을 만든다."""
    w, h = res
    zone_counts = sum((d["zones"] for d in detections), np.zeros((3, 3), dtype=int))
    covered = zone_counts >= 2
    missing = [ZONE_NAMES[r * 3 + c] for r in range(3) for c in range(3) if not covered[r, c]]
    if detections:
        all_pts = np.vstack([d["img_pts"] for d in detections])
        x_span = float((all_pts[:, 0].max() - all_pts[:, 0].min()) / max(w, 1))
        y_span = float((all_pts[:, 1].max() - all_pts[:, 1].min()) / max(h, 1))
        normals = np.array([d["normal"] for d in detections], dtype=np.float64)
        tx_rng, ty_rng = float(np.ptp(normals[:, 0])), float(np.ptp(normals[:, 1]))
    else:
        x_span = y_span = tx_rng = ty_rng = 0.0
    tilts = [float(d["tilt_deg"]) for d in detections]
    tilted_n, max_tilt = sum(t >= min_tilt_deg for t in tilts), (max(tilts) if tilts else 0.0)

    reasons: list[str] = []
    if len(detections) < min_frames:
        reasons.append(f"유효한 사진이 부족합니다 ({len(detections)}/{min_frames}장).")
    if int(covered.sum()) < min_zones:
        reasons.append(f"화면 구역 분포가 부족합니다 ({int(covered.sum())}/9구역, 부족: {', '.join(missing)}).")
    if x_span < 0.55 or y_span < 0.55:
        reasons.append(f"코너가 화면 한쪽에 몰려 있습니다 (가로 {x_span * 100:.0f}%, 세로 {y_span * 100:.0f}%; 각 55% 이상 필요).")
    if tilted_n < min_tilted or max_tilt < 18.0:
        reasons.append(f"판을 기울인 사진이 부족합니다 ({min_tilt_deg:.0f}도 이상 {tilted_n}/{min_tilted}장, 최대 {max_tilt:.1f}도). 정면 사진만으로는 초점거리를 정확히 잴 수 없습니다.")
    elif tx_rng < 0.25 and ty_rng < 0.25:
        reasons.append("판의 기울임 방향이 한쪽으로만 몰려 있습니다. 좌우와 상하로 번갈아 기울여 찍어 주세요.")

    hints: list[str] = []
    if missing:
        hints.append(f"부족한 구역: {', '.join(missing)}")
    if tilted_n < min_tilted or max_tilt < 18.0:
        hints.append(f"기울기 부족: 상하·좌우로 20~40도 기울인 사진 더 필요 ({tilted_n}/{min_tilted}장)")
    elif tx_rng < 0.25:
        hints.append("기울기 안내: 좌우로 기울인 사진을 더 찍어 주세요")
    elif ty_rng < 0.25:
        hints.append("기울기 안내: 상하로 기울인 사진을 더 찍어 주세요")
    return {
        "ok": not reasons, "reasons": reasons, "covered_zones": int(covered.sum()), "missing_zones": missing,
        "x_span_ratio": round(x_span, 3), "y_span_ratio": round(y_span, 3),
        "tilted_count": tilted_n, "max_tilt_deg": round(max_tilt, 1),
        "summary_ko": " / ".join(hints) if hints else "구역과 기울기 조건을 모두 채웠습니다.",
    }


# ---- 렌즈 내부 보정 (요구 2) ----


def calibrate_lens(
    images: list[np.ndarray], spec: BoardSpec, *, max_reproj_px: float = 1.0, max_zone_px: float = 2.0, min_frames: int = 8
) -> dict[str, Any]:
    """원본 영상 묶음에서 카메라 초점거리·주점·왜곡 계수를 구하고 품질을 판정한다."""
    if not images:
        return {"ok": False, "reasons": ["입력 영상이 없습니다."], "used_frames": 0}
    h0, w0 = _to_gray(images[0]).shape[:2]
    res = (w0, h0)
    detections: list[dict[str, Any]] = []
    for idx, img in enumerate(images):
        gray = _to_gray(img)
        if (gray.shape[1], gray.shape[0]) != res:
            raise ValueError(f"{idx}번 영상 해상도({gray.shape[1]}x{gray.shape[0]})가 첫 장({w0}x{h0})과 다릅니다.")
        det = detect_board(gray, spec)
        if det is not None:
            detections.append(det)

    cov = coverage_guidance(detections, res, min_frames=min_frames)
    if not cov["ok"]:
        return {"ok": False, "reasons": cov["reasons"], "used_frames": len(detections), "resolution": [w0, h0], "coverage": cov}

    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera(
        [d["obj_pts"].astype(np.float32) for d in detections],
        [d["img_pts"].astype(np.float32) for d in detections],
        res, None, None,
    )
    dist5 = dist.reshape(-1)[:5].astype(float)
    zone_sq: list[list[float]] = [[] for _ in range(9)]
    all_sq: list[float] = []
    for d, rv, tv in zip(detections, rvecs, tvecs):
        proj = cv2.projectPoints(d["obj_pts"], rv, tv, k, dist5)[0].reshape(-1, 2)
        err2 = np.sum((proj - d["img_pts"]) ** 2, axis=1)
        all_sq.extend(err2.tolist())
        zx = np.clip((d["img_pts"][:, 0] / w0 * 3.0).astype(int), 0, 2)
        zy = np.clip((d["img_pts"][:, 1] / h0 * 3.0).astype(int), 0, 2)
        for zi, e2 in zip(zy * 3 + zx, err2):
            zone_sq[int(zi)].append(float(e2))

    rms_px = float(math.sqrt(np.mean(all_sq))) if all_sq else float(rms)
    zone_rms = {ZONE_NAMES[i]: (round(math.sqrt(float(np.mean(v))), 4) if v else None) for i, v in enumerate(zone_sq)}
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    reasons: list[str] = []
    if not np.isfinite([fx, fy, cx, cy, *dist5]).all() or fx <= 0 or fy <= 0:
        reasons.append("계산된 초점거리 또는 왜곡 계수가 비정상입니다.")
    elif abs(fx - fy) / max(fx, fy) > 0.15:
        reasons.append(f"가로·세로 초점거리 차이가 너무 큽니다 (fx={fx:.1f}, fy={fy:.1f}).")
    if not (0.0 < cx < w0 and 0.0 < cy < h0):
        reasons.append(f"광축 중심({cx:.1f}, {cy:.1f})이 화면 밖으로 계산되었습니다.")
    if rms_px > max_reproj_px:
        reasons.append(f"재투영 오차({rms_px:.3f}px)가 기준({max_reproj_px:.2f}px)보다 큽니다.")
    bad_zones = [f"{z}({v:.2f}px)" for z, v in zone_rms.items() if v is not None and v > max_zone_px]
    if bad_zones:
        reasons.append(f"일부 구역 재투영 오차가 큽니다(기준 {max_zone_px:.2f}px): {', '.join(bad_zones)}")

    intr = {"fx": round(fx, 4), "fy": round(fy, 4), "cx": round(cx, 4), "cy": round(cy, 4), "dist": [round(float(v), 6) for v in dist5]}
    return {"ok": not reasons, "reasons": reasons, "resolution": [w0, h0], "intrinsics": intr,
            "rms_px": round(rms_px, 4), "zone_rms_px": zone_rms, "used_frames": len(detections), "coverage": cov}


# ---- 고정 카메라 외부 위치 보정 + 상부 RGB-D 깊이 점검 (요구 3, 4) ----


@dataclass(frozen=True)
class BoardPlacement:
    """셀 좌표(mm, z=0은 벨트 윗면)에서의 보드 배치.

    facing="up": 패턴이 위(+Z)를 향함. yaw=0이면 패턴 +X -> 셀 +X, 패턴 +Y -> 셀 -Y.
    facing="down": 패턴이 아래(-Z)를 향함(검사 카메라 위). yaw=0이면 패턴 +X -> 셀 -X, 패턴 +Y -> 셀 -Y.
    """

    center_mm: tuple[float, float, float]
    yaw_deg: float = 0.0
    facing: str = "up"


def board_to_cell_transform(spec: BoardSpec, placement: BoardPlacement) -> tuple[np.ndarray, np.ndarray]:
    """보드 로컬 좌표(mm) -> 셀 좌표(mm, z=0은 벨트 윗면)의 (R_b2w, t_b2w)."""
    if placement.facing not in ("up", "down"):
        raise ValueError(f"facing은 'up' 또는 'down'이어야 합니다: {placement.facing!r}")
    c, s = math.cos(math.radians(placement.yaw_deg)), math.sin(math.radians(placement.yaw_deg))
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    r_b2w = rz @ (np.diag([1.0, -1.0, -1.0]) if placement.facing == "up" else np.diag([-1.0, -1.0, 1.0]))
    return r_b2w, np.asarray(placement.center_mm, dtype=np.float64) - r_b2w @ spec.center_board_mm


def pose_from_rt(r_c2w: np.ndarray, eye_mm: np.ndarray, target_dist_mm: float = 600.0) -> dict[str, list[float]]:
    """카메라->대상좌표계 강체변환(열=[right, down, fwd])을 eye/target/up 형식으로 바꾼다."""
    eye = np.asarray(eye_mm, dtype=np.float64).reshape(3)
    fwd = np.asarray(r_c2w[:, 2], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up = -np.asarray(r_c2w[:, 1], dtype=np.float64)
    up /= np.linalg.norm(up)
    target = eye + float(max(target_dist_mm, 50.0)) * fwd
    return {"eye": [round(float(v), 3) for v in eye], "target": [round(float(v), 3) for v in target], "up": [round(float(v), 6) for v in up]}


def _same_placement(a: BoardPlacement, b: BoardPlacement) -> bool:
    pos_diff = float(np.linalg.norm(np.asarray(a.center_mm, float) - np.asarray(b.center_mm, float)))
    yaw_diff = abs(((a.yaw_deg - b.yaw_deg + 180.0) % 360.0) - 180.0)
    return a.facing == b.facing and pos_diff < 5.0 and yaw_diff < 5.0


def calibrate_fixed_pose(
    fit_samples: list[tuple[np.ndarray, BoardPlacement]],
    check_samples: list[tuple[np.ndarray, BoardPlacement]],
    spec: BoardSpec,
    intrinsics: dict[str, Any],
    *,
    max_check_mm: float = 5.0,
) -> dict[str, Any]:
    """고정 카메라의 셀 좌표(mm) 위치를 적합하고 별도 검증 위치에서 오차(mm)를 확인한다."""
    if not fit_samples:
        raise ValueError("위치 계산용 촬영 자료(--fit)가 하나 이상 필요합니다.")
    if not check_samples:
        raise ValueError("재는 데 쓰지 않은 별도 검증 자료(--check)가 하나 이상 필요합니다.")
    if any(_same_placement(cp, fp) for _, cp in check_samples for _, fp in fit_samples):
        raise ValueError("검증 위치(--check)는 적합 위치(--fit)와 다른 자리여야 합니다.")

    k, dist = _k_dist_from_dict(intrinsics)
    fit_cell, fit_img = [], []
    init: tuple[int, np.ndarray, np.ndarray, float] | None = None
    for idx, (img, place) in enumerate(fit_samples):
        det = detect_board(img, spec)
        if det is None:
            raise ValueError(f"적합 {idx + 1}번 영상에서 ChArUco 판을 찾지 못했습니다.")
        r_b2w, t_b2w = board_to_cell_transform(spec, place)
        fit_cell.append(det["obj_pts"] @ r_b2w.T + t_b2w)
        fit_img.append(det["img_pts"])
        rv_b, tv_b = _solve_board_pnp(det["obj_pts"], det["img_pts"], k, dist)
        r_w2c = cv2.Rodrigues(rv_b)[0] @ r_b2w.T
        t_w2c = tv_b.reshape(3) - r_w2c @ t_b2w
        if init is None or len(det["ids"]) > init[0]:
            init = (len(det["ids"]), r_w2c, t_w2c, float(np.linalg.norm(tv_b)))

    assert init is not None
    all_cell, all_img = np.vstack(fit_cell), np.vstack(fit_img)
    ok, rvec, tvec = cv2.solvePnP(all_cell, all_img, k, dist, cv2.Rodrigues(init[1])[0], init[2].reshape(3, 1), useExtrinsicGuess=True)
    if not ok:
        raise ValueError("셀 좌표 기준 카메라 위치 최적화에 실패했습니다.")
    rvec, tvec = cv2.solvePnPRefineLM(all_cell, all_img, k, dist, rvec, tvec)
    r_c2w = cv2.Rodrigues(rvec)[0].T
    eye = (-r_c2w @ tvec.reshape(3)).reshape(3)
    fit_proj = cv2.projectPoints(all_cell, rvec, tvec, k, dist)[0].reshape(-1, 2)
    fit_reproj_px = float(np.sqrt(np.mean(np.sum((fit_proj - all_img) ** 2, axis=1))))

    check_reports: list[dict[str, Any]] = []
    for idx, (img, place) in enumerate(check_samples):
        det = detect_board(img, spec)
        if det is None:
            raise ValueError(f"검증 {idx + 1}번 영상에서 ChArUco 판을 찾지 못했습니다.")
        r_b2w, t_b2w = board_to_cell_transform(spec, place)
        pts_true = det["obj_pts"] @ r_b2w.T + t_b2w
        proj = cv2.projectPoints(pts_true, rvec, tvec, k, dist)[0].reshape(-1, 2)
        reproj_px = float(np.sqrt(np.mean(np.sum((proj - det["img_pts"]) ** 2, axis=1))))
        rv_c, tv_c = _solve_board_pnp(det["obj_pts"], det["img_pts"], k, dist)
        r_b2c = cv2.Rodrigues(rv_c)[0]
        pts_est = (det["obj_pts"] @ r_b2c.T + tv_c.reshape(3)) @ r_c2w.T + eye
        errs = np.linalg.norm(pts_est - pts_true, axis=1)
        center_est = r_c2w @ (r_b2c @ spec.center_board_mm + tv_c.reshape(3)) + eye
        center_err = float(np.linalg.norm(center_est - np.asarray(place.center_mm, float)))
        check_reports.append({
            "center_mm": list(place.center_mm), "reproj_px": round(reproj_px, 4),
            "center_err_mm": round(center_err, 3), "corner_rms_mm": round(float(np.sqrt(np.mean(errs ** 2))), 3),
            "corner_max_mm": round(float(errs.max()), 3),
        })

    check_max_mm = max(r["center_err_mm"] for r in check_reports)
    reasons = [f"별도 검증 위치 오차({check_max_mm:.2f}mm)가 기준({max_check_mm:.2f}mm)보다 큽니다."] if check_max_mm > max_check_mm else []
    return {
        "ok": not reasons, "reasons": reasons, "pose": pose_from_rt(r_c2w, eye, target_dist_mm=init[3]),
        "R_c2w": r_c2w.tolist(), "fit_reproj_px": round(fit_reproj_px, 4),
        "check_reports": check_reports, "check_max_mm": round(check_max_mm, 3),
    }


def check_rgbd_depth(rgb: np.ndarray, depth_m: np.ndarray, spec: BoardSpec, intrinsics: dict[str, Any]) -> dict[str, Any]:
    """상부 RGB-D 판 평면의 실측 깊이와 RGB로 계산한 거리를 비교해 치우침·흔들림(mm)만 보고한다."""
    det = detect_board(rgb, spec)
    if det is None:
        raise ValueError("깊이 점검용 RGB 영상에서 ChArUco 판을 찾지 못했습니다.")
    k, dist = _k_dist_from_dict(intrinsics)
    rvec, tvec = _solve_board_pnp(det["obj_pts"], det["img_pts"], k, dist)
    n_c = cv2.Rodrigues(rvec)[0][:, 2]
    d_plane = float(n_c @ tvec.reshape(3))

    h, w = depth_m.shape[:2]
    hull = cv2.convexHull(det["img_pts"].astype(np.float32)).reshape(-1, 2)
    shrunk = np.rint(hull.mean(0) + (hull - hull.mean(0)) * 0.90).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, shrunk, 1)
    inside = mask > 0
    d_arr = np.asarray(depth_m, dtype=np.float64)
    vs, us = np.nonzero(inside & np.isfinite(d_arr) & (d_arr > 0.0))
    if len(us) < 20:
        raise ValueError(f"판 안쪽의 유효한 깊이 화소가 부족합니다 ({len(us)}개).")
    norm_xy = cv2.undistortPoints(np.stack([us, vs], 1).astype(np.float64).reshape(-1, 1, 2), k, dist).reshape(-1, 2)
    denom = norm_xy[:, 0] * n_c[0] + norm_xy[:, 1] * n_c[1] + n_c[2]
    good = np.abs(denom) > 1e-6
    z_rgb_mm = d_plane / denom[good]
    z_depth_mm = d_arr[vs[good], us[good]] * 1000.0
    diff = z_depth_mm - z_rgb_mm
    return {
        "valid_pixels": int(good.sum()), "valid_ratio": round(float(good.sum() / max(int(inside.sum()), 1)), 4),
        "rgb_mean_mm": round(float(np.mean(z_rgb_mm)), 3), "depth_mean_mm": round(float(np.mean(z_depth_mm)), 3),
        "bias_mean_mm": round(float(np.mean(diff)), 3), "bias_median_mm": round(float(np.median(diff)), 3),
        "std_mm": round(float(np.std(diff)), 3), "p95_abs_mm": round(float(np.percentile(np.abs(diff), 95)), 3),
    }


# ---- 손목 카메라 Hand-Eye 계산 (요구 5) ----


@dataclass(frozen=True)
class WristSample:
    """손목 카메라 Hand-Eye 보정용 (팔 자세 4x4 mm, 판 영상) 짝."""

    gripper_pose: np.ndarray  # T_base_from_gripper (4x4 mm, so101.links()["gripper_link"] 규약)
    image: np.ndarray | None = None
    image_path: str | None = None


def load_wrist_dataset(path: str | Path) -> tuple[str, str, list[WristSample]]:
    """손목 보정 JSON 자료를 읽어 (mount, board_name, samples)를 돌려준다."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    raw = data.get("samples")
    if not isinstance(raw, list) or not raw:
        raise ValueError("손목 보정 JSON에 'samples' 목록이 있어야 합니다.")
    samples: list[WristSample] = []
    for idx, item in enumerate(raw):
        pose = np.asarray(item["gripper_pose"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{idx}번 샘플의 gripper_pose는 유한한 4x4 행렬(mm)이어야 합니다.")
        ip = Path(item["image"])
        if not ip.is_absolute():
            ip = p.parent / ip
        samples.append(WristSample(pose, np.asarray(Image.open(ip).convert("RGB")), str(ip)))
    return str(data.get("mount") or "arm2"), str(data.get("board") or "small"), samples


def _make_T(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3], m[:3, 3] = r, np.asarray(t, dtype=np.float64).reshape(3)
    return m


def _inv_T(m: np.ndarray) -> np.ndarray:
    return _make_T(m[:3, :3].T, -m[:3, :3].T @ m[:3, 3])


def _average_se3(mats: list[np.ndarray]) -> np.ndarray:
    u, _, vt = np.linalg.svd(sum(m[:3, :3] for m in mats))
    return _make_T(u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt, np.mean([m[:3, 3] for m in mats], axis=0))


def _refine_hand_eye_lm(
    x0: np.ndarray, z0: np.ndarray, t_b2g: list[np.ndarray], obj_list: list[np.ndarray],
    img_list: list[np.ndarray], k: np.ndarray, dist: np.ndarray, max_iter: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """재투영 오차 최소화(LM, numpy 전용)로 X(T_gripper_from_cam)와 Z(T_base_from_board)를 정밀화한다."""
    params = np.concatenate([cv2.Rodrigues(x0[:3, :3])[0].ravel(), x0[:3, 3], cv2.Rodrigues(z0[:3, :3])[0].ravel(), z0[:3, 3]])
    t_g2b = [_inv_T(m) for m in t_b2g]

    def residuals(p: np.ndarray) -> np.ndarray:
        x_inv = _inv_T(_make_T(cv2.Rodrigues(p[0:3])[0], p[3:6]))
        z_mat = _make_T(cv2.Rodrigues(p[6:9])[0], p[9:12])
        errs = []
        for g2b, obj, obs in zip(t_g2b, obj_list, img_list):
            t_cb = x_inv @ g2b @ z_mat
            proj = cv2.projectPoints(obj, cv2.Rodrigues(t_cb[:3, :3])[0], t_cb[:3, 3].reshape(3, 1), k, dist)[0]
            errs.append((proj.reshape(-1, 2) - obs).ravel())
        return np.concatenate(errs)

    r0, lam = residuals(params), 1e-3
    cost = float(r0 @ r0)
    eps = np.array([1e-5, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3] * 2)
    for _ in range(max_iter):
        jac = np.column_stack([(residuals(params + np.eye(12)[j] * eps[j]) - r0) / eps[j] for j in range(12)])
        jtj = jac.T @ jac
        step = -np.linalg.solve(jtj + lam * np.diag(np.maximum(np.diag(jtj), 1e-8)), jac.T @ r0)
        rc = residuals(params + step)
        if float(rc @ rc) < cost:
            params, r0, cost, lam = params + step, rc, float(rc @ rc), max(lam * 0.3, 1e-7)
            if float(np.linalg.norm(step)) < 1e-7:
                break
        else:
            lam = min(lam * 5.0, 1e6)
    return _make_T(cv2.Rodrigues(params[0:3])[0], params[3:6]), _make_T(cv2.Rodrigues(params[6:9])[0], params[9:12])


def calibrate_wrist_hand_eye(
    samples: list[WristSample], spec: BoardSpec, intrinsics: dict[str, Any], *,
    mount: str = "arm2", min_samples: int = 6, max_reproj_px: float = 1.5,
) -> dict[str, Any]:
    """팔 자세(gripper_link)와 고정 보드 사진 짝에서 그리퍼 기준 손목 카메라 위치를 구한다."""
    k, dist = _k_dist_from_dict(intrinsics)
    r_g2b, t_g2b, r_b2c, t_b2c, t_b2g, t_c2b, obj_l, img_l = [], [], [], [], [], [], [], []
    for s in samples:
        if s.image is None:
            raise ValueError("WristSample.image가 비어 있습니다.")
        det = detect_board(s.image, spec)
        if det is None:
            continue
        rv, tv = _solve_board_pnp(det["obj_pts"], det["img_pts"], k, dist)
        rot_bc = cv2.Rodrigues(rv)[0]
        pose = np.asarray(s.gripper_pose, dtype=np.float64)
        r_g2b.append(pose[:3, :3])
        t_g2b.append(pose[:3, 3].reshape(3, 1))
        r_b2c.append(rot_bc)
        t_b2c.append(tv.reshape(3, 1))
        t_b2g.append(pose)
        t_c2b.append(_make_T(rot_bc, tv))
        obj_l.append(det["obj_pts"])
        img_l.append(det["img_pts"])

    if len(t_b2g) < min_samples:
        return {"ok": False, "reasons": [f"유효한 손목 자세-사진 짝이 부족합니다 ({len(t_b2g)}/{min_samples}개)."], "used_samples": len(t_b2g)}
    sv = np.linalg.svd(np.array([cv2.Rodrigues(r_g2b[0].T @ r)[0].ravel() for r in r_g2b[1:]]), compute_uv=False)
    if len(sv) < 2 or sv[0] < math.radians(10.0) or sv[1] < math.radians(5.0):
        return {"ok": False, "reasons": ["팔 자세의 회전 방향이 부족합니다. 손목을 서로 다른 두 축 이상으로 돌려 찍어 주세요."], "used_samples": len(t_b2g)}

    best_x = best_z = None
    best_score = float("inf")
    for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_DANIILIDIS, cv2.CALIB_HAND_EYE_TSAI):
        try:
            rx_m, tx_m = cv2.calibrateHandEye(r_g2b, t_g2b, r_b2c, t_b2c, method=method)
            xc = _make_T(rx_m, tx_m)
            zs = [g @ xc @ c for g, c in zip(t_b2g, t_c2b)]
            za = _average_se3(zs)
            sc = float(np.mean([np.linalg.norm(z[:3, 3] - za[:3, 3]) for z in zs]))
            if math.isfinite(sc) and sc < best_score:
                best_score, best_x, best_z = sc, xc, za
        except cv2.error:
            continue
    if best_x is None or best_z is None:
        return {"ok": False, "reasons": ["Hand-Eye 초기해 계산에 실패했습니다."], "used_samples": len(t_b2g)}

    x_opt, z_opt = _refine_hand_eye_lm(best_x, best_z, t_b2g, obj_l, img_l, k, dist)
    x_inv = _inv_T(x_opt)
    sq_errs, pos_devs, ang_devs = [], [], []
    for g, c_mat, obj, obs in zip(t_b2g, t_c2b, obj_l, img_l):
        t_cb = x_inv @ _inv_T(g) @ z_opt
        proj = cv2.projectPoints(obj, cv2.Rodrigues(t_cb[:3, :3])[0], t_cb[:3, 3].reshape(3, 1), k, dist)[0].reshape(-1, 2)
        sq_errs.extend(np.sum((proj - obs) ** 2, axis=1).tolist())
        zi = g @ x_opt @ c_mat
        pos_devs.append(float(np.linalg.norm(zi[:3, 3] - z_opt[:3, 3])))
        ang_devs.append(math.degrees(math.acos(float(np.clip((np.trace(zi[:3, :3].T @ z_opt[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))))

    reproj_rms = float(math.sqrt(np.mean(sq_errs)))
    reasons = [f"손목 재투영 오차({reproj_rms:.3f}px)가 기준({max_reproj_px:.2f}px)보다 큽니다."] if reproj_rms > max_reproj_px else []
    pose = pose_from_rt(x_opt[:3, :3], x_opt[:3, 3], target_dist_mm=150.0)
    return {
        "ok": not reasons, "reasons": reasons, "mount": mount, "frame": "gripper_link",
        "pose": pose, "workcell_entry": {"mount": mount, **pose}, "T_gripper_from_cam": x_opt.tolist(),
        "reproj_rms_px": round(reproj_rms, 4), "board_consistency_mm": round(float(np.max(pos_devs)), 3),
        "board_consistency_deg": round(float(np.max(ang_devs)), 3), "used_samples": len(t_b2g),
    }


# ---- 주석 보존 YAML 갱신 (요구 6) ----


def _fmt_yaml_val(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        text = f"{val:.6f}".rstrip("0")
        return text + "0" if text.endswith(".") else text
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False) if re.search(r"[:#\s]", val) else val
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_fmt_yaml_val(v) for v in val) + "]"
    raise TypeError(f"YAML 직렬화 불가: {type(val)}")


def _split_comment(line: str) -> tuple[str, str]:
    sq = dq = False
    for i, ch in enumerate(line):
        if ch == "'" and not dq:
            sq = not sq
        elif ch == '"' and not sq:
            dq = not dq
        elif ch == "#" and not sq and not dq and (i == 0 or line[i - 1].isspace()):
            body = line[:i].rstrip(" ")
            return body, line[len(body) :]
    return line, ""


def _block_end(lines: list[str], start: int, indent: int) -> int:
    i = start + 1
    while i < len(lines):
        st = lines[i].strip()
        if st and not st.startswith("#") and (len(lines[i]) - len(lines[i].lstrip(" "))) <= indent:
            break
        i += 1
    return i


def _find_key(lines: list[str], start: int, end: int, key: str, expected_indent: int | None = None) -> tuple[int, int] | None:
    pat = re.compile(rf"^(\s*){re.escape(key)}\s*:(.*)$")
    for i in range(start, end):
        st = lines[i].strip()
        if st and not st.startswith("#") and (m := pat.match(lines[i])):
            ind = len(m.group(1))
            if expected_indent is None or ind == expected_indent:
                return i, ind
    return None


def _set_key(lines: list[str], start: int, end: int, key: str, val: Any, child_indent: int) -> list[str]:
    if found := _find_key(lines, start, end, key, expected_indent=child_indent):
        idx, ind = found
        _, comment = _split_comment(lines[idx])
        return lines[:idx] + [f"{' ' * ind}{key}: {_fmt_yaml_val(val)}{comment}"] + lines[_block_end(lines, idx, ind) :]
    ins = end
    while ins > start and not lines[ins - 1].strip():
        ins -= 1
    return lines[:ins] + [f"{' ' * child_indent}{key}: {_fmt_yaml_val(val)}"] + lines[ins:]


def update_camera_yaml(path: str | Path, cam_name: str, updates: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    """다른 항목과 주석을 보존하면서 지정 카메라의 값만 YAML에 갱신한다."""
    cfg_path = Path(path)
    orig_text = cfg_path.read_text(encoding="utf-8")
    before = load_camera_config(cfg_path)
    if cam_name not in before["cameras"]:
        raise CameraConfigError(f"설정에 없는 카메라 이름입니다: {cam_name!r}")
    previous = {k: (before["cameras"][cam_name] or {}).get(k) for k in updates}

    lines = orig_text.splitlines()
    cams_hdr = _find_key(lines, 0, len(lines), "cameras", expected_indent=0)
    if cams_hdr is None:
        raise CameraConfigError("YAML에서 최상위 'cameras:' 블록을 찾을 수 없습니다.")
    cam_hdr = _find_key(lines, cams_hdr[0] + 1, _block_end(lines, *cams_hdr), cam_name)
    if cam_hdr is None:
        raise CameraConfigError(f"YAML에서 카메라 블록 '{cam_name}:'을 찾을 수 없습니다.")
    cs, ci = cam_hdr
    ce = _block_end(lines, cs, ci)
    child_ind = next((len(l) - len(l.lstrip(" ")) for l in lines[cs + 1 : ce] if l.strip() and not l.strip().startswith("#")), ci + 2)

    for key, val in updates.items():
        ce = _block_end(lines, cs, ci)
        if isinstance(val, dict):
            sec = _find_key(lines, cs + 1, ce, key, expected_indent=child_ind)
            if sec is None:
                ins = ce
                while ins > cs + 1 and not lines[ins - 1].strip():
                    ins -= 1
                block = [f"{' ' * child_ind}{key}:"] + [f"{' ' * (child_ind + 2)}{sk}: {_fmt_yaml_val(sv)}" for sk, sv in val.items()]
                lines = lines[:ins] + block + lines[ins:]
            else:
                ss, si = sec
                se = _block_end(lines, ss, si)
                sub_ind = next((len(l) - len(l.lstrip(" ")) for l in lines[ss + 1 : se] if l.strip() and not l.strip().startswith("#")), si + 2)
                for sk, sv in val.items():
                    lines = _set_key(lines, ss + 1, _block_end(lines, ss, si), sk, sv, sub_ind)
        else:
            lines = _set_key(lines, cs + 1, ce, key, val, child_ind)

    new_text = "\n".join(lines) + ("\n" if orig_text.endswith("\n") else "")
    after = yaml.safe_load(new_text)
    if not isinstance(after, dict) or cam_name not in (after.get("cameras") or {}):
        raise CameraConfigError("갱신된 YAML 검증에 실패했습니다.")
    for other, oval in before["cameras"].items():
        if other != cam_name and after["cameras"].get(other) != oval:
            raise CameraConfigError(f"다른 카메라({other}) 설정이 의도치 않게 변경되어 쓰기를 중단했습니다.")
    if not dry_run:
        cfg_path.write_text(new_text, encoding="utf-8")
    return {"previous": previous, "updated": updates, "written": not dry_run}


# ---- CLI ----


def parse_placement_arg(text: str) -> tuple[str, BoardPlacement]:
    """'경로(또는 live)@x,y,z[,yaw[,up|down]]' 형식의 위치 인자를 파싱한다."""
    if "@" not in text:
        raise argparse.ArgumentTypeError("형식은 '경로(또는 live)@x,y,z[,yaw[,up|down]]'입니다.")
    src, rest = text.rsplit("@", 1)
    parts = [p.strip() for p in rest.split(",")]
    if len(parts) not in (3, 4, 5):
        raise argparse.ArgumentTypeError("좌표는 x,y,z[,yaw[,up|down]] 형식이어야 합니다.")
    facing = parts[4].lower() if len(parts) == 5 else "up"
    if facing not in ("up", "down"):
        raise argparse.ArgumentTypeError("방향은 up 또는 down이어야 합니다.")
    return src, BoardPlacement((float(parts[0]), float(parts[1]), float(parts[2])), float(parts[3]) if len(parts) >= 4 else 0.0, facing)


def _load_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _save_with_preview(cfg_path: str | Path, cam_name: str, updates: dict[str, Any], dry_run: bool) -> None:
    prev = update_camera_yaml(cfg_path, cam_name, updates, dry_run=True)["previous"]
    print(f"\n== [{cam_name}] 설정 변경 내용 (이전 값 -> 새 값) ==")
    for key, new_val in updates.items():
        print(f"  {key} 이전: {prev.get(key)}")
        print(f"  {key} 새값: {new_val}")
    if not dry_run:
        update_camera_yaml(cfg_path, cam_name, updates, dry_run=False)
        print(f"저장 완료: {cfg_path}")


def _capture_lens_live(manager: CameraManager, cam_name: str, spec: BoardSpec, count: int, prompt_fn=input) -> list[np.ndarray]:
    images, detections = [], []
    print(f"[{cam_name}] 원본 영상으로 {count}장 수집을 시작합니다. Enter로 촬영, q로 종료합니다.")
    while len(images) < count:
        if prompt_fn(f"  촬영 ({len(images)}/{count}) [Enter=찍기, q=종료]: ").strip().lower() == "q":
            break
        rgb = manager.shoot(cam_name, depth=False, rectify=False)["rgb"]
        det = detect_board(rgb, spec)
        if det is None:
            print("    판이 보이지 않거나 코너가 6개 미만입니다. 다시 찍어 주세요.")
            continue
        images.append(rgb)
        detections.append(det)
        cov = coverage_guidance(detections, det["res"])
        print(f"    검출 성공: 코너 {len(det['ids'])}개, 기울기 {det['tilt_deg']:.1f}도 | {cov['summary_ko']}")
    return images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m real.calibrate_cameras", description="OmniScan 실물 카메라 렌즈·위치·손목 보정 도구")
    sub = parser.add_subparsers(dest="command", required=True)
    pb = sub.add_parser("board", help="A4 인쇄용 ChArUco 판(100mm 확인 막대 포함) 생성")
    pb.add_argument("--size", choices=("large", "small", "both"), default="both")
    pb.add_argument("--out", default="out/boards")
    pb.add_argument("--format", choices=("pdf", "png", "both"), default="both")
    pb.add_argument("--dpi", type=int, default=DEFAULT_DPI)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--measured-bar-mm", type=float, default=None, help="자로 잰 100mm 막대 실제 길이(mm)")
        p.add_argument("--measured-square-mm", type=float, default=None, help="자로 잰 한 칸 실제 크기(mm)")
        p.add_argument("--dry-run", action="store_true", help="YAML에 저장하지 않고 결과만 확인")

    pl = sub.add_parser("lens", help="단일 카메라 렌즈 초점거리·왜곡 보정")
    pl.add_argument("camera")
    pl.add_argument("--config", required=True)
    pl.add_argument("--board", choices=("large", "small"), required=True)
    pl.add_argument("--images", default=None, help="원본 사진 폴더 (비우면 카메라에서 직접 촬영)")
    pl.add_argument("--count", type=int, default=18)
    pl.add_argument("--max-reproj-px", type=float, default=1.0)
    add_common(pl)

    pp = sub.add_parser("pose", help="고정 카메라의 셀 좌표(mm) 위치 보정 및 별도 검증")
    pp.add_argument("camera")
    pp.add_argument("--config", required=True)
    pp.add_argument("--board", choices=("large", "small"), required=True)
    pp.add_argument("--fit", action="append", required=True, help="이미지(또는 live)@x,y,z[,yaw[,up|down]]")
    pp.add_argument("--check", action="append", required=True, help="별도 검증: 이미지(또는 live)@x,y,z[,yaw[,up|down]]")
    pp.add_argument("--depth", action="store_true", help="상부 RGB-D 깊이 치우침·흔들림 보고")
    pp.add_argument("--max-check-mm", type=float, default=5.0)
    add_common(pp)

    pw = sub.add_parser("wrist", help="손목 카메라 Hand-Eye 변환 계산 (JSON 자료 입력)")
    pw.add_argument("camera")
    pw.add_argument("--config", required=True)
    pw.add_argument("--dataset", required=True)
    add_common(pw)
    return parser


def main(argv: list[str] | None = None, *, backends: dict[str, Any] | None = None, prompt_fn=input) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "board":
        paths = save_board_files(["large", "small"] if args.size == "both" else [args.size], args.out, fmt=args.format, dpi=args.dpi)
        print(f"ChArUco A4 인쇄 판 {len(paths)}개 생성 완료:")
        for p in paths:
            print(f"  - {p}")
        return 0

    if args.command == "lens":
        spec = effective_board(args.board, measured_bar_mm=args.measured_bar_mm, measured_square_mm=args.measured_square_mm)
        if args.images:
            images = [_load_image(p) for p in sorted(Path(args.images).iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
        else:
            with CameraManager(args.config, backends=backends) as mgr:
                images = _capture_lens_live(mgr, args.camera, spec, args.count, prompt_fn=prompt_fn)
        res = calibrate_lens(images, spec, max_reproj_px=args.max_reproj_px)
        if not res["ok"]:
            print(f"[{args.camera}] 렌즈 보정 거절 (저장하지 않음):", file=sys.stderr)
            for r in res["reasons"]:
                print(f"  - {r}", file=sys.stderr)
            return 1
        print(f"[{args.camera}] 렌즈 보정 완료: {res['used_frames']}장, 재투영 오차 {res['rms_px']:.4f}px")
        print("  구역별 오차(px): " + ", ".join(f"{k}={v}" for k, v in res["zone_rms_px"].items() if v is not None))
        _save_with_preview(args.config, args.camera, {"resolution": res["resolution"], "intrinsics": res["intrinsics"]}, args.dry_run)
        return 0

    cfg = load_camera_config(args.config)
    cam_cfg = cfg["cameras"].get(args.camera)
    if cam_cfg is None:
        raise CameraConfigError(f"설정에 없는 카메라입니다: {args.camera}")

    if args.command == "pose":
        spec = effective_board(args.board, measured_bar_mm=args.measured_bar_mm, measured_square_mm=args.measured_square_mm)
        fit_p, chk_p = [parse_placement_arg(s) for s in args.fit], [parse_placement_arg(s) for s in args.check]
        fit_s, chk_s, depth_pair = [], [], None
        if any(src == "live" for src, _ in fit_p + chk_p):
            with CameraManager(args.config, backends=backends) as mgr:
                use_depth = args.depth or str(cam_cfg.get("kind", "")).lower() == "astra"
                for tag, parsed, dst in (("적합", fit_p, fit_s), ("검증", chk_p, chk_s)):
                    for src, pl in parsed:
                        if src == "live":
                            prompt_fn(f"  [{tag}] 판을 {pl.center_mm}mm (yaw={pl.yaw_deg}도, {pl.facing})에 놓고 Enter: ")
                            shot = mgr.shoot(args.camera, depth=use_depth and depth_pair is None, rectify=False)
                            dst.append((shot["rgb"], pl))
                            if shot.get("depth") is not None and depth_pair is None:
                                depth_pair = (shot["rgb"], shot["depth"])
                        else:
                            dst.append((_load_image(src), pl))
        else:
            fit_s = [(_load_image(s), p) for s, p in fit_p]
            chk_s = [(_load_image(s), p) for s, p in chk_p]

        res = calibrate_fixed_pose(fit_s, chk_s, spec, cam_cfg.get("intrinsics"), max_check_mm=args.max_check_mm)
        print(f"[{args.camera}] 적합 재투영 오차: {res['fit_reproj_px']:.4f}px | 별도 검증 최대 중심 오차: {res['check_max_mm']:.3f}mm")
        for cr in res["check_reports"]:
            print(f"  검증 {cr['center_mm']}mm -> 중심 {cr['center_err_mm']:.3f}mm, 코너 RMS {cr['corner_rms_mm']:.3f}mm, 재투영 {cr['reproj_px']:.3f}px")
        if depth_pair is not None:
            dr = check_rgbd_depth(depth_pair[0], depth_pair[1], spec, cam_cfg.get("intrinsics"))
            print(f"  [RGB-D 깊이 점검 - 수정 안 함] 유효 {dr['valid_pixels']}px({dr['valid_ratio'] * 100:.1f}%), 치우침 평균 {dr['bias_mean_mm']:+.2f}mm (중앙값 {dr['bias_median_mm']:+.2f}mm), 흔들림(std) {dr['std_mm']:.2f}mm")
        if not res["ok"]:
            print(f"[{args.camera}] 위치 보정 거절 (저장하지 않음):", file=sys.stderr)
            for r in res["reasons"]:
                print(f"  - {r}", file=sys.stderr)
            return 1
        _save_with_preview(args.config, args.camera, {"pose": res["pose"]}, args.dry_run)
        return 0

    if args.command == "wrist":
        mount, board_name, samples = load_wrist_dataset(args.dataset)
        w_spec = effective_board(board_name, measured_bar_mm=args.measured_bar_mm, measured_square_mm=args.measured_square_mm)
        res = calibrate_wrist_hand_eye(samples, w_spec, cam_cfg.get("intrinsics"), mount=mount)
        if not res["ok"]:
            print(f"[{args.camera}] 손목 보정 거절 (저장하지 않음):", file=sys.stderr)
            for r in res["reasons"]:
                print(f"  - {r}", file=sys.stderr)
            return 1
        print(f"[{args.camera}] 손목 Hand-Eye 완료 ({res['used_samples']}개, {res['mount']}/{res['frame']}): 재투영 {res['reproj_rms_px']:.4f}px, 보드 일관성 {res['board_consistency_mm']:.3f}mm / {res['board_consistency_deg']:.3f}도")
        _save_with_preview(args.config, args.camera, {"mount": res["mount"], "pose": res["pose"]}, args.dry_run)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
