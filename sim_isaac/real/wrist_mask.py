"""실물 손목 카메라에서 닫힌 손가락이 가리는 자리를 여러 자세의 사진으로 추정한다.

셀이나 팔 제어 코드를 전혀 모른다. 손가락을 닫은 채 팔을 여러 자세(6~10개 권장)로
옮겨 찍은 사진(numpy 배열 또는 이미지 파일)만 받아, 여러 장에서 거의 변하지 않은 화소 중
배경이 원래 밋밋해 변하지 않은 곳(판정 불가)을 걸러 내고 손가락 가림 마스크를 만든다.

실행 예:
    python -m real.wrist_mask photos/ --out mask.png
    python -m real.wrist_mask img1.png img2.png ... --out mask.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np

WRIST_MASK_VERSION = 1
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class WristMaskResult:
    """손목 카메라 손가락 가림 마스크 추정 결과."""

    mask: np.ndarray  # 팽창까지 끝낸 최종 가림 마스크 (bool, HxW)
    raw_mask: np.ndarray  # 팽창 전 손가락 추정 마스크 (bool, HxW)
    uncertain_mask: np.ndarray  # 배경이 밋밋하거나 경계 단서가 없어 판정할 수 없는 화소 (bool, HxW)
    background_mask: np.ndarray  # 프레임 간 변동이 충분한 확실한 배경 화소 (bool, HxW)
    scales: np.ndarray  # 추정한 프레임별 상대 밝기 배율 (float32, N)
    stats: dict  # 요약 통계


def wrist_mask_key(wrist_cfg: dict, gripper_rad: float, fingers: Sequence[float | None]) -> str:
    """손목 카메라 설정(자리·화각·해상도)과 손가락 각·모양(깎은 양, 두께 mm)으로 마스크 파일 이름 키를 만든다."""
    spec = {
        "v": WRIST_MASK_VERSION,
        "eye": [round(float(v), 3) for v in wrist_cfg["eye"]],
        "target": [round(float(v), 3) for v in wrist_cfg["target"]],
        "up": [round(float(v), 3) for v in wrist_cfg["up"]],
        "hfov": round(float(wrist_cfg["hfov"]), 3),
        "resolution": [int(v) for v in wrist_cfg["resolution"]],
        "fingers": [None if v is None else round(float(v), 3) for v in fingers],
        "gripper_deg": round(math.degrees(float(gripper_rad)), 2),
    }
    digest = hashlib.sha1(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    w, h = spec["resolution"]
    hfov = f"{spec['hfov']:g}"
    grip = f"{spec['gripper_deg']:g}"
    return f"wrist_{w}x{h}_fov{hfov}_grip{grip}_{digest}"


def _to_float_rgb(images: Sequence[np.ndarray]) -> np.ndarray:
    if len(images) < 3:
        raise ValueError(f"손목 마스크를 추정하려면 서로 다른 자세의 사진이 최소 3장 필요합니다 (현재 {len(images)}장)")
    frames = []
    shape_hw = None
    for idx, raw in enumerate(images):
        arr = np.asarray(raw)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
        else:
            raise ValueError(f"{idx}번째 사진의 모양이 올바르지 않습니다: {arr.shape}")
        if shape_hw is None:
            shape_hw = arr.shape[:2]
            if shape_hw[0] < 8 or shape_hw[1] < 8:
                raise ValueError(f"사진 크기가 너무 작습니다: {shape_hw}")
        elif arr.shape[:2] != shape_hw:
            raise ValueError(f"모든 사진의 크기가 같아야 합니다 ({shape_hw} != {arr.shape[:2]})")
        frames.append(arr.astype(np.float32))
    return np.stack(frames, axis=0)


def _touches_frame_border(mask: np.ndarray) -> bool:
    return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


def _is_flat_background_piece(
    comp: np.ndarray,
    bg: np.ndarray,
    norm: np.ndarray,
    border_tol: float,
    step: int,
    min_same_frames: int,
) -> bool:
    """정적 조각이 여러 프레임에서 인접 배경과 에지 없이 같은 색으로 이어지는지 판정한다."""
    n, h, w, _ = norm.shape
    in_ys, in_xs, out_ys, out_xs = [], [], [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sdy, sdx = dy * step, dx * step
        y0_in, y1_in = max(0, -sdy), h - max(0, sdy)
        x0_in, x1_in = max(0, -sdx), w - max(0, sdx)
        y0_out, y1_out = max(0, sdy), h - max(0, -sdy)
        x0_out, x1_out = max(0, sdx), w - max(0, -sdx)
        if y1_in <= y0_in or x1_in <= x0_in:
            continue
        hit = comp[y0_in:y1_in, x0_in:x1_in] & bg[y0_out:y1_out, x0_out:x1_out]
        if hit.any():
            hy, hx = np.nonzero(hit)
            in_ys.append(hy + y0_in)
            in_xs.append(hx + x0_in)
            out_ys.append(hy + y0_out)
            out_xs.append(hx + x0_out)
    if not in_ys:
        return False
    iy = np.concatenate(in_ys)
    ix = np.concatenate(in_xs)
    oy = np.concatenate(out_ys)
    ox = np.concatenate(out_xs)
    same_frames = 0
    for k in range(n):
        diff = np.abs(norm[k, iy, ix] - norm[k, oy, ox]).max(axis=1)
        if float(np.median(diff)) <= border_tol:
            same_frames += 1
            if same_frames >= min_same_frames:
                return True
    return False


def estimate_wrist_mask(
    images: Sequence[np.ndarray],
    *,
    dilate_px: int | None = None,
    min_bg_ratio: float = 0.35,
) -> WristMaskResult:
    """여러 자세에서 찍은 손목 카메라 사진 목록으로 손가락 가림 마스크를 추정한다.

    단계:
      1) 조명 변화(밝기 ±10% 등)에 둔감한 초기 안정 코어로 프레임별 상대 밝기 배율을 맞춘다.
      2) 가벼운 공간 평활로 센서 잡음을 줄인 뒤, 시간축 변동이 작은 정적 화소를 고른다.
      3) 배경 변동이 부족하거나, 여러 프레임에서 인접 배경과 에지 없이 이어지거나,
         화면 경계에 닿지 않는 고립 조각은 판정 불가(uncertain_mask)로 따로 분리한다.
      4) 빠뜨린 손가락 화소를 줄이기 위해 내부 작은 구멍을 메우고 안전 여유만큼 팽창한다.
    """
    stack = _to_float_rgb(images)
    n, h, w, _ = stack.shape

    # 1단계: 프레임별 상대 밝기 배율 추정 (배경이 바뀌므로 전체 평균이 아니라 정적 코어만 사용)
    gray = stack.mean(axis=3)
    med_g = np.median(gray, axis=0)
    rel_spread = (np.percentile(gray, 85, axis=0) - np.percentile(gray, 15, axis=0)) / np.maximum(med_g, 20.0)
    chroma = stack / (gray[..., None] + 15.0)
    chroma_spread = (np.percentile(chroma, 90, axis=0) - np.percentile(chroma, 10, axis=0)).max(axis=2)
    core = (rel_spread < 0.30) & (chroma_spread < 0.15)
    valid_core = core & (med_g >= 15.0) & (med_g <= 240.0)
    if float(valid_core.mean()) >= 0.005:
        ratios = (gray[:, valid_core] + 1.0) / (med_g[None, valid_core] + 1.0)
        scales = np.median(ratios, axis=1).astype(np.float32)
        scales = np.clip(scales / max(1e-6, float(np.median(scales))), 0.7, 1.35).astype(np.float32)
    else:
        scales = np.ones(n, dtype=np.float32)
    norm = stack / scales[:, None, None, None]

    # 2단계: 공간 평활 후 시간축 변동폭 측정 및 노이즈 적응 임계값 계산
    smooth = np.stack([cv2.GaussianBlur(norm[k], (3, 3), 0.8) for k in range(n)], axis=0)
    spread = (np.percentile(smooth, 90, axis=0) - np.percentile(smooth, 10, axis=0)).max(axis=2)
    smooth_sigma = float(np.percentile(smooth.std(axis=0).mean(axis=2), 10))
    thresh = min(22.0, max(9.0, 5.5 * smooth_sigma))
    static = spread <= thresh
    bg = ~static

    # 3단계: 밋밋한 배경(uncertain)과 손가락(raw_mask) 분리
    raw_mask = np.zeros((h, w), dtype=bool)
    reason = "ok"
    if float(bg.mean()) < min_bg_ratio:
        reason = "insufficient_background_variation"
        uncertain = static.copy()
    else:
        med = np.median(norm, axis=0)
        med_s = cv2.GaussianBlur(med, (3, 3), 0.8)
        gx = np.abs(med_s[:, 1:] - med_s[:, :-1]).max(axis=2)
        gy = np.abs(med_s[1:, :] - med_s[:-1, :]).max(axis=2)
        grad = np.zeros((h, w), dtype=np.float32)
        grad[:, :-1] = np.maximum(grad[:, :-1], gx)
        grad[:, 1:] = np.maximum(grad[:, 1:], gx)
        grad[:-1, :] = np.maximum(grad[:-1, :], gy)
        grad[1:, :] = np.maximum(grad[1:, :], gy)
        seam = grad > max(15.0, 4.0 * smooth_sigma)
        pieces = static & ~seam

        raw_sigma = float(np.percentile(norm.std(axis=0).mean(axis=2), 10))
        border_tol = max(10.0, 2.5 * raw_sigma)
        step = max(3, round(3 * w / 648))
        min_same = max(2, math.ceil(n * 0.4))

        # 3-a: 색 동질 조각별로 인접 배경과 에지 없이 이어지는 밋밋한 배경 조각 제거
        n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(pieces.astype(np.uint8), connectivity=4)
        flat_bg_pieces = np.zeros((h, w), dtype=bool)
        for i in range(1, n_cc):
            comp = lab == i
            comp_full = comp | ((cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & static & seam)
            if _is_flat_background_piece(comp_full, bg, norm, border_tol, step, min_same):
                flat_bg_pieces |= comp_full

        # 3-b: 밋밋한 배경을 뺀 정적 화소들을 다시 묶어 화면 경계에 닿는 손가락 성분만 채택
        remaining = static & ~flat_bg_pieces
        min_area = max(32, int(0.001 * h * w))
        n_rem, rlab, rstats, _ = cv2.connectedComponentsWithStats(remaining.astype(np.uint8), connectivity=8)
        for i in range(1, n_rem):
            if rstats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            comp = rlab == i
            if _touches_frame_border(comp):
                raw_mask |= comp

        # 3-c: 손가락 내부의 작은 구멍(잡음·나사 반사 등) 메우기
        if raw_mask.any():
            inv = (~raw_mask).astype(np.uint8)
            n_h, hlab, hstats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            max_hole = int(0.01 * h * w)
            for i in range(1, n_h):
                if hstats[i, cv2.CC_STAT_AREA] > max_hole:
                    continue
                hole = hlab == i
                if not _touches_frame_border(hole):
                    raw_mask |= hole
        else:
            reason = "no_finger_found"
        uncertain = static & ~raw_mask

    # 4단계: 안전 여유 팽창 (648px 폭 기준 11x11, 해상도 비례)
    if dilate_px is None:
        ksize = max(3, round(11 * w / 648)) | 1
    elif dilate_px <= 0:
        ksize = 0
    else:
        ksize = int(dilate_px) | 1
    if ksize > 0 and raw_mask.any():
        mask = cv2.dilate(raw_mask.astype(np.uint8), np.ones((ksize, ksize), np.uint8)) > 0
    else:
        mask = raw_mask.copy()

    finger_ratio = float(mask.mean())
    raw_ratio = float(raw_mask.mean())
    uncertain_ratio = float(uncertain.mean())
    bg_ratio = float(bg.mean())
    reliable = reason == "ok" and 0.002 < raw_ratio < 0.5 and uncertain_ratio < 0.25
    if reason == "ok" and not reliable:
        if uncertain_ratio >= 0.25:
            reason = "too_many_uncertain_pixels"
        else:
            reason = "finger_area_out_of_range"

    stats_out = {
        "n_images": int(n),
        "shape": [int(h), int(w)],
        "finger_pixels": int(mask.sum()),
        "raw_finger_pixels": int(raw_mask.sum()),
        "uncertain_pixels": int(uncertain.sum()),
        "background_pixels": int(bg.sum()),
        "finger_ratio": round(finger_ratio, 6),
        "raw_finger_ratio": round(raw_ratio, 6),
        "uncertain_ratio": round(uncertain_ratio, 6),
        "background_ratio": round(bg_ratio, 6),
        "threshold": round(float(thresh), 3),
        "smooth_sigma": round(float(smooth_sigma), 3),
        "dilate_kernel": int(ksize),
        "scales": [round(float(s), 4) for s in scales],
        "reliable": bool(reliable),
        "reason": reason,
    }
    return WristMaskResult(
        mask=mask,
        raw_mask=raw_mask,
        uncertain_mask=uncertain,
        background_mask=bg,
        scales=scales,
        stats=stats_out,
    )


def save_wrist_mask(path: Path | str, mask: np.ndarray) -> Path:
    """손목 가림 마스크(bool)를 0/255 PNG로 원자적으로 저장한다."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    data = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if not cv2.imwrite(str(tmp), data):
        raise OSError(f"손목 마스크를 저장하지 못했습니다: {dst}")
    os.replace(tmp, dst)
    return dst


def load_wrist_mask(path: Path | str) -> np.ndarray:
    """저장된 손목 가림 마스크 PNG를 bool 배열로 읽는다."""
    src = Path(path)
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if img is None or img.ndim != 2 or img.size == 0:
        raise RuntimeError(f"손목 마스크 파일을 읽지 못했습니다: {src}")
    return img > 127


def make_comparison_image(
    sample_rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    uncertain_mask: np.ndarray | None = None,
) -> np.ndarray:
    """추정 마스크와 정답 마스크의 겹침·빠뜨림·초과·판정 불가를 한 장의 비교 그림(RGB)으로 만든다.

    색: 초록=정답과 일치, 빨강=빠뜨린 정답 손가락(위험), 노랑=정답 밖 추가 가림, 파랑=판정 불가.
    """
    base = np.asarray(sample_rgb, dtype=np.uint8)
    if base.ndim == 2:
        base = np.repeat(base[..., None], 3, axis=2)
    h, w = gt_mask.shape[:2]
    if base.shape[:2] != (h, w):
        base = cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA)
    overlay = base.astype(np.float32)

    tp = pred_mask & gt_mask
    fn = gt_mask & ~pred_mask
    fp = pred_mask & ~gt_mask
    overlay[tp] = 0.55 * overlay[tp] + 0.45 * np.array([40, 210, 80])
    overlay[fp] = 0.55 * overlay[fp] + 0.45 * np.array([245, 200, 40])
    overlay[fn] = 0.25 * overlay[fn] + 0.75 * np.array([240, 40, 40])
    if uncertain_mask is not None:
        unc = uncertain_mask & ~pred_mask & ~gt_mask
        overlay[unc] = 0.55 * overlay[unc] + 0.45 * np.array([60, 140, 240])

    left = base.copy()
    right = np.clip(overlay, 0, 255).astype(np.uint8)
    gap = np.full((h, 6, 3), 240, dtype=np.uint8)
    return np.concatenate([left, gap, right], axis=1)


def _collect_image_paths(inputs: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in _IMAGE_EXTS))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"사진 경로를 찾을 수 없습니다: {p}")
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="여러 자세의 손목 카메라 사진으로 손가락 가림 마스크를 만든다.")
    parser.add_argument("inputs", nargs="+", help="사진 파일 또는 사진이 들어 있는 폴더")
    parser.add_argument("--out", required=True, help="저장할 마스크 PNG 경로")
    parser.add_argument("--dilate", type=int, default=None, help="팽창 커널 크기(픽셀, 비우면 해상도 비례 자동)")
    parser.add_argument("--min-bg-ratio", type=float, default=0.35, help="확실한 배경이 차지해야 하는 최소 화면 비율")
    parser.add_argument("--uncertain-out", default=None, help="판정 불가 화소 마스크 PNG 저장 경로(선택)")
    parser.add_argument("--stats-json", default=None, help="통계 JSON 저장 경로(선택)")
    parser.add_argument("--allow-unreliable", action="store_true", help="판정 불가 화소가 많아도 강제로 저장한다")
    args = parser.parse_args(argv)

    paths = _collect_image_paths(args.inputs)
    if len(paths) < 3:
        print(f"오류: 사진이 최소 3장 필요합니다 (찾은 파일 {len(paths)}장)", file=sys.stderr)
        return 2

    images = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"오류: 사진을 읽지 못했습니다: {p}", file=sys.stderr)
            return 2
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    res = estimate_wrist_mask(images, dilate_px=args.dilate, min_bg_ratio=args.min_bg_ratio)
    if args.stats_json:
        sp = Path(args.stats_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(res.stats, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.uncertain_out:
        save_wrist_mask(args.uncertain_out, res.uncertain_mask)
    if not res.stats["reliable"] and not args.allow_unreliable:
        print(
            f"오류: 마스크를 확정할 수 없습니다 ({res.stats['reason']}). "
            f"손가락 {res.stats['raw_finger_ratio']:.1%}, 판정 불가 {res.stats['uncertain_ratio']:.1%}, "
            f"확실한 배경 {res.stats['background_ratio']:.1%}. 배경이 더 달라지게 여러 자세로 다시 찍으세요.",
            file=sys.stderr,
        )
        return 1

    saved = save_wrist_mask(args.out, res.mask)
    print(
        f"손목 마스크 저장 완료: {saved} "
        f"(입력 {res.stats['n_images']}장, 가림 {res.stats['finger_ratio']:.1%}, "
        f"원래 {res.stats['raw_finger_ratio']:.1%}, 판정 불가 {res.stats['uncertain_ratio']:.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
