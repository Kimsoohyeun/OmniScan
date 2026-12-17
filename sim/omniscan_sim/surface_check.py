"""겉면 파손 검사: 카메라에 보인 면을 반듯하게 편 영상을, 같은 상품의 등록 사진과 자리별로 비교한다. numpy만 쓴다.

Isaac Sim 쪽(`sim_isaac/surface_check.py`)과 같은 방법이다. 면 전체를 숫자 하나로 줄이면 작은 파손이 묻히므로 자리별로 견준다.
조금 어긋난 것은 이웃 자리 가운데 가장 가까운 값을 써서 넘긴다. 조명 세기의 차이는 밝기의 중앙값을 맞춰 지운다.

면을 펴려면 박스의 자세를 알아야 한다. 여기서는 부르는 쪽이 준다(시뮬레이션은 정답 자세, 실제 장비는 인지가 잰 자세).
"""

from __future__ import annotations

import math

import numpy as np

PX_PER_MM = 1.5  # 편 영상의 해상도
SATURATED = 250.0  # 한 채널이라도 이 밝기를 넘으면 빛이 넘친 자리다. 색을 믿을 수 없어 더 크게 달라야 다르다고 본다
SATURATED_SLACK = 2.5  # 빛이 넘친 자리에서 색 차이의 기준에 곱하는 값
LUMA_WEIGHT = 25.0  # 밝기의 로그 비에 곱하는 값. 밝기가 2배 다르면 17이다
TOLERANCE = 2  # 통째로 맞춘 뒤에도 남는 어긋남(픽셀). 자리마다 이만큼 이웃까지 보고 가장 가까운 색과 견준다. 상단 카메라는 1mm에 0.7픽셀이라 편 영상의 2픽셀이 영상의 1픽셀쯤이다


def face_grid(size, normal_axis: int, sign: float) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """박스 좌표계에서 그 면 위의 점들 (행, 열, 3), 면의 두 축 번호(행 쪽, 열 쪽), 편 영상의 크기(행, 열). 열 쪽이 긴 변이다."""
    a, b = [axis for axis in range(3) if axis != normal_axis]
    row_axis, col_axis = (a, b) if size[a] <= size[b] else (b, a)
    rows, cols = (max(8, int(round(size[axis] * 1000 * PX_PER_MM))) for axis in (row_axis, col_axis))
    points = np.zeros((rows, cols, 3))
    points[..., row_axis] = (((np.arange(rows) + 0.5) / rows - 0.5) * size[row_axis])[:, None]
    points[..., col_axis] = (((np.arange(cols) + 0.5) / cols - 0.5) * size[col_axis])[None, :]
    points[..., normal_axis] = sign * size[normal_axis] / 2.0
    return points, (row_axis, col_axis), (rows, cols)


def project(points: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray, fovy_deg: float, shape) -> np.ndarray:
    """작업면 좌표의 점들이 영상에 찍히는 자리 (…, 2) = (열, 행). 카메라는 -z를 보고 영상의 오른쪽이 x, 위쪽이 y다."""
    local = (points - cam_pos) @ cam_rot
    focal = shape[0] / 2.0 / math.tan(math.radians(fovy_deg) / 2.0)
    depth = np.maximum(-local[..., 2], 1e-6)
    return np.stack([shape[1] / 2.0 + focal * local[..., 0] / depth - 0.5, shape[0] / 2.0 - focal * local[..., 1] / depth - 0.5], axis=-1)


def flatten(image: np.ndarray, mask: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """영상에서 `uv` 자리의 값을 읽어 편 영상과, 믿을 수 있는 자리(`mask` 안)를 돌려준다. 둘레 네 픽셀이 모두 `mask` 안이어야 믿는다."""
    height, width = mask.shape
    low = np.floor(uv).astype(int)
    inside = (low[..., 0] >= 0) & (low[..., 1] >= 0) & (low[..., 0] < width - 1) & (low[..., 1] < height - 1)
    col, row = np.clip(low[..., 0], 0, width - 2), np.clip(low[..., 1], 0, height - 2)
    fx, fy = (uv[..., 0] - low[..., 0])[..., None], (uv[..., 1] - low[..., 1])[..., None]
    img = image.astype(float)
    flat = (
        img[row, col] * (1 - fx) * (1 - fy) + img[row, col + 1] * fx * (1 - fy)
        + img[row + 1, col] * (1 - fx) * fy + img[row + 1, col + 1] * fx * fy
    )
    good = inside & mask[row, col] & mask[row, col + 1] & mask[row + 1, col] & mask[row + 1, col + 1]
    return flat, good


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    out = np.pad(mask, radius, constant_values=False)
    result = out.copy()
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            result &= np.roll(out, (dr, dc), axis=(0, 1))
    return result[radius:-radius, radius:-radius]


def _luminance(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb / 255.0 <= 0.04045, rgb / 255.0 / 12.92, ((rgb / 255.0 + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def _grow(mask: np.ndarray) -> np.ndarray:
    grown = np.zeros_like(mask)
    padded = np.pad(mask, 1, constant_values=False)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            grown |= padded[dr : dr + mask.shape[0], dc : dc + mask.shape[1]]
    return grown


def _shifted(image: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    """`image`를 (dr, dc)만큼 옮긴 것. 비는 자리는 `fill`로 채운다."""
    out = np.full_like(image, fill)
    rows, cols = image.shape[:2]
    out[max(dr, 0) : rows + min(dr, 0), max(dc, 0) : cols + min(dc, 0)] = image[max(-dr, 0) : rows - max(dr, 0), max(-dc, 0) : cols - max(dc, 0)]
    return out


def _features(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """자리마다 (색의 비율 셋, 밝기). 색의 비율은 R, G, B가 차지하는 몫(×100)이다. 밝기는 `mask` 안 중앙값에 대한 로그 비(×`LUMA_WEIGHT`)다.

    조명이 면 안에서 고르지 않아도(밝기가 1.4배쯤 달라도) 색의 비율은 그대로라 정상 면이 같게 나온다.
    파손 자국은 색의 비율이나 밝기가 크게 다르다.
    """
    rgb = rgb.astype(float)
    total = rgb.sum(axis=2, keepdims=True) + 3.0
    lum = _luminance(rgb) + 1e-3
    middle = float(np.median(lum[mask])) if mask.any() else 1.0
    return np.concatenate([100.0 * rgb / total, (LUMA_WEIGHT * np.log(lum / middle))[..., None]], axis=2)


def changed(flat: np.ndarray, good: np.ndarray, ref: np.ndarray, ref_good: np.ndarray, limit: float, shift: int = 1, edge: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """등록 사진과 다른 자리와, 견줄 수 있었던 자리. 크기가 같은 두 편 영상(RGB)을 받는다.

    자리마다 색의 비율과 밝기(함께 보이는 자리의 중앙값에 대한 비)를 견준다(`_features`). 등록 사진의 이웃(`shift` 픽셀 안) 가운데
    가장 가까운 것과 견준다. 한두 픽셀짜리 줄과 점은 펼 때의 어긋남으로 보고 뺀다.
    """
    usable = good & ref_good
    usable[:edge], usable[-edge:], usable[:, :edge], usable[:, -edge:] = False, False, False, False
    if not usable.any():
        return usable, usable
    clear = (flat.max(axis=2) < SATURATED) & (ref.max(axis=2) < SATURATED)
    base_mask = usable & clear if (usable & clear).any() else usable  # 밝기는 빛이 넘치지 않은 자리로 맞춘다
    query, base = _features(flat, base_mask), _features(ref, base_mask)
    padded = np.pad(base, ((shift, shift), (shift, shift), (0, 0)), mode="edge")
    best = np.full(usable.shape, np.inf)
    for dr in range(2 * shift + 1):
        for dc in range(2 * shift + 1):
            best = np.minimum(best, np.linalg.norm(query - padded[dr : dr + best.shape[0], dc : dc + best.shape[1]], axis=2))
    different = usable & (best > np.where(clear, limit, limit * SATURATED_SLACK))
    return _grow(_erode(different, 1)) & different, usable


def _pattern_cost(lum: np.ndarray, good: np.ndarray, ref_lum: np.ndarray, ref_good: np.ndarray, dr: int, dc: int, min_seen: float) -> float | None:
    """등록 사진을 (dr, dc)만큼 옮겼을 때 두 밝기 무늬의 차이(각자의 중앙값으로 나눠 견준다). 함께 보이는 자리가 적으면 None."""
    joint = _shifted(ref_good, dr, dc, False) & good
    if joint.mean() < min_seen:
        return None
    a, b = lum[joint], _shifted(ref_lum, dr, dc, 0.0)[joint]
    return float(np.mean(np.abs(a / max(float(np.median(a)), 1e-4) - b / max(float(np.median(b)), 1e-4))))


def damage_score(flat: np.ndarray, good: np.ndarray, refs, limit: float, min_seen: float = 0.4, search: int = 3, keep: int = 3, turn: bool = True) -> float | None:
    """가장 잘 맞는 등록 사진과 견줘 바뀐 자리의 비율(견줄 수 있었던 자리 가운데). 견줄 수 없으면 None.

    `refs`는 (편 영상, 믿는 자리)의 목록이다. `turn`이 참이면 면이 어느 쪽으로 돌아가 있는지 모른다고 보고 180° 돌린 것도 본다.
    정사각형 면은 90° 돌린 것도 본다. 같은 면의 사진이고 방향도 맞춰 폈으면 `turn`을 거짓으로 준다. 박스 자세의 오차로 생긴 어긋남은 밝기 무늬가 가장 잘 맞는 자리를 `search` 픽셀 안에서 찾아 맞춘다.

    1. 옮기지 않은 채로 밝기 무늬가 비슷한 `keep`장을 고르고, 장마다 옮겨 가며 가장 잘 맞는 자리를 찾는다.
    2. 그 가운데 무늬가 가장 잘 맞는 것과 거의 같게 맞는 것만 견준다. 방향을 잘못 맞춘 사진과 견주면 정상 면도 다 다르게 나오기 때문이다.
    면이 `min_seen`보다 적게 보이면 판단하지 않는다. 등록 사진은 보이는 자리의 80% 넘게를 함께 덮어야 견준다.
    """
    if good.mean() < min_seen:
        return None
    need = 0.8 * float(good.mean())  # 함께 보여야 하는 넓이(면 전체에 대한 비율)
    lum = _luminance(flat.astype(float))
    candidates = []  # (옮기지 않았을 때의 무늬 차이, 차례, 등록 사진, 믿는 자리, 밝기)
    for ref, ref_good in refs:
        ref_lum = _luminance(ref.astype(float))
        turns = ([0, 2] + ([1, 3] if ref.shape[0] == ref.shape[1] else [])) if turn else [0]
        for quarter in turns:
            turned, turned_good, turned_lum = np.rot90(ref, quarter), np.rot90(ref_good, quarter), np.rot90(ref_lum, quarter)
            if turned.shape != flat.shape:
                continue
            cost = _pattern_cost(lum, good, turned_lum, turned_good, 0, 0, need)
            if cost is not None:
                candidates.append((cost, len(candidates), turned, turned_good, turned_lum))
    fits = []  # (맞춘 무늬 차이, 등록 사진, 믿는 자리, 옮긴 만큼)
    for _, _, turned, turned_good, turned_lum in sorted(candidates, key=lambda c: c[:2])[:keep]:
        fit = None
        for dr in range(-search, search + 1):
            for dc in range(-search, search + 1):
                cost = _pattern_cost(lum, good, turned_lum, turned_good, dr, dc, need)
                if cost is not None and (fit is None or cost < fit[0]):
                    fit = (cost, dr, dc)
        if fit is not None:
            fits.append((fit[0], turned, turned_good, fit[1], fit[2]))
    if not fits:
        return None
    best_cost = min(f[0] for f in fits)
    best = None
    for cost, turned, turned_good, dr, dc in fits:
        if cost > best_cost * 1.5 + 0.02:
            continue  # 무늬가 훨씬 덜 맞는다(방향이 다르거나 다른 면이다)
        mask, usable = changed(flat, good, _shifted(turned, dr, dc, 0.0), _shifted(turned_good, dr, dc, False), limit, shift=TOLERANCE, edge=TOLERANCE + 1)
        if usable.any():
            score = float(mask.sum()) / float(usable.sum())
            best = score if best is None else min(best, score)
    return best
