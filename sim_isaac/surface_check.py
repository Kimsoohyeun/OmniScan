"""겉면 파손 검사. 편 면 영상(flow.flatten_face)을 같은 상품, 같은 면 크기의 등록 사진과 자리별로 비교한다.

외관 특징(ResNet18 + 색 히스토그램) 하나로 비교하면 찢김, 눌림, 얼룩이 면의 20~30%를 덮어도 유사도가 0.90~0.99로
정상(0.86~0.95)과 겹쳐 파손이 드러나지 않았다 (상품 7종의 텍스처로 잰 값). 면 전체를 한 숫자로 줄이면 국소 변화가 묻힌다.
그래서 박스 자세를 알고 편 영상끼리 같은 자리를 비교한다. 작은 어긋남(±3px, 약 0.4mm)은 이웃 자리 중 가장 가까운 값을 써서 넘긴다.

Isaac Sim 없이 numpy와 OpenCV만 쓴다. 실제 장비에서는 편 영상의 자세를 위 카메라(깊이)로 잰 박스 자세로 구한다고 본다.
"""

from __future__ import annotations

import cv2
import numpy as np

DIFF_LAB = 28.0  # 이웃 자리 중 가장 가까운 값과도 이만큼(Lab 거리) 넘게 다르면 바뀐 자리로 본다
DIFF_LAB_MONO = 18.0  # 질의와 등록 사진이 모두 흑백일 때의 기준. 흑백은 색차(a*, b*)가 0이라 L* 차이만 남는다 (합성 30건: 기준 28은 컬러 29/30·흑백 22~23/30, 기준 18은 흑백 28/30·정상 최대 0.0%)
SHIFT_PX = 3  # 어긋남을 넘겨 주는 범위
EDGE_PX = 12  # 면 가장자리(모서리 선, 펼 때 어긋나는 곳)는 보지 않는다
EDGE_PX_SIDE = 32  # 비스듬히(42도) 본 옆면은 가장자리 4mm를 뺀다. 그늘과 펼 때의 어긋남이 가장자리에 몰려 정상 면을 2%로 잰 일이 있었다
MIN_AREA = 0.01  # 바뀐 자리가 면의 이 비율을 넘으면 파손으로 본다. 작은 면은 바코드가 대부분을 덮어 파손이 보이는 자리가 좁다
MIN_AREA_MONO = 0.005  # 흑백 면의 기준. 찢겨 드러난 골판지와 노란 바탕이 비슷한 회색이라 줄무늬 자리만 0.7%로 잡혀 1%를 못 넘은 일이 있었다. 그린 파손으로 흔든 시험(mono_damage_study)에서 정상 오검 5/1600, 파손 검출 95% (1%일 때 0/1600, 93%). 시뮬레이션 값이라 실물 사진으로 다시 정한다
UNUSABLE_STD = 2.0  # 채널별 표준편차 최댓값이 이보다 작고
UNUSABLE_SPAN = 6.0  # 채널별 상위 1% - 하위 1% 범위 최댓값이 이보다 작으면 거의 한 가지 값만 있는 쓸 수 없는 사진으로 본다


def is_unusable_image(img: np.ndarray | None) -> bool:
    """거의 한 가지 값만 있는 쓸 수 없는 사진(까만 영상, 포화, 단색 프리징 등)인지 판별한다."""
    if img is None:
        return True
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3):
        return True
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return True
    step = max(1, min(h, w) // 160)
    sub = arr[::step, ::step]
    if sub.ndim == 2:
        chans = (sub,)
    elif sub.shape[2] >= 1:
        chans = tuple(sub[..., c] for c in range(min(3, sub.shape[2])))
    else:
        return True
    if all(int(c.max()) == int(c.min()) for c in chans):
        return True
    max_std = max(float(c.std()) for c in chans)
    if max_std >= UNUSABLE_STD:
        return False
    max_span = max(float(np.subtract(*np.percentile(c, [99, 1]))) for c in chans)
    return max_span < UNUSABLE_SPAN


def _is_monochrome(img: np.ndarray) -> bool:
    """단일 채널이거나 3채널 R=G=B가 모두 같은 흑백 영상인지 판별한다."""
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        return True
    if img.ndim == 3 and img.shape[2] >= 3:
        return bool(np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 0], img[..., 2]))
    raise ValueError(f"영상 형식이 올바르지 않습니다: shape={img.shape}")


def area_limit(img: np.ndarray, *, mono: bool | None = None) -> float:
    """면 영상이 흑백이면 MIN_AREA_MONO(0.5%), 컬러이면 MIN_AREA(1%)를 돌려준다."""
    is_mono = _is_monochrome(img) if mono is None else bool(mono)
    return MIN_AREA_MONO if is_mono else MIN_AREA


def is_damaged(score: float, img: np.ndarray, *, mono: bool | None = None) -> bool:
    """면 하나의 바뀐 자리 비율(score)이 그 면의 기준(흑백 0.5%, 컬러 1%)을 넘는지 판정한다."""
    return bool(score > area_limit(img, mono=mono))


def summarize_faces_damage(
    results: list[tuple[str, float, np.ndarray]] | list[tuple[str, float, np.ndarray, bool | None]],
) -> tuple[float, str | None, bool]:
    """면별 (면 이름, score, 면 영상[, mono]) 목록을 면별 기준으로 합쳐 (대표 비율, 대표 면, 파손 여부)를 돌려준다.

    흑백 면(0.5%)과 컬러 면(1%)이 섞일 수 있으므로 면마다 자기 기준과 비교해 파손 여부를 정하고,
    대표 면은 기준 대비 비율(score / 기준)이 가장 큰 면으로 고른다.
    """
    damage, damage_face, damaged = 0.0, None, False
    best_ratio = 0.0
    for item in results:
        if len(item) == 4:
            face, score, flat, mono = item
        else:
            face, score, flat = item
            mono = None
        limit = area_limit(flat, mono=mono)
        if score > limit:
            damaged = True
        ratio = score / limit
        if ratio > best_ratio:
            best_ratio, damage, damage_face = ratio, score, face
    return damage, damage_face, damaged


def _as_3ch_gray(img: np.ndarray) -> np.ndarray:
    """2차원 또는 1채널 흑백 영상을 OpenCV RGB2LAB 입력용 3채널(R=G=B)로 맞춘다."""
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    return img


def _lab(img: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (5, 5), 1.5)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255  # OpenCV는 L을 0~255로 늘려 둔다
    lab[..., 0] -= lab[..., 0].mean()  # 조명 세기 차이를 지운다
    return lab


def changed_mask(flat: np.ndarray, ref: np.ndarray, edge: int = EDGE_PX, *,
                 exclude: np.ndarray | None = None, mono: bool | None = None) -> np.ndarray:
    """ref와 비교해 바뀐 자리 (flat 크기의 bool). 두 영상은 같은 면을 같은 방향으로 편 것이어야 한다.

    exclude를 받으면 바코드 밖의 밝기를 맞추고 그 자리만 비교한다.
    mono가 주어지면 카메라 설정을 그대로 따르고(무채색 컬러 면을 흑백으로 오판하지 않음),
    mono가 None이면 화소로 판별해 한쪽만 흑백일 때 ValueError를 낸다.
    """
    if mono is None:
        flat_mono, ref_mono = _is_monochrome(flat), _is_monochrome(ref)
        if flat_mono != ref_mono:
            raise ValueError("파손 검사는 질의와 등록 사진이 모두 컬러이거나 모두 흑백이어야 합니다.")
        both_mono = flat_mono and ref_mono
    else:
        both_mono = bool(mono)
        if not both_mono and (flat.ndim != 3 or flat.shape[2] < 3 or ref.ndim != 3 or ref.shape[2] < 3):
            raise ValueError("컬러 파손 검사에는 3채널 영상이 필요합니다.")
    diff_thr = DIFF_LAB_MONO if both_mono else DIFF_LAB
    if both_mono:
        flat = _as_3ch_gray(flat)
        ref = _as_3ch_gray(ref)
    h, w = flat.shape[:2]
    ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA) if ref.shape[:2] != (h, w) else ref
    if exclude is not None:
        if exclude.shape != (h, w):
            exclude = cv2.resize(exclude.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        outside = ~exclude[edge:-edge, edge:-edge]
        if not outside.any():
            return np.zeros((h, w), dtype=bool)
        ref = _match_exposure(flat, ref, exclude, edge)
    q, r = _lab(flat), _lab(ref)
    if exclude is not None:
        # 바코드 자리의 밝기 변화가 면의 나머지까지 번지지 않게 한다.
        q[..., 0] -= q[edge:-edge, edge:-edge, 0][outside].mean()
        r[..., 0] -= r[edge:-edge, edge:-edge, 0][outside].mean()
    pad = cv2.copyMakeBorder(r, SHIFT_PX, SHIFT_PX, SHIFT_PX, SHIFT_PX, cv2.BORDER_REPLICATE)
    if exclude is None:
        best = np.full((h, w), np.inf, np.float32)
        for dy in range(2 * SHIFT_PX + 1):
            for dx in range(2 * SHIFT_PX + 1):
                best = np.minimum(best, np.linalg.norm(q - pad[dy:dy + h, dx:dx + w], axis=2))
        mask = (best > diff_thr).astype(np.uint8)
    else:
        # 이웃 한 곳이라도 비슷하면 그 점은 나머지 이동에서 다시 비교하지 않는다.
        yy, xx = np.nonzero(outside)
        yy, xx = yy + edge, xx + edge
        for dy in range(2 * SHIFT_PX + 1):
            for dx in range(2 * SHIFT_PX + 1):
                different = np.linalg.norm(q[yy, xx] - pad[yy + dy, xx + dx], axis=1) > diff_thr
                yy, xx = yy[different], xx[different]
        mask = np.zeros((h, w), np.uint8)
        mask[yy, xx] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask[:edge], mask[-edge:], mask[:, :edge], mask[:, -edge:] = 0, 0, 0, 0
    return mask.astype(bool)


def damage_score(flat: np.ndarray, refs: list[np.ndarray], edge: int = EDGE_PX, *,
                 unreadable: bool = False, mono: bool | None = None) -> tuple[float, np.ndarray | None]:
    """등록 사진 중 가장 잘 맞는 것(180도 돌린 것 포함, 정사각형 면은 90도도)과 비교해 바뀐 자리의 비율과 그 자리를 돌려준다.
    unreadable이면 바코드 라벨 위치를 알 수 있는 등록 사진의 라벨 밖만 본다.
    비교할 사진이 없으면 (0, None)."""
    best, best_mask = None, None
    square = abs(flat.shape[0] - flat.shape[1]) <= 2
    turns = (0, 2, 1, 3) if square else (0, 2)
    for ref in refs:
        exclude = None
        if unreadable:
            if mono is None and _is_monochrome(flat) != _is_monochrome(ref):
                continue
            if mono is False and (ref.ndim != 3 or ref.shape[2] < 3):
                continue
            exclude = _barcode_region(ref)
            if exclude is None:
                continue
        for k in turns:
            region = None if exclude is None else np.rot90(exclude, k)
            mask = changed_mask(flat, np.rot90(ref, k), edge, exclude=region, mono=mono)
            score = float(mask.mean())
            if best is None or score < best:
                best, best_mask = score, mask
            if unreadable and best == 0:
                return best, best_mask
    return (best, best_mask) if best is not None else (0.0, None)


def _barcode_region(ref: np.ndarray) -> np.ndarray | None:
    """등록 사진에서 읽힌 막대의 범위와 라벨 여백을 제외한다."""
    detector = cv2.barcode.BarcodeDetector()
    boxes = []
    for scale in (1, 2, 0.5):
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        image = ref if scale == 1 else cv2.resize(ref, None, fx=scale, fy=scale, interpolation=interp)
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        _, codes, kinds, points = detector.detectAndDecodeWithType(image)
        if points is not None:
            boxes.extend(box / scale for code, kind, box in zip(codes, kinds, points)
                         if kind == "EAN_13" and len(code) == 13)
    if not boxes:
        return None
    x, y, w, h = cv2.boundingRect(np.concatenate(boxes))
    pad = 24  # 막대 바깥 흰 여백과 촬영 오차 (3mm)
    region = np.zeros(ref.shape[:2], dtype=bool)
    region[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = True
    return region


def _match_exposure(flat: np.ndarray, ref: np.ndarray, exclude: np.ndarray, edge: int) -> np.ndarray:
    """바코드 밖의 밝기 비율에 평면을 맞춘다. 구역별 중앙값으로 얼룩의 영향을 줄인다."""
    src, dst = (cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (9, 9), 2).astype(np.float32)
                for im in (ref, flat))
    h, w = src.shape
    x, y = np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32)
    valid = ~exclude & (src >= 30) & (dst <= 247)
    valid[:edge], valid[-edge:], valid[:, :edge], valid[:, -edge:] = False, False, False, False
    coords, gains = [], []
    for yi in np.array_split(np.arange(0, h, 4), 6):
        for xi in np.array_split(np.arange(0, w, 4), 6):
            ids = np.ix_(yi, xi)
            keep = valid[ids]
            if keep.sum() >= 10:
                gains.append(np.median(dst[ids][keep] / src[ids][keep]))
                coords.append((1.0, x[xi].mean(), y[yi].mean()))
    if len(gains) < 6:
        return ref
    coords, gains = np.asarray(coords), np.asarray(gains)
    good = np.ones(len(gains), dtype=bool)
    for _ in range(3):
        coef, _, rank, _ = np.linalg.lstsq(coords[good], gains[good], rcond=None)
        if rank < 3:
            return ref
        err = np.abs(coords @ coef - gains)
        good = err <= max(0.035, 2.5 * np.median(err))
    gain = np.clip(coef[0] + coef[1] * x[None, :] + coef[2] * y[:, None], 0.45, 1.55)
    return np.rint(np.clip(ref * gain[..., None], 0, 255)).astype(np.uint8)


def self_test() -> None:
    """텍스처에 어긋남, 흐림, 밝기 차이를 넣은 정상 면과 세 가지 파손 면을 비교한다."""
    from box_model import DAMAGES, _draw_face

    rng = np.random.default_rng(0)
    worst_normal, least_damage = 0.0, 1.0
    for product, (w_mm, h_mm) in ((0, (80, 40)), (5, (60, 40)), (7, (40, 30)), (6, (45, 30)), (1, (150, 40))):
        ref = cv2.resize(np.asarray(_draw_face(product, w_mm, h_mm, True)), (w_mm * 8, h_mm * 8), interpolation=cv2.INTER_AREA)

        def seen(img):  # 다시 찍어 편 것처럼: 1~2px 어긋남, 흐림, 밝기 차이, 잡음
            img = cv2.resize(np.asarray(img), (w_mm * 8, h_mm * 8), interpolation=cv2.INTER_AREA).astype(np.float32)
            m = np.float32([[1, 0, rng.uniform(-2, 2)], [0, 1, rng.uniform(-2, 2)]])
            img = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            img = cv2.GaussianBlur(img, (3, 3), 0.8) * rng.uniform(0.85, 1.1) + rng.normal(0, 3, img.shape)
            return np.clip(img, 0, 255).astype(np.uint8)

        normal = damage_score(seen(_draw_face(product, w_mm, h_mm, True)), [ref])[0]
        worst_normal = max(worst_normal, normal)
        for kind in DAMAGES:
            score = damage_score(seen(_draw_face(product, w_mm, h_mm, True, kind, product * 7 + 3)), [ref])[0]
            least_damage = min(least_damage, score)
    print(f"파손 검사: 정상 면의 바뀐 자리 최대 {worst_normal:.1%}, 파손 면 최소 {least_damage:.1%} (기준 {MIN_AREA:.0%})")
    assert worst_normal < MIN_AREA < least_damage


if __name__ == "__main__":
    self_test()
