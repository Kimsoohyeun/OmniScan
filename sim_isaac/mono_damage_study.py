"""상품 텍스처만으로 흑백 파손 검사 기준을 비교한다."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

import surface_check as sc
from box_model import DAMAGES, _draw_face

# 원래 흔들기 시험에서 사용한 상품별 면 크기(mm).
FACE_SIZES = ((80, 40), (150, 40), (50, 40), (80, 40), (40, 40),
              (60, 40), (45, 30), (40, 30), (50, 40), (40, 30))
EXPOSURES = (1.0, 0.8)
STRENGTHS = {1: "약함", 2: "강함"}
SEED = 50_000
ALT_DIFF = 12.0
ALT_AREA = 0.005
MODES = (
    ("옛 기준", sc.DIFF_LAB_MONO, sc.MIN_AREA),
    ("채택", sc.DIFF_LAB_MONO, sc.MIN_AREA_MONO),
    ("밝기 맞춤", ALT_DIFF, ALT_AREA),
    ("차이만 낮춤", ALT_DIFF, ALT_AREA),
)


@dataclass(frozen=True)
class Measurement:
    exposure: float
    strength: int
    damage: str | None
    areas: tuple[float, ...]
    flagged: tuple[bool, ...]


def _texture(product_id, barcode, damage, seed):
    width, height = FACE_SIZES[product_id]
    image = _draw_face(product_id, width, height, barcode, damage, seed)
    flat = cv2.resize(np.asarray(image), (width * 8, height * 8),
                      interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)


def _perturb(image, seed, strength, exposure):
    rng = np.random.default_rng(seed)
    height, width = image.shape
    angle = rng.uniform(-0.3, 0.3) * strength
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    transform[:, 2] += rng.uniform(-1.2, 1.2, 2) * strength
    moved = cv2.warpAffine(image.astype(np.float32) * exposure, transform, (width, height),
                           borderMode=cv2.BORDER_REPLICATE)
    blurred = cv2.GaussianBlur(moved, (5, 5), rng.uniform(0.4, 0.7 * strength + 0.2))
    slope_x, slope_y = rng.uniform(-0.08, 0.08, 2) * strength
    gradient = slope_x * np.linspace(-1, 1, width) + slope_y * np.linspace(-1, 1, height)[:, None]
    gain = rng.uniform(1 - 0.12 * strength, 1 + 0.10 * strength)
    noise = rng.normal(0, 2.5 * strength, image.shape)
    lit = blurred * (1 + gradient)
    if exposure < 1:
        # 0.8배 조건에서는 흰색이 포화될 때만 전체 이득을 제한한다.
        gain = min(gain, float(np.min((254 - noise) / np.maximum(lit, 1))))
    return np.clip(lit * gain + noise, 0, 255).astype(np.uint8)


def _lab_lightness(gray):
    # 실제 비교와 같은 흐림과 Lab 척도. 밝기 맞춤은 평균을 빼기 전 L*를 쓴다.
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
    rgb = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * (100 / 255)


def _fit_lightness(query, ref, x, y):
    """등록 사진의 L*에 선형 이득 평면과 상수 오프셋을 맞춘다."""
    y_grid, x_grid = np.broadcast_arrays(y, x)
    q, r, sx, sy = (plane[::4, ::4].ravel() for plane in (query, ref, x_grid, y_grid))
    if r.std() < 1.5:
        return None
    design = np.stack((r, r * sx, r * sy, np.ones_like(r)), axis=1)
    keep = np.ones(q.size, dtype=bool)
    for _ in range(4):
        if keep.mean() < 0.4:
            return None
        # 네 변수의 작은 회귀를 OpenCV 단일 스레드에서 푼다.
        ok, coefficients = cv2.solve(design[keep], q[keep],
                                     flags=cv2.DECOMP_NORMAL | cv2.DECOMP_CHOLESKY)
        if not ok:
            return None
        base, slope_x, slope_y, offset = coefficients.ravel()
        residual = np.abs(r * (base + slope_x * sx + slope_y * sy) + offset - q)
        keep = residual < max(6.0, 2 * np.median(residual))
    return ref * (base + slope_x * x + slope_y * y) + offset


def _alternative_area(query, ref):
    height, width = query.shape
    shift = sc.SHIFT_PX
    padded = cv2.copyMakeBorder(ref, shift, shift, shift, shift, cv2.BORDER_REPLICATE)
    nearest = np.full(query.shape, np.inf, np.float32)
    for dy, dx in product(range(2 * shift + 1), repeat=2):
        difference = cv2.absdiff(query, padded[dy:dy + height, dx:dx + width])
        cv2.min(nearest, difference, dst=nearest)
    mask = cv2.morphologyEx((nearest > ALT_DIFF).astype(np.uint8),
                            cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    edge = sc.EDGE_PX
    mask[:edge], mask[-edge:], mask[:, :edge], mask[:, -edge:] = 0, 0, 0, 0
    return float(mask.mean())


def _alternative_scores(query, ref):
    height, width = query.shape
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    query_l = _lab_lightness(query)
    centered_query = query_l - query_l.mean()
    rotations = (0, 2, 1, 3) if height == width else (0, 2)
    fitted_areas, lowered_areas = [], []
    for turns in rotations:
        ref_l = _lab_lightness(np.rot90(ref, turns))
        lowered = _alternative_area(centered_query, ref_l - ref_l.mean())
        fitted_ref = _fit_lightness(query_l, ref_l, x, y)
        fitted = _alternative_area(query_l, fitted_ref) if fitted_ref is not None else lowered
        fitted_areas.append(fitted)
        lowered_areas.append(lowered)
    return min(fitted_areas), min(lowered_areas)


def _measure_job(job):
    product_id, barcode, repeat, with_damage, exposures, strengths = job
    damage_seed = SEED + 17 * repeat + product_id
    normal = _texture(product_id, barcode, None, damage_seed)
    measurements = []
    for kind_id, damage in enumerate((None, *DAMAGES) if with_damage else (None,)):
        image = normal if damage is None else _texture(product_id, barcode, damage, damage_seed)
        # 노출과 흔들기 강도만 바꿔 같은 파손 그림과 난수 표본을 비교한다.
        seed = np.random.SeedSequence((SEED, product_id, int(barcode), repeat, kind_id))
        for exposure, strength in product(exposures, strengths):
            ref = (normal * exposure).astype(np.uint8)
            query = _perturb(image, seed, strength, exposure)
            score, _ = sc.damage_score(query, [ref])
            fitted, lowered = _alternative_scores(query, ref)
            measurements.append(Measurement(
                exposure, strength, damage, (score, score, fitted, lowered),
                (score > sc.MIN_AREA, sc.is_damaged(score, query),
                 fitted > ALT_AREA, lowered > ALT_AREA),
            ))
    return measurements


def run_study(*, workers=4, repeats=1, normal_repeats=20, products=tuple(range(len(FACE_SIZES))),
              exposures=EXPOSURES, strengths=tuple(STRENGTHS)):
    """spawn으로 텍스처 묶음을 분담하고 입력 순서대로 결과를 돌려준다."""
    if workers < 1 or repeats < 1 or normal_repeats < 1:
        raise ValueError("작업 프로세스와 반복은 1 이상이어야 합니다.")
    jobs = [(p, barcode, repeat, repeat < repeats, exposures, strengths)
            for p, barcode, repeat in product(products, (False, True), range(max(repeats, normal_repeats)))]
    with mp.get_context("spawn").Pool(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        return [sample for batch in pool.imap(_measure_job, jobs) for sample in batch]


def _rate(samples, mode):
    flagged = sum(sample.flagged[mode] for sample in samples)
    return f"{flagged}/{len(samples)} ({flagged / len(samples):.2%})"


def format_table(measurements):
    """정상 오검과 파손 종류별 검출 개수·비율을 마크다운 표로 만든다."""
    lines = [
        "| 밝기 | 흔들기 | 방식 | 차이 / 면적 기준 | 정상 오검 | 정상 최대 면적 | 찢김 | 눌림 | 젖은 얼룩 | 전체 검출 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    conditions = dict.fromkeys((m.exposure, m.strength) for m in measurements)
    for exposure, strength in conditions:
        group = [m for m in measurements if (m.exposure, m.strength) == (exposure, strength)]
        normal = [m for m in group if m.damage is None]
        damaged = [m for m in group if m.damage is not None]
        by_kind = [[m for m in damaged if m.damage == kind] for kind in DAMAGES]
        for mode, (label, diff, limit) in enumerate(MODES):
            max_normal = max(m.areas[mode] for m in normal)
            cells = [f"{exposure:.1f}배", STRENGTHS[strength], label, f"{diff:g} / {limit:.1%}",
                     _rate(normal, mode), f"{max_normal:.2%}",
                     *(_rate(samples, mode) for samples in by_kind), _rate(damaged, mode)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4,
                        help="작업 프로세스 수 (기본 4)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="상품·바코드·파손 종류별 파손 표본 수 (기본 1)")
    parser.add_argument("--normal-repeats", type=int, default=20,
                        help="상품·바코드별 정상 표본 수 (기본 20). 오검은 드물어 파손보다 많이 본다")
    args = parser.parse_args()
    if min(args.workers, args.repeats, args.normal_repeats) < 1:
        parser.error("--workers, --repeats, --normal-repeats는 1 이상이어야 합니다.")
    print(format_table(run_study(workers=args.workers, repeats=args.repeats, normal_repeats=args.normal_repeats)))


if __name__ == "__main__":
    main()
