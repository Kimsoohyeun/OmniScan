"""여러 무작위 더미로 일렬 배치 흐름을 되풀이해 성공률을 낸다. Isaac Sim은 실행마다 따로 띄운다 (python 하나에 장면 하나).

실행: python sim_isaac/trials.py make --seeds 0-19         (더미 설정만 만든다: out/trials/inputs/아래의 새 폴더)
      python sim_isaac/trials.py run --seeds 0-19 --jobs 2  (만들고 돌린다. 한 번에 약 20~40분, 두 개씩 동시에)
      python sim_isaac/trials.py report --batch 실행폴더     (batch.json 기준으로 재집계, 이전 형식은 report --seeds 0-19)
      python sim_isaac/trials.py selftest-density           (밀집도별 더미 생성 자체 시험, Isaac 없이 numpy만)
      python sim_isaac/trials.py run --density mid --condition direct --stage1-only --seeds 900 --jobs 1

더미 만들기
  - 박스 4~6개. 상품은 products 표에서 고르고 (DB 상품이 많게, 신상품은 실행마다 0~2개), 상품마다 박스 크기는 정해져 있다
  - 바코드 면은 윗면, 바닥면, 긴 옆면 둘, 끝면 둘 중에서 고르고 (끝면은 드물게), 8%는 바코드를 가린다 (none)
  - 바코드가 있는 DB 상품의 20%는 겉면 파손(찢김, 눌림, 얼룩)이 있다. 70%는 바코드 면에, 30%는 다른 면에 둔다
  - 1층은 Arm 1 앞 더미 자리(벨트 시작 쪽)에 겹치지 않게 흩고, 1~2개를 그 위에 얹는다 (2층)
  - --density hand는 실물 벨트(폭 85mm)에 사람이 쌓을 수 있는 더미다 (3~5개, 1~2단, 벨트 옆으로 7mm까지, workcell_real_setup.yaml)
  - --density low|mid|high를 주면 밀집도 3단계(낮음 3개 >30mm 떨어짐 / 중간 5개 1층 0~3mm 밀착 / 높음 1층 5개 밀착 + 2층 2개)로 만든다

정답 (기대하는 마지막 처리)
  DB 상품, 파손 없음 → normal (벨트 끝으로)      바코드를 가린 정상 DB 상품 → barcode_damage 트레이
  DB 상품, 파손 있음 → item_damage 트레이        바코드를 가린 신상품 → hold (판단 보류 트레이)
    (바코드가 없거나 젖어서 끝까지 안 읽힌 경우에도 파손 있음은 item_damage)
  신상품 → 등록한 뒤 다시 올려 normal            끝면 바코드 → 검사 카메라에서 읽으면 normal
  긴 박스(150mm)가 예외면 → 사람 호출 (턴테이블에 들어가지 않는다)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from box_model import FACES, barcode_scale, face_size_mm  # noqa: E402
from config import load_config  # noqa: E402
import trial_batch as batch  # noqa: E402

OUT = HERE / "out" / "trials"
KPI_OUT = HERE / "out" / "kpi"
FACE_WEIGHTS = {"top": 0.3, "bottom": 0.16, "side": 0.2, "side2": 0.2, "front": 0.07, "back": 0.07}
DAMAGES = ("torn", "crushed", "wet")
DENSITY_SEED_OFFSET = {"low": 10000, "mid": 20000, "high": 30000, "hand": 40000}
DENSITY_COUNTS = {"low": (3, 0), "mid": (5, 0), "high": (5, 2)}  # (1층 박스 수, 2층 박스 수)
LOW_MIN_GAP_MM = 30.0
TIGHT_GAP_RANGE_MM = (0.0, 3.0)
HAND_COUNTS = (3, 4, 5)  # 사람이 실물 벨트에 손으로 쌓는 더미의 상자 수
HAND_SIDE = 85 / 2 + 7.0  # 실물 벨트에 쌓을 때 상자 꼭짓점의 |y| 상한. 고무면 옆 강재 턱(폭 7.5mm) 위로 7mm까지 (mm)
HAND_STACK_INSET = 5.0  # 2층 상자의 가운데가 받치는 상자 윗면 안쪽으로 이만큼 들어와야 손을 떼도 서 있다 (mm)
_ARM1_CACHE: dict[tuple, object] = {}


def corners(xy, size, yaw_deg) -> np.ndarray:
    a = math.radians(yaw_deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return np.array([xy + u * x * size[0] / 2 + v * y * size[1] / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def overlap(p: np.ndarray, q: np.ndarray, margin: float = 0.0) -> bool:
    for poly in (p, q):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            a, b = p @ n, q @ n
            if a.max() + margin <= b.min() or b.max() + margin <= a.min():
                return False
    return True


def inside(poly: np.ndarray, points: np.ndarray) -> bool:
    """점이 모두 볼록 다각형(반시계 방향) 안에 있는가."""
    edge = np.roll(poly, -1, axis=0) - poly
    rel = points[:, None] - poly[None]
    return bool((edge[:, 0] * rel[..., 1] - edge[:, 1] * rel[..., 0] >= 0).all())


def _point_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float((pt - a) @ ab) / denom))
    return float(np.linalg.norm(pt - (a + t * ab)))


def poly_dist(p: np.ndarray, q: np.ndarray) -> float:
    """볼록 다각형 두 개 사이의 최소 거리 (mm). 겹치면 0."""
    if overlap(p, q, 0.0):
        return 0.0
    best = float("inf")
    for src, dst in ((p, q), (q, p)):
        for pt in src:
            for i in range(len(dst)):
                d = _point_seg_dist(pt, dst[i], dst[(i + 1) % len(dst)])
                if d < best:
                    best = d
    return best


def _get_arm1(cfg: dict):
    """Arm 1 역기구학 객체 (SO-101 URDF가 없으면 None)."""
    from so101 import So101, finger_spec

    trim, _ = finger_spec(cfg)
    base = (*cfg["arm1"]["axis_xy"], cfg["arm1"]["facing"], cfg["plane_height"] + cfg["arm_riser"], trim)
    if base not in _ARM1_CACHE:
        try:
            _ARM1_CACHE[base] = So101(cfg["arm1"]["axis_xy"], cfg["arm1"]["facing"],
                                      cfg["plane_height"] + cfg["arm_riser"], finger_trim=trim)
        except FileNotFoundError:
            _ARM1_CACHE[base] = None
    arm = _ARM1_CACHE[base]
    return arm, float(trim) if arm is not None else 0.0


def _entry_to_box(i: int, entry: dict, cfg: dict):
    from cell_logic import Box
    from so101 import rot_z

    px, py = cfg.get("pile_zone_xy", (0, 0))
    z0 = cfg["plane_height"]
    size = tuple(float(v) for v in cfg["box_types"][entry["type"]])
    center = np.array([entry["xy"][0] + px, entry["xy"][1] + py, z0 + entry["z"] + size[2] / 2], float)
    return Box(f"pile{i}", entry["product"], center, rot_z(math.radians(entry["yaw"])), size, entry["barcode"])


def _arm1_reaches_alone(entry: dict, cfg: dict) -> bool:
    """이웃 없이 이 박스 하나를 Arm 1이 집을 수 있는가 (SO-101 모델이 없으면 True)."""
    arm1, trim = _get_arm1(cfg)
    if arm1 is None:
        return True
    from cell_logic import Tray, grasps
    from so101 import GRIP_DEPTH, grip_offset

    b = _entry_to_box(0, entry, cfg)
    tray = Tray(1e4, cfg["plane_height"], cfg["plane_height"])
    depth = cfg["grasp"]["depth"]
    tcp_open = grip_offset(b.dims[1] + 12.0, GRIP_DEPTH, trim=trim)
    tcp_hold = grip_offset(b.dims[1], GRIP_DEPTH, trim=trim)
    for g in grasps(b, [b], tray, depth, GRIP_DEPTH):
        if all(arm1.solve_down(g.point + [0, 0, up], g.finger_yaw, tcp) is not None
               for up, tcp in ((60, tcp_open), (0, tcp_open), (30, tcp_hold))):
            return True
    return False


def _initial_arm1_graspable(pile: list[dict], cfg: dict) -> list[str]:
    """처음 상태에서 Arm 1이 바로 집을 수 있는 박스 목록 (flow_line.arm1_grasps와 같은 규칙)."""
    from cell_logic import Tray, _blocked, grasps, grip_depth, rect
    from so101 import GRIP_DEPTH, grip_offset

    arm1, trim = _get_arm1(cfg)
    boxes = [_entry_to_box(i, e, cfg) for i, e in enumerate(pile)]
    tray = Tray(1e4, cfg["plane_height"], cfg["plane_height"])
    depth = cfg["grasp"]["depth"]
    blade_w = float(cfg["arm1"]["pusher"][0])
    pusher_from_face = (15.0, 31.0)
    shallow_depths = (14.0, 12.0)

    def plate_free(g, b):
        f = np.array([math.cos(g.finger_yaw), math.sin(g.finger_yaw)])
        face = g.point[:2] - f * b.dims[1] / 2
        mid = face - f * sum(pusher_from_face) / 2
        plate = rect(mid, np.array([-f[1], f[0]]), f, blade_w / 2, (pusher_from_face[1] - pusher_from_face[0]) / 2)
        return not _blocked(plate, float(g.point[2] - GRIP_DEPTH), boxes, b.id, tray)

    out = []
    for b in boxes:
        base_d = grip_depth(b, depth)
        depths = [depth, *(d for d in shallow_depths if d < base_d - 0.5)]
        tcp_open = grip_offset(b.dims[1] + 12.0, GRIP_DEPTH, trim=trim)
        tcp_hold = grip_offset(b.dims[1], GRIP_DEPTH, trim=trim)
        ok = False
        for d in depths:
            for g in grasps(b, boxes, tray, d, GRIP_DEPTH):
                if not plate_free(g, b):
                    continue
                if arm1 is None or all(arm1.solve_down(g.point + [0, 0, up], g.finger_yaw, tcp) is not None
                                       for up, tcp in ((60, tcp_open), (0, tcp_open), (30, tcp_hold))):
                    ok = True
                    break
            if ok:
                break
        if ok:
            out.append(b.id)
    return out


def product_barcode_face(product: int, cfg: dict) -> str:
    """상품 번호마다 하나의 고정 바코드 면을 결정적으로 고른다 (더미 생성 rng를 건드리지 않는다)."""
    info = cfg["products"][product]
    size = cfg["box_types"][info["type"]]
    faces = [f for f in FACES if barcode_scale(*face_size_mm(f, size)) is not None]
    explicit = info.get("barcode_face")
    if explicit is not None:
        if explicit not in faces:
            raise ValueError(f"상품 {product}의 barcode_face={explicit!r}는 허용 면 {faces} 밖입니다.")
        return str(explicit)
    w = np.array([FACE_WEIGHTS[f] for f in faces])
    prng = np.random.default_rng(100000 + int(product))
    return str(prng.choice(faces, p=w / w.sum()))


def make_pile(seed: int, cfg: dict, density: str | None = None, *, fixed_product_face: bool = False) -> list[dict]:
    """자리가 모자라면 같은 상품 구성으로 놓는 자리만 다시 뽑는다. density가 없으면 기존 무작위 더미와 같다.

    fixed_product_face=False(기본): 상자마다 무작위 바코드 면(기존과 완전히 같은 난수 순서).
    fixed_product_face=True: 같은 상품이면 모든 상자·seed에서 같은 바코드 면을 쓴다(8% 가림은 유지).
    """
    if density is None:
        rng = np.random.default_rng(1000 + seed)
        for _ in range(100):
            try:
                return _make_pile(rng, seed, cfg, fixed_product_face=fixed_product_face)
            except RuntimeError:
                continue
        raise RuntimeError(f"seed {seed}: 더미를 만들지 못했다")
    if density not in DENSITY_SEED_OFFSET:
        raise ValueError(f"알 수 없는 밀집도: {density}")
    if density == "hand":
        return _make_pile_hand(seed, cfg, fixed_product_face=fixed_product_face)
    rng = np.random.default_rng(DENSITY_SEED_OFFSET[density] + seed)
    for _ in range(200):
        try:
            return _make_pile_density(rng, seed, cfg, density, fixed_product_face=fixed_product_face)
        except RuntimeError:
            continue
    raise RuntimeError(f"seed {seed} ({density}): 더미를 만들지 못했다")


def _sample_entries(rng: np.random.Generator, n: int, cfg: dict, *, fixed_product_face: bool = False) -> list[dict]:
    """상품·바코드 면·파손·신상품 규칙으로 박스 목록 n개를 뽑는다 (_make_pile과 같은 규칙)."""
    products = cfg["products"]
    known = [p for p, v in products.items() if v["db"]]
    new = [p for p, v in products.items() if not v["db"]]
    n_new = int(rng.choice([0, 1, 1, 2]))
    chosen = list(rng.choice(new, size=min(n_new, len(new)), replace=False)) + list(rng.choice(known, size=n - min(n_new, len(new))))
    rng.shuffle(chosen)
    entries = []
    for product in chosen:
        product = int(product)
        kind = products[product]["type"]
        size = cfg["box_types"][kind]
        if fixed_product_face:
            barcode = "none" if rng.random() < 0.08 else product_barcode_face(product, cfg)
        else:
            faces = [f for f in FACES if barcode_scale(*face_size_mm(f, size)) is not None]
            w = np.array([FACE_WEIGHTS[f] for f in faces])
            barcode = "none" if rng.random() < 0.08 else str(rng.choice(faces, p=w / w.sum()))
        entry = {"type": kind, "product": product, "barcode": barcode}
        if product in known and barcode != "none" and rng.random() < 0.2:
            entry["damage"] = str(rng.choice(DAMAGES))
            entry["damage_face"] = barcode if rng.random() < 0.7 else str(rng.choice([f for f in FACES if f != barcode]))
        entries.append(entry)
    return entries


def _make_pile_density(
    rng: np.random.Generator,
    seed: int,
    cfg: dict,
    density: str,
    *,
    fixed_product_face: bool = False,
) -> list[dict]:
    """밀집도 3단계(low/mid/high) 더미 생성기.
    - low : 1층 3개, 서로 30mm 넘게 떨어짐
    - mid : 1층 5개, 새 박스를 이미 놓인 1층 박스의 긴 옆면에 0~3mm 틈으로 밀착
    - high: mid처럼 붙인 1층 5개 위에 2층 2개 (무게중심 아래 받침, 긴 박스 제외)
    """
    n_l0, n_l1 = DENSITY_COUNTS[density]
    entries = _sample_entries(rng, n_l0 + n_l1, cfg, fixed_product_face=fixed_product_face)
    half_w = cfg["belt"]["width"] / 2
    upper_pool = [i for i, e in enumerate(entries) if e["type"] != "long"]
    if len(upper_pool) < n_l1:
        raise RuntimeError(f"seed {seed} ({density}): 2층에 올릴 수 있는 박스(긴 박스 제외)가 모자란다")
    rng.shuffle(upper_pool)
    upper = set(upper_pool[:n_l1])
    l0_indices = [i for i in range(len(entries)) if i not in upper]
    # 긴 박스를 먼저 놓아야 150mm 벨트 폭 안에서 밀착·이격 자리를 안정적으로 찾는다
    l0_order = sorted(l0_indices, key=lambda idx: (-cfg["box_types"][entries[idx]["type"]][0], idx))
    layer0: list[tuple[np.ndarray, float, np.ndarray, list[float], float]] = []  # (poly, h, xy, size, yaw)

    for rank, i in enumerate(l0_order):
        e = entries[i]
        size = cfg["box_types"][e["type"]]
        for attempt in range(500):
            if density == "low" or rank == 0:
                yaw_lim = 35.0 if size[0] > 120 else 90.0
                yaw = round(float(rng.uniform(-yaw_lim, yaw_lim)), 1)
                if density == "low":
                    xy = np.array([round(float(rng.uniform(-70, 80)), 1), round(float(rng.uniform(-45, 45)), 1)])
                else:
                    # 밀착 더미의 첫 박스는 가운데 근처에 놓아 양옆으로 4개를 붙일 여유를 둔다
                    xy = np.array([round(float(rng.uniform(-35, 35)), 1), round(float(rng.uniform(-25, 25)), 1)])
                poly = corners(xy, size, yaw)
                if np.abs(poly[:, 1]).max() > half_w - 8 or poly[:, 0].min() < -95 or poly[:, 0].max() > 110:
                    continue
                if density == "low" and any(poly_dist(poly, q) <= LOW_MIN_GAP_MM + 0.2 for q, *_ in layer0):
                    continue
            else:
                # 이미 놓인 1층 박스 하나의 긴 옆면에 0~3mm 틈으로 밀착
                a_poly, _, a_xy, a_size, a_yaw = layer0[int(rng.integers(len(layer0)))]
                rad = math.radians(a_yaw)
                u = np.array([math.cos(rad), math.sin(rad)])
                v = np.array([-math.sin(rad), math.cos(rad)])
                side = -1.0 if rng.random() < 0.5 else 1.0
                gap = float(rng.uniform(0.6, 2.4))  # 0.1mm 반올림 뒤에도 (0, 3]mm 안이고 PhysX 초기 겹침이 없게
                max_shift = max(0.0, (a_size[0] + size[0]) / 2 - 15.0)
                if attempt < 300:
                    lim = min(max_shift, 0.35 * min(a_size[0], size[0]))
                else:
                    lim = max_shift
                shift = float(rng.uniform(-lim, lim)) if lim > 0 else 0.0
                yaw = a_yaw
                raw_xy = a_xy + side * v * (a_size[1] / 2 + size[1] / 2 + gap) + u * shift
                xy = np.array([round(float(raw_xy[0]), 1), round(float(raw_xy[1]), 1)])
                poly = corners(xy, size, yaw)
                if np.abs(poly[:, 1]).max() > half_w - 8 or poly[:, 0].min() < -95 or poly[:, 0].max() > 110:
                    continue
                if any(overlap(poly, q, 0.0) or poly_dist(poly, q) < 0.3 for q, *_ in layer0):
                    continue
                if not (0.3 <= poly_dist(poly, a_poly) <= TIGHT_GAP_RANGE_MM[1]):
                    continue
            cand = dict(e, xy=[float(xy[0]), float(xy[1])], yaw=float(yaw), layer=0, z=0)
            if not _arm1_reaches_alone(cand, cfg):
                continue
            break
        else:
            raise RuntimeError(f"seed {seed} ({density}): 1층에 {e}을 놓을 자리가 없다")
        e.update(xy=[float(xy[0]), float(xy[1])], yaw=float(yaw), layer=0, z=0)
        layer0.append((poly, size[2], xy, size, yaw))

    layer1 = []
    for i in sorted(upper):
        e = entries[i]
        size = cfg["box_types"][e["type"]]
        for _ in range(500):
            base_poly = layer0[int(rng.integers(len(layer0)))][0]
            raw_c = base_poly.mean(axis=0) + rng.uniform(-15, 15, 2)
            center = np.array([round(float(raw_c[0]), 1), round(float(raw_c[1]), 1)])
            yaw = round(float(rng.uniform(-90, 90)), 1)
            poly = corners(center, size, yaw)
            under = [(q, h) for q, h, *_ in layer0 if overlap(poly, q)]
            if np.abs(poly[:, 1]).max() > half_w - 4 or poly[:, 0].min() < -95 or poly[:, 0].max() > 110 \
                    or any(overlap(poly, q, 2.0) for q in layer1):
                continue
            if not any(overlap(corners(center, (6, 6), 0), q) for q, _ in under):
                continue
            z_val = max(h for _, h in under)
            cand = dict(e, xy=[float(center[0]), float(center[1])], yaw=float(yaw), layer=1, z=z_val)
            if not _arm1_reaches_alone(cand, cfg):
                continue
            break
        else:
            raise RuntimeError(f"seed {seed} ({density}): 2층에 {e}을 올릴 자리가 없다")
        e.update(xy=[float(center[0]), float(center[1])], yaw=float(yaw), layer=1, z=z_val)
        layer1.append(poly)
    return entries


def side_limit(cfg: dict) -> float:
    """더미 상자의 꼭짓점이 놓일 수 있는 |y|. 강재 턱이 있는 벨트는 그 위로 side_ledge_mm까지 나와도 되고, 없으면 8mm 안쪽이다."""
    belt = cfg["belt"]
    return belt["width"] / 2 + (belt["side_ledge_mm"] if belt.get("side_rail_mm") else -8.0)


def _make_pile_hand(seed: int, cfg: dict, *, fixed_product_face: bool = False) -> list[dict]:
    """사람이 손으로 쌓는 더미: 3~5개, 1~2단, 2층은 한두 개.
    상자 구성(상품, 바코드 면, 파손, 어느 상자가 2층인지)은 seed로만 정하고 벨트 폭은 놓는 자리에만 쓴다.
    그래서 같은 seed를 폭이 다른 벨트 설정에 주면 같은 상자를 나란히 비교할 수 있다."""
    for k in range(100):
        key = [DENSITY_SEED_OFFSET["hand"] + seed, k]
        rng = np.random.default_rng(key)
        entries = _sample_entries(rng, int(rng.choice(HAND_COUNTS)), cfg, fixed_product_face=fixed_product_face)
        pool = [i for i, e in enumerate(entries) if e["type"] != "long"]  # 긴 상자는 2층에 올리지 않는다
        rng.shuffle(pool)
        upper = set(pool[:int(rng.integers(0, 3)) if len(entries) > 3 else int(rng.integers(0, 2))])
        # 실물 벨트에 다 올라가지 않는 구성은 벨트 폭과 상관없이 버린다
        narrow = _hand_layout(key, entries, upper, cfg, HAND_SIDE)
        if narrow is None:
            continue
        y_max = side_limit(cfg)
        pile = narrow if y_max == HAND_SIDE else _hand_layout(key, entries, upper, cfg, y_max)
        if pile is not None:
            return pile
    raise RuntimeError(f"seed {seed} (hand): 더미를 만들지 못했다")


def _hand_layout(key: list[int], entries: list[dict], upper: set, cfg: dict, y_max: float) -> list[dict] | None:
    """정한 상자들을 |y| <= y_max 안에 놓는다. 40번 다시 놓아도 자리가 없으면 None."""
    spot = np.random.default_rng([*key, 1])

    def fits(poly):
        return np.abs(poly[:, 1]).max() <= y_max and poly[:, 0].min() >= -95 and poly[:, 0].max() <= 110

    def layout() -> list[dict] | None:
        layer0, layer1, out = [], [], [dict(e) for e in entries]
        for i in sorted(set(range(len(out))) - upper, key=lambda i: (-cfg["box_types"][out[i]["type"]][0], i)):  # 긴 것부터
            size = cfg["box_types"][out[i]["type"]]
            for _ in range(500):
                xy, yaw = np.round([spot.uniform(-80, 95), spot.uniform(-45, 45)], 1), round(float(spot.uniform(-90, 90)), 1)
                poly = corners(xy, size, yaw)
                if fits(poly) and not any(overlap(poly, q, 2.0) for q, _ in layer0):
                    break
            else:
                return None
            out[i].update(xy=xy.tolist(), yaw=yaw, layer=0, z=0)
            layer0.append((poly, size[2]))
        for i in sorted(upper):
            size = cfg["box_types"][out[i]["type"]]
            for _ in range(500):
                on, _ = layer0[int(spot.integers(len(layer0)))]
                xy, yaw = np.round(on.mean(axis=0) + spot.uniform(-15, 15, 2), 1), round(float(spot.uniform(-90, 90)), 1)
                poly = corners(xy, size, yaw)
                under = [(q, h) for q, h in layer0 if overlap(poly, q)]
                top = max((h for _, h in under), default=0)
                # 가장 높은 받침 위에 가운데가 있어야 기울지 않고 선다
                inset = corners(xy, (2 * HAND_STACK_INSET,) * 2, 0)
                steady = any(h == top and inside(q, inset) for q, h in under)
                if fits(poly) and steady and not any(overlap(poly, q, 2.0) for q in layer1):
                    break
            else:
                return None
            out[i].update(xy=xy.tolist(), yaw=yaw, layer=1, z=top)
            layer1.append(poly)
        return out

    return next((pile for _ in range(40) if (pile := layout()) is not None), None)


def _make_pile(rng: np.random.Generator, seed: int, cfg: dict, *, fixed_product_face: bool = False) -> list[dict]:
    products = cfg["products"]
    known = [p for p, v in products.items() if v["db"]]
    new = [p for p, v in products.items() if not v["db"]]
    n = int(rng.integers(4, 7))
    n_new = int(rng.choice([0, 1, 1, 2]))
    chosen = list(rng.choice(new, size=min(n_new, len(new)), replace=False)) + list(rng.choice(known, size=n - min(n_new, len(new))))
    rng.shuffle(chosen)
    half_w = cfg["belt"]["width"] / 2
    entries, layer0 = [], []
    for product in chosen:
        product = int(product)
        kind = products[product]["type"]
        size = cfg["box_types"][kind]
        if fixed_product_face:
            barcode = "none" if rng.random() < 0.08 else product_barcode_face(product, cfg)
        else:
            faces = [f for f in FACES if barcode_scale(*face_size_mm(f, size)) is not None]
            w = np.array([FACE_WEIGHTS[f] for f in faces])
            barcode = "none" if rng.random() < 0.08 else str(rng.choice(faces, p=w / w.sum()))
        entry = {"type": kind, "product": product, "barcode": barcode}
        if product in known and barcode != "none" and rng.random() < 0.2:
            entry["damage"] = str(rng.choice(DAMAGES))
            entry["damage_face"] = barcode if rng.random() < 0.7 else str(rng.choice([f for f in FACES if f != barcode]))
        entries.append(entry)
    # 2층에 올릴 박스: 긴 박스는 빼고 1~2개 (박스가 4개면 1개)
    upper = [i for i, e in enumerate(entries) if e["type"] != "long"]
    rng.shuffle(upper)
    upper = set(upper[: int(rng.integers(1, 3)) if n > 4 else 1])
    for i, e in enumerate(entries):
        if i in upper:
            continue
        size = cfg["box_types"][e["type"]]
        for _ in range(500):
            yaw = float(rng.uniform(-90, 90))
            xy = np.array([rng.uniform(-70, 80), rng.uniform(-45, 45)])
            poly = corners(xy, size, yaw)
            if np.abs(poly[:, 1]).max() > half_w - 8 or poly[:, 0].min() < -95:  # 벨트 폭 안, 벨트 시작(-100)보다 안쪽
                continue
            if not any(overlap(poly, q, 2.0) for q, _ in layer0):
                break
        else:
            raise RuntimeError(f"seed {seed}: 1층에 {e}을 놓을 자리가 없다")
        e.update(xy=[round(float(xy[0]), 1), round(float(xy[1]), 1)], yaw=round(yaw, 1), layer=0, z=0)
        layer0.append((poly, size[2]))
    layer1 = []
    for i in sorted(upper):
        e = entries[i]
        size = cfg["box_types"][e["type"]]
        for _ in range(500):
            base_poly, _ = layer0[int(rng.integers(len(layer0)))]
            center = base_poly.mean(axis=0) + rng.uniform(-15, 15, 2)
            yaw = float(rng.uniform(-90, 90))
            poly = corners(center, size, yaw)
            under = [(q, h) for q, h in layer0 if overlap(poly, q)]
            if np.abs(poly[:, 1]).max() > half_w - 4 or any(overlap(poly, q, 2.0) for q in layer1):
                continue
            # 무게중심 아래에 받치는 박스가 있어야 한다 (가운데 점이 받침 다각형 안)
            if not any(overlap(corners(center, (6, 6), 0), q) for q, _ in under):
                continue
            break
        else:
            raise RuntimeError(f"seed {seed}: 2층에 {e}을 올릴 자리가 없다")
        e.update(xy=[round(float(center[0]), 1), round(float(center[1]), 1)], yaw=round(yaw, 1), layer=1,
                 z=max(h for _, h in under))
        layer1.append(poly)
    return entries


def trials_dir(perception: str = "gt", density: str | None = None, condition: str | None = None) -> Path:
    if density is not None:
        cond = condition or "push"
        suffix = "" if perception == "gt" else f"_{perception}"
        return KPI_OUT / f"{density}_{cond}{suffix}"
    return OUT if perception == "gt" else HERE / "out" / f"trials_{perception}"


def write_config(seed: int, root: Path, density: str | None = None, *, fixed_product_face: bool = False) -> Path:
    cfg = load_config("workcell_real_setup.yaml" if density == "hand" else "workcell_line.yaml")
    pile = make_pile(seed, cfg, density=density, fixed_product_face=fixed_product_face)
    path = root / f"workcell_trial_{seed:02d}.yaml"
    body = dict(cfg, pile=pile)  # 기반 YAML이 바뀌어도 실행 조건을 재현할 수 있게 전부 보관
    tag = f"seed {seed}" if density is None else f"seed {seed}, 밀집도 {density}"
    if fixed_product_face:
        tag += ", 상품별 고정 바코드 면"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(f"# trials.py가 만든 무작위 더미 ({tag})\n")
        yaml.safe_dump(body, stream, allow_unicode=True, sort_keys=False)
    return path


def seeds_of(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def out_dir(seed: int, perception: str = "gt", density: str | None = None, condition: str | None = None) -> Path:
    if density is not None:
        return trials_dir(perception, density, condition) / f"flow_{seed:02d}"
    if perception == "gt":
        return HERE / "out" / f"flow_trial_{seed:02d}"
    return trials_dir(perception) / f"flow_{seed:02d}"


def run(seeds: list[int], jobs: int, perception: str = "gt", weights: str = "",
        density: str | None = None, condition: str | None = None, stage1_only: bool = False,
        flow_args: list[str] | tuple = (), tag: str = "", *, fixed_product_face: bool = False) -> Path:
    """flow_args: flow_line.py에 그대로 넘길 옵션 (예: --push-lookahead 1). tag: 실험 폴더 이름 앞에 붙여 변형끼리 구분한다."""
    batch.check_seeds(seeds)
    if jobs < 1:
        raise ValueError("--jobs는 1 이상이어야 합니다.")
    eff_cond = condition or ("push" if density is not None else None)
    baseline = eff_cond == "none"
    stage1_only = stage1_only and not baseline
    mode = "baseline" if baseline else "stage1" if stage1_only else "full"
    if perception == "model" and not weights:
        default = HERE / "out/seg/model_v2.pt"
        weights = str(default if default.exists() else default.with_name("model.pt"))
    if weights:
        weights = str(Path(weights).resolve(strict=True))
    root = batch.new_folder(trials_dir(perception, density, eff_cond) / "runs", f"{mode}_{tag}" if tag else mode)
    print(f"[실험 폴더] {root}", flush=True)
    files = {str(seed): batch.digest(write_config(seed, root, density, fixed_product_face=fixed_product_face)) for seed in seeds}
    manifest = dict(seeds=seeds, perception=perception, density=density, condition=eff_cond,
                    stage1_only=stage1_only, flow_args=list(flow_args), tag=tag, configs=files, weights_sha256=batch.digest(Path(weights)) if weights else None)
    if fixed_product_face:
        manifest["fixed_product_face"] = True
    (root / "batch.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    queue = list(seeds)
    running: dict[int, tuple[subprocess.Popen, float]] = {}
    while queue or running:
        while queue and len(running) < jobs:
            seed = queue.pop(0)
            cfg = root / f"workcell_trial_{seed:02d}.yaml"
            log = root / f"trial_{seed:02d}.log"
            cmd = [sys.executable, str(HERE / "flow_line.py"), "--config", str(cfg), "--no-movie",
                   "--out", str(root / f"flow_{seed:02d}"), "--perception", perception]
            if weights:
                cmd += ["--weights", weights]
            if eff_cond == "none":
                cmd += ["--baseline"]
            elif eff_cond == "direct":
                cmd += ["--no-push", "--human-remove"]
            elif eff_cond == "push":
                cmd += ["--human-remove"]
            if stage1_only and eff_cond != "none":
                cmd += ["--stage1-only"]
            cmd += list(flow_args)
            with log.open("x") as stream:
                running[seed] = (subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=root), time.time())
            tag = perception if density is None else f"{density}/{eff_cond}/{perception}" + ("/s1" if stage1_only else "")
            print(f"[시작] seed {seed} ({tag})", flush=True)
            if queue and len(running) < jobs:
                time.sleep(60)  # 두 실행이 한꺼번에 장면을 만들면 시작이 느려진다
        for seed, (proc, t0) in list(running.items()):
            if proc.poll() is not None:
                tag = perception if density is None else f"{density}/{eff_cond}/{perception}" + ("/s1" if stage1_only else "")
                print(f"[끝] seed {seed} ({tag}): {(time.time() - t0) / 60:.1f}분, 종료 코드 {proc.returncode}", flush=True)
                folder = root / f"flow_{seed:02d}"
                outputs = {n: batch.digest(folder / n) for n in ("summary.json", "log.jsonl") if (folder / n).is_file()}
                status = {"returncode": proc.returncode, "outputs": outputs}
                (root / f"exit_{seed:02d}.json").write_text(json.dumps(status), encoding="utf-8")
                del running[seed]
        if running:
            time.sleep(10)
    return root


def selftest_density() -> None:
    """밀집도 3단계(low/mid/high) 더미 생성기 자체 시험 (Isaac 없이 numpy만). seed 900~904와 100~119 확인."""
    cfg = load_config("workcell_line.yaml")
    half_w = cfg["belt"]["width"] / 2
    test_seeds = list(range(900, 905)) + list(range(100, 120))
    arm1, _ = _get_arm1(cfg)
    arm_note = "Arm 1 IK 포함" if arm1 is not None else "SO-101 URDF 없어 Arm 1 IK 건너뜀"

    # 기존 무작위 더미(density=None)가 깨지지 않았는지 확인
    legacy = make_pile(0, cfg)
    assert 4 <= len(legacy) <= 6, f"기본 더미 박스 수 이상: {len(legacy)}"

    # 밀집도별 rng 독립성 확인
    p_low = make_pile(900, cfg, density="low")
    p_mid = make_pile(900, cfg, density="mid")
    p_high = make_pile(900, cfg, density="high")
    assert p_low != p_mid and p_mid != p_high and p_low != p_high

    print(f"[자체 시험] 밀집도 3단계 × {len(test_seeds)}개 seed (900~904, 100~119), {arm_note}")
    for density in ("low", "mid", "high"):
        want_l0, want_l1 = DENSITY_COUNTS[density]
        min_gaps, max_nn_gaps, init_graspable = [], [], []
        for seed in test_seeds:
            pile = make_pile(seed, cfg, density=density)
            assert len(pile) == want_l0 + want_l1, f"{density} seed {seed}: 박스 수 {len(pile)} != {want_l0 + want_l1}"
            l0 = [e for e in pile if e["layer"] == 0]
            l1 = [e for e in pile if e["layer"] == 1]
            assert len(l0) == want_l0 and len(l1) == want_l1, f"{density} seed {seed}: 층 구성 ({len(l0)}, {len(l1)})"

            polys0 = [corners(np.array(e["xy"], float), cfg["box_types"][e["type"]], e["yaw"]) for e in l0]
            for e, poly in zip(l0, polys0):
                assert np.abs(poly[:, 1]).max() <= half_w - 8 + 1e-6, f"{density} seed {seed}: 1층 벨트 폭 벗어남"
                assert poly[:, 0].min() >= -95 - 1e-6 and poly[:, 0].max() <= 110 + 1e-6, f"{density} seed {seed}: 1층 더미 자리 x 벗어남"
                assert _arm1_reaches_alone(e, cfg), f"{density} seed {seed}: Arm 1 도달 불가 {e}"

            # 1층 박스 사이 틈 확인
            pair_dists = [poly_dist(polys0[i], polys0[j]) for i in range(len(polys0)) for j in range(i + 1, len(polys0))]
            assert all(d > 0.0 for d in pair_dists), f"{density} seed {seed}: 1층 박스 겹침 {pair_dists}"
            nn_dists = [min(poly_dist(polys0[i], polys0[j]) for j in range(len(polys0)) if j != i) for i in range(len(polys0))]
            min_gaps.append(min(pair_dists))
            max_nn_gaps.append(max(nn_dists))
            if density == "low":
                assert min(pair_dists) > LOW_MIN_GAP_MM, f"low seed {seed}: 최소 틈 {min(pair_dists):.2f}mm <= {LOW_MIN_GAP_MM}mm"
            else:
                assert all(0.0 < d <= TIGHT_GAP_RANGE_MM[1] for d in nn_dists), f"{density} seed {seed}: 최근접 틈 {nn_dists}"
                # 0~3mm 이웃으로 연결된 한 덩어리인지 확인
                visited = {0}
                stack = [0]
                while stack:
                    cur = stack.pop()
                    for nxt in range(len(polys0)):
                        if nxt not in visited and poly_dist(polys0[cur], polys0[nxt]) <= TIGHT_GAP_RANGE_MM[1]:
                            visited.add(nxt)
                            stack.append(nxt)
                assert len(visited) == len(polys0), f"{density} seed {seed}: 1층이 0~3mm로 연결되지 않음 ({len(visited)}/{len(polys0)})"

            # 2층 규칙 확인
            polys1 = [corners(np.array(e["xy"], float), cfg["box_types"][e["type"]], e["yaw"]) for e in l1]
            for e, poly in zip(l1, polys1):
                assert e["type"] != "long", f"{density} seed {seed}: 2층에 긴 박스"
                assert np.abs(poly[:, 1]).max() <= half_w - 4 + 1e-6, f"{density} seed {seed}: 2층 벨트 폭 벗어남"
                under = [(q, cfg["box_types"][b0["type"]][2]) for q, b0 in zip(polys0, l0) if overlap(poly, q)]
                assert any(overlap(corners(np.array(e["xy"], float), (6, 6), 0), q) for q, _ in under), f"{density} seed {seed}: 2층 무게중심 받침 없음"
                assert e["z"] == max(h for _, h in under), f"{density} seed {seed}: 2층 높이 z 불일치"
                assert _arm1_reaches_alone(e, cfg), f"{density} seed {seed}: 2층 Arm 1 도달 불가 {e}"
            for i in range(len(polys1)):
                for j in range(i + 1, len(polys1)):
                    assert not overlap(polys1[i], polys1[j], 2.0), f"{density} seed {seed}: 2층 박스끼리 겹침"

            init_graspable.append(len(_initial_arm1_graspable(pile, cfg)))

        print(f"  - {density:4s}: {len(test_seeds)}/{len(test_seeds)} 통과 | 박스 {want_l0 + want_l1}개 (1층 {want_l0}, 2층 {want_l1}) | "
              f"1층 최소 틈 {min(min_gaps):.1f}mm, 최근접 틈 최대 {max(max_nn_gaps):.1f}mm | "
              f"초기 Arm 1 바로 집기 가능 박스 수: 평균 {np.mean(init_graspable):.2f}개 (최소 {min(init_graspable)}, 최대 {max(init_graspable)})")
    print(f"통과: 모든 밀집도·seed에서 박스 수, 1층 틈, 층 수 확인 ({arm_note})")


def expected(entry: dict, known: set, *, inspect: bool = True) -> str:
    """기대하는 마지막 처리."""
    is_known = entry["product"] in known
    if is_known and entry.get("damage"):
        final = "item_damage"
    elif entry["barcode"] == "none":
        final = "barcode_damage" if is_known else "hold"
    else:
        final = "normal"  # 신상품은 등록한 뒤, 끝면 바코드는 정정한 뒤 다시 올려 normal
    # 검사 카메라가 있으면 정상 긴 박스의 끝면도 턴테이블 없이 읽을 수 있다.
    needs_table = not inspect and entry["barcode"] in ("front", "back")
    if entry["type"] == "long" and (final != "normal" or not is_known or needs_table):
        final = "사람 호출"
    return final


def report_batch(root: Path) -> bool:
    manifest = json.loads((root / "batch.json").read_text(encoding="utf-8"))
    batch.check_seeds(manifest["seeds"])
    if set(manifest["configs"]) != {str(seed) for seed in manifest["seeds"]}:
        raise ValueError("batch.json seed 목록과 설정 목록 불일치")
    return report(manifest["seeds"], manifest["perception"], manifest["density"], manifest["condition"],
                  manifest["stage1_only"], batch_dir=root, configs=manifest["configs"])


def report(seeds: list[int], perception: str = "gt", density: str | None = None,
           condition: str | None = None, stage1_only: bool = False, *, batch_dir: Path | None = None,
           configs: dict | None = None) -> bool:
    batch.check_seeds(seeds)
    eff_cond = condition or ("push" if density is not None else None)
    root = batch_dir or trials_dir(perception, density, eff_cond)
    cfg = load_config("workcell_line.yaml")
    rows, totals = [], {"boxes": 0, "ok": 0, "unprocessed": 0, "failed": 0, "dropped": 0, "runs": 0, "crashed": 0}
    by_kind: dict[str, list[int]] = {}
    by_type: dict[str, list[int]] = {}
    damage_seen = {"barcode_face": [0, 0], "other_face": [0, 0], "seen_face": [0, 0]}
    verdict_hits: dict[str, list[int]] = {}
    table = {"jobs": 0, "seconds": [], "picks_meanwhile": 0, "scanned_meanwhile": 0, "iou": [], "iou_depth": [], "wait": []}
    damage_scores = {"normal": [], "damaged": []}
    hidden = {"처음 DB": [0, 0], "끝난 뒤 DB": [0, 0]}
    minutes = []
    work = {k: 0 for k in ("rolls", "roll_fails", "unrollable", "end_reads", "wrist_shots", "inspect_boxes", "inspect_shots", "table_jobs", "reinducted", "tray_emptied")}
    inspect_s = 0.0
    sim_minutes = []
    sim_seconds = []
    perc = {"calls": 0, "found": 0, "visible": 0, "ghosts": 0, "time_s": [], "render_s": [], "infer_s": [],
            "planned": 0, "plan_pos": [], "plan_yaw": [], "plan_type_ok": 0, "plan_layer_ok": 0, "confusion": {},
            "all_boxes": 0, "all_pos": [], "all_yaw": [], "all_type_ok": 0, "all_layer_ok": 0}
    # KPI 지표 집계
    kpi_raw = {
        "valid_runs": 0, "input_boxes": 0, "has_barcode_boxes": 0,
        "lined_up_boxes": 0, "stage1_pick_attempts": 0, "stage1_pick_successes": 0,
        "pick_attempts": 0, "pick_successes": 0, "pushes": [],
        "human_removed": 0, "human_touched_runs": 0, "double_picks": 0,
        "line_picks": 0, "assumed_exits": 0, "unassisted_runs": 0, "stopped_runs": 0,
        "stage1_sim_s": 0.0, "first_pass_reads": 0, "final_reads": 0,
        "baseline_reads": 0, "baseline_up_uncovered": 0, "baseline_cameras": {},
        "has_stage1_kpi": False, "has_baseline": False, "all_stage1_only": True,
    }
    for seed in seeds:
        path = root / f"workcell_trial_{seed:02d}.yaml"
        folder = root / f"flow_{seed:02d}" if batch_dir else out_dir(seed, perception, density, eff_cond)
        totals["runs"] += 1
        try:
            expected_run = None
            if batch_dir:
                flags = dict(stage1_only=stage1_only, baseline=eff_cond == "none", perception=perception,
                             no_push=eff_cond == "direct", human_remove=eff_cond in ("direct", "push"))
                expected_run = dict(config_sha256=configs[str(seed)], exit=f"exit_{seed:02d}.json", flags=flags)
            trial_cfg, data, events = batch.load_trial(path, folder, expected=expected_run,
                                                       stage1_only=stage1_only, baseline=eff_cond == "none")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
            totals["crashed"] += 1
            reason = f"{Path(error.filename).name} {error.strerror}" if isinstance(error, OSError) and error.filename else str(error)
            rows.append({"seed": seed, "crashed": True, "error": reason})
            continue
        pile = trial_cfg["pile"]
        known = {p for p, v in trial_cfg["products"].items() if v["db"]}
        st = data["stats"]
        if events and "wall_s" in events[-1]:
            minutes.append(events[-1]["wall_s"] / 60)
        last: dict[str, dict] = {}
        first_verdict: dict[str, str] = {}
        checked_faces: dict[str, set] = {}  # 파손 검사에 쓴 면
        for o in data["outcomes"]:
            last[o["box"]] = o
        for ev in events:
            box = ev.get("box")
            if ev.get("kind") == "판정" and box and "verdict" in ev and box not in first_verdict:
                first_verdict[box] = ev["verdict"]["result"]
            if box and ev.get("faces_checked"):
                checked_faces.setdefault(box, set()).update(f.split("/")[0] for f in ev["faces_checked"])
            if ev.get("kind") == "판정" and box and "damage" in ev and box.startswith("pile"):
                i = int(box[4:])
                checked = {f.split("/")[0] for f in ev.get("faces_checked", [])}
                if not pile[i].get("damage"):
                    damage_scores["normal"].append(ev["damage"])
                elif pile[i]["damage_face"] in checked:
                    damage_scores["damaged"].append(ev["damage"])
            if ev.get("kind") == "Stage 3" and "seconds" in ev:
                table["jobs"] += 1
                table["seconds"].append(ev["seconds"])
                table["picks_meanwhile"] += ev["picks"]
                table["scanned_meanwhile"] += ev["scanned"]
                table["iou"] += ev["ious"]
                table["iou_depth"] += ev["ious_depth"]
                table["wait"].append(ev["waited"])
            if ev.get("kind") == "재인식":
                hidden[ev["stage"]][0] += bool(ev["correct"])
                hidden[ev["stage"]][1] += 1
            if ev.get("kind") == "인지" and "found" in ev:
                perc["calls"] += 1
                perc["found"] += int(ev["found"])
                perc["visible"] += int(ev["visible"])
                perc["ghosts"] += int(ev["ghosts"])
                perc["time_s"].append(float(ev["time_s"]))
                if "render_s" in ev:
                    perc["render_s"].append(float(ev["render_s"]))
                if "infer_s" in ev:
                    perc["infer_s"].append(float(ev["infer_s"]))
                for info in (ev.get("boxes") or {}).values():
                    perc["all_boxes"] += 1
                    perc["all_pos"].append(float(info["pos_mm"]))
                    perc["all_yaw"].append(float(info["yaw_deg"]))
                    perc["all_type_ok"] += bool(info["type_ok"])
                    perc["all_layer_ok"] += bool(info["layer_ok"])
            if ev.get("kind") == "인지 계획":
                perc["planned"] += 1
                perc["plan_pos"].append(float(ev["pos_mm"]))
                perc["plan_yaw"].append(float(ev["yaw_deg"]))
                perc["plan_type_ok"] += bool(ev["type_ok"])
                perc["plan_layer_ok"] += bool(ev["layer_ok"])
                if not ev["type_ok"]:
                    key = f"{ev['gt_type']}->{ev['est_type']}"
                    perc["confusion"][key] = perc["confusion"].get(key, 0) + 1
        for k in work:
            work[k] += st.get(k, 0)
        inspect_s += float(st.get("inspect_s", 0.0))
        if "sim_s" in st:
            sim_seconds.append(float(st["sim_s"]))
            sim_minutes.append(st["sim_s"] / 60)
        totals["failed"] += st["failed"]
        totals["dropped"] += st["dropped"]

        # KPI 집계
        kpi_raw["valid_runs"] += 1
        kpi_raw["input_boxes"] += int(st.get("input_boxes", len(pile)))
        kpi_raw["has_barcode_boxes"] += sum(1 for e in pile if e["barcode"] != "none")
        if "lined_up_boxes" in st or "stage1_pick_attempts" in st:
            kpi_raw["has_stage1_kpi"] = True
        if st.get("baseline"):
            kpi_raw["has_baseline"] = True
        if not st.get("stage1_only"):
            kpi_raw["all_stage1_only"] = False
        kpi_raw["lined_up_boxes"] += int(st.get("lined_up_boxes", 0))
        kpi_raw["stage1_pick_attempts"] += int(st.get("stage1_pick_attempts", 0))
        kpi_raw["stage1_pick_successes"] += int(st.get("stage1_pick_successes", 0))
        p_att = int(st.get("pick_attempts", st.get("picks", 0) + st.get("pick_retries", 0)))
        p_suc = int(st.get("pick_successes", st.get("picks", 0)))
        kpi_raw["pick_attempts"] += p_att
        kpi_raw["pick_successes"] += p_suc
        kpi_raw["pushes"].append(int(st.get("pushes", 0)))
        hr = int(st.get("human_removed", 0))
        kpi_raw["human_removed"] += hr
        kpi_raw["line_picks"] += int(st.get("line_picks", 0))
        exits = st.get("assumed_exits", sum("자리 확보 배출" in o.get("note", "") for o in data["outcomes"]))
        stopped = st.get("stage1_stopped", any(
            "줄 세우기를 멈춘다" in e.get("text", "") or "Stage 1 종료:" in e.get("text", "") for e in events))
        kpi_raw["assumed_exits"] += exits
        kpi_raw["stopped_runs"] += int(stopped)
        # 치움 횟수와 개입한 더미 수를 구분한다. 낙하·처리 실패도 사람이 치운 것으로 처리한다.
        called = any(o["result"] == "사람 호출" for o in data["outcomes"]) or any(
            e.get("kind") in ("인지", "Stage 1") and any(note in e.get("text", "") for note in ("사람 호출", "사람을 부른다"))
            for e in events
        )
        intervention = hr or st["dropped"] or st["failed"] or called
        if intervention:
            kpi_raw["human_touched_runs"] += 1
        elif not stopped and not exits and st.get("lined_up_boxes") == len(pile):
            kpi_raw["unassisted_runs"] += 1
        kpi_raw["double_picks"] += int(st.get("double_picks", 0))
        kpi_raw["stage1_sim_s"] += float(st.get("stage1_sim_s", 0.0))
        kpi_raw["first_pass_reads"] += int(st.get("first_pass_reads", 0))
        kpi_raw["final_reads"] += int(st.get("final_reads", 0))
        kpi_raw["baseline_reads"] += int(st.get("baseline_reads", 0))
        kpi_raw["baseline_up_uncovered"] += int(st.get("baseline_up_uncovered", 0))
        if st.get("baseline_camera_mode"):
            cm = str(st["baseline_camera_mode"])
            kpi_raw["baseline_cameras"][cm] = kpi_raw["baseline_cameras"].get(cm, 0) + 1

        boxes = []
        for i, e in enumerate(pile):
            name = f"pile{i}"
            want = expected(e, known, inspect="inspect" in trial_cfg["cameras"])
            got = last.get(name, {}).get("result", "처리 안 됨")
            if not (st.get("stage1_only") or st.get("baseline")) and got in ("처리 안 됨", "registered", "corrected"):
                totals["unprocessed"] += 1
            ok = got == want
            totals["boxes"] += 1
            totals["ok"] += ok
            kind = ("신상품" if e["product"] not in known else "DB 상품") + (", 바코드 가림" if e["barcode"] == "none" else "") + \
                   (", 파손" if e.get("damage") else "") + (", 끝면 바코드" if e["barcode"] in ("front", "back") else "")
            by_kind.setdefault(kind, [0, 0])
            by_kind[kind][0] += ok
            by_kind[kind][1] += 1
            by_type.setdefault(e["type"], [0, 0])
            by_type[e["type"]][0] += ok
            by_type[e["type"]][1] += 1
            if e.get("damage") and e["product"] in known:
                key = "barcode_face" if e["damage_face"] == e["barcode"] else "other_face"
                damage_seen[key][0] += got == "item_damage"
                damage_seen[key][1] += 1
                if e["damage_face"] in checked_faces.get(name, ()):
                    damage_seen["seen_face"][0] += got == "item_damage"
                    damage_seen["seen_face"][1] += 1
            fv = first_verdict.get(name)
            want_first = "new_product" if e["product"] not in known and e["barcode"] != "none" else want
            if e["barcode"] == "none" and want == "item_damage":
                want_first = "barcode_damage"  # 파손 여부는 턴테이블을 거친 뒤 확정한다
            if e["barcode"] in ("front", "back") or (e.get("damage") == "wet" and e.get("damage_face") == e["barcode"]):
                want_first = None  # 첫 판정은 바코드를 읽었는지에 따라 갈린다. 마지막 처리로 평가한다
            if not (st.get("stage1_only") or st.get("baseline")) and want_first in (
                    "normal", "item_damage", "barcode_damage", "hold", "new_product"):
                verdict_hits.setdefault(want_first, [0, 0])
                verdict_hits[want_first][0] += fv == want_first
                verdict_hits[want_first][1] += 1
            boxes.append({"box": name, "type": e["type"], "product": e["product"], "barcode": e["barcode"], "damage": e.get("damage"),
                          "damage_face": e.get("damage_face"), "expected": want, "got": got, "ok": ok, "first_verdict": fv,
                          "note": last.get(name, {}).get("note", "")})
        rows.append({"seed": seed, "boxes": boxes, "stats": st})

    def _summary(vals: list[float]) -> dict | None:
        if not vals:
            return None
        return {"median": round(float(np.median(vals)), 3), "p95": round(float(np.percentile(vals, 95)), 3), "sum": round(float(sum(vals)), 3)}

    perc_summary = None
    if perc["calls"]:
        perc_summary = {
            "mode": perception,
            "calls": perc["calls"],
            "found": perc["found"],
            "visible": perc["visible"],
            "ghosts": perc["ghosts"],
            "time_s": _summary(perc["time_s"]),
            "render_s": _summary(perc["render_s"]),
            "infer_s": _summary(perc["infer_s"]),
            "planned": perc["planned"],
            "plan_pos_mm": _summary(perc["plan_pos"]),
            "plan_yaw_deg": _summary(perc["plan_yaw"]),
            "plan_type_ok": [perc["plan_type_ok"], perc["planned"]],
            "plan_layer_ok": [perc["plan_layer_ok"], perc["planned"]],
            "confusion": perc["confusion"],
            "all_boxes": perc["all_boxes"],
            "all_pos_mm": _summary(perc["all_pos"]),
            "all_yaw_deg": _summary(perc["all_yaw"]),
            "all_type_ok": [perc["all_type_ok"], perc["all_boxes"]],
            "all_layer_ok": [perc["all_layer_ok"], perc["all_boxes"]],
        }

    is_baseline = (eff_cond == "none") or kpi_raw["has_baseline"]
    is_stage1_only = stage1_only or (kpi_raw["valid_runs"] > 0 and kpi_raw["all_stage1_only"])
    pushes_dist: dict[int, int] = {}
    for p in kpi_raw["pushes"]:
        pushes_dist[p] = pushes_dist.get(p, 0) + 1
    total_sim_s = sum(sim_seconds)
    in_n = kpi_raw["input_boxes"]
    kpi = {
        "density": density,
        "condition": eff_cond,
        "stage1_only": is_stage1_only,
        "baseline": is_baseline,
        "valid_runs": kpi_raw["valid_runs"],
        "input_boxes": in_n,
        "has_barcode_boxes": kpi_raw["has_barcode_boxes"],
        "stage1": {
            "robot_lined_up": [kpi_raw["lined_up_boxes"], in_n],
            "stage1_pick_success": [kpi_raw["stage1_pick_successes"], kpi_raw["stage1_pick_attempts"]],
            "pick_success": [kpi_raw["pick_successes"], kpi_raw["pick_attempts"]],
            "pushes_mean": round(float(np.mean(kpi_raw["pushes"])), 3) if kpi_raw["pushes"] else 0.0,
            "pushes_median": round(float(np.median(kpi_raw["pushes"])), 3) if kpi_raw["pushes"] else 0.0,
            "pushes_min": min(kpi_raw["pushes"]) if kpi_raw["pushes"] else 0,
            "pushes_max": max(kpi_raw["pushes"]) if kpi_raw["pushes"] else 0,
            "pushes_dist": {str(k): v for k, v in sorted(pushes_dist.items())},
            "pushes_values": kpi_raw["pushes"],
            "human_removed_boxes": kpi_raw["human_removed"],
            "line_picks": kpi_raw["line_picks"],
            "assumed_exits": kpi_raw["assumed_exits"],
            "stopped_piles": [kpi_raw["stopped_runs"], kpi_raw["valid_runs"]],
            "unassisted_lined_piles": [kpi_raw["unassisted_runs"], kpi_raw["valid_runs"]],
            "human_touched_piles": [kpi_raw["human_touched_runs"], kpi_raw["valid_runs"]],
            "double_picks": kpi_raw["double_picks"],
            "dropped": totals["dropped"],
            "stage1_sim_s_total": round(kpi_raw["stage1_sim_s"], 1),
            "stage1_sim_s_per_box": round(kpi_raw["stage1_sim_s"] / in_n, 2) if in_n else 0.0,
        },
    }
    if is_baseline:
        kpi["baseline_metrics"] = {
            "decoded": [kpi_raw["baseline_reads"], in_n],
            "decoded_with_barcode": [kpi_raw["baseline_reads"], kpi_raw["has_barcode_boxes"]],
            "up_uncovered": [kpi_raw["baseline_up_uncovered"], in_n],
            "camera_modes": kpi_raw["baseline_cameras"],
        }
    elif not is_stage1_only:
        kpi["full"] = {
            "first_pass_read": [kpi_raw["first_pass_reads"], in_n],
            "first_pass_with_barcode": [kpi_raw["first_pass_reads"], kpi_raw["has_barcode_boxes"]],
            "final_read": [kpi_raw["final_reads"], in_n],
            "final_with_barcode": [kpi_raw["final_reads"], kpi_raw["has_barcode_boxes"]],
            "expected_ok": [totals["ok"], totals["boxes"]],
            "sim_s_total": round(total_sim_s, 1),
            "sim_s_per_box": round(total_sim_s / in_n, 2) if in_n else 0.0,
            "throughput_per_hour": round(in_n / (total_sim_s / 3600.0), 1) if total_sim_s > 0 else 0.0,
            "throughput_per_min": round(in_n / (total_sim_s / 60.0), 2) if total_sim_s > 0 else 0.0,
        }

    result = {"perception_mode": perception, "density": density, "condition": eff_cond, "stage1_only": is_stage1_only,
              "totals": totals, "kpi": kpi, "by_kind": by_kind, "by_type": by_type,
              "damage_seen": damage_seen, "verdict_hits": verdict_hits,
              "table": {k: (v if not isinstance(v, list) else [round(float(x), 3) for x in v]) for k, v in table.items()},
              "damage_scores": damage_scores, "hidden": hidden, "minutes": minutes, "sim_minutes": sim_minutes,
              "work": work, "perception": perc_summary, "rows": rows}
    root.mkdir(parents=True, exist_ok=True)
    if (root / "report.json").exists() or (root / "report.md").exists():
        root = batch.new_folder(root / "reports", "report")
    with (root / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1)
    print(f"[보고서] {root / 'report.md'}")

    def pct(a, b):
        return f"{a}/{b} ({a / b:.0%})" if b else "-"

    tags = []
    if density is not None:
        tags.append(f"밀집도 {density}")
    if eff_cond is not None:
        tags.append(f"조건 {eff_cond}")
    if is_stage1_only and not is_baseline:
        tags.append("Stage 1만")
    if perception != "gt":
        tags.append(f"인지 {perception}")
    mode_tag = (", " + ", ".join(tags)) if tags else ""
    seed_label = f"{seeds[0]}~{seeds[-1]}" if len(seeds) > 1 and all(b == a + 1 for a, b in zip(seeds, seeds[1:])) else ", ".join(map(str, seeds))
    lines = [f"# 반복 실행 결과 (시뮬레이션, 두 팔 모두 5축 SO-101{mode_tag}, seed {seed_label})", "",
             f"- 실행 {totals['runs']}번 (검증에서 제외한 실행 {totals['crashed']}번), 박스 {totals['boxes']}개"]
    if totals["crashed"]:
        lines += ["", "**불완전한 실험입니다. 아래 seed를 집계에서 제외했습니다.**"]
        lines.extend(f"- seed {row['seed']} — {row['error']}" for row in rows if row.get("crashed"))
        lines.append("")
    if not is_baseline and not is_stage1_only:
        lines.append(f"- 박스가 기대한 곳으로 간 비율: {pct(totals['ok'], totals['boxes'])}")
        lines.append(f"- 최종 처리 기록이 없는 박스 {totals['unprocessed']}개")
    lines.append(f"- 처리 실패 {totals['failed']}번, 떨어뜨림 {totals['dropped']}번")
    lines.append("")
    if minutes:
        lines.append(f"- 실행 시간(실제 시계): 중앙값 {np.median(minutes):.0f}분, 최대 {max(minutes):.0f}분")
    if sim_minutes:
        total_fmt = ".1f" if density is not None else ".0f"
        lines.append(f"- 셀이 일한 시간(시뮬레이션 시계): 합 {sum(sim_minutes):{total_fmt}}분, 실행당 중앙값 {np.median(sim_minutes):.1f}분")

    if is_baseline:
        bm = kpi["baseline_metrics"]
        cam_str = ", ".join(f"{k} {v}회" for k, v in sorted(bm["camera_modes"].items())) or "-"
        lines += ["", "## KPI: 기준선 (가) 개입 없음", "",
                  f"- 고정 카메라로 읽힌 비율 (1차 통과 판독률): {pct(*bm['decoded'])} (바코드 있는 박스 기준 {pct(*bm['decoded_with_barcode'])})",
                  f"- 바코드 면이 위를 향하고 가려지지 않은 박스 비율 (위 한계): {pct(*bm['up_uncovered'])}",
                  f"- 카메라 방식: {cam_str}", ""]
    elif density is not None or is_stage1_only:
        s1 = kpi["stage1"]
        dist_str = ", ".join(f"{k}회:{v}더미" for k, v in sorted(pushes_dist.items())) or "-"
        lines += ["", "## KPI: Stage 1 (줄 세우기)", "",
                  f"- 정렬된 박스 (사람 개입 후 포함) {pct(*s1['robot_lined_up'])}",
                  f"- 중단·사람 개입·가상 배출 없이 전부 정렬한 더미 {pct(*s1['unassisted_lined_piles'])}",
                  f"- 정렬 도중 멈춘 더미 {pct(*s1['stopped_piles'])}",
                  f"- Arm 1 놓기 완료 {s1['line_picks']}회 (임시 이동 포함), 자리 확보용 가상 배출 {s1['assumed_exits']}개",
                  f"- 들어 올리기 성공률 (Stage 1, Arm 1) {pct(*s1['stage1_pick_success'])} (전체 팔: {pct(*s1['pick_success'])})",
                  f"- 더미당 밀기 횟수: 평균 {s1['pushes_mean']:.2f}회 (중앙값 {s1['pushes_median']:.1f}, 범위 {s1['pushes_min']}~{s1['pushes_max']}, 분포: {dist_str})",
                  f"- 사람이 직접 치운 박스 {pct(s1['human_removed_boxes'], in_n)}, 낙하·처리 실패·사람 호출 포함 개입 더미 {pct(*s1['human_touched_piles'])}",
                  f"- 이중 처리: {s1['double_picks']}회, 떨어뜨림: {s1['dropped']}개",
                  f"- 박스당 Stage 1 시간 (시뮬레이션 시계): {s1['stage1_sim_s_per_box']:.1f}초/박스 (합 {s1['stage1_sim_s_total']:.1f}초)", ""]
        if not is_stage1_only and "full" in kpi:
            fm = kpi["full"]
            lines += ["## KPI: 끝까지 (판정)", "",
                      f"- 스캔 지점 첫 촬영 판독률 (Arm 1 처리 후) {pct(*fm['first_pass_read'])} (바코드 있는 박스 기준 {pct(*fm['first_pass_with_barcode'])})",
                      f"- 최종 판독률: {pct(*fm['final_read'])} (바코드 있는 박스 기준 {pct(*fm['final_with_barcode'])})",
                      f"- 박스가 기대한 곳으로 감: {pct(*fm['expected_ok'])}",
                      f"- 개당 처리 시간 (시뮬레이션 시계, 인지 계산 시간 제외): {fm['sim_s_per_box']:.1f}초/박스",
                      f"- 처리량 (시뮬레이션 시계): {fm['throughput_per_hour']:.1f}개/시간 ({fm['throughput_per_min']:.2f}개/분)", ""]

    if not is_baseline and not is_stage1_only:
        ins_text = (f", 검사 카메라 {work['inspect_boxes']}박스/{work['inspect_shots']}장 (박스당 평균 {inspect_s / work['inspect_boxes']:.1f}초)"
                    if work["inspect_boxes"] else "")
        lines += [f"- Arm 2 동작: 굴리기 {work['rolls']}번 (실패 {work['roll_fails']}번), 굴릴 수 없어 건너뜀 {work['unrollable']}번, "
                  f"끝면에서 바로 읽음 {work['end_reads']}번, 손목 카메라 촬영 {work['wrist_shots']}번{ins_text}, 턴테이블 {work['table_jobs']}번, "
                  f"다시 올림 {work['reinducted']}번",
                  f"- 격리 트레이 비움 {work['tray_emptied']}번 (사람 개입 집계에서 제외)", ""]
        lines += ["## 박스 유형별", "", "| 유형 | 기대한 곳으로 감 |", "|---|---|"]
        lines += [f"| {k} | {pct(*v)} |" for k, v in sorted(by_kind.items())]
        lines += ["", "## 박스 크기별", "", "| 크기 | 기대한 곳으로 감 |", "|---|---|"]
        lines += [f"| {k} {cfg['box_types'][k]} | {pct(*v)} |" for k, v in sorted(by_type.items())]
        lines += ["", "## 첫 판정 정답률", "", "첫 판정이 빠진 박스도 분모에 넣는다. 끝면 바코드와 바코드 면이 젖은 박스는 최종 처리로 평가한다.", "", "| 기대한 첫 판정 | 맞음 |", "|---|---|"]
        lines += [f"| {k} | {pct(*v)} |" for k, v in sorted(verdict_hits.items())]
        lines += ["", "## 파손 찾기", "",
                  f"- 바코드 면의 파손: {pct(*damage_seen['barcode_face'])}을 최종 처리에서 item_damage로 찾음",
                  f"- 다른 면의 파손: {pct(*damage_seen['other_face'])}",
                  f"- 파손된 면을 카메라로 본 경우: {pct(*damage_seen['seen_face'])}"]
        if damage_scores["normal"]:
            lines.append(f"- 바뀐 자리 비율: 파손 없는 박스 최대 {max(damage_scores['normal']):.1%}, "
                         f"파손된 면을 본 박스 최소 {min(damage_scores['damaged'], default=float('nan')):.1%} (기준 1%)")
        if table["jobs"]:
            lines += ["", "## 턴테이블 고정 카메라", "",
                      f"- 촬영 {table['jobs']}번, 한 번에 중앙값 {np.median(table['seconds']):.0f}초 (시뮬레이션 시간)",
                      f"- 촬영하는 동안 팔이 한 일: 집기 {table['picks_meanwhile']}번, 판정 {table['scanned_meanwhile']}개",
                      f"- 팔이 화면을 가려 기다린 시간: 합 {sum(table['wait']):.0f}초",
                      f"- 자동 라벨 IoU (색 차이): 평균 {np.mean(table['iou']):.3f}, 최소 {min(table['iou']):.3f}. "
                      f"비교용 깊이 차이 {np.mean(table['iou_depth']):.3f}"]
        if hidden["처음 DB"][1]:
            lines += ["", "## 바코드를 가린 박스를 외관만으로 알아보기", "",
                      f"- 처음 DB: {pct(*hidden['처음 DB'])}, 흐름이 끝난 뒤 DB(신상품 등록 후): {pct(*hidden['끝난 뒤 DB'])}"]
    if perc_summary:
        ts = perc_summary["time_s"]
        lines += ["", f"## 상부 RGB-D 인지 ({perception})", "",
                  f"- 인지 호출 {perc_summary['calls']}회: 찾은 박스 / 보이는 박스 {pct(perc_summary['found'], perc_summary['visible'])}, 유령 {perc_summary['ghosts']}개",
                  f"- 렌더+추론 시간: 합 {ts['sum']:.1f}초, 1회 중앙값 {ts['median'] * 1000:.0f}ms / 95% {ts['p95'] * 1000:.0f}ms"]
        if perc_summary["planned"]:
            pp, py = perc_summary["plan_pos_mm"], perc_summary["plan_yaw_deg"]
            lines += [f"- 계획에 쓴 박스 ({perc_summary['planned']}회): 위치 오차 중앙값 {pp['median']:.2f}mm / 95% {pp['p95']:.2f}mm, "
                      f"방향 오차 중앙값 {py['median']:.2f}도 / 95% {py['p95']:.2f}도",
                      f"- 계획에 쓴 박스 정확도: 종류 맞음 {pct(*perc_summary['plan_type_ok'])}, 층 맞음 {pct(*perc_summary['plan_layer_ok'])}"]
            if perc_summary["confusion"]:
                conf = ", ".join(f"{k} {v}회" for k, v in sorted(perc_summary["confusion"].items(), key=lambda x: -x[1]))
                lines.append(f"- 계획에 쓴 박스 종류 혼동: {conf}")
        if perc_summary["all_boxes"]:
            ap, ay = perc_summary["all_pos_mm"], perc_summary["all_yaw_deg"]
            lines += [f"- 인지된 모든 박스 ({perc_summary['all_boxes']}개): 위치 오차 중앙값 {ap['median']:.2f}mm / 95% {ap['p95']:.2f}mm, "
                      f"방향 오차 중앙값 {ay['median']:.2f}도 / 95% {ay['p95']:.2f}도, "
                      f"종류 맞음 {pct(*perc_summary['all_type_ok'])}, 층 맞음 {pct(*perc_summary['all_layer_ok'])}"]
    if not is_baseline and not is_stage1_only:
        lines += ["", "## 기대와 다른 박스", "", "| seed | 박스 | 상품 | 크기 | 바코드 | 파손 | 기대 | 결과 | 첫 판정 | 메모 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r.get("crashed"):
                lines.append(f"| {r['seed']} | - | - | - | - | - | - | 실행이 멈춤 | - | - |")
                continue
            for b in r["boxes"]:
                if not b["ok"]:
                    hurt = f"{b['damage']}({b['damage_face']})" if b["damage"] else "-"
                    lines.append(f"| {r['seed']} | {b['box']} | {b['product']} | {b['type']} | {b['barcode']} | {hurt} | {b['expected']} | "
                                 f"{b['got']} | {b['first_verdict']} | {b['note'][:60]} |")
    else:
        lines += ["", "## 더미별 요약", "", "| seed | 박스 수 | 결과 요약 |", "|---|---|---|"]
        for r in rows:
            if r.get("crashed"):
                lines.append(f"| {r['seed']} | - | 실행이 멈춤 |")
                continue
            rs = r["stats"]
            if is_baseline:
                lines.append(f"| {r['seed']} | {rs.get('input_boxes', len(r['boxes']))} | "
                             f"읽힘 {rs.get('baseline_reads', 0)}/{rs.get('input_boxes', len(r['boxes']))}, "
                             f"위+비가림 {rs.get('baseline_up_uncovered', 0)}, 카메라 {rs.get('baseline_camera_mode', '-')} |")
            else:
                lines.append(f"| {r['seed']} | {rs.get('input_boxes', len(r['boxes']))} | "
                             f"줄 세움 {rs.get('lined_up_boxes', 0)}, 들어 올림 {rs.get('stage1_pick_successes', 0)}/{rs.get('stage1_pick_attempts', 0)}, "
                             f"놓기 {rs.get('line_picks', 0)}, 밀기 {rs.get('pushes', 0)}, 사람 치움 {rs.get('human_removed', 0)} ({rs.get('human_removed_boxes', [])}), "
                             f"이중 처리 {rs.get('double_picks', 0)}, 떨어뜨림 {rs.get('dropped', 0)}, Stage 1 {rs.get('stage1_sim_s', 0):.1f}초 |")
    with (root / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines[:18]))
    return totals["crashed"] == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["make", "run", "report", "selftest-density"])
    ap.add_argument("--seeds")
    ap.add_argument("--batch", type=Path, help="실험 폴더의 batch.json에 기록된 조건으로 다시 집계")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--perception", choices=("gt", "mask", "model"), default="gt",
                    help="Stage 1 인지 방식 (gt: out/trials, mask: out/trials_mask, model: out/trials_model)")
    ap.add_argument("--weights", default="", help="분할 모델 가중치 경로 (model 모드)")
    ap.add_argument("--density", choices=("low", "mid", "high", "hand"), default=None,
                    help="KPI 실험용 밀집도 (지정하지 않으면 기존 무작위 더미 사용)")
    ap.add_argument("--condition", choices=("none", "direct", "push"), default=None,
                    help="KPI 실험 조건: none(개입 없음), direct(바로 집기), push(밀고 집기)")
    ap.add_argument("--flow-arg", action="append", default=[], metavar="ARG",
                    help="flow_line.py에 넘길 옵션. 여러 번 쓴다 (예: --flow-arg=--push-lookahead --flow-arg=1)")
    ap.add_argument("--tag", default="", help="실험 폴더 이름에 붙일 변형 이름 (run)")
    ap.add_argument("--stage1-only", action="store_true",
                    help="Stage 1이 끝나면 판정 단계로 가지 않고 종료")
    ap.add_argument("--fixed-product-face", action="store_true",
                    help="같은 상품이면 모든 상자·seed에서 바코드 면을 하나로 고정 (기본: 상자마다 무작위)")
    a = ap.parse_args()
    if a.what == "selftest-density":
        selftest_density()
        return
    if a.batch:
        if a.what != "report" or a.seeds or a.density or a.condition or a.stage1_only or a.weights or a.perception != "gt":
            ap.error("report --batch 폴더는 다른 실험 조건 없이 사용하세요.")
        if not report_batch(a.batch.resolve()):
            raise SystemExit(1)
        return
    seeds = seeds_of(a.seeds if a.seeds is not None else "0-19")
    batch.check_seeds(seeds)
    eff_cond = a.condition or ("push" if a.density is not None else None)
    if a.what == "make":
        folder = batch.new_folder(trials_dir(a.perception, a.density, eff_cond) / "inputs", "make")
        print(f"[설정 폴더] {folder}")
        for seed in seeds:
            path = write_config(seed, folder, a.density, fixed_product_face=a.fixed_product_face)
            pile = yaml.safe_load(path.read_text(encoding="utf-8"))["pile"]
            print(path.name, [f"{e['type']}/p{e['product']}/{e['barcode']}" + (f"/{e['damage']}@{e['damage_face']}" if e.get("damage") else "")
                              + f"/L{e['layer']}" for e in pile])
    elif a.what == "run":
        folder = run(seeds, a.jobs, a.perception, a.weights, density=a.density, condition=eff_cond, stage1_only=a.stage1_only,
                     flow_args=a.flow_arg, tag=a.tag, fixed_product_face=a.fixed_product_face)
        if not report_batch(folder):
            raise SystemExit(1)
    elif not report(seeds, a.perception, density=a.density, condition=eff_cond, stage1_only=a.stage1_only):
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
