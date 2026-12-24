"""워크셀 장면 생성.

설정 파일을 읽어 작업면, Arm 1(푸셔), Arm 2(집기), 상단 카메라, 스캔 슬롯, 격리 트레이,
박스 더미를 한 MuJoCo 모델로 만든다. 더미는 시드와 밀집도 수준으로 재현된다.

설정의 `layout`이 `tray`면 벨트 위 작업 구역 대신 낮은 벽이 있는 고정 트레이를 만들고,
설정에 있는 팔만 둔다(`configs/tray.yaml`은 Arm 1 하나).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .config import Config
from .geometry import rect_inside_range, rects_overlap, rot2, yaw_to_quat
from .paths import require_so101

DENSITY_LEVELS = ("low", "medium", "high")
ARM_NAMES = ("arm1", "arm2")
LAYOUT_BELT, LAYOUT_TRAY, LAYOUT_CONVEYOR = "belt", "tray", "conveyor"
BELT_JOINT, BELT_MARKS = "belt_slide", "belt_marks"  # 움직이는 벨트의 관절과, 움직임을 보여 주는 줄무늬


def layout_of(cfg: Config) -> str:
    return str(cfg.get("layout") or LAYOUT_BELT)


def scan_camera_name(name: str) -> str:
    """판독 자리 카메라의 장면 안 이름."""
    return f"scan_{name}"


def arm_names(cfg: Config) -> tuple[str, ...]:
    """설정에 있는 팔. `null`로 지운 팔은 장면에 두지 않는다."""
    return tuple(name for name in ARM_NAMES if cfg.arms.get(name))
BARCODE_AXES = {  # 바코드 판이 붙는 면의 법선 (박스 좌표계)
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
    "side": (0.0, 1.0, 0.0),
    "end": (1.0, 0.0, 0.0),
    "side_neg": (0.0, -1.0, 0.0),
    "end_neg": (-1.0, 0.0, 0.0),
}
PARKING_X = 5.0  # 치운 박스를 옮겨 두는 곳(시야 밖)
# 창에만 보이는 장식(카메라 몸체, 받침대, 상태 등)의 geom 그룹. 인지와 판독에 쓰는 렌더는 기본 설정이라 이 그룹을 그리지 않는다.
DECOR_GROUP = 3


def active_pallets(cfg: Config) -> dict:
    """벨트 라인의 목적지(팔레트). 설정에서 `null`로 지운 것은 뺀다."""
    return {name: pallet for name, pallet in (cfg.conveyor.get("pallets") or {}).items() if pallet}


def ships_out(cfg: Config) -> bool:
    """정상품을 벨트 끝으로 내보내는 라인인가(목적지 가운데 `ship`이 참인 것이 있다)."""
    return any(bool(pallet.get("ship")) for pallet in active_pallets(cfg).values())


def camera_rig_names(camera: str) -> tuple[str, str]:
    """장면 카메라 하나에 붙인 장식의 (몸체 geom 이름, 상태등 geom 이름)."""
    return f"rig_{camera}_body", f"rig_{camera}_led"


def _camera_rig(body, camera: str, pos, look, floor_z: float, mount: str = "post") -> None:
    """카메라 자리에 몸체, 렌즈, 상태등과 받침대를 그린다. 보이기만 하고 부딪히지 않으며, 카메라 렌더에도 나오지 않는다.

    mount: post(바닥에서 세운 기둥), gantry(팔 뒤쪽에서 벨트 위로 뻗은 받침. 높은 상단 카메라용).
    """
    box_type, cylinder, sphere = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE
    pos = np.asarray(pos, dtype=float)
    look = np.asarray(look, dtype=float) / np.linalg.norm(look)
    quat = np.zeros(4)
    mujoco.mju_quatZ2Vec(quat, look)
    shell, led = camera_rig_names(camera)

    def decor(name, geom_type, at, size, rgba, **extra):
        body.add_geom(name=name, type=geom_type, pos=[float(v) for v in at], size=size, rgba=rgba, contype=0, conaffinity=0, group=DECOR_GROUP, **extra)

    housing = pos - look * 0.026
    decor(shell, box_type, housing, [0.015, 0.015, 0.022], [0.12, 0.13, 0.15, 1], quat=list(quat))
    decor(f"rig_{camera}_lens", cylinder, pos - look * 0.003, [0.009, 0.003], [0.05, 0.25, 0.45, 1], quat=list(quat))
    decor(led, sphere, pos - look * 0.050, [0.006], [0.35, 0.35, 0.35, 1])
    top = housing[2] - 0.022 * abs(look[2]) - 0.015 * (1.0 - abs(look[2]))
    if mount == "gantry":
        rise = housing[2] + 0.04
        foot = np.array([housing[0], housing[1] - 0.48, 0.0])  # 팔 뒤쪽(사람이 서는 앞쪽을 가리지 않게)
        decor(f"rig_{camera}_post", box_type, [foot[0], foot[1], (floor_z + rise) / 2.0], [0.008, 0.008, (rise - floor_z) / 2.0], [0.55, 0.57, 0.6, 1])
        decor(f"rig_{camera}_beam", box_type, [housing[0], (housing[1] + foot[1]) / 2.0, rise], [0.008, abs(foot[1] - housing[1]) / 2.0 + 0.008, 0.008], [0.55, 0.57, 0.6, 1])
        decor(f"rig_{camera}_drop", box_type, [housing[0], housing[1], (rise + housing[2]) / 2.0], [0.005, 0.005, (rise - housing[2]) / 2.0], [0.55, 0.57, 0.6, 1])
    elif top - floor_z > 0.005:
        decor(f"rig_{camera}_post", box_type, [housing[0], housing[1], (floor_z + top) / 2.0], [0.005, 0.005, (top - floor_z) / 2.0], [0.55, 0.57, 0.6, 1])

# 충돌 비트: 같은 팔의 링크끼리는 부딪히지 않고, 박스·작업면·상대 팔과는 부딪힌다.
_WORLD_BIT, _ARM_BITS = 1, {"arm1": 2, "arm2": 4}

# 그리퍼 손가락의 충돌 형상. gripperframe 좌표계에서 (중심, 반치수)로 적는다.
# x = 도구 축(끝 방향), y = 손가락 폭, z = 집는 방향. SO-101 메시의 꼭짓점 범위를 재서 정했다.
_FIXED_BODY, _JAW_BODY = "gripper", "moving_jaw_so101_v1"
_GRIPPER_PADS = (
    # (이름, 몸체, 중심, 반치수(y는 설정의 pad_half_width로 덮어쓴다), 패드인가)
    ("fixed_pad", _FIXED_BODY, (-0.028, 0.0, -0.006), (0.032, None, 0.005), True),
    ("palm", _FIXED_BODY, (-0.081, -0.002, 0.005), (0.019, 0.026, 0.032), False),
    # 움직이는 손가락은 안쪽 면이 끝에서 4mm 튀어나와 있다(턱). 몸통과 턱을 따로 둔다.
    ("jaw_pad", _JAW_BODY, (-0.0045, 0.0, 0.022), (0.0105, None, 0.006), True),
    ("jaw_finger", _JAW_BODY, (-0.030, 0.0, 0.025), (0.015, None, 0.005), True),
    ("jaw_base", _JAW_BODY, (-0.065, 0.0, 0.028), (0.020, 0.024, 0.010), False),
)
_FINGER_TIP_X = 0.004  # 고정 손가락이 gripperframe 원점보다 더 내려온 길이 (fixed_pad의 끝)
# 손가락의 안쪽 면(박스를 잡는 면)이 향하는 방향. gripperframe의 z 부호다.
_INNER_SIDE = {"fixed_pad": 1.0, "jaw_pad": -1.0, "jaw_finger": -1.0}
_SKIN_THICKNESS, _SKIN_PROUD, _SKIN_INSET = 0.0015, 0.0003, 0.001


@dataclass(frozen=True)
class BoxSpec:
    """박스 하나의 규격과 처음 자세."""

    id: int
    size: tuple[float, float, float]  # 길이(x), 폭(y), 높이(z)
    mass: float
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]  # (w, x, y, z)
    barcode_face: str = "top"
    rgba: tuple[float, float, float, float] = (0.72, 0.55, 0.36, 1.0)
    damage_face: str | None = None  # 파손 자국을 그릴 면(BARCODE_AXES의 이름). None이면 자국을 만들지 않는다
    product: int | None = None  # 상품 번호. 주면 그 상품의 무늬를 입힌다(conveyor.products). None이면 rgba 한 색이다
    damage_corner: tuple[int, int] = (1, 1)  # 자국이 있는 모서리. 그 면의 두 변 방향 부호(+1 또는 -1)

    @property
    def name(self) -> str:
        return f"box{self.id}"


@dataclass
class SceneInfo:
    """컴파일한 모델에서 필요한 이름과 치수."""

    boxes: list[BoxSpec]
    box_body: dict[int, str] = field(default_factory=dict)
    box_geom: dict[int, str] = field(default_factory=dict)
    barcode_geom: dict[int, str] = field(default_factory=dict)
    damage_geom: dict[int, str] = field(default_factory=dict)  # 파손 자국이 있는 박스만
    arm_prefix: dict[str, str] = field(default_factory=dict)
    camera: str = "top"


# ---------------------------------------------------------------- 더미 생성


def _random_box(rng: np.random.Generator, cfg: Config) -> tuple[tuple[float, float, float], float, tuple]:
    ranges = cfg.boxes.get("size_range")
    if ranges:  # 변마다 범위를 따로 준 경우
        size = np.array([rng.uniform(*ranges.length), rng.uniform(*ranges.width), rng.uniform(*ranges.height)])
    else:
        nominal = np.array(cfg.boxes.nominal_size, dtype=float)
        jitter = float(cfg.boxes.size_jitter)
        size = nominal * rng.uniform(1.0 - jitter, 1.0 + jitter, size=3)
    mass = float(rng.uniform(*cfg.boxes.mass_range))
    # 골판지 색 근처에서 조금씩 다르게
    shade = rng.uniform(0.85, 1.15)
    tint = rng.uniform(-0.05, 0.05, size=3)
    rgb = np.clip(np.array([0.72, 0.55, 0.36]) * shade + tint, 0.2, 0.95)
    return tuple(float(v) for v in size), mass, (*[float(v) for v in rgb], 1.0)


def _separated_layout(rng, cfg, sizes, level) -> list[tuple[float, float, float]]:
    """서로 떨어진 배치. (x, y, yaw) 목록."""
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    gap = float(level.min_gap)
    for _ in range(200):
        placed: list[tuple[float, float, float]] = []
        for size in sizes:
            half = np.array(size[:2]) / 2.0
            for _ in range(200):
                yaw = float(rng.uniform(-math.pi, math.pi))
                center = np.array([rng.uniform(*zone_x), rng.uniform(*zone_y)])
                if not rect_inside_range(center, half, yaw, zone_x, zone_y, margin=0.005):
                    continue
                if any(
                    rects_overlap(center, half, yaw, np.array(p[:2]), np.array(s[:2]) / 2.0, p[2], margin=gap)
                    for p, s in zip(placed, sizes)
                ):
                    continue
                placed.append((float(center[0]), float(center[1]), yaw))
                break
            else:
                break
        if len(placed) == len(sizes):
            return placed
    raise RuntimeError("떨어진 배치를 만들지 못했다. 작업 구역이 좁거나 박스가 너무 많다.")


def _packed_layout(rng, cfg, sizes, gap: float, margin: float = 0.003) -> list[tuple[float, float, float]]:
    """서로 밀착한 배치. 박스를 하나씩 기존 박스의 옆면에 붙여 덩어리를 만든다."""
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    for _ in range(300):
        # 덩어리 좌표계에서 축에 맞춰 놓는다. 박스마다 0도 또는 90도로 돌린다.
        halves, centers, quarter = [], [], []
        ok = True
        for size in sizes:
            turned = bool(rng.integers(0, 2))
            half = np.array([size[1], size[0]] if turned else [size[0], size[1]]) / 2.0
            if not centers:
                halves.append(half), centers.append(np.zeros(2)), quarter.append(turned)
                continue
            candidates = []
            for _ in range(24):
                anchor = int(rng.integers(0, len(centers)))
                side = int(rng.integers(0, 4))
                axis = side % 2  # 0: x쪽 면, 1: y쪽 면
                sign = 1.0 if side < 2 else -1.0
                offset_limit = halves[anchor][1 - axis] + half[1 - axis] - 0.012
                center = centers[anchor].copy()
                center[axis] += sign * (halves[anchor][axis] + half[axis] + gap)
                center[1 - axis] += rng.uniform(-offset_limit, offset_limit) * 0.6
                if any(
                    abs(center[0] - c[0]) < h[0] + half[0] + gap * 0.5 and abs(center[1] - c[1]) < h[1] + half[1] + gap * 0.5
                    for c, h in zip(centers, halves)
                ):
                    continue
                candidates.append(center)
            if not candidates:
                ok = False
                break
            centroid = np.mean(centers, axis=0)
            best = min(candidates, key=lambda c: float(np.linalg.norm(c - centroid)))
            halves.append(half), centers.append(best), quarter.append(turned)
        if not ok:
            continue
        # 덩어리 전체를 무작위로 돌리고 작업 구역 가운데 근처에 둔다.
        cluster_yaw = float(rng.uniform(-math.pi, math.pi))
        centers_arr = np.array(centers)
        lo, hi = (centers_arr - np.array(halves)).min(0), (centers_arr + np.array(halves)).max(0)
        centers_arr = (centers_arr - (lo + hi) / 2.0) @ rot2(cluster_yaw).T
        zone_center = np.array([sum(zone_x) / 2.0, sum(zone_y) / 2.0])
        shift = zone_center + rng.uniform(-0.015, 0.015, size=2)
        layout = []
        inside = True
        for center, size, turned in zip(centers_arr, sizes, quarter):
            yaw = cluster_yaw + (math.pi / 2.0 if turned else 0.0)
            world = center + shift
            if not rect_inside_range(world, np.array(size[:2]) / 2.0, yaw, zone_x, zone_y, margin=margin):
                inside = False
                break
            layout.append((float(world[0]), float(world[1]), float(yaw)))
        if inside:
            return layout
    raise RuntimeError("밀착 배치를 만들지 못했다. 작업 구역이 좁거나 박스가 너무 많다.")


def _start_margin(cfg: Config) -> float:
    """더미를 처음 놓을 때 작업 구역 가장자리에서 띄우는 거리."""
    tray = cfg.get("tray")
    return float(tray.start_margin) if tray and layout_of(cfg) == LAYOUT_TRAY else 0.003


def _side_by_side_layout(rng, cfg, sizes, level) -> list[tuple[float, float, float]]:
    """긴 옆면을 맞대고 나란히 붙은 배치(v2의 "붙음"). 길이 방향으로 조금씩 어긋나 있다.

    잡는 방향(폭 방향)의 양옆이 서로 막혀 있어 어느 박스에도 손가락이 들어갈 틈이 없다.
    """
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    zone_center = np.array([sum(zone_x) / 2.0, sum(zone_y) / 2.0])
    gap, shift, margin = float(level.gap), float(level.max_shift), _start_margin(cfg)
    for _ in range(300):
        yaw = float(rng.uniform(-math.pi, math.pi))
        centers, across = [], 0.0
        for index, size in enumerate(sizes):
            if index:
                across += sizes[index - 1][1] / 2.0 + gap + size[1] / 2.0
            centers.append([float(rng.uniform(-shift, shift)), across])
        centers = np.array(centers)
        halves = np.array([[size[0], size[1]] for size in sizes]) / 2.0
        lo, hi = (centers - halves).min(0), (centers + halves).max(0)
        world = (centers - (lo + hi) / 2.0) @ rot2(yaw).T + zone_center + rng.uniform(-0.015, 0.015, size=2)
        if all(rect_inside_range(c, h, yaw, zone_x, zone_y, margin=margin) for c, h in zip(world, halves)):
            return [(float(c[0]), float(c[1]), yaw) for c in world]
    raise RuntimeError("나란히 붙은 배치를 만들지 못했다. 작업 구역이 좁거나 박스가 너무 많다.")


def _place_upper(rng, level, base, base_sizes, upper_sizes) -> list[tuple[tuple[float, float, float], float]]:
    """아래층 박스 위에 박스를 얹는다. ((x, y, z), yaw) 목록.

    `cover`는 얹는 박스의 중심이 아래 박스의 중심에서 벗어난 정도다. 0이면 한가운데, 1이면 아래 박스의
    가장자리 위다. 1에 가까우면 걸쳐 놓이고, 넘으면 기울어 한쪽이 바닥에 닿는다.
    """
    cover_lo, cover_hi = (float(v) for v in level.cover)
    rects = [(np.array(p[:2]), np.array(s[:2]) / 2.0, p[2], s[2]) for p, s in zip(base, base_sizes)]
    anchors = [int(v) for v in rng.permutation(len(base))]
    upper: list[tuple[np.ndarray, np.ndarray, float, float]] = []  # 중심, 반치수, 회전각, 윗면 높이
    poses = []
    for index, size in enumerate(upper_sizes):
        half = np.array(size[:2]) / 2.0
        anchor_center, anchor_half, anchor_yaw, _ = rects[anchors[index % len(anchors)]]
        center, yaw = anchor_center.copy(), anchor_yaw
        for _ in range(20):
            reach = float(rng.uniform(cover_lo, cover_hi))
            angle = float(rng.uniform(-math.pi, math.pi))
            offset = reach * np.array([math.cos(angle), math.sin(angle)]) * anchor_half
            trial = anchor_center + offset @ rot2(anchor_yaw).T
            trial_yaw = anchor_yaw + math.pi / 2.0 * float(rng.integers(0, 2)) + float(rng.uniform(-0.45, 0.45))
            if not any(rects_overlap(trial, half, trial_yaw, c, h, y, margin=0.003) for c, h, y, _ in upper):
                center, yaw = trial, trial_yaw
                break
        below = [h for c, hf, y, h in rects if rects_overlap(center, half, yaw, c, hf, y)]
        below += [top for c, hf, y, top in upper if rects_overlap(center, half, yaw, c, hf, y)]
        z = max(below, default=0.0) + float(level.drop_height) + size[2] / 2.0
        upper.append((center, half, yaw, z + size[2] / 2.0))
        poses.append(((float(center[0]), float(center[1]), z), float(yaw)))
    return poses


def generate_pile(cfg: Config, density: str, seed: int) -> list[BoxSpec]:
    """밀집도 수준과 시드로 박스 더미를 만든다. 같은 입력이면 같은 더미가 나온다."""
    level = cfg.density.get(density)
    if level is None:
        raise ValueError(f"밀집도(더미 난이도)는 {tuple(cfg.density)} 중 하나다: {density}")
    if density in DENSITY_LEVELS:
        stream = DENSITY_LEVELS.index(density)
    else:  # 새로 더한 수준은 이름에서 정한 번호를 쓴다. 설정 파일의 순서가 바뀌어도 같은 더미가 나온다
        stream = 1000 + zlib.crc32(str(density).encode("utf-8")) % 1_000_000
    rng = np.random.default_rng([stream, int(seed)])
    if isinstance(level.count, (list, tuple)):
        count = int(rng.integers(int(level.count[0]), int(level.count[1]) + 1))
    else:
        count = int(level.count)
    drawn = [_random_box(rng, cfg) for _ in range(count)]
    sizes = [d[0] for d in drawn]
    face = str(cfg.boxes.barcode_face)

    poses: list[tuple[tuple[float, float, float], float]] = []  # ((x, y, z), yaw)
    if level.layout == "separated":
        for (x, y, yaw), size in zip(_separated_layout(rng, cfg, sizes, level), sizes):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
    elif level.layout == "packed":
        for (x, y, yaw), size in zip(_packed_layout(rng, cfg, sizes, float(level.gap)), sizes):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
    elif level.layout == "stacked":
        base_count = int(rng.integers(level.base_count[0], level.base_count[1] + 1))
        base = _packed_layout(rng, cfg, sizes[:base_count], float(level.gap))
        for (x, y, yaw), size in zip(base, sizes[:base_count]):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
        # 위층 박스는 아래층 박스 하나의 중심 근처에 올린다. 덩어리 가장자리에 걸쳐 놓으면
        # 미끄러져 작업면 밖으로 떨어지는 일이 생긴다.
        base_rects = [(np.array(p[:2]), np.array(s[:2]) / 2.0, p[2], s[2]) for p, s in zip(base, sizes[:base_count])]
        jitter = float(level.top_jitter)
        upper: list[tuple[np.ndarray, np.ndarray, float, float]] = []  # 중심, 반치수, 회전각, 윗면 높이
        anchors = list(rng.permutation(base_count))
        for size in sizes[base_count:]:
            half = np.array(size[:2]) / 2.0
            center, yaw = None, 0.0
            for anchor in anchors:
                anchor_center, _, anchor_yaw, _ = base_rects[anchor]
                for attempt in range(20):
                    # 처음에는 조금 비틀어 올리고, 자리가 없으면 아래 박스와 나란히 올린다.
                    spread = jitter if attempt < 15 else 0.0
                    trial = anchor_center + rng.uniform(-spread, spread, size=2)
                    trial_yaw = anchor_yaw + float(rng.uniform(-0.45, 0.45)) * (1.0 if attempt < 15 else 0.0)
                    trial_yaw += math.pi / 2.0 * float(rng.integers(0, 2)) if attempt < 10 else 0.0
                    if not any(rects_overlap(trial, half, trial_yaw, c, h, y, margin=0.003) for c, h, y, _ in upper):
                        center, yaw = trial, trial_yaw
                        break
                if center is not None:
                    anchors.remove(anchor)
                    break
            if center is None:  # 2층에 자리가 없으면 3층으로 올린다
                anchor_center, _, anchor_yaw, _ = base_rects[anchors.pop(0)]
                center, yaw = anchor_center.copy(), anchor_yaw
            below = [h for c, hf, y, h in base_rects if rects_overlap(center, half, yaw, c, hf, y)]
            below += [top for c, hf, y, top in upper if rects_overlap(center, half, yaw, c, hf, y)]
            z = max(below) + float(level.drop_height) + size[2] / 2.0
            upper.append((center, half, yaw, z + size[2] / 2.0))
            poses.append(((float(center[0]), float(center[1]), z), float(yaw)))
    elif level.layout == "side_by_side":
        for (x, y, yaw), size in zip(_side_by_side_layout(rng, cfg, sizes, level), sizes):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
    elif level.layout in ("overlap", "two_layer"):
        if level.layout == "overlap":  # 아래에 1~2개를 나란히 두고 마지막 하나를 걸쳐 얹는다
            base_count = count - 1
            base = _side_by_side_layout(rng, cfg, sizes[:base_count], level)
        else:  # 아래층 2~3개(밀착, 방향은 제각각), 나머지는 위층
            base_count = {3: 2, 5: 3}.get(count) or int(rng.integers(2, min(3, count - 1) + 1))
            base = _packed_layout(rng, cfg, sizes[:base_count], float(level.gap), _start_margin(cfg))
        for (x, y, yaw), size in zip(base, sizes[:base_count]):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
        poses.extend(_place_upper(rng, level, base, sizes[:base_count], sizes[base_count:]))
    else:
        raise ValueError(f"알 수 없는 배치 방식: {level.layout}")

    boxes = []
    for index, ((size, mass, rgba), (pos, yaw)) in enumerate(zip(drawn, poses)):
        boxes.append(
            BoxSpec(
                id=index,
                size=size,
                mass=mass,
                pos=tuple(float(v) for v in pos),
                quat=tuple(float(v) for v in yaw_to_quat(yaw)),
                barcode_face=face,
                rgba=rgba,
            )
        )
    return boxes


# ---------------------------------------------------------------- 모델 만들기


def _site_to_body_frames() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """gripperframe 좌표계를 그리퍼 두 몸체의 좌표계로 옮기는 (회전, 이동)."""
    model = mujoco.MjModel.from_xml_path(str(require_so101()))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    site = model.site("gripperframe").id
    site_rot, site_pos = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
    frames = {}
    for name in (_FIXED_BODY, _JAW_BODY):
        body = model.body(name).id
        body_rot, body_pos = data.xmat[body].reshape(3, 3), data.xpos[body]
        frames[name] = (body_rot.T @ site_rot, body_rot.T @ (site_pos - body_pos))
    return frames


def _prepare_arm(cfg: Config, arm: str, frames) -> mujoco.MjSpec:
    """팔 하나의 모델을 불러 충돌 설정을 바꾸고 손가락 충돌 형상을 붙인다."""
    spec = mujoco.MjSpec.from_file(str(require_so101()))
    color = cfg.arms[arm].get("color")  # 팔의 색(보이기만 한다). 두 팔을 구별하려고 칠한다. 없으면 SO-101 모델의 노란색
    if color:
        for material in spec.materials:
            if material.rgba[0] > 0.5:  # 노란 몸체만 칠한다. 검은 모터는 그대로 둔다
                material.rgba = [float(v) for v in color] + [1.0]
    bit = _ARM_BITS[arm]
    affinity = _WORLD_BIT | sum(b for a, b in _ARM_BITS.items() if a != arm)
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = bit, affinity
    # 그리퍼 메시는 볼록 껍질로 충돌을 계산해 두 손가락 사이 공간까지 채워 버린다.
    # 메시 충돌을 끄고 손가락·손바닥을 상자 도형으로 대신한다.
    half_width = float(cfg.gripper.pad_half_width)
    for body_name in (_FIXED_BODY, _JAW_BODY):
        for geom in spec.body(body_name).geoms:
            geom.contype, geom.conaffinity = 0, 0
    for name, body_name, center, half, is_pad in _GRIPPER_PADS:
        rot, shift = frames[body_name]
        size = [half[0], half_width if half[1] is None else half[1], half[2]]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        geom = spec.body(body_name).add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=rot @ np.array(center) + shift,
            quat=quat,
            size=size,
            contype=bit,
            conaffinity=affinity,
            group=3,
            mass=0.0,
            rgba=[0.2, 0.6, 0.9, 0.4],
        )
        body_friction = cfg.gripper.get("body_friction")
        if is_pad and body_friction is None:
            geom.condim = 4
            geom.friction = [float(cfg.gripper.pad_friction), float(cfg.gripper.pad_torsional_friction), 0.0001]
            geom.priority = 1  # 패드와 박스의 접촉은 패드의 마찰 계수와 접촉 강성을 쓴다
            geom.solref = [float(v) for v in cfg.gripper.pad_solref]
        elif is_pad:
            # 손가락 몸통은 플라스틱 마찰을 쓰고, 안쪽 면에만 얇은 패드를 따로 붙인다.
            # 닫은 그리퍼로 밀 때 박스에 닿는 것은 손가락의 옆면이지 패드가 아니기 때문이다.
            # 패드는 옆으로 조금 들어가 있어 옆면으로 밀 때는 닿지 않고, 안쪽으로 조금 나와 있어 잡을 때 먼저 닿는다.
            geom.friction = [float(body_friction), 0.005, 0.0001]
            inner = _INNER_SIDE[name]
            skin_center = np.array(center) + np.array([0.0, 0.0, inner * (half[2] - _SKIN_THICKNESS / 2.0 + _SKIN_PROUD)])
            skin = spec.body(body_name).add_geom(
                name=f"{name}_skin",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=rot @ skin_center + shift,
                quat=quat,
                size=[half[0] - _SKIN_INSET, size[1] - _SKIN_INSET, _SKIN_THICKNESS / 2.0],
                contype=bit,
                conaffinity=affinity,
                group=3,
                mass=0.0,
                rgba=[0.9, 0.3, 0.3, 0.5],
            )
            skin.condim = 4
            skin.friction = [float(cfg.gripper.pad_friction), float(cfg.gripper.pad_torsional_friction), 0.0001]
            skin.priority = 1
            skin.solref = [float(v) for v in cfg.gripper.pad_solref]
    pusher = cfg.get("pusher")
    if arm == "arm1" and pusher and float(pusher.plate_width) > 0.0:
        # 납작 푸셔: 고정 손가락의 바깥면에 붙인 판. 아래 끝은 손가락 끝과 같은 높이다.
        rot, shift = frames[_FIXED_BODY]
        thickness, height = float(pusher.plate_thickness), float(pusher.plate_height)
        center = (_FINGER_TIP_X - height / 2.0, 0.0, -float(pusher.finger_back) - thickness / 2.0)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        spec.body(_FIXED_BODY).add_geom(
            name="pusher_plate",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=rot @ np.array(center) + shift,
            quat=quat,
            size=[height / 2.0, float(pusher.plate_width) / 2.0, thickness / 2.0],
            contype=bit,
            conaffinity=affinity,
            mass=0.0,
            friction=[float(pusher.plate_friction), 0.005, 0.0001],
            rgba=[0.9, 0.5, 0.1, 1.0],
        )
    torque = float(cfg.gripper.max_torque)
    for actuator in spec.actuators:
        if actuator.name == "gripper":
            actuator.forcerange = [-torque, torque]
    return spec


def build_model(cfg: Config, boxes: list[BoxSpec]) -> tuple[mujoco.MjModel, SceneInfo]:
    """워크셀 전체를 한 모델로 만든다."""
    world = mujoco.MjSpec()
    world.option.timestep = float(cfg.sim.timestep)
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    world.option.impratio = float(cfg.sim.impratio)
    world.visual.global_.offwidth = max(int(cfg.camera.width), 640)
    world.visual.global_.offheight = max(int(cfg.camera.height), 480)
    # 다중 샘플링을 켜면 경계 픽셀에서 세그멘테이션 id와 뎁스가 섞여 틀린 값이 나온다.
    world.visual.quality.offsamples = 0
    body = world.worldbody
    box_type, plane_type = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE

    surface = cfg.surface
    table_z = -float(surface.height_above_table)
    friction = float(surface.friction)
    body.add_geom(name="table", type=plane_type, size=[1.5, 1.5, 0.05], pos=[0, 0, table_z], rgba=[0.55, 0.57, 0.6, 1])
    sx, sy = surface.x_range, surface.y_range
    moving = layout_of(cfg) == LAYOUT_CONVEYOR
    surface_pos = [sum(sx) / 2.0, sum(sy) / 2.0, -float(surface.thickness) / 2.0]
    # 움직이는 벨트는 진행 방향 미끄럼 관절에 얹는다. 속도는 SimWorld가 매 걸음 정해 준다.
    belt = body.add_body(name="belt", pos=surface_pos) if moving else body
    if moving:
        belt.add_joint(name=BELT_JOINT, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    belt.add_geom(
        name="surface",
        type=box_type,
        pos=[0.0, 0.0, 0.0] if moving else surface_pos,
        size=[(sx[1] - sx[0]) / 2.0, (sy[1] - sy[0]) / 2.0, float(surface.thickness) / 2.0],
        friction=[friction, 0.005, 0.0001],
        rgba=[0.16, 0.17, 0.19, 1],
        **({"mass": 200.0} if moving else {}),  # 박스의 마찰력으로는 속도가 바뀌지 않을 만큼 무겁게
    )
    shadows = bool((cfg.get("lighting") or {}).get("shadows", True))  # 끄면 그림자가 지지 않는다(확산 조명의 흉내)
    body.add_light(pos=[0.0, 0.0, 1.5], diffuse=[0.8, 0.8, 0.8], castshadow=shadows)
    body.add_light(pos=[0.4, -0.4, 1.2], diffuse=[0.3, 0.3, 0.3], castshadow=shadows)

    # 표시만 하는 구역들 (충돌 없음)
    def marker(name, x_range, y_range, rgba):
        body.add_geom(
            name=name,
            type=box_type,
            pos=[sum(x_range) / 2.0, sum(y_range) / 2.0, 0.0002],
            size=[(x_range[1] - x_range[0]) / 2.0, (y_range[1] - y_range[0]) / 2.0, 0.0002],
            contype=0,
            conaffinity=0,
            rgba=rgba,
        )

    if moving:
        _add_conveyor_line(cfg, body, table_z, friction)
    else:
        marker("work_zone", cfg.work_zone.x_range, cfg.work_zone.y_range, [0.25, 0.27, 0.32, 1])
    if layout_of(cfg) == LAYOUT_TRAY:
        _add_pile_tray(cfg, body, table_z, friction)
    slot = cfg.scan_slot
    slot_x = [slot.center[0] - slot.size[0] / 2.0, slot.center[0] + slot.size[0] / 2.0]
    slot_y = [slot.center[1] - slot.size[1] / 2.0, slot.center[1] + slot.size[1] / 2.0]
    if not moving:
        marker("scan_slot", slot_x, slot_y, [0.1, 0.45, 0.25, 1])

    # 격리 트레이: 탁자 위에 받침을 두어 작업면과 같은 높이로 맞춘다. 낮은 벽이 있다.
    tray = cfg.get("isolation_tray")
    if tray:
        tx, ty = float(tray.center[0]), float(tray.center[1])
        thx, thy = float(tray.size[0]) / 2.0, float(tray.size[1]) / 2.0
        body.add_geom(
            name="tray_floor",
            type=box_type,
            pos=[tx, ty, table_z / 2.0],
            size=[thx, thy, -table_z / 2.0],
            friction=[friction, 0.005, 0.0001],
            rgba=[0.5, 0.2, 0.2, 1],
        )
        wall_h, wall_t = float(tray.wall_height) / 2.0, 0.003
        for index, (dx, dy, hx, hy) in enumerate(
            ((thx + wall_t, 0, wall_t, thy), (-thx - wall_t, 0, wall_t, thy), (0, thy + wall_t, thx, wall_t), (0, -thy - wall_t, thx, wall_t))
        ):
            body.add_geom(
                name=f"tray_wall{index}",
                type=box_type,
                pos=[tx + dx, ty + dy, wall_h],
                size=[hx, hy, wall_h],
                rgba=[0.6, 0.25, 0.25, 1],
            )

    # 상단 카메라. 기본 방향이 아래(-z)이고 영상의 오른쪽이 +x, 위쪽이 +y다.
    cam = cfg.camera
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(float(cam.hfov)) / 2.0) * cam.height / cam.width))
    body.add_camera(name=str(cam.name), pos=list(cam.position), fovy=vfov)
    if moving:
        _camera_rig(body, str(cam.name), cam.position, [0.0, 0.0, -1.0], table_z, mount="gantry")
    body.add_camera(name="overview", pos=[0.52, -0.50, 0.42], xyaxes=[0.7, 0.7, 0, -0.38, 0.38, 0.84])

    # 두 팔과 받침
    frames = _site_to_body_frames()
    info = SceneInfo(boxes=list(boxes), camera=str(cam.name))
    for arm in arm_names(cfg):
        arm_cfg = cfg.arms[arm]
        pos = [float(v) for v in arm_cfg.base_pos]
        prefix = f"{arm}_"
        pedestal_half = (pos[2] - table_z) / 2.0
        body.add_geom(
            name=f"{arm}_pedestal",
            type=box_type,
            pos=[pos[0], pos[1], table_z + pedestal_half],
            size=[0.06, 0.06, pedestal_half],
            contype=0,
            conaffinity=0,
            rgba=[0.35, 0.35, 0.38, 1],
        )
        frame = body.add_frame(pos=pos, quat=yaw_to_quat(math.radians(float(arm_cfg.base_yaw))))
        world.attach(_prepare_arm(cfg, arm, frames), prefix=prefix, frame=frame)
        info.arm_prefix[arm] = prefix

    catalog = product_catalog(cfg)
    for product in catalog.values():
        _add_product_skin(world, product)

    # 박스. 바코드 면은 색이 다른 얇은 판으로 표시한다(충돌 없음).
    box_friction = [float(cfg.boxes.friction), 0.005, 0.0001]
    coverage = float(cfg.boxes.barcode_coverage)
    for box in boxes:
        box_body = body.add_body(name=box.name, pos=list(box.pos), quat=list(box.quat))
        box_body.add_freejoint(name=f"{box.name}_joint")
        half = np.array(box.size) / 2.0
        box_body.add_geom(
            name=f"{box.name}_geom", type=box_type, size=half, mass=box.mass, friction=box_friction,
            **({"rgba": list(box.rgba)} if box.product is None else {"rgba": [1, 1, 1, 1], "material": product_skin(box.product)}),
        )
        normal = np.array(BARCODE_AXES[box.barcode_face])
        axis = int(np.argmax(np.abs(normal)))
        plate_half = half * coverage
        plate_half[axis] = 0.0003
        box_body.add_geom(
            name=f"{box.name}_barcode",
            type=box_type,
            pos=normal * (half[axis] + 0.0002),
            size=plate_half,
            contype=0,
            conaffinity=0,
            mass=0.0,
            rgba=[0.97, 0.97, 0.97, 1],
        )
        info.box_body[box.id] = box.name
        info.box_geom[box.id] = f"{box.name}_geom"
        info.barcode_geom[box.id] = f"{box.name}_barcode"
        if box.damage_face is not None:
            # 파손 자국: 그 면의 한 모서리에 있는 어두운 판(충돌 없음). 바코드 판(가운데 60%)과 겹치지 않는 크기로 둔다.
            d_normal = np.array(BARCODE_AXES[box.damage_face])
            d_axis = int(np.argmax(np.abs(d_normal)))
            mark = float(((cfg.get("conveyor") or {}).get("defect") or {}).get("mark") or 0.2)
            mark_half = half * mark
            mark_half[d_axis] = 0.0003
            mark_pos = d_normal * (half[d_axis] + 0.0004)
            for sign, in_face in zip(box.damage_corner, [a for a in range(3) if a != d_axis]):
                mark_pos[in_face] = float(sign) * (half[in_face] - mark_half[in_face])
            box_body.add_geom(
                name=f"{box.name}_damage", type=box_type, pos=mark_pos, size=mark_half,
                contype=0, conaffinity=0, mass=0.0, rgba=[0.32, 0.05, 0.05, 1],
            )
            info.damage_geom[box.id] = f"{box.name}_damage"

    model = world.compile()
    return model, info


def _add_pile_tray(cfg: Config, body, table_z: float, friction: float) -> None:
    """더미를 담는 고정 트레이. 안쪽 바닥이 z=0이고 사방에 낮은 벽이 있다."""
    tray = cfg.tray
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    half_x, half_y = float(tray.size[0]) / 2.0, float(tray.size[1]) / 2.0
    cx, cy = sum(zone_x) / 2.0, sum(zone_y) / 2.0
    if not (math.isclose(zone_x[1] - zone_x[0], 2 * half_x) and math.isclose(zone_y[1] - zone_y[0], 2 * half_y)):
        raise ValueError("tray.size와 work_zone의 크기가 다르다. 두 값을 같게 맞춘다.")
    wall, height = float(tray.wall_thickness), float(tray.wall_height)
    box_type = mujoco.mjtGeom.mjGEOM_BOX
    body.add_geom(
        name="pile_tray_floor",
        type=box_type,
        pos=[cx, cy, table_z / 2.0],
        size=[half_x + wall, half_y + wall, -table_z / 2.0],
        friction=[friction, 0.005, 0.0001],
        rgba=[0.22, 0.24, 0.28, 1],
    )
    sides = (
        (half_x + wall / 2.0, 0.0, wall / 2.0, half_y + wall),
        (-half_x - wall / 2.0, 0.0, wall / 2.0, half_y + wall),
        (0.0, half_y + wall / 2.0, half_x, wall / 2.0),
        (0.0, -half_y - wall / 2.0, half_x, wall / 2.0),
    )
    for index, (dx, dy, hx, hy) in enumerate(sides):
        body.add_geom(
            name=f"pile_tray_wall{index}",
            type=box_type,
            pos=[cx + dx, cy + dy, height / 2.0],
            size=[hx, hy, height / 2.0],
            friction=[float(tray.wall_friction), 0.005, 0.0001],
            rgba=[0.45, 0.47, 0.52, 1],
        )


def product_catalog(cfg: Config) -> dict[int, Config]:
    """상품 번호 → 상품의 설정(type, db, base, accent, bands). 상품을 따지지 않는 설정이면 비어 있다."""
    products = (cfg.get("conveyor") or {}).get("products") or {}
    return {int(item["id"]): Config(item) for item in products.get("catalog") or []} if products.get("enabled") else {}


def product_skin(product: int) -> str:
    """상품의 겉모습을 담은 재질의 이름."""
    return f"product{product}"


def _add_product_skin(world: mujoco.MjSpec, product: Config) -> None:
    """상품의 겉모습: 바탕색 위에 다른 색의 띠. 여섯 면에 같은 무늬가 들어간다."""
    size = 48
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:, :] = (np.array(product.base, dtype=float) * 255).round().astype(np.uint8)
    for start, stop in product.bands:  # 면의 한 변을 0~1로 본 띠의 자리
        image[int(round(start * size)) : int(round(stop * size)), :] = (np.array(product.accent, dtype=float) * 255).round().astype(np.uint8)
    name = product_skin(int(product["id"]))
    texture = world.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=size, height=size, nchannel=3)
    texture.data = image.tobytes()
    material = world.add_material(name=name, specular=0.0, shininess=0.0)  # 골판지처럼 광택이 없다(광택이 있으면 보는 각도에 따라 색이 바래 보여 파손 검사가 정상을 파손으로 본다)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name


def flip_config(cfg: Config) -> Config | None:
    """뒤집기 받침의 설정(`conveyor.scan.flip`). 위에서 읽히지 않는 박스를 받침에서 굴려 읽는 설정(`scan.hidden: flip`)이 아니면 None."""
    scan = (cfg.get("conveyor") or {}).get("scan") or {}
    if not scan.get("enabled") or str(scan.get("hidden") or "show") != "flip":
        return None
    return scan.get("flip") or None


def flip_plate(cfg: Config) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    """뒤집기 받침의 (x 범위, y 범위, 경사각(rad)). 두지 않는 설정이면 None.

    윗면의 높이는 벨트 쪽 가장자리(y 범위의 첫 값)에서 0이고, 먼 쪽으로 갈수록 경사각만큼 높아진다.
    """
    flip = flip_config(cfg)
    plate = None if flip is None else flip.get("plate")
    if not plate:
        return None
    cx, cy = float(plate.center[0]), float(plate.center[1])
    hx, hy = float(plate.size[0]) / 2.0, float(plate.size[1]) / 2.0
    return (cx - hx, cx + hx), (cy - hy, cy + hy), math.radians(float(plate.get("incline") or 0.0))


def conveyor_spawn_x(cfg: Config) -> float:
    """박스가 벨트에 놓이는 자리(상류 끝의 스캔 터널 안)."""
    return float(cfg.surface.x_range[0]) + float(cfg.conveyor.spawn_inset)


def conveyor_tunnel_x(cfg: Config) -> tuple[float, float]:
    """스캔 터널이 덮는 구간."""
    start = float(cfg.surface.x_range[0])
    return start, start + float(cfg.conveyor.tunnel.length)


def _add_conveyor_line(cfg: Config, body, table_z: float, friction: float) -> None:
    """움직이는 벨트 둘레의 설비: 줄무늬, 옆 프레임과 롤러, 스캔 터널, 목적지별 팔레트, 놓친 박스 수거함.

    박스와 닿는 것은 팔레트, 수거함, 스캔 터널의 옆벽과 뒷벽이다. 나머지는 보이기만 한다.
    """
    line = cfg.conveyor
    sx, sy = cfg.surface.x_range, cfg.surface.y_range
    half_y = (sy[1] - sy[0]) / 2.0
    cy = sum(sy) / 2.0
    box_type, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER

    def visual(parent, name, geom_type, pos, size, rgba, **extra):
        parent.add_geom(name=name, type=geom_type, pos=pos, size=size, rgba=rgba, contype=0, conaffinity=0, **extra)

    # 줄무늬: 벨트와 같은 속도로 움직여 벨트가 도는 것을 보여 준다. 한 간격을 가면 처음 자리로 돌아온다.
    pitch = float(line.stripe_pitch)
    marks = body.add_body(name=BELT_MARKS, mocap=True, pos=[0.0, 0.0, 0.0])
    x = sx[0] + 0.004
    index = 0
    while x + pitch <= sx[1] - 0.004 + 1e-9:
        visual(marks, f"belt_mark{index}", box_type, [x, cy, 0.0003], [0.003, half_y - 0.004, 0.0003], [0.26, 0.28, 0.31, 1])
        x, index = x + pitch, index + 1

    # 옆 프레임과 양 끝 롤러
    frame_color, roller_r = [0.55, 0.57, 0.6, 1], float(cfg.surface.thickness) / 2.0
    for side, name in ((1.0, "left"), (-1.0, "right")):
        y = cy + side * (half_y + 0.006)
        visual(body, f"belt_frame_{name}", box_type, [sum(sx) / 2.0, y, -0.012], [(sx[1] - sx[0]) / 2.0 + roller_r, 0.005, 0.014], frame_color)
        legs = max(2, int(round((sx[1] - sx[0]) / 0.4)) + 1)
        for index in range(legs):
            x_leg = sx[0] + 0.03 + (sx[1] - sx[0] - 0.06) * index / (legs - 1)
            visual(body, f"belt_leg_{name}_{index}", box_type, [x_leg, y, (table_z - 0.026) / 2.0], [0.006, 0.005, (-0.026 - table_z) / 2.0], frame_color)
    for end, x_end in (("in", sx[0]), ("out", sx[1])):
        visual(body, f"belt_roller_{end}", cylinder, [x_end, cy, -roller_r], [roller_r, half_y], [0.3, 0.31, 0.33, 1], quat=[0.7071068, 0.7071068, 0.0, 0.0])

    # 스캔 터널: 박스가 여기서 나온다. 덮개가 상단 카메라를 가린다. 바코드 읽기를 따지는 설정(`conveyor.scan.enabled`)에서는
    # 입구 덮개일 뿐이고 바코드는 나온 뒤에 읽는다. 따지지 않는 설정에서는 이 안에서 읽어 목적지를 안다고 본다.
    # 옆벽과 뒷벽은 박스와 닿는다. 겹쳐 떨어진 박스가 굴러도 벨트 밖으로 나가지 않게 하는 가드다.
    tunnel = line.tunnel
    tx, height = conveyor_tunnel_x(cfg), float(tunnel.height)
    t_half = (tx[1] - tx[0]) / 2.0
    tunnel_color = [0.2, 0.33, 0.5, 1]
    visual(body, "tunnel_roof", box_type, [sum(tx) / 2.0, cy, height + 0.003], [t_half, half_y + 0.014, 0.003], tunnel_color)
    for side, name in ((1.0, "left"), (-1.0, "right")):
        body.add_geom(name=f"tunnel_wall_{name}", type=box_type, pos=[sum(tx) / 2.0, cy + side * (half_y + 0.003), height / 2.0], size=[t_half, 0.003, height / 2.0], rgba=tunnel_color)
    body.add_geom(name="tunnel_wall_back", type=box_type, pos=[tx[0] - 0.003, cy, height / 2.0], size=[0.003, half_y + 0.006, height / 2.0], rgba=tunnel_color)
    visual(body, "tunnel_light", box_type, [tx[1] - 0.004, cy, height - 0.002], [0.002, half_y, 0.002], [0.9, 0.2, 0.2, 1])

    # 목적지별 팔레트. 윗면이 벨트 윗면과 같은 높이다.
    for name, pallet in active_pallets(cfg).items():
        if pallet.get("ship"):  # 출고: 팔레트를 두지 않는다. 벨트가 실어 내보낸다
            continue
        px, py = float(pallet.center[0]), float(pallet.center[1])
        hx, hy = float(pallet.size[0]) / 2.0, float(pallet.size[1]) / 2.0
        body.add_geom(
            name=f"pallet_{name}",
            type=box_type,
            pos=[px, py, table_z / 2.0],
            size=[hx, hy, -table_z / 2.0],
            friction=[friction, 0.005, 0.0001],
            rgba=[*[float(v) * 0.55 for v in pallet.color], 1],
        )
        for index, slot in enumerate(pallet.slots):
            visual(body, f"pallet_{name}_slot{index}", box_type, [float(slot[0]), float(slot[1]), 0.0002], [0.022, 0.042, 0.0002], [*[float(v) for v in pallet.color], 1])

    # 판독 자리: 팔이 집은 박스를 들어 보이는 카메라들. 보이기만 하는 표식과 렌더링용 카메라다.
    # 예외 받침: 끝내 읽지 못한 박스를 두는 자리이자, 다시 잡으려고 잠깐 내려놓는 자리. 윗면이 벨트 윗면과 같은 높이다.
    # 바코드 읽기를 따지지 않는 설정에서는 둘 다 두지 않는다(전의 장면과 같다).
    scan = line.get("scan") or {}
    scan = scan if scan.get("enabled") else {}
    # 판독 자리의 카메라는 들어 보여 읽는 설정에서만 둔다. 받침에서 굴려 읽는 설정에서는 그 자리에 뒤집기 받침이 온다.
    flip = flip_config(cfg)
    station = (scan.get("station") if flip is None else flip) or {}
    for name, cam in station.get("cameras", {}).items():
        look = np.array([float(v) for v in cam.look])
        look = look / np.linalg.norm(look)
        if abs(look[2]) > 0.9:  # 위나 아래를 본다
            xyaxes = [1.0, 0.0, 0.0, 0.0, -float(np.sign(look[2])), 0.0]
        else:  # 옆이나 비스듬히 본다. 영상의 오른쪽이 수평이고 위쪽이 +z에 가깝다
            right = np.array([look[1], -look[0], 0.0]) / math.hypot(look[0], look[1])
            xyaxes = [*(float(v) for v in right), *(float(v) for v in np.cross(right, look))]
        body.add_camera(name=scan_camera_name(name), pos=[float(v) for v in cam.position], xyaxes=xyaxes, fovy=float(cam.get("fovy") or 45.0))
        marker = np.array([float(v) for v in cam.position]) - look * 0.012
        visual(body, f"scan_marker_{name}", box_type, list(marker), [0.01, 0.01, 0.01], [0.15, 0.15, 0.18, 1])
        _camera_rig(body, scan_camera_name(name), cam.position, look, table_z)
    pad = scan.get("exception")
    if pad:
        px, py = float(pad.center[0]), float(pad.center[1])
        hx, hy = float(pad.size[0]) / 2.0, float(pad.size[1]) / 2.0
        body.add_geom(name="exception_pad", type=box_type, pos=[px, py, table_z / 2.0], size=[hx, hy, -table_z / 2.0], friction=[friction, 0.005, 0.0001], rgba=[0.5, 0.2, 0.2, 1])

    # 뒤집기 받침: 벨트 건너편 가장자리에 붙은 경사판. 벨트 쪽 가장자리가 벨트 윗면과 같은 높이이고 먼 쪽이 높다.
    # 팔이 박스를 기울여 이 위에 모서리로 세우고 놓으면 박스가 팔 쪽으로 넘어가 옆면이 위로 온다.
    plate = flip_plate(cfg)
    if plate is not None:
        (px0, px1), (py0, py1), slope = plate
        depth, thick = (py1 - py0) / math.cos(slope), 0.004
        mid = np.array([(px0 + px1) / 2.0, (py0 + py1) / 2.0, (py1 - py0) / 2.0 * math.tan(slope)])
        normal = np.array([0.0, -math.sin(slope), math.cos(slope)])
        body.add_geom(
            name="flip_plate", type=box_type, pos=list(mid - normal * thick / 2.0), size=[(px1 - px0) / 2.0, depth / 2.0, thick / 2.0],
            quat=[math.cos(slope / 2.0), math.sin(slope / 2.0), 0.0, 0.0],
            friction=[float(flip_config(cfg).plate.get("friction") or friction), 0.005, 0.0001], rgba=[0.2, 0.45, 0.42, 1],
        )
        visual(body, "flip_plate_base", box_type, [mid[0], mid[1], table_z / 2.0 - 0.003], [(px1 - px0) / 2.0, (py1 - py0) / 2.0, -table_z / 2.0 - 0.003], [0.16, 0.3, 0.29, 1])

    # 불량 받침: 겉면이 파손된 박스를 두는 자리. 팔과 하류 쪽 팔레트 사이에 있고, 윗면이 벨트 윗면과 같은 높이다.
    defect = line.get("defect") or {}
    tray = defect.get("tray") if defect.get("enabled") else None
    if tray:
        px, py = float(tray.center[0]), float(tray.center[1])
        hx, hy = float(tray.size[0]) / 2.0, float(tray.size[1]) / 2.0
        body.add_geom(name="defect_tray", type=box_type, pos=[px, py, table_z / 2.0], size=[hx, hy, -table_z / 2.0], friction=[friction, 0.005, 0.0001], rgba=[0.45, 0.12, 0.38, 1])

    # 놓친 박스 수거함: 벨트 끝 아래. 탁자 위에 낮은 벽을 둘러 떨어진 박스가 흩어지지 않게 한다.
    # 정상품을 벨트 끝으로 내보내는 라인에서는 출고 자리다(초록).
    bin_cfg = line.reject_bin
    out = ships_out(cfg)
    bin_start = float(sx[1]) + float(bin_cfg.gap)
    bx, by = (bin_start, bin_start + float(bin_cfg.length)), bin_cfg.y_range
    wall_h, wall_t = float(bin_cfg.wall_height) / 2.0, 0.003
    bcx, bcy, bhx, bhy = sum(bx) / 2.0, sum(by) / 2.0, (bx[1] - bx[0]) / 2.0, (by[1] - by[0]) / 2.0
    visual(body, "reject_floor", box_type, [bcx, bcy, table_z + 0.0003], [bhx, bhy, 0.0003], [0.18, 0.42, 0.24, 1] if out else [0.45, 0.18, 0.18, 1])
    for index, (dx, dy, hx, hy) in enumerate(
        ((bhx + wall_t, 0, wall_t, bhy + 2 * wall_t), (0, bhy + wall_t, bhx, wall_t), (0, -bhy - wall_t, bhx, wall_t))
    ):
        body.add_geom(name=f"reject_wall{index}", type=box_type, pos=[bcx + dx, bcy + dy, table_z + wall_h], size=[hx, hy, wall_h], rgba=[0.25, 0.55, 0.3, 1] if out else [0.6, 0.25, 0.25, 1])


def box_at(
    box_id: int,
    size: tuple[float, float, float],
    x: float,
    y: float,
    yaw: float = 0.0,
    z_bottom: float = 0.0,
    barcode_face: str = "top",
    mass: float = 0.06,
    flipped: bool = False,
) -> BoxSpec:
    """손으로 장면을 만들 때 쓰는 박스. `flipped`면 위아래를 뒤집어 놓는다."""
    quat = yaw_to_quat(yaw)
    if flipped:  # x축 둘레로 180도 돌린 뒤 yaw를 적용한다
        w, z = quat[0], quat[3]
        quat = np.array([0.0, w, z, 0.0])
    return BoxSpec(
        id=box_id,
        size=tuple(float(v) for v in size),
        mass=mass,
        pos=(float(x), float(y), float(z_bottom) + size[2] / 2.0 + 0.001),
        quat=tuple(float(v) for v in quat),
        barcode_face=barcode_face,
    )


def generate_single(cfg: Config, seed: int, barcode_face: str = "top") -> list[BoxSpec]:
    """드러난 단일 박스 하나. 작업 구역 안의 무작위 위치·회전 (Core 1단계의 투입 조건)."""
    rng = np.random.default_rng([101, int(seed)])
    size, mass, rgba = _random_box(rng, cfg)
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    half = np.array(size[:2]) / 2.0
    while True:
        yaw = float(rng.uniform(-math.pi, math.pi))
        center = np.array([rng.uniform(*zone_x), rng.uniform(*zone_y)])
        if rect_inside_range(center, half, yaw, zone_x, zone_y, margin=0.003):
            break
    return [
        BoxSpec(
            id=0,
            size=size,
            mass=mass,
            pos=(float(center[0]), float(center[1]), size[2] / 2.0 + 0.001),
            quat=tuple(float(v) for v in yaw_to_quat(yaw)),
            barcode_face=barcode_face,
            rgba=rgba,
        )
    ]
