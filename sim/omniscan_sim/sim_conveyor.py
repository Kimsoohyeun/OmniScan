"""움직이는 컨베이어 라인의 시뮬레이션 구현: 박스 공급, 벨트 상태, 목적지별 팔레트.

벨트 자체의 움직임은 `SimWorld`가 만든다(`scene.py`의 미끄럼 관절). 여기서는 그 위에
"상류에서 박스가 들어온다", "끝까지 간 박스는 수거함으로 떨어진다", "팔레트가 차면 바꾼다"를 더한다.

박스는 제멋대로 들어온다: 간격(몰려 들어오기도 하고 길게 비기도 한다), 좌우 위치, 방향, 크기,
놓인 자세(바로 또는 옆으로 누워), 색이 무작위다. 붙어서 들어온 박스는 서로 손가락 자리를 막을 수 있다.
일부는 앞 박스 위에 겹쳐 떨어진다. 가운데에 떨어지면 얹히고, 벗어나 떨어지면 걸쳐서 기운다.

박스가 들어오는 방식은 둘이다.
  정해진 흐름   `generate_stream`이 만든 목록대로 들어오고, 다 들어오면 끝난다. 평가에 쓴다.
  끝없는 흐름   팔레트에 실려 나갔거나 수거함에서 치운 박스를 새 박스로 다시 내보낸다. 멈출 때까지 들어온다.
              같은 몸체를 다시 쓰므로 박스마다 새 번호를 매긴다. 작업 논리가 보는 id는 이 번호다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .config import Config
from .conveyor_flip import FlippingPicker
from .conveyor_pick import TrackingPicker, TrackingPusher
from .geometry import quat_to_mat, rects_overlap, support_extent
from .ik import angle_diff
from .interfaces import BarcodeFace, BoxObservation, GraspMonitor, HeightMap, Observation, Perception, PlacementJudgement, PlaceTarget
from .line_interfaces import DEFECT, EXCEPTION, NEW_PRODUCT, Belt, FlipStation, HandScanner, LineCell, PalletSlot, PalletStation, ShowStation, Sorter
from .perception_gt import GroundTruthPerception
from .perception_noise import ErrorParams, NoisyPerception
from .product_db import ProductDatabase, barcode_of
from .scene import BARCODE_AXES, BoxSpec, active_pallets, box_at, conveyor_spawn_x, conveyor_tunnel_x, flip_plate, product_catalog, product_skin, scan_camera_name
from .sim_backend import HIDDEN_GROUP, Lockstep, SimGraspMonitor, SimWorld
from .sim_products import SimProductDesk, make_database
from .sim_surface import ImageDamageSpotter
from .sim_workcell import make_driver, shared_gripper

FALL_Z = -0.012  # 박스 중심이 이보다 낮으면 벨트나 팔레트에서 떨어진 것이다
END_MARGIN = 0.012  # 박스 중심이 벨트 끝을 이만큼 넘으면 끝으로 나간 것이다
CARRY_Z = 0.075  # 그리퍼가 들고 옮기는 박스의 중심은 이보다 높다. 벨트 위에 겹쳐 놓인 박스의 중심은 이보다 낮다
STRAY_TIME = 8.0  # 벨트 옆으로 나간 박스가 이 시간 넘게 그대로면 잃은 것으로 센다
PLATE_TIME = 240.0  # 뒤집기 받침 위에서는 굴리는 동안 머문다. 이 시간 넘게 그대로면 잃은 것으로 센다


@dataclass(frozen=True)
class FeedItem:
    """상류에서 들어오는 박스 하나."""

    box_id: int
    time: float  # 시작한 뒤 이 시각에 벨트에 놓인다
    destination: str
    on_top: bool = False  # 앞 박스 위에 겹쳐 떨어진다(앞 박스가 아직 터널 안에 있을 때)
    offset: tuple[float, float] = (0.0, 0.0)  # 겹쳐 떨어질 때 아래 박스 중심에서 벗어나는 거리
    kind: str = ""  # 박스 종류의 이름(`conveyor.box_types`에서 뽑았을 때). 기록용
    defect: str = ""  # 불량의 종류: 빈 값(정상), item(겉면 파손), barcode(바코드 훼손. 읽히지 않는다)
    product: int | None = None  # 상품 번호(정답). 상품을 따지지 않는 설정이면 None


@dataclass(frozen=True)
class Arrival:
    """박스 하나가 들어올 때 무작위로 정해지는 것."""

    y: float
    yaw: float
    destination: str
    color: tuple[float, float, float]
    gap: float  # 앞 박스와의 간격(초). 첫 박스에서는 쓰지 않는다
    on_top: bool = False  # 앞 박스 위에 겹쳐 떨어진다
    offset: tuple[float, float] = (0.0, 0.0)


def resting_pose(size, x: float, y: float, yaw: float, on_side: bool) -> tuple[tuple, tuple]:
    """벨트 위에 놓인 박스의 (위치, 쿼터니언). `on_side`면 폭이 위를 향하게 옆으로 누인다."""
    cz, sz = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    if on_side:  # x축 둘레로 90도 돌린 뒤 yaw를 적용한다
        h = math.sqrt(0.5)
        return (float(x), float(y), size[1] / 2.0 + 0.001), (cz * h, cz * h, sz * h, sz * h)
    return (float(x), float(y), size[2] / 2.0 + 0.001), (cz, 0.0, 0.0, sz)


# 바코드 면이 놓인 자세에서 향하는 쪽 → 박스 좌표계의 면 이름. (바로 놓인 박스, 옆으로 누운 박스)
# 옆으로 누운 박스는 폭 방향(+y)이 위를 향한다. 두 면 가운데 어느 쪽인지는 따로 뽑는다.
BARCODE_FACES = {
    "up": (("top",), ("side",)),
    "down": (("bottom",), ("side_neg",)),
    "long_side": (("side", "side_neg"), ("top", "bottom")),
    "end": (("end", "end_neg"), ("end", "end_neg")),
}


UNREAD_COLOR = [0.93, 0.93, 0.93]  # 아직 읽히지 않은 바코드 판의 색(화면 표시용)
DAMAGED_BARCODE_COLOR = [0.42, 0.40, 0.38]  # 훼손돼 읽히지 않는 바코드 판의 색(화면 표시용)
DAMAGE_FACES = tuple(BARCODE_AXES)  # 파손 자국이 있을 수 있는 면(여섯 면 모두)


def barcode_toward(face: str, on_side: bool) -> str:
    """바코드 면(박스 좌표계의 이름)이 놓인 자세에서 향하는 쪽: up, down, long_side, end."""
    return next(toward for toward, options in BARCODE_FACES.items() if face in options[1 if on_side else 0])


def scan_enabled(cfg: Config) -> bool:
    """바코드 읽기를 따지는 설정인가."""
    return bool((cfg.conveyor.get("scan") or {}).get("enabled"))


def defect_enabled(cfg: Config) -> bool:
    """불량품(겉면 파손, 바코드 훼손)을 섞어 넣는 설정인가."""
    return bool((cfg.conveyor.get("defect") or {}).get("enabled"))


def products_enabled(cfg: Config) -> bool:
    """상품과 신상품을 따지는 설정인가. 바코드를 읽어야 상품을 알므로, 읽기를 따지지 않으면 뜻이 없다. 박스 종류도 정해져 있어야 한다."""
    return bool(product_catalog(cfg)) and scan_enabled(cfg) and bool(cfg.conveyor.get("box_types"))


def draw_product(rng: np.random.Generator, cfg: Config, size) -> int:
    """그 크기의 상품 하나를 뽑는다. 신상품(DB에 없는 상품)이 있는 크기면 `new_share`의 확률로 신상품이다."""
    draw, pick = float(rng.random()), float(rng.random())
    types = cfg.conveyor.box_types
    fits = [p for p, item in product_catalog(cfg).items() if np.allclose([float(v) for v in types[item.type].size], size, atol=1e-6)]
    if not fits:
        raise ValueError(f"크기 {tuple(size)}의 상품이 conveyor.products.catalog에 없다")
    new = [p for p in fits if not product_catalog(cfg)[p].db]
    known = [p for p in fits if p not in new]
    group = new if new and (not known or draw < float(cfg.conveyor.products.new_share)) else known
    return group[min(int(pick * len(group)), len(group) - 1)]


def draw_defect(rng: np.random.Generator, cfg: Config) -> tuple[str, str, tuple[int, int]]:
    """박스 하나의 (불량의 종류, 파손 자국을 둘 면, 그 면의 모서리)를 뽑는다. 정상이어도 면과 모서리는 뽑는다(쓰지 않는다).

    바코드 훼손은 바코드 읽기를 따지는 설정에서만 뜻이 있다. 따지지 않으면 정상으로 친다.
    """
    defect = cfg.conveyor.defect
    draw = float(rng.random())
    face = DAMAGE_FACES[int(rng.integers(0, len(DAMAGE_FACES)))]
    corner = (1 if rng.random() < 0.5 else -1, 1 if rng.random() < 0.5 else -1)
    item = float(defect.item_rate)
    barcode = float(defect.barcode_rate) if scan_enabled(cfg) else 0.0
    return ("item" if draw < item else "barcode" if draw < item + barcode else ""), face, corner


def draw_barcode_face(rng: np.random.Generator, cfg: Config, on_side: bool) -> str:
    """바코드가 붙은 면(박스 좌표계의 이름)을 뽑는다. 놓인 자세에서 위, 아래, 긴 옆면, 끝면을 향하는 비율은 설정에서 받는다."""
    faces = cfg.conveyor.scan.faces
    names = list(BARCODE_FACES)
    weights = np.array([float(faces.get(name) or 0.0) for name in names])
    toward = names[int(rng.choice(len(names), p=weights / weights.sum()))]
    options = BARCODE_FACES[toward][1 if on_side else 0]
    return options[int(rng.integers(0, len(options)))]


def footprint(size, pos, rot) -> tuple[np.ndarray, np.ndarray, float]:
    """박스를 위에서 본 직사각형: (중심, 반 크기, 방향각). 어느 면으로 누웠든 쓴다."""
    rot = np.asarray(rot, dtype=float).reshape(3, 3)
    up = int(np.argmax(np.abs(rot[2, :])))
    a, b = [axis for axis in range(3) if axis != up]
    return np.array(pos[:2], dtype=float), np.array([size[a] / 2.0, size[b] / 2.0]), math.atan2(rot[1, a], rot[0, a])


def draw_arrival(rng: np.random.Generator, cfg: Config, size, on_side: bool, first: bool = False) -> Arrival:
    """들어오는 박스 하나의 좌우 위치, 방향, 목적지, 색, 앞 박스와의 간격, 겹쳐 떨어지는지를 뽑는다.

    옆으로 누운 박스와 첫 박스는 겹쳐 떨어지지 않는다.
    """
    line = cfg.conveyor
    yaw = math.radians(float(rng.uniform(*line.yaw_range)))
    half = (size[0] / 2.0, (size[2] if on_side else size[1]) / 2.0)
    sy = cfg.surface.y_range
    room = (sy[1] - sy[0]) / 2.0 - float(line.edge_margin) - support_extent(half, yaw, np.array([0.0, 1.0]))
    reach = max(0.0, min(float(line.lateral), room))  # 박스가 벨트 밖으로 나가지 않는 범위
    y = (sy[0] + sy[1]) / 2.0 + float(rng.uniform(-reach, reach))
    names = list(active_pallets(cfg).keys())
    destination = names[int(rng.integers(0, len(names)))]
    color = tuple(float(v) for v in line.colors[int(rng.integers(0, len(line.colors)))])
    # 간격: 일부는 앞 박스 위에 겹쳐 떨어지고, 일부는 바로 붙어 들어오고, 나머지는 지수분포다.
    # 셋을 합친 평균이 mean_interval이 되게 맞춘다.
    stack_ratio, stack = float(line.stack_ratio), [float(v) for v in line.stack_gap]
    burst_ratio, burst = float(line.burst_ratio), [float(v) for v in line.burst_gap]
    kind = float(rng.random())
    reach_top = float(line.stack_offset)
    offset = (float(rng.uniform(-reach_top, reach_top)), float(rng.uniform(-reach_top, reach_top)))
    on_top = kind < stack_ratio and not on_side and not first
    if on_top:
        gap = float(rng.uniform(*stack))
    elif kind < stack_ratio + burst_ratio:
        gap = float(rng.uniform(*burst))
    else:
        short = stack_ratio * sum(stack) / 2.0 + burst_ratio * sum(burst) / 2.0
        cap = float(line.max_gap_ratio)
        mean = max(0.1, (float(line.mean_interval) - short) / max(1e-6, 1.0 - stack_ratio - burst_ratio))
        mean /= 1.0 - math.exp(-cap)  # 상한에서 자르면 평균이 줄어든다. 그만큼 키워 전체 평균을 맞춘다
        gap = min(float(rng.exponential(mean)), cap * mean)
    return Arrival(y, yaw, destination, color, gap, on_top, offset)


def generate_stream(cfg: Config, seed: int, count: int | None = None) -> tuple[list[BoxSpec], list[FeedItem]]:
    """들어올 박스들과 들어오는 시각. 같은 시드는 같은 흐름을 낸다.

    박스의 자세는 벨트에 놓이는 순간의 것이다. 크기(종류), 놓인 자세, 좌우 위치, 방향, 간격, 목적지, 색을 무작위로 뽑는다.
    크기는 `conveyor.box_types`가 있으면 그 종류 가운데 하나이고, 없으면 `boxes.size_range` 안에서 고르게 뽑는다.
    시각은 "이때부터 들어올 수 있다"는 뜻이다. 터널 안의 자리가 앞 박스와 겹치면 겹치지 않을 때까지 늦게 들어온다.
    """
    line = cfg.conveyor
    rng = np.random.default_rng([9001, int(seed)])
    scan = scan_enabled(cfg)
    face_rng = np.random.default_rng([9006, int(seed)])  # 바코드 면은 따로 뽑는다. 읽기를 켜든 끄든 나머지 흐름은 같다
    defects = defect_enabled(cfg)
    defect_rng = np.random.default_rng([9007, int(seed)])  # 불량도 따로 뽑는다. 켜든 끄든 나머지 흐름은 같다
    products = products_enabled(cfg)
    product_rng = np.random.default_rng([9011, int(seed)])  # 상품도 따로 뽑는다. 켜든 끄든 색을 빼면 나머지 흐름은 같다
    types = line.get("box_types")
    if types:
        names = list(types)
        weights = np.array([float(types[name].weight) for name in names])
        weights = weights / weights.sum()
    else:
        ranges = cfg.boxes.size_range
    specs, feed = [], []
    when = float(line.first_delay)
    for box_id in range(int(line.count if count is None else count)):
        if types:  # 정해진 종류 가운데 하나
            kind = names[int(rng.choice(len(names), p=weights))]
            size = tuple(float(v) for v in types[kind].size)
        else:  # 범위 안에서 고르게
            kind = ""
            size = tuple(float(rng.uniform(*r)) for r in (ranges.length, ranges.width, ranges.height))
        mass = float(rng.uniform(*cfg.boxes.mass_range))
        on_side = bool(rng.random() < float(line.on_side_ratio))
        arrival = draw_arrival(rng, cfg, size, on_side, first=box_id == 0)
        if box_id > 0:
            when += arrival.gap
        pos, quat = resting_pose(size, conveyor_spawn_x(cfg), arrival.y, arrival.yaw, on_side)
        defect, damage_face, damage_corner = draw_defect(defect_rng, cfg) if defects else ("", None, (1, 1))
        product = draw_product(product_rng, cfg, size) if products else None
        specs.append(BoxSpec(
            id=box_id, size=size, mass=mass, pos=pos, quat=quat,
            # 읽기를 따지지 않으면 놓였을 때 위를 향하는 면에 둔다. 따지면 여섯 면 가운데 하나다.
            barcode_face=draw_barcode_face(face_rng, cfg, on_side) if scan else ("side" if on_side else "top"),
            rgba=(*arrival.color, 1.0),
            damage_face=damage_face, damage_corner=damage_corner, product=product,
        ))
        feed.append(FeedItem(box_id, when, arrival.destination, arrival.on_top, arrival.offset, kind, defect, product))
    return specs, feed


class SimConveyor(Belt, Sorter):
    """벨트에 박스를 공급하고, 끝에서 떨어진 박스를 센다.

    `endless_seed`를 주면 `feed`를 쓰지 않고 끝없이 들어오게 한다. 이때 박스 번호는 들어온 순서(0, 1, 2, ...)이고,
    장면의 박스 몸체는 돌려 쓴다. 정해진 흐름에서는 박스 번호가 몸체 번호와 같다.
    몸체는 팔레트가 나가거나 수거함을 비울 때 돌아오므로, 팔레트 자리를 모두 합친 수보다 넉넉히 많아야 한다.
    """

    def __init__(self, world: SimWorld, feed: list[FeedItem], endless_seed: int | None = None):
        self.world = world
        self.endless = endless_seed is not None
        self.feed = [] if self.endless else sorted(feed, key=lambda item: item.time)
        self.line = world.cfg.conveyor
        self.started = float(world.data.time)
        (self.x_lo, self.x_hi), (self.y_lo, self.y_hi) = world.cfg.surface.x_range, world.cfg.surface.y_range
        self.destinations = {item.box_id: item.destination for item in self.feed}
        self.fed_at: dict[int, float] = {}  # 벨트에 놓인 시각 (박스 번호별)
        self.fell_at: dict[int, float] = {}  # 벨트나 팔레트 밖으로 떨어진 시각 (박스 번호별)
        self.exited: dict[int, float] = {}  # 그 가운데 벨트 끝으로 나간 시각. 정상품을 내보내는 라인에서는 출고다
        self.body_of: dict[int, int] = {i: i for i in world.box_ids}  # 박스 번호 → 장면의 몸체
        self.serial_of: dict[int, int] = {i: i for i in world.box_ids}  # 몸체 → 지금 그 몸체가 맡은 박스 번호
        self._rng = np.random.default_rng([9002, int(endless_seed)]) if self.endless else None
        self._next_time = float(self.line.first_delay)
        self._last_fed = 0.0
        self._base_speed = float(world.belt_speed)
        self._serial = 0
        self._next = 0
        self._count = 0
        self._pending: tuple | None = None  # 끝없는 흐름에서, 뽑아 놓고 자리가 나기를 기다리는 박스
        self.stacked_on: dict[int, int] = {}  # 겹쳐 떨어진 박스 번호 → 그 아래 박스 번호
        self.is_placed = None  # 몸체가 팔레트에 놓인 것으로 기록됐는지 알려 주는 함수. `make_line`이 넣는다
        self.scan = scan_enabled(world.cfg)  # 바코드를 읽어야 목적지를 안다
        self.read_at: dict[int, tuple[float, str]] = {}  # 박스 번호 → (읽힌 시각, 읽힌 곳: belt 또는 hand:<카메라>)
        self.defect = defect_enabled(world.cfg)  # 불량품이 섞여 들어온다
        self.defects: dict[int, str] = {item.box_id: item.defect for item in self.feed if item.defect}  # 박스 번호 → 불량의 종류(정답)
        self.defect_found: dict[int, tuple[float, str]] = {}  # 박스 번호 → (파손을 찾은 시각, 찾은 곳: belt 또는 hand:<카메라>)
        self.products: dict[int, int] = {item.box_id: item.product for item in self.feed if item.product is not None}  # 박스 번호 → 상품(정답)
        self.registers = False  # 신상품을 등록할 수 있는 라인인가. `make_line`이 정한다(평가에만 쓴다)
        self.database: ProductDatabase | None = None  # 상품 DB. `make_line`이 넣는다. 없으면 읽힌 바코드는 모두 아는 상품이다
        self._product_rng = np.random.default_rng([9012, int(endless_seed)]) if self.endless and products_enabled(world.cfg) else None
        self._defect_rng = np.random.default_rng([9008, int(endless_seed)]) if self.endless and self.defect else None
        self._off_since: dict[int, float] = {}
        plate = flip_plate(world.cfg)  # 뒤집기 받침. 이 위의 박스는 팔이 굴리는 중이다
        self.plate = None if plate is None else (plate[0], plate[1])
        # 몸체마다 놓이는 자세(바로, 옆으로)는 처음 정한 대로 둔다. 바코드 판이 위를 향하게 하려는 것이다.
        self._on_side = {i: abs(quat_to_mat(np.array(world.specs[i].quat))[2, 1]) > 0.5 for i in world.box_ids}
        for geom in world.damage_geom.values():  # 파손 자국은 파손된 박스가 들어올 때만 보이게 한다
            world.model.geom_group[geom] = HIDDEN_GROUP
        for item in self.feed:
            self._label(item.box_id, item.destination, item.defect)
        for box_id in world.box_ids:  # 들어오기 전까지는 치워 둔다
            world.remove_box(box_id)
        world.step_hooks.append(self._hook)

    # ---- Belt, Sorter ----
    def velocity(self) -> tuple[float, float]:
        """팔이 아는 벨트 속도. `speed_error`를 주면 실제 속도와 다르게 알려 준다(엔코더 오차의 흉내)."""
        return (float(self.world.belt_speed) * (1.0 + float(self.line.get("speed_error") or 0.0)), 0.0)

    def more_coming(self) -> bool:
        self._mark_fallen(self.now())  # 벨트 끝을 막 넘은 박스를 세지 않은 채로 "비었다"고 답하지 않게 한다
        if self.endless or self._next < len(self.feed) or self.on_belt():
            return True
        # 벨트 옆으로 나가 있는 박스는 잃은 것으로 셀 때까지 기다린다.
        return any(i not in self.world.removed and self.serial_of[i] not in self.fell_at for i in self._off_since)

    def set_speed_ratio(self, ratio: float) -> None:
        self.world.belt_speed = self._base_speed * float(np.clip(ratio, 0.05, 1.5))

    def destination(self, box_id: int) -> str | None:
        if box_id in self.defect_found:
            return DEFECT  # 겉면의 파손이 보였다. 바코드를 읽었든 아니든 불량 받침으로 간다
        if self.scan and box_id not in self.read_at:
            return None  # 아직 바코드를 읽지 못했다
        if self.database is not None and box_id in self.products and not self.database.knows(barcode_of(self.products[box_id])):
            return NEW_PRODUCT  # 읽은 바코드가 DB에 없다. 등록해야 목적지를 안다
        return self.destinations.get(box_id)

    def mark_defect(self, box_id: int, where: str, found_by_image: bool = False) -> None:
        """그 박스의 겉면에서 파손을 찾았다고 적는다.

        `found_by_image`가 참이면 영상 검사가 판단한 것이다. 정상 박스를 파손으로 잘못 본 것도 그대로 적는다.
        """
        if box_id in self.defect_found or box_id not in self.destinations:
            return
        if found_by_image or self.defects.get(box_id) == "item":
            self.defect_found[box_id] = (self.now(), where)

    def expected(self, box_id: int) -> str | None:
        """그 박스가 가야 할 곳(정답. 평가에만 쓴다): 겉면 파손은 불량 받침, 바코드 훼손은 예외 받침, 나머지는 목적지 팔레트.

        신상품을 등록할 수 없는 라인에서는 신상품도 예외 받침이 맞다.
        """
        kind = self.defects.get(box_id, "")
        if kind:
            return DEFECT if kind == "item" else EXCEPTION
        return EXCEPTION if self.is_new(box_id) and not self.registers else self.destinations.get(box_id)

    def is_new(self, box_id: int) -> bool:
        """처음에 DB에 없던 상품인가(정답)."""
        product = self.products.get(box_id)
        return product is not None and not product_catalog(self.world.cfg)[product].db

    def mark_read(self, box_id: int, where: str) -> None:
        """그 박스의 바코드가 읽혔다고 적는다. 모르는 번호(잘못 찾은 것)는 무시한다. 훼손된 바코드는 읽히지 않는다."""
        if self.defects.get(box_id) == "barcode":
            return
        if box_id in self.destinations and box_id not in self.read_at:
            self.read_at[box_id] = (self.now(), where)
            color = [float(v) for v in self.line.pallets[self.destinations[box_id]].color]
            self.world.model.geom_rgba[self.world.barcode_geom[self.body_of[box_id]], :3] = color  # 화면에 읽혔다는 표시

    # ---- 상태 ----
    def now(self) -> float:
        return float(self.world.data.time) - self.started

    def _over_belt(self, pos) -> bool:
        return self.y_lo - 0.01 <= pos[1] <= self.y_hi + 0.01

    def _fell(self, pos) -> bool:
        """벨트나 팔레트 아래로 떨어졌거나, 벨트 끝을 넘어갔는가(수거함 안에 서 있는 박스도 여기에 든다)."""
        return pos[2] < FALL_Z or (pos[0] > self.x_hi + END_MARGIN and pos[2] < CARRY_Z and self._over_belt(pos))

    def _strayed(self, body: int, pos, now: float) -> bool:
        """벨트 옆으로 밀려 나가 팔레트 같은 데 얹힌 채로 있는가. 팔이 놓은 박스는 아니어야 한다.

        팔이 팔레트에 내려놓고 기록하기까지 몇 초가 걸리므로, 그보다 오래 그 상태일 때만 그렇다고 본다.
        """
        off = not self._over_belt(pos) and pos[2] < CARRY_Z and not (self.is_placed is not None and self.is_placed(body))
        if not off:
            self._off_since.pop(body, None)
            return False
        return now - self._off_since.setdefault(body, now) > (PLATE_TIME if self.on_plate(pos) else STRAY_TIME)

    def on_plate(self, pos) -> bool:
        """박스 중심이 뒤집기 받침 위에 있는가(들려 있는 박스는 아니다)."""
        if self.plate is None:
            return False
        (x_lo, x_hi), (y_lo, y_hi) = self.plate
        return x_lo - 0.01 <= pos[0] <= x_hi + 0.01 and y_lo - 0.005 <= pos[1] <= y_hi + 0.01 and FALL_Z <= pos[2] < CARRY_Z

    def on_belt(self) -> list[int]:
        """벨트가 실어 가고 있는 박스. 끝에 걸쳐 아직 떨어지지 않은 박스도 든다."""
        world = self.world
        found = []
        for box_id in world.active_boxes():
            pos = world.box_pos(box_id)
            if self.serial_of[box_id] not in self.fell_at and self._over_belt(pos) and pos[0] <= self.x_hi + END_MARGIN and FALL_Z <= pos[2] < CARRY_Z:
                found.append(box_id)
        return found

    def _label(self, body: int, destination: str, defect: str = "") -> None:
        """바코드 판을 목적지 색으로 칠한다. 화면에서 어디로 갈 박스인지 보이게 하려는 것이다.

        바코드를 읽어야 목적지를 아는 설정에서는 읽히기 전까지 흰색으로 둔다(`mark_read`가 칠한다).
        훼손된 바코드는 어둡게 칠하고, 겉면이 파손된 박스는 파손 자국을 보이게 한다.
        """
        color = UNREAD_COLOR if self.scan else [float(v) for v in self.line.pallets[destination].color]
        if defect == "barcode":
            color = DAMAGED_BARCODE_COLOR
        self.world.model.geom_rgba[self.world.barcode_geom[body], :3] = color
        mark = self.world.damage_geom.get(body)
        if mark is not None:
            self.world.model.geom_group[mark] = 0 if defect == "item" else HIDDEN_GROUP

    def _spawn_clear(self, body: int, pos, quat) -> bool:
        """그 자세로 놓아도 벨트 위의 다른 박스와 겹치지 않는가."""
        world = self.world
        margin = float(self.line.spawn_margin)
        center, half, yaw = footprint(world.specs[body].size, pos, quat_to_mat(np.array(quat, dtype=float)))
        for other in self.on_belt():
            c2, h2, yaw2 = footprint(world.specs[other].size, world.box_pos(other), world.box_rot(other))
            if other != body and rects_overlap(center, half, yaw, c2, h2, yaw2, margin):
                return False
        return True

    def _stack_pose(self, body: int, quat, offset) -> tuple | None:
        """터널 안에 있는 가장 최근 박스 위에 겹쳐 떨어뜨릴 자세. 그럴 박스가 없거나 너무 높아지면 None."""
        world, line = self.world, self.line
        hidden = conveyor_tunnel_x(world.cfg)[1] - 0.010
        riding = self.on_belt()
        bases = [i for i in riding if world.box_pos(i)[0] <= hidden]
        if not bases:
            return None
        base = min(bases, key=lambda i: world.box_pos(i)[0])
        base_pos, base_rot = world.box_pos(base), world.box_rot(base)
        up = int(np.argmax(np.abs(base_rot[2, :])))
        if abs(base_rot[2, up]) < 0.98:
            return None  # 아래 박스가 기울어 있다
        for other in riding:  # 이미 다른 박스가 얹혀 있으면 더 쌓지 않는다
            pos = world.box_pos(other)
            if other != base and pos[2] > base_pos[2] + 0.008 and np.linalg.norm(pos[:2] - base_pos[:2]) < 0.08:
                return None
        base_top = float(base_pos[2]) + world.specs[base].size[up] / 2.0
        height = world.specs[body].size[2]
        if base_top + height > float(line.stack_max_height):
            return None
        # 벨트 밖으로 떨어지지 않게 좌우를 벨트 안으로 당긴다(실제 벨트의 옆 가드에 해당).
        size = world.specs[body].size
        yaw = 2.0 * math.atan2(quat[3], quat[0])
        room = (self.y_hi - self.y_lo) / 2.0 - float(line.edge_margin) - support_extent((size[0] / 2.0, size[1] / 2.0), yaw, np.array([0.0, 1.0]))
        center_y = (self.y_lo + self.y_hi) / 2.0
        y = center_y + float(np.clip(float(base_pos[1]) + offset[1] - center_y, -max(0.0, room), max(0.0, room)))
        back = self.x_lo + float(line.edge_margin) + support_extent((size[0] / 2.0, size[1] / 2.0), yaw, np.array([1.0, 0.0]))
        pos = (max(back, float(base_pos[0]) + offset[0]), y, base_top + float(line.stack_drop) + height / 2.0)
        # 아래 박스 옆에 더 높은 박스가 있어 떨어질 자리와 겹치면 겹쳐 놓지 않는다(물리 계산이 튄다).
        center, half, _ = footprint(size, pos, quat_to_mat(np.array(quat, dtype=float)))
        bottom = pos[2] - height / 2.0
        for other in riding:
            if other == base:
                continue
            o_pos, o_rot = world.box_pos(other), world.box_rot(other)
            c2, h2, yaw2 = footprint(world.specs[other].size, o_pos, o_rot)
            o_top = float(o_pos[2]) + world.specs[other].size[int(np.argmax(np.abs(o_rot[2, :])))] / 2.0
            if o_top > bottom - 0.002 and rects_overlap(center, half, yaw, c2, h2, yaw2, float(line.spawn_margin)):
                return None
        return pos, quat, base

    def _release(self, body: int, pos, quat, on_top: bool, offset) -> bool:
        """박스를 벨트에 놓는다. 겹쳐 떨어질 박스는 앞 박스 위에, 아니면 제자리에 놓는다. 자리가 없으면 False."""
        world = self.world
        pose = self._stack_pose(body, quat, offset) if on_top else None
        if pose is None:
            pose = (pos, quat, None)
            if not self._spawn_clear(body, pos, quat):
                return False
        world.put_box(body, pose[0], pose[1], (world.belt_speed, 0.0, 0.0))
        self._stack_base = None if pose[2] is None else self.serial_of[pose[2]]  # 번호는 부른 쪽이 매긴 뒤에 적는다
        return True

    def _hook(self, world: SimWorld) -> None:
        self._count += 1
        if self._count % 10:
            return
        now = self.now()
        # 공급: 시각이 됐고 놓을 자리가 비어 있으면 벨트 속도로 움직이는 채로 놓는다.
        if self.endless:
            self._feed_endless(now)
        elif self._next < len(self.feed) and now >= self.feed[self._next].time:
            item = self.feed[self._next]
            spec = world.specs[item.box_id]
            if self._release(item.box_id, spec.pos, spec.quat, item.on_top, item.offset):
                self.fed_at[item.box_id] = now
                if self._stack_base is not None:
                    self.stacked_on[item.box_id] = self._stack_base
                self._next += 1
        self._mark_fallen(now)
        for box_id in world.active_boxes():  # 떨어진 박스는 잠시 뒤 치운다
            fell = self.fell_at.get(self.serial_of[box_id])
            if fell is not None and now - fell > float(self.line.linger):
                world.remove_box(box_id)

    def _feed_endless(self, now: float) -> None:
        """치워 둔 몸체 하나를 새 박스로 내보낸다. 좌우 위치, 방향, 목적지, 색, 다음 간격을 새로 뽑는다."""
        world = self.world
        if self._pending is None:  # 다음 박스를 미리 뽑아 둔다. 앞 박스와의 간격이 여기서 정해진다
            free = [i for i in world.box_ids if i in world.removed]
            if not free:
                return  # 돌려 쓸 몸체가 없다. 팔레트가 나가거나 수거함이 비면 다시 들어온다
            body = free[int(self._rng.integers(0, len(free)))]  # 크기가 제각각인 몸체 가운데 아무거나
            first = self._serial == 0
            arrival = draw_arrival(self._rng, world.cfg, world.specs[body].size, self._on_side[body], first)
            self._pending = (body, arrival)
            if not first:
                self._next_time = self._last_fed + arrival.gap
        if now < self._next_time:
            return
        body, arrival = self._pending
        if body not in world.removed:  # 그사이 다른 데서 쓰였다(일어나지 않아야 한다). 다시 뽑는다
            self._pending = None
            return
        pos, quat = resting_pose(world.specs[body].size, conveyor_spawn_x(world.cfg), arrival.y, arrival.yaw, self._on_side[body])
        if not self._release(body, pos, quat, arrival.on_top, arrival.offset):
            return  # 터널 안에 자리가 날 때까지 기다린다
        serial, self._serial = self._serial, self._serial + 1
        self.body_of[serial], self.serial_of[body] = body, serial
        self.destinations[serial] = arrival.destination
        if self._product_rng is not None:
            self.products[serial] = draw_product(self._product_rng, world.cfg, world.specs[body].size)
            world.model.geom_matid[world.box_geom[body]] = world.model.material(product_skin(self.products[serial])).id
        else:
            world.model.geom_rgba[world.box_geom[body], :3] = arrival.color
        defect = draw_defect(self._defect_rng, world.cfg)[0] if self._defect_rng is not None else ""
        if defect:
            self.defects[serial] = defect
        self._label(body, arrival.destination, defect)
        self.fed_at[serial] = now
        if self._stack_base is not None:
            self.stacked_on[serial] = self._stack_base
        self._last_fed = now
        self._pending = None

    def _mark_fallen(self, now: float) -> None:
        for box_id in self.world.active_boxes():
            serial = self.serial_of[box_id]
            pos = self.world.box_pos(box_id)
            if serial not in self.fell_at and (self._fell(pos) or self._strayed(box_id, pos, now)):
                self.fell_at[serial] = now
                if pos[0] > self.x_hi and self._over_belt(pos):
                    self.exited[serial] = now


class SerialPerception(Perception):
    """끝없는 흐름에서 인지 결과의 박스 id를 몸체 번호에서 박스 번호로 바꾼다."""

    def __init__(self, inner: Perception, conveyor: SimConveyor):
        self.inner, self.conveyor = inner, conveyor

    def observe(self) -> Observation:
        obs = self.inner.observe()
        serial_of = self.conveyor.serial_of
        return replace(obs, boxes=tuple(replace(box, id=serial_of[box.id]) for box in obs.boxes))


def patch_view(world: SimWorld, body: int, geom: int, face: str, center, camera: str, camera_pos, min_cos: float, min_pixels: int) -> tuple[float, float]:
    """박스의 한 면에 붙은 판(바코드 판, 파손 자국)이 그 카메라에 보이는 비율과, 그 면이 카메라를 마주 보는 정도.

    보이는 비율은 판이 보이는 픽셀 수를 그 박스만 있을 때의 픽셀 수로 나눈 값이다(다른 것이 가린 만큼 준다).
    마주 보는 정도는 면의 법선과 카메라 쪽 방향의 cos다. 비스듬히 보거나, 너무 작게 보이거나, 영상 가장자리에 걸려 잘리면 0이다.
    """
    normal = world.box_rot(body) @ np.array(BARCODE_AXES[face])
    toward = np.asarray(camera_pos, dtype=float) - np.asarray(center, dtype=float)
    facing = float(normal @ toward / np.linalg.norm(toward))
    if facing < min_cos:
        return 0.0, facing
    alone = world.render_solo_geom_ids(camera, body) == geom
    solo = int(alone.sum())
    if solo < min_pixels or alone[0].any() or alone[-1].any() or alone[:, 0].any() or alone[:, -1].any():
        return 0.0, facing
    return int((world.render_geom_ids(camera) == geom).sum()) / solo, facing


class DamageSpotter:
    """카메라에 보인 면의 파손 자국을 찾는다(파손 검사의 흉내).

    자국이 있는 면이 카메라를 마주 보고 자국이 정해진 비율 넘게 보이면 찾은 것으로 본다. 손가락이나 다른 박스가 가리면 못 찾는다.
    판정의 오류(없는 파손을 찾거나, 보이는 파손을 놓치는 것)는 넣지 않았다.
    """

    def __init__(self, world: SimWorld, conveyor: SimConveyor, defect: Config):
        self.world, self.conveyor = world, conveyor
        self.min_visible = float(defect.min_visible)
        self.min_cos = math.cos(math.radians(float(defect.max_angle)))
        self.min_pixels = int(defect.min_pixels)

    def look(self, box_id: int, camera: str, camera_pos, where: str) -> bool:
        """그 카메라로 박스를 본다. 파손을 찾았으면(전에 찾은 것 포함) 참."""
        conveyor, world = self.conveyor, self.world
        if box_id in conveyor.defect_found:
            return True
        if conveyor.defects.get(box_id) != "item":
            return False
        body = conveyor.body_of[box_id]
        geom = world.damage_geom.get(body)
        if geom is None or body in world.removed:
            return False
        ratio, _ = patch_view(
            world, body, geom, world.specs[body].damage_face, world.data.geom_xpos[geom], camera, camera_pos, self.min_cos, self.min_pixels
        )
        if ratio >= self.min_visible:
            conveyor.mark_defect(box_id, where)
            return True
        return False


class ScanningPerception(Perception):
    """상단 판독 카메라의 흉내: 인지 결과에서 바코드 면이 위로 보이는 박스는 그때 읽힌 것으로 적는다.

    "위로 보인다"는 인지가 판단한 것이다(바코드 면이 위를 향하고, 판이 정해진 비율 넘게 보인다).
    박스를 못 찾은 장면에서는 읽히지 않는다. 디코딩이 실패하는 경우는 넣지 않았다.
    `spotter`를 주면 같은 카메라로 위를 향한 면의 파손도 찾는다.
    """

    def __init__(self, inner: Perception, conveyor: SimConveyor, spotter: "DamageSpotter | ImageDamageSpotter | None" = None):
        self.inner, self.conveyor, self.spotter = inner, conveyor, spotter

    @property
    def counts(self) -> dict:
        """안쪽 인지가 센 오차의 수(오차를 켰을 때만 있다)."""
        return getattr(self.inner, "counts", {})

    def observe(self) -> Observation:
        obs = self.inner.observe()
        camera = self.conveyor.world.camera
        for box in obs.boxes:
            if self.conveyor.scan and box.barcode_face == BarcodeFace.TOP:
                self.conveyor.mark_read(box.id, "belt")
            if self.spotter is not None:
                self.spotter.look(box.id, camera.name, camera.position, "belt")
        return obs


class SimHandScanner(HandScanner):
    """판독 자리의 카메라들. 팔이 든 박스의 바코드 판이 카메라에 충분히 보이면 읽힌 것으로 본다.

    카메라마다 장면을 그려, 바코드 판이 보이는 픽셀 수를 그 박스만 있을 때의 픽셀 수로 나눈다(손가락이 가린 만큼 준다).
    바코드 면이 카메라를 비스듬히 보면 읽지 못한다. 디코딩은 하지 않는다.
    """

    MIN_PIXELS = 200  # 판이 이보다 작게 보이면 읽지 못한다

    def __init__(self, world: SimWorld, conveyor: SimConveyor, station: Config, spotter: "DamageSpotter | ImageDamageSpotter | None" = None, where: str = "hand"):
        self.world, self.conveyor, self.spotter = world, conveyor, spotter
        self.where = where  # 읽힌 곳의 이름: hand(판독 자리) 또는 plate(뒤집기 받침)
        self.min_visible = float(station.min_visible)
        self.min_cos = math.cos(math.radians(float(station.max_angle)))
        self.cameras = {name: np.array([float(v) for v in cam.position]) for name, cam in station.cameras.items()}
        self.checks: list[dict] = []  # 읽으려 한 기록(확인용)

    def visible(self, body: int, camera: str) -> tuple[float, float]:
        """그 카메라에 바코드 판이 보이는 비율과, 판이 카메라를 마주 보는 정도(법선과 카메라 쪽 방향의 cos)."""
        world = self.world
        face = world.specs[body].barcode_face
        normal = world.box_rot(body) @ np.array(BARCODE_AXES[face])
        axis = int(np.argmax(np.abs(BARCODE_AXES[face])))
        center = world.box_pos(body) + normal * world.specs[body].size[axis] / 2.0
        return patch_view(
            world, body, world.barcode_geom[body], face, center, scan_camera_name(camera), self.cameras[camera], self.min_cos, self.MIN_PIXELS
        )

    def read(self, box_id: int) -> bool:
        body = self.conveyor.body_of.get(box_id)
        if body is None or box_id not in self.conveyor.destinations:
            return False
        if box_id not in self.conveyor.read_at:
            for camera in self.cameras:
                ratio, facing = self.visible(body, camera)
                self.checks.append({"box": box_id, "camera": camera, "visible": round(ratio, 3), "facing": round(facing, 3)})
                if ratio >= self.min_visible:
                    self.conveyor.mark_read(box_id, f"{self.where}:{camera}")
                    if box_id in self.conveyor.read_at:  # 훼손된 바코드는 보여도 읽히지 않는다
                        break
        if self.spotter is not None:  # 같은 카메라들로 보이는 면의 파손도 찾는다(영상 검사는 바코드로 상품을 알아야 하므로 읽은 뒤에 본다)
            for camera, position in self.cameras.items():
                if self.spotter.look(box_id, scan_camera_name(camera), position, f"{self.where}:{camera}"):
                    break
        return box_id in self.conveyor.read_at


class SimFlipStation(FlipStation):
    """뒤집기 받침을 보는 카메라들. 받침 위의 박스를 정답 자세로 알려 주고, 바코드 판이 보이면 읽힌 것으로 적는다.

    읽는 기준은 판독 자리의 카메라(`SimHandScanner`)와 같다. 손가락이나 팔이 가린 만큼 덜 보인다.
    인지 오차(`conveyor.perception_error`)는 받침 위의 박스에는 씌우지 않는다.
    """

    def __init__(self, world: SimWorld, conveyor: SimConveyor, spotter: "DamageSpotter | ImageDamageSpotter | None" = None):
        self.world, self.conveyor, self.spotter = world, conveyor, spotter
        self._describe = GroundTruthPerception(world)._describe
        self._nothing = HeightMap(points=np.zeros((0, 3)), owner=np.zeros(0, dtype=int))
        self.scanner = SimHandScanner(world, conveyor, world.cfg.conveyor.scan.flip, spotter, "plate")
        self._faces: dict[int, set[str]] = {}  # 박스 번호 → 카메라가 마주 본 면들

    def read(self, box_id: int) -> bool:
        return self.scanner.read(box_id)

    def seen_all(self, box_id: int) -> bool:
        return len(self._faces.get(box_id, ())) == len(BARCODE_AXES)

    def _note_faces(self, serial: int, body: int) -> None:
        """받침에 놓인 박스의 어느 면을 카메라가 보았는지 적는다(자세로 따진다. 바코드가 어느 면에 있는지는 쓰지 않는다)."""
        world, seen = self.world, self._faces.setdefault(serial, set())
        half = np.array(world.specs[body].size) / 2.0
        for face, axis in BARCODE_AXES.items():
            normal = world.box_rot(body) @ np.array(axis)
            center = world.box_pos(body) + normal * float(half @ np.abs(axis))
            for position in self.scanner.cameras.values():
                toward = position - center
                if float(normal @ toward / np.linalg.norm(toward)) >= self.scanner.min_cos:
                    seen.add(face)

    def look(self) -> tuple[BoxObservation, ...]:
        world, conveyor = self.world, self.conveyor
        camera = world.camera
        frame, geom_ids = camera.capture_with_geoms()
        found = []
        for body in world.active_boxes():
            if not conveyor.on_plate(world.box_pos(body)):
                continue
            solo_ids = world.render_solo_geom_ids(camera.name, body)
            solo = int((solo_ids >= 0).sum())
            solo_barcode = int((solo_ids == world.barcode_geom[body]).sum())
            occlusion = 1.0 - int((frame.segmentation == body).sum()) / solo if solo > 0 else 1.0
            ratio = int((geom_ids == world.barcode_geom[body]).sum()) / solo_barcode if solo_barcode > 0 else 0.0
            serial = conveyor.serial_of[body]
            box = replace(self._describe(body, max(0.0, occlusion), ratio, False, self._nothing), id=serial)
            if conveyor.scan:
                self.scanner.read(serial)
            self._note_faces(serial, body)
            found.append(box)
        return tuple(found)


class SerialGraspMonitor(GraspMonitor):
    """끝없는 흐름에서 들린 박스의 id를 몸체 번호에서 박스 번호로 바꾼다."""

    def __init__(self, inner: GraspMonitor, conveyor: SimConveyor):
        self.inner, self.conveyor = inner, conveyor

    def mark(self) -> None:
        self.inner.mark()

    def raised(self, min_rise: float) -> tuple[int, ...]:
        return tuple(self.conveyor.serial_of[i] for i in self.inner.raised(min_rise))


class SimPalletStation(PalletStation):
    """목적지별 팔레트. 박스의 정답 자세로 놓인 자리를 판정한다.

    `body_of`는 박스 번호를 장면의 몸체 번호로 바꾸는 표다. 없으면 둘이 같다고 본다.
    """

    def __init__(self, world: SimWorld, body_of: dict[int, int] | None = None):
        self.world = world
        self.body_of = body_of
        line = world.cfg.conveyor
        self.max_position = float(line.tolerance.position)
        self.max_yaw = math.radians(float(line.tolerance.yaw))
        self.slots: dict[str, list[PalletSlot]] = {}
        pallets = active_pallets(world.cfg)
        self.ship = {name for name, pallet in pallets.items() if pallet.get("ship")}  # 벨트 끝으로 내보내는 목적지
        self.ship_horizon = 3.0  # 다시 놓을 자리를 고를 때, 벨트 위의 박스가 이 시간(초) 동안 지나갈 자리까지 피한다
        # 벨트에 다시 놓을 때는 바닥이 벨트에 닿기 전에(이만큼 위에서) 놓는다. 쥔 채로 움직이는 벨트에 닿으면
        # 바닥만 끌려가 박스가 돌거나 기운다
        self.ship_drop = 0.008
        for name, pallet in pallets.items():
            yaw = math.radians(float(pallet.yaw))
            self.slots[name] = [
                PalletSlot(name, index, PlaceTarget((float(x), float(y)), yaw)) for index, (x, y) in enumerate(pallet.slots)
            ]
        pad = line.scan.get("exception") if scan_enabled(world.cfg) else None
        if pad:  # 끝내 읽지 못한 박스를 두는 자리. 다음에 쓸 때 사람이 치웠다고 본다
            self.slots[EXCEPTION] = [PalletSlot(EXCEPTION, 0, PlaceTarget((float(pad.center[0]), float(pad.center[1])), math.radians(float(pad.yaw))))]
        tray = line.defect.get("tray") if defect_enabled(world.cfg) else None
        if tray:  # 겉면이 파손된 박스를 두는 자리. 예외 받침처럼 다음에 쓸 때 사람이 치웠다고 본다
            self.slots[DEFECT] = [PalletSlot(DEFECT, 0, PlaceTarget((float(tray.center[0]), float(tray.center[1])), math.radians(float(tray.yaw))))]
        self.filled: dict[str, dict[int, int]] = {name: {} for name in self.slots}  # 자리 번호 → 박스
        self.shipped: dict[str, int] = {name: 0 for name in self.slots if name not in (EXCEPTION, DEFECT) and name not in self.ship}  # 바꿔 나간 팔레트에 실린 박스 수
        self.exchanges = 0
        self.exceptions_cleared = 0  # 예외 받침에서 치운 박스 수
        self.defects_cleared = 0  # 불량 받침에서 치운 박스 수

    def ships(self, destination: str | None) -> bool:
        return destination in self.ship

    def _free_spot(self, destination: str) -> PalletSlot:
        """벨트 위에 다시 놓을 자리 가운데, 벨트 위의 다른 박스와 앞으로 `ship_horizon`초 동안 가장 멀리 떨어지는 곳.

        상단 카메라가 벨트를 본다고 보고 박스의 자리를 정답으로 쓴다. 들려 있는 박스(놓으려는 박스)는 뺀다.
        거리는 두 박스의 바닥을 감싸는 원 사이의 틈으로 잰다. 놓을 박스는 가장 큰 박스로 본다.
        """
        world = self.world
        speed = float(world.belt_speed)
        others = []
        for i in world.active_boxes():
            pos = world.box_pos(i)
            if FALL_Z < pos[2] < CARRY_Z:
                size = world.specs[i].size
                others.append((pos, 0.5 * math.hypot(max(size), sorted(size)[1])))
        mine = max((0.5 * math.hypot(max(spec.size), sorted(spec.size)[1]) for spec in world.specs.values()), default=0.045)
        times = np.linspace(0.0, self.ship_horizon, 7)

        def clearance(slot: PalletSlot) -> float:
            center = np.array(slot.target.center)
            gaps = [float(np.min(np.hypot(pos[0] + speed * times - center[0], pos[1] - center[1]))) - radius - mine for pos, radius in others]
            return min(gaps, default=1.0)

        best = max(self.slots[destination], key=clearance)
        return replace(best, target=replace(best.target, surface_height=best.target.surface_height + self.ship_drop))

    def next_slot(self, destination: str) -> PalletSlot | None:
        slots = self.slots.get(destination)
        if slots is None:
            return None
        if destination in self.ship:
            return self._free_spot(destination)
        filled = self.filled[destination]
        if len(filled) >= len(slots):  # 가득 찼다. 새 팔레트로 바꾼다
            for box_id in filled.values():
                if box_id not in self.world.removed:
                    self.world.remove_box(box_id)
            if destination == EXCEPTION:  # 예외 받침을 비우는 것은 팔레트 교체로 세지 않는다
                self.exceptions_cleared += len(filled)
            elif destination == DEFECT:
                self.defects_cleared += len(filled)
            else:
                self.shipped[destination] += len(filled)
                self.exchanges += 1
            filled.clear()
        return next(slot for slot in slots if slot.index not in filled)

    def _body(self, box_id: int) -> int:
        return box_id if self.body_of is None else self.body_of[box_id]

    def judge(self, box_id: int, slot: PalletSlot) -> PlacementJudgement:
        world = self.world
        box_id = self._body(box_id)
        pos, rot = world.box_pos(box_id), world.box_rot(box_id)
        up_axis = int(np.argmax(np.abs(rot[2, :])))
        tilt = math.acos(float(np.clip(abs(rot[2, up_axis]), 0.0, 1.0)))
        position_error = float(np.linalg.norm(pos[:2] - np.array(slot.target.center)))
        # 방향은 바닥에 닿은 면의 변으로 잰다(인지가 박스의 방향을 정하는 방식과 같다). 세워져 놓인 박스는 길이 축이
        # 위를 향하므로 길이 축으로는 잴 수 없다. 바닥에 닿은 면이 정사각형이면 90° 돌아가도 같은 자세다.
        _, half, lying_yaw = footprint(world.specs[box_id].size, pos, rot)
        period = math.pi / 2.0 if abs(half[0] - half[1]) < 0.0005 else math.pi
        yaw_error = abs(angle_diff(lying_yaw, slot.target.yaw, period))
        problems = []
        if pos[2] < FALL_Z or tilt > math.radians(15.0):
            problems.append("normal")
        if slot.destination in self.ship:  # 벨트에 다시 놓았다. 벨트가 실어 가므로 자리는 따지지 않는다
            return PlacementJudgement(not problems, tilt, position_error, yaw_error, ",".join(problems))
        if position_error > self.max_position:
            problems.append("position")
        if yaw_error > self.max_yaw:
            problems.append("yaw")
        return PlacementJudgement(not problems, tilt, position_error, yaw_error, ",".join(problems))

    def commit(self, slot: PalletSlot, box_id: int) -> None:
        if slot.destination in self.ship:
            return  # 벨트가 실어 간다. 자리를 채우지 않는다
        self.filled[slot.destination][slot.index] = self._body(box_id)  # 팔레트를 바꿀 때 치울 몸체

    def on_pallets(self) -> int:
        return sum(len(filled) for filled in self.filled.values())


def make_line(
    world: SimWorld, feed: list[FeedItem], endless_seed: int | None = None, seed: int = 0, arm: str = "arm1",
) -> tuple[LineCell, SimConveyor, SimPalletStation]:
    """시뮬레이션 세계를 컨베이어 라인의 작업 논리가 쓰는 `LineCell`로 묶는다.

    `endless_seed`를 주면 `feed` 대신 박스가 끝없이 들어온다(장면의 박스 몸체를 돌려 쓴다).
    설정에 인지 오차(`conveyor.perception_error`)가 켜져 있으면 인지 결과에 오차를 씌운다. `seed`는 그 오차의 시드다.
    `arm`은 집고 들어 보이는 팔이다(두 팔 라인에서는 하류의 arm2).
    """
    conveyor = SimConveyor(world, feed, endless_seed)
    perception: Perception = GroundTruthPerception(world)
    monitor: GraspMonitor = SimGraspMonitor(world, arm if len(world.arms) > 1 else None)
    pallets = SimPalletStation(world, conveyor.body_of if conveyor.endless else None)
    conveyor.is_placed = lambda body: any(body in filled.values() for filled in pallets.filled.values())
    if conveyor.endless:
        perception, monitor = SerialPerception(perception, conveyor), SerialGraspMonitor(monitor, conveyor)
    errors = ErrorParams.from_config(world.cfg)
    if errors is not None:
        types = [spec.size for spec in (world.cfg.conveyor.get("box_types") or {}).values()]
        perception = NoisyPerception(perception, errors, seed, types)
    scanner, station, flip = None, None, None
    flipping = flip_plate(world.cfg) is not None  # 위에서 읽히지 않는 박스를 뒤집기 받침에서 굴려 읽는다(판독 자리는 쓰지 않는다)
    # 불량품이 섞여 들어오면 카메라에 보이는 면의 파손을 찾는다(벨트 위에서는 상단 카메라로, 들어 보일 때는 판독 카메라로).
    spotter = None
    if conveyor.defect:
        image_check = str(world.cfg.conveyor.defect.get("check") or "visible") == "image" and products_enabled(world.cfg)
        spotter = ImageDamageSpotter(world, conveyor, seed) if image_check else DamageSpotter(world, conveyor, world.cfg.conveyor.defect)
    if spotter is not None and not conveyor.scan:
        perception = ScanningPerception(perception, conveyor, spotter)
    if conveyor.scan:  # 바코드를 읽어야 목적지를 안다: 벨트 위에서는 상단 카메라로, 안 읽히면 팔이 판독 자리에 들어 보여서
        perception = ScanningPerception(perception, conveyor, spotter)
        station_cfg = world.cfg.conveyor.scan.get("station")
        if flipping:
            flip = SimFlipStation(world, conveyor, spotter)
        elif station_cfg:
            scanner = SimHandScanner(world, conveyor, station_cfg, spotter)
            station = ShowStation(
                center=(float(station_cfg.center[0]), float(station_cfg.center[1])),
                yaws=tuple(math.radians(float(v)) for v in station_cfg.yaws),
                dwell=float(station_cfg.dwell),
            )
    desk = None
    if products_enabled(world.cfg):
        conveyor.database = make_database(world.cfg)
        conveyor.registers = (scanner is not None or flip is not None) and bool(world.cfg.conveyor.products.register)
        reader = scanner if scanner is not None else flip.scanner if flip is not None else None
        cameras = tuple(reader.cameras) if reader is not None else ()
        desk = SimProductDesk(world, conveyor, conveyor.database, cameras, int(world.cfg.conveyor.products.min_photos))
    driver = make_driver(world, arm)  # 한 팔이 밀기와 집기를 모두 한다. 구동기를 함께 쓴다
    picker = (FlippingPicker if flip is not None else TrackingPicker)(driver, world.clock, world.cfg, monitor, shared_gripper())
    pusher = TrackingPusher(driver, world.clock, world.cfg)
    cell = LineCell(
        clock=world.clock, perception=perception, belt=conveyor, sorter=conveyor, pallets=pallets, picker=picker, pusher=pusher,
        scanner=scanner, station=station, flip=flip, flipper=picker if flip is not None else None, products=desk,
    )
    return cell, conveyor, pallets


def is_dual(cfg) -> bool:
    """두 팔 라인의 설정인가(Arm 1이 떼어 놓고 Arm 2가 읽는다)."""
    return bool(cfg.conveyor.get("dual")) and bool(cfg.arms.get("arm2"))


def make_dual_line(
    world: SimWorld, feed: list[FeedItem], endless_seed: int | None = None, seed: int = 0,
) -> tuple[LineCell, LineCell, SimConveyor, SimPalletStation]:
    """두 팔 라인: (Arm 1의 셀, Arm 2의 셀, 벨트, 팔레트). 두 셀은 벨트, 인지, 판정을 함께 쓰고 팔만 다르다."""
    cell2, conveyor, pallets = make_line(world, feed, endless_seed, seed, arm="arm2")
    monitor: GraspMonitor = SimGraspMonitor(world, "arm1")
    if conveyor.endless:
        monitor = SerialGraspMonitor(monitor, conveyor)
    driver = make_driver(world, "arm1")
    cell1 = LineCell(
        clock=world.clock, perception=cell2.perception, belt=conveyor, sorter=conveyor, pallets=pallets,
        picker=TrackingPicker(driver, world.clock, world.cfg, monitor, shared_gripper()), pusher=TrackingPusher(driver, world.clock, world.cfg),
    )
    return cell1, cell2, conveyor, pallets


def run_dual(world: SimWorld, cell1: LineCell, cell2: LineCell, on_event=None, policy=None):
    """두 팔을 함께 돌린다(`Lockstep`). (Arm 2의 LineResult, Arm 1의 SingulateResult)를 돌려준다.

    Arm 2가 끝나면(들어올 박스가 없고 벨트가 비었다) Arm 1도 멈춘다. Arm 1이 박스를 들고 있는 동안은 Arm 2가 끝내지 않는다.
    """
    from .conveyor_task import LineParams, SingulateParams, run_line, run_singulator  # noqa: PLC0415

    cfg = world.cfg
    finished, busy = [False], [False]

    def arm2():
        try:
            return run_line(cell2, LineParams.from_config(cfg), on_event, others_busy=lambda: busy[0])
        finally:
            finished[0] = True

    def arm1():
        return run_singulator(cell1, SingulateParams.from_config(cfg), lambda: finished[0], on_event, policy, busy)

    result1, result2 = Lockstep(world).run([arm1, arm2])
    return result2, result1
