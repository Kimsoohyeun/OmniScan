"""상자 계획 자세와 공정 확인용 관측을 따로 보관한다. 거리와 깊이 단위는 mm다."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import hypot
from typing import Literal

import cv2
import numpy as np

from cell_logic import Box
from cell_port import Check, Verdict

MATCH_MM = 35.0  # 기존 상부 인지 추적의 기본 대응 거리. 실측 필요.
TOUCH_MM = 55.0  # 밀거나 쓰러진 상자의 추가 위치 불확실성. 실측 필요.
MISS_COST = 0.25  # 대응 한계 거리의 후보도 미검출보다 이만큼 우선한다. 실측 필요.
WRONG_BOX_COST = 0.2  # 목표 대신 같은 종류 이웃을 옮겼다는 설명. 근소한 차이는 헷갈림으로 남긴다.
STALL_COST = 0.5  # 명령 오차 밖의 정지는 관측 대응이 더 잘 설명할 때만 채택한다.
AMBIGUITY_COST = 0.45  # 무차원 대응 비용 차이. 쌓인 상자가 무너지는 경우를 포함한다. 실측 필요.
POSITION_MM = 8.0  # 정지 후 중심점 차이 허용값. 실측 필요.
DIMENSION_MM = 5.0  # 윗면 치수 차이 허용값. 실측 필요.
FLAT_RAD = np.deg2rad(3)  # 이보다 덜 기울었으면 바닥의 한 높이로 받침을 비교한다.
YAW_RAD = np.deg2rad(12)  # 놓기·이웃 확인에서 긴 변의 방향 허용값. 실측 필요.
DEPTH_MM = 12.0  # 600 mm 합성 깊이의 한 장 표준편차는 약 2.2 mm. 실측 필요.
SUPPORT_MM = 4.0  # 드러난 받침면과 상자 바닥의 허용 차이. 윗면 높이 오차 0.5 mm와 받침 틈 1~2 mm보다 크고 상자 높이 차이(5 mm)보다 작다.
KEEP_FRACTION = 0.7  # 상자 화소의 이 비율이 같은 깊이면 그대로, 바닥 깊이면 빈자리로 본다. 실측 필요.
RIM_MM = 3.5  # 가장자리 화소 섞임과 1~2 mm 밀림이 만드는 띠의 폭. 실측 필요.
DEPTH_PATCH_PIXELS = 4  # 연결된 높이 차이만 증거로 사용한다. 단일 튐을 제외한다.
MIN_BOX_FACE_MM2 = 30 * 25  # 가장 작은 상자의 끝면. 다른 셀에서는 DepthSurface에 지정한다.
BLOB_FACE_FRACTION = 0.25  # 기움·부분 가림·사선 투영을 고려해 끝면의 1/4부터 물체로 본다.
FOOTPRINT_MARGIN_MM = 5.0  # 상부 인지의 상자 가장자리 위치 오차 여유. 실측 필요.
MIN_PIXELS = 9  # 투영 영역의 최소 유효 픽셀 수. 실측 필요.
CARRY_MATCH_MM = 15.0  # 목표와 같은 강체 이동을 따라간 이웃을 함께 들림으로 보는 허용 거리.

Zone = Literal["belt", "table", "storage", "plate", "spot"]


@dataclass(frozen=True)
class Detection:
    kind: str
    pose: Box
    zone: Zone = "belt"
    top_label: str | None = None  # 영상으로 구별한 윗면의 비교 가능한 표지
    mask: np.ndarray | None = None  # 깊이와 정합한 이 상자의 관측 픽셀
    sure: bool = True  # 알려진 받침에 놓인 상자로 종류가 하나로 정해졌다


@dataclass(frozen=True)
class Region:
    polygon: np.ndarray  # 반시계 또는 시계 방향의 볼록한 바닥 영역 (N, 2)
    z: float


def _has_patch(mask, count) -> bool:
    """화소가 count개 이상 이어진 덩어리가 있는가."""
    return bool(np.count_nonzero(mask) >= count and cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=4)[2][1:, cv2.CC_STAT_AREA].max() >= count)


class DepthSurface:
    """고정 카메라의 깊이 영상(mm)을 작업 셀 높이로 바꿔 영역과 화소를 비교한다."""

    def __init__(self, depth: np.ndarray, camera: dict, *, min_box_face_mm2=MIN_BOX_FACE_MM2):
        if not np.isfinite(min_box_face_mm2) or min_box_face_mm2 <= 0:
            raise ValueError("가장 작은 상자 면적은 양수여야 합니다.")
        self.eye = np.asarray(camera["eye"], float).copy()
        self.rotation = np.asarray(camera["R"], float).copy()
        self.center = np.array([camera["cx"], camera["cy"]])
        self.focal = np.array([camera["fx"], camera["fy"]])
        self.min_box_face_mm2 = min_box_face_mm2
        y, x = np.ogrid[:depth.shape[0], :depth.shape[1]]
        axis = self.rotation[:, 2]
        self.height = np.where(
            np.isfinite(depth) & (depth > 0),
            self.eye[2] + depth * (axis[2] + axis[0] * (x + .5 - self.center[0]) / self.focal[0]
                                   + axis[1] * (y + .5 - self.center[1]) / self.focal[1]),
            np.nan,
        ).astype(np.float32)

    def same_camera(self, other):
        return (self.height.shape == other.height.shape
                and all(np.array_equal(getattr(self, key), getattr(other, key))
                        for key in ("eye", "rotation", "center", "focal")))

    def project(self, points):
        rays = (points - self.eye) @ self.rotation.T
        if np.any(rays[:, 2] <= 0):
            return None
        return rays[:, :2] / rays[:, 2:] * self.focal + self.center

    def outside(self, points):
        pixels = self.project(points)
        return pixels is not None and bool(np.any(
            np.all(pixels < 0, axis=0) | np.all(pixels >= self.height.shape[::-1], axis=0)))

    def raster(self, points, *, clip=False):
        """이 점들을 둘러싼 볼록 영역의 화소. 시야를 벗어나면 None이고, clip이면 보이는 만큼만 쓴다."""
        pixels = self.project(points)
        if pixels is None or not clip and (np.any(pixels < 0) or np.any(pixels > self.height.shape[::-1])):
            return None
        mask = np.zeros(self.height.shape, np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round((pixels - .5) * 16).astype(np.int32)), 1, shift=4)
        return mask.astype(bool)

    def region(self, region):
        return self.raster(np.column_stack((region.polygon, np.full(len(region.polygon), region.z))))

    def silhouette(self, box):
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        return self.raster(box.center + (corners * (np.array(box.size) / 2)) @ box.rot.T, clip=True)

    def has_blob(self, pixels, z, *, rim=False):
        """이 높이의 가장 작은 상자를 숨길 만한 덩어리가 있는가. rim이면 가장자리 띠를 먼저 지운다."""
        # 시야 가장자리 광선으로 평면까지의 최대 깊이를 구해 픽셀 면적의 보수적인 하한을 쓴다.
        h, w = self.height.shape
        corners = (np.array([[0, 0], [w, 0], [0, h], [w, h]]) - self.center) / self.focal
        vertical = -(corners @ self.rotation[:2, 2] + self.rotation[2, 2])
        if z >= self.eye[2] or vertical.min() <= 0:
            return True
        scale = vertical.min() / (self.eye[2] - z)
        if rim:
            size = 2 * round(RIM_MM * scale * self.focal.max()) + 1
            pixels = cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        face = self.min_box_face_mm2 * scale**2 * np.prod(self.focal) * vertical.min()
        return _has_patch(pixels, max(1, int(face * BLOB_FACE_FRACTION)))

    def explained(self, boxes):
        """(검출, 높이 한계)마다 그 상자의 윤곽 안에서 한계보다 높지 않은 화소."""
        result = np.zeros(self.height.shape, dtype=bool)
        for found, limit in boxes:
            result |= (self.silhouette(found.pose) | found.mask) & (self.height <= limit + DEPTH_MM)
        return result

    def holds(self, pixels, box):
        """이 화소들을 받침으로 볼 때 상자의 무게중심이 받침 위에 있는가."""
        pixels = cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        center = self.project(np.array([[*box.center[:2], box.bottom]]))
        return bool(pixels.any()) and center is not None and cv2.pointPolygonTest(
            cv2.convexHull(cv2.findNonZero(pixels)), tuple(center[0] - .5), False) >= 0

    def clear(self, region, *, peers=()):
        """영역 전체가 보이고 그 높이의 면만 있는가. 더 높은 깊이는 팔이나 미검출 물체일 수 있다."""
        pixels = self.region(region)
        if pixels is None:
            return False
        valid = pixels & np.isfinite(self.height)
        high = valid & (self.height > region.z + DEPTH_MM)
        # 가리지 않은, 이름이 확실한 다른 상자의 윗면과 사선으로 보이는 자기 옆면만 출구에서 제외한다.
        high &= ~self.explained([(peer, peer.pose.top) for peer in peers])
        return (np.count_nonzero(valid) >= MIN_PIXELS
                and not self.has_blob(pixels & ~valid, region.z)
                and not _has_patch(high, DEPTH_PATCH_PIXELS)
                and not _has_patch(valid & (self.height < region.z - DEPTH_MM), DEPTH_PATCH_PIXELS))

    def clear_top(self, box, margin: float = FOOTPRINT_MARGIN_MM) -> bool:
        """상자 윗면(기운 면 포함)이 가려지거나 깊이 결측 없이 보이는가."""
        a, b, up = box.lying
        ha, hb = max(0.0, box.dims[0] / 2 - margin), max(0.0, box.dims[1] / 2 - margin)
        u, v = box.rot[:, a] * ha, box.rot[:, b] * hb
        normal = box.rot[:, up] * (1.0 if box.rot[2, up] >= 0 else -1.0)
        if normal[2] <= 1e-6:
            return False
        top_c = box.center + normal * (box.dims[2] / 2)
        corners = np.array([top_c - u - v, top_c + u - v, top_c + u + v, top_c - u + v])
        pixels = self.raster(corners)
        if pixels is None:
            return False
        valid = pixels & np.isfinite(self.height)
        if np.count_nonzero(valid) < MIN_PIXELS or self.has_blob(pixels & ~valid, box.top):
            return False
        ys, xs = np.nonzero(valid)
        rays = (np.column_stack(((xs + 0.5 - self.center[0]) / self.focal[0],
                                 (ys + 0.5 - self.center[1]) / self.focal[1],
                                 np.ones(len(xs)))) @ self.rotation)
        denom = rays @ normal
        if np.any(np.abs(denom) <= 1e-6):
            return False
        expected_z = self.eye[2] + (float((top_c - self.eye) @ normal) / denom) * rays[:, 2]
        diff = np.zeros(self.height.shape, dtype=np.float32)
        diff[ys, xs] = self.height[ys, xs] - expected_z
        return (not _has_patch(valid & (diff > DEPTH_MM), DEPTH_PATCH_PIXELS)
                and not _has_patch(valid & (diff < -DEPTH_MM), DEPTH_PATCH_PIXELS))


@dataclass(frozen=True)
class Observation:
    tick: int
    detections: tuple[Detection, ...]
    surface: DepthSurface
    work_area: Region  # 집기 전후에 다른 물체를 확인할 범위
    valid: bool = True


@dataclass(frozen=True)
class Track:
    pose: Box
    kind: str
    zone: Zone | Literal["hand"]
    source: Literal["observed", "predicted", "hand"]
    observed_tick: int
    occluded: bool = False
    certain: bool = True
    epoch: int = 0


@dataclass
class _Grip:
    name: str
    before: Observation | None
    detections: dict[str, Detection]
    origin: Track
    relative: np.ndarray
    dropped: bool = False
    goal: Box | None = None  # 놓을 계획 자세. None이면 아직 손에 있다.
    goal_empty: bool = False  # 집기 전 영상에서 놓을 자리가 비어 있었다.
    bare: np.ndarray | None = None  # 집기 전까지 받침면이 드러난 것을 본 화소
    turned: np.ndarray | None = None  # 집은 뒤 턴테이블이 돌았으면 그 중심축의 한 점
    lifted: tuple[int, Verdict] | None = None  # 목표만 떠난 것을 확인한 때의 사건 번호와 답
    rejected: set[str] = field(default_factory=set)  # 1차 가림 등에서 임시로 표시한 이름 변경 후보


@dataclass(frozen=True)
class _BeltShift:
    origins: dict[str, Box]
    distance: float
    uncertainty: float
    exit_x: float | None


@dataclass(frozen=True)
class _Travel:
    origin: Box
    lower_mm: float
    peers: frozenset[str]


def _copy(box: Box, **changes) -> Box:
    return replace(box, center=box.center.copy(), rot=box.rot.copy(), **changes)


def _footprint(box: Box, z: float, margin: float = 0) -> Region:
    axes = np.array(box.axes())
    local = (box.footprint() - box.center[:2]) @ axes.T
    half = np.maximum(np.abs(local).max(axis=0) + margin, 0)
    polygon = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    return Region(polygon @ axes + box.center[:2], z)


def _same_pose(a: Box, b: Box) -> bool:
    if (np.linalg.norm(a.center - b.center) > POSITION_MM
            or np.max(np.abs(np.subtract(a.dims, b.dims))) > DIMENSION_MM):
        return False
    # 대칭인 윗면은 90도, 그 외는 180도 차이가 같은 윤곽이다.
    period = np.pi / 2 if abs(a.dims[0] - a.dims[1]) <= DIMENSION_MM else np.pi
    return abs((a.yaw - b.yaw + period / 2) % period - period / 2) <= YAW_RAD


def _keeps_depth(before: Observation, after: Observation, mask) -> bool:
    """이 화소들의 깊이가 대부분 그대로인가."""
    if mask is None:
        return False
    change = np.abs(after.surface.height[mask] - before.surface.height[mask])
    change = change[np.isfinite(change)]
    return len(change) >= MIN_PIXELS and np.mean(change <= DEPTH_MM) >= KEEP_FRACTION


def _shifted(a: Box, b: Box) -> bool:
    """위에서 본 윤곽이 가장자리 띠보다 더 움직였는가."""
    gaps = np.linalg.norm(a.footprint()[:, None] - b.footprint()[None], axis=2)
    return bool(gaps.min(axis=1).max() > RIM_MM)


def _left_place(old: Box, new: Box) -> bool:
    """손끝에 밀린 정도가 아니라 자리를 옮겼는가. 중심이 옛 윤곽을 벗어났거나 얹힌 높이가 달라졌는지로 본다."""
    local = np.abs(np.array(old.axes()) @ (new.center - old.center)[:2])
    return bool(np.any(local > np.array(old.dims[:2]) / 2)) or abs(new.bottom - old.bottom) > DEPTH_MM


def _carried_with(old_target: Box, new_target: Box | None, old_peer: Box, new_peer: Box) -> bool:
    """이웃이 살짝 밀린 것이 아니라 목표와 함께 들려 옮겨졌거나 크게 밀려났는지 본다."""
    if old_peer.tilt <= np.deg2rad(12) and _left_place(old_peer, new_peer):
        return True
    delta_xy = float(np.linalg.norm((new_peer.center - old_peer.center)[:2]))
    if new_target is None:
        return False
    far = float(np.linalg.norm((new_target.center - old_target.center)[:2])) >= CARRY_MATCH_MM
    period = np.pi / 2 if abs(old_target.dims[0] - old_target.dims[1]) <= DIMENSION_MM else np.pi
    base_d = new_target.yaw - old_target.yaw
    rel = (old_peer.center - old_target.center)[:2]
    # 목표를 가까이 옮겼거나 이웃이 함께 돌아 제자리 가까이에 내려앉으면 이동이 짧다. 그때는 제자리보다 이 설명에 더 가까워야 함께 들린 것이다.
    reach = CARRY_MATCH_MM if far and delta_xy > POSITION_MM else min(CARRY_MATCH_MM, delta_xy)
    for step in range(round(2 * np.pi / period)):
        ang = base_d + step * period
        c, s = np.cos(ang), np.sin(ang)
        pred = new_target.center[:2] + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        if float(np.linalg.norm(new_peer.center[:2] - pred)) <= reach:
            return True
    return False


def _supports(low: Box, high: Box) -> bool:
    """low가 high의 바로 밑에 있는가."""
    local = np.abs(np.array(high.axes()) @ (low.center - high.center)[:2])
    return low.top <= high.bottom + DEPTH_MM and bool(np.all(local <= np.array(high.dims[:2]) / 2))


def _passes(start: Box, middle: Box, end: Box) -> bool:
    """start에서 end로 가는 직선이 middle을 지나는가."""
    path, offset = (end.center - start.center)[:2], (middle.center - start.center)[:2]
    length = np.linalg.norm(path)
    along = offset @ path / max(length, 1e-9)
    return 0 < along < length and np.linalg.norm(offset) ** 2 - along**2 <= (middle.dims[1] / 2) ** 2


def _assign(rows, miss_costs, budget=None):
    """검출 비트마스크로 최저비용 대응과 근소한 모든 대안에서 달라지는 행을 찾는다."""
    @lru_cache(maxsize=None)
    def best(i, used):
        if i == len(rows):
            return 0.0, -1
        return min((cost + best(i + 1, used | bit)[0], j)
                   for j, cost, bit in options[i] if not used & bit)

    options = [[(-1, miss, 0)] + [(j, cost, 1 << j) for j, cost in row]
               for row, miss in zip(rows, miss_costs)]
    score = best(0, 0)[0]
    ceiling = score + AMBIGUITY_COST if budget is None else budget
    chosen, ambiguous, uncertain_detections, used = [], set(), set(), 0
    prefixes = {0: 0.0}
    for i, row in enumerate(options):
        j = best(i, used)[1]
        chosen.append(j)
        if j != -1:
            used |= 1 << j
        next_prefixes = {}
        for mask, prefix in prefixes.items():
            for alternative, cost, bit in row:
                end = mask | bit
                if mask & bit or prefix + cost + best(i + 1, end)[0] > ceiling:
                    continue
                if alternative != j:
                    ambiguous.add(i)
                    uncertain_detections.update((j, alternative))
                next_prefixes[end] = min(next_prefixes.get(end, np.inf), prefix + cost)
        prefixes = next_prefixes
    return score, chosen, ambiguous, uncertain_detections


class BoxLedger:
    """한 제어 틱 순서로 이동 사건과 상부 관측을 받는다."""

    def __init__(self):
        self._tracks: dict[str, Track] = {}
        self._seen: dict[str, Detection] = {}
        self._uncertainty: dict[str, float] = {}
        self._identity_changes: set[str] = set()
        self._partial: set[str] = set()  # 한 번도 확실한 종류로 관측되지 않은 부분 검출 이름
        self._partial_mask: dict[str, np.ndarray] = {}
        self._last_motion = self._last_frame = self._last_turn = -1
        self._events = 0  # 상자가 움직였을 수 있는 사건의 수
        self._bare: np.ndarray | None = None  # 벨트 밖에서 받침면이 드러난 것을 보았고 그 뒤 덮이지 않은 화소
        self._frame: Observation | None = None
        self._empty_prev: Observation | None = None
        self._still: dict[str, int] = {}  # 깊이가 그대로인 이름과 묶은 검출 번호
        self._unsure: set[str] = set()  # 이번 관측에서 대응이 헷갈린 이름
        self._next_name = 0
        self._grip: _Grip | None = None
        self._before_turn: dict[str, Detection] = {}
        self._travel: dict[str, _Travel] = {}
        self._shift: _BeltShift | None = None

    def _move(self, tick: int):
        if tick < max(self._last_motion, self._last_frame):
            raise ValueError("이동 틱은 장부의 최신 틱보다 빠를 수 없습니다.")
        self._last_motion = tick
        self._events += 1

    def disturb(self):
        """장부에 넣을 만큼은 아니지만 상자를 건드렸을 수 있는 일이 있었다. 앞서 확인한 답을 다시 쓰지 않는다."""
        self._events += 1

    def _held(self) -> _Grip:
        if self._grip is None or self._grip.goal is not None:
            raise ValueError("손에 든 상자가 없습니다.")
        return self._grip

    def _end_grip(self):
        """놓은 뒤 다른 것이 움직이면 집기 전 영상과 더 비교하지 않는다."""
        if self._grip is not None and self._grip.goal is not None:
            self._grip = None

    def end_grip(self):
        """확인이 끝나고 다음 계획을 위해 새로 볼 때 직전 놓기 비교를 마무리한다."""
        self._end_grip()

    def box(self, name: str) -> Track:
        """계획에 사용할 자세와 근거, 마지막 관측 틱과 이름 번호를 읽는다."""
        track = self._tracks[name]
        return replace(track, pose=_copy(track.pose))

    def pile(self) -> list[Box]:
        """가려진 상자까지 포함하여 벨트 위 계획 자세를 돌려준다."""
        poses = [_copy(t.pose) for t in self._tracks.values() if t.zone == "belt"]
        grip = self._grip
        if (grip is not None and grip.goal is None and grip.origin.zone == "belt"
                and self.confirm_lift(grip.name).check is not Check.YES):
            poses.append(_copy(grip.origin.pose))
        return poses

    def observe(self, frame: Observation) -> tuple[str, ...]:
        """이동 뒤 새 프레임을 반영하고 검출 순서대로 이름을 돌려준다."""
        if frame.tick <= max(self._last_motion, self._last_frame) or frame.tick < self._last_turn:
            return ()
        self._empty_prev = self._frame if self._frame is not None and not self._frame.detections else None
        reference = (self._frame, self._seen)
        if self._grip is not None and self._grip.before is not None:
            reference = (self._grip.before, self._grip.detections)
        self._frame, self._last_frame = frame, frame.tick
        self._seen, self._still, self._unsure = {}, {}, set()
        if not frame.valid:
            self._tracks = {n: replace(t, occluded=True) for n, t in self._tracks.items()}
            return ()
        self._remember_bare(frame)
        names = list(self._tracks)
        assigned, ambiguous, uncertain_detections = self._match(names, frame, *reference)
        self._identity_changes.update(names[i] for i in ambiguous)
        self._check_belt_identity(names, assigned, frame)
        self._retain_partial_tracks(names, assigned, frame, *reference)
        self._check_revealed_support_identity(names, assigned, frame, reference[1])
        absorbed = self._absorb_partial_tracks(names, assigned, frame)
        self._unsure = {names[i] for i in ambiguous if names[i] not in absorbed}
        if any(j >= 0 and name not in absorbed and self._tracks[name].zone == "belt" for name, j in zip(names, assigned)):
            self._shift = None
        grip, detected_names = self._grip, {}
        for i, (name, j) in enumerate(zip(names, assigned)):
            if name in absorbed:
                continue
            track = self._tracks[name]
            # 놓을 자리가 비어 있었다는 증거가 없으면 거기서 본 상자가 옮긴 상자인지 알 수 없다.
            unproven = (j >= 0 and grip is not None and grip.before is not None and name == grip.name
                        and track.source == "predicted" and not grip.goal_empty and self._at_goal(frame.detections[j]))
            if unproven:
                self._identity_changes.add(name)
            if (i in ambiguous or unproven) and track.certain:
                track = replace(track, certain=False, epoch=track.epoch + 1)
                self._travel.pop(name, None)
                self._before_turn.pop(name, None)
            self._tracks[name] = replace(track, occluded=True)
            detected_names[j] = name
        for j, found in enumerate(frame.detections):
            if j not in detected_names:
                detected_names[j] = f"track{self._next_name}"
                self._next_name += 1
                self._tracks[detected_names[j]] = Track(found.pose, found.kind, found.zone, "observed",
                                                        frame.tick, certain=j not in uncertain_detections)
                if not found.sure:
                    self._partial.add(detected_names[j])
            name = detected_names[j]
            if found.sure:
                self._partial.discard(name)
                self._partial_mask.pop(name, None)
            elif name in self._partial and found.mask is not None:
                self._partial_mask[name] = found.mask.copy()
            pose = _copy(found.pose, id=name)
            self._seen[name] = replace(found, pose=pose, mask=None if found.mask is None else found.mask.copy())
            visible = frame.surface.clear_top(pose, FOOTPRINT_MARGIN_MM)
            track = replace(self._tracks[name], observed_tick=frame.tick, occluded=not visible)
            if track.zone != "hand":
                track = replace(track, pose=pose, source="observed")
                self._uncertainty.pop(name, None)
            self._tracks[name] = track
        return tuple(detected_names[j] for j in range(len(frame.detections)))

    def _check_belt_identity(self, names, assigned, frame: Observation) -> None:
        """벨트가 예상대로 움직였다는 가정만으로 같은 종류의 이름을 이어 쓰지 않는다."""
        shift = self._shift
        if shift is None:
            return
        for name, j in zip(names, assigned):
            if j < 0 or name not in shift.origins:
                continue
            found, start = frame.detections[j], shift.origins[name]
            dx = found.pose.center[0] - start.center[0]
            for peer, k in zip(names, assigned):
                if peer == name or peer not in shift.origins or self._tracks[peer].kind != found.kind:
                    continue
                other = shift.origins[peer]
                alt_dx, dy, dz = found.pose.center - other.center
                compatible = hypot(dy, dz) <= MATCH_MM and alt_dx * shift.distance >= 0
                outside_error = abs(dx - shift.distance) > shift.uncertainty + POSITION_MM
                if not compatible:
                    continue
                if k >= 0:
                    peer_dx = frame.detections[k].pose.center[0] - other.center[0]
                    risk = outside_error or abs(dx - peer_dx) > 2 * POSITION_MM
                else:
                    past_exit = shift.exit_x is None or other.footprint()[:, 0].min() + dx >= shift.exit_x
                    spare = any(d.kind == found.kind and d.zone == "belt" and m not in assigned
                                for m, d in enumerate(frame.detections))
                    risk = spare or not past_exit or outside_error
                if risk:
                    self._identity_changes.update((name, peer))

    def _check_revealed_support_identity(self, names, assigned, frame, seen) -> None:
        """위 상자의 이름이 높이가 맞는 미검출 받침 상자에 붙을 때 두 이름의 기록을 해제한다."""
        for name, j in zip(names, assigned):
            old = seen.get(name)
            if j < 0 or old is None:
                continue
            found = frame.detections[j]
            if (found.zone != old.zone or old.pose.top - found.pose.top <= DEPTH_MM
                    or np.linalg.norm(old.pose.center[:2] - found.pose.center[:2]) > POSITION_MM):
                continue
            for peer, k in zip(names, assigned):
                track = self._tracks[peer]
                if (k < 0 and track.zone == found.zone
                        and abs(track.pose.top - found.pose.top) <= DEPTH_MM
                        and np.linalg.norm(track.pose.center[:2] - found.pose.center[:2]) <= DEPTH_MM):
                    self._identity_changes.update((name, peer))

    def _retain_partial_tracks(self, names, assigned, frame: Observation, before, seen) -> None:
        """부분만 보여 종류가 바뀐 검출은 가까운 미검출 상자와 비교하고 검사 기록을 해제한다."""
        if self._shift is not None or self._grip is not None:
            return
        if self._uncertainty:
            for j, found in enumerate(frame.detections):
                if found.sure:
                    continue
                nearby = [i for i, name in enumerate(names) if (track := self._tracks[name]).zone == found.zone
                          and abs(track.pose.top - found.pose.top) <= DEPTH_MM
                          and cv2.intersectConvexConvex(track.pose.footprint().astype(np.float32),
                                                       found.pose.footprint().astype(np.float32))[0]
                          > found.pose.dims[0] * found.pose.dims[1] / 2]
                kinds = {self._tracks[names[i]].kind for i in nearby}
                self._identity_changes.update(n for n, t in self._tracks.items()
                                              if t.kind in kinds and t.zone == found.zone)
                if j in assigned:
                    continue
                missing = [i for i in nearby if assigned[i] < 0]
                if not missing:
                    # 밀려 붙은 상자는 서로 가린다. 같은 종류 중 하나만 사라진 경우에는
                    # 새 이름을 더하지 않고 그 이름을 계획에만 쓴다.
                    missing = [i for i, n in enumerate(names) if assigned[i] < 0
                               and self._tracks[n].kind in kinds and self._tracks[n].zone == found.zone]
                if len(missing) == 1:
                    assigned[missing[0]] = j
            # 밀기 뒤 같은 구역에서 사라진 상자가 다른 같은 종류 자리로 들어갔을 수 있으면 그 구역의 같은 종류 기록을 모두 해제한다.
            for zone, kind in {(self._tracks[names[i]].zone, self._tracks[names[i]].kind)
                               for i, j in enumerate(assigned) if j < 0 and names[i] not in self._still}:
                moved_same = any(j >= 0 and self._tracks[names[i]].zone == zone and self._tracks[names[i]].kind == kind
                                 and names[i] not in self._still for i, j in enumerate(assigned))
                spare_det = any(j not in assigned and d.zone == zone for j, d in enumerate(frame.detections))
                if moved_same or spare_det:
                    self._identity_changes.update(
                        n for n, t in self._tracks.items() if t.zone == zone and t.kind == kind)
            return
        # 움직임이 없는데 깊이 잡음으로 불확실한 상자의 종류 추정만 흔들릴 때는 같은 화소의 기존 이름을 유지한다.
        if before is None or not before.surface.same_camera(frame.surface):
            return
        for j, found in enumerate(frame.detections):
            if j in assigned or found.mask is None:
                continue
            new_px = int(np.count_nonzero(found.mask))
            if new_px < MIN_PIXELS:
                continue
            best = None
            for i, name in enumerate(names):
                if assigned[i] >= 0 or self._still.get(name) != -1:
                    continue
                old = seen.get(name)
                if old is None or old.mask is None or old.zone != found.zone or (old.sure and found.sure):
                    continue
                old_px = int(np.count_nonzero(old.mask))
                if old_px < MIN_PIXELS:
                    continue
                overlap = int(np.count_nonzero(old.mask & found.mask)) / min(old_px, new_px)
                if overlap >= 0.5 and (best is None or overlap > best[0]):
                    best = (overlap, i)
            if best is not None:
                i = best[1]
                assigned[i] = j
                self._identity_changes.add(names[i])

    def _absorb_partial_tracks(self, names, assigned, frame: Observation) -> set[str]:
        """가려져서 불확실한 조각으로 등록된 이름이 위 상자가 치워진 뒤 온전한 상자에 흡수되면 유령 이름을 지운다."""
        if self._shift is not None or self._grip is not None or not self._partial:
            return set()
        absorbed: set[str] = set()
        sure_dets = [d for d in frame.detections if d.sure and d.mask is not None]
        if not sure_dets:
            return absorbed
        for i, name in enumerate(names):
            if assigned[i] >= 0 or name not in self._partial:
                continue
            old_mask = self._partial_mask.get(name)
            if old_mask is None or old_mask.shape != frame.surface.height.shape:
                continue
            old_px = int(np.count_nonzero(old_mask))
            if old_px < MIN_PIXELS:
                continue
            track = self._tracks[name]
            for d in sure_dets:
                if d.zone != track.zone or abs(d.pose.top - track.pose.top) > DEPTH_MM:
                    continue
                if np.count_nonzero(old_mask & d.mask) / old_px < 0.5:
                    continue
                rem = old_mask & ~d.mask
                rem_h = frame.surface.height[rem]
                rem_h = rem_h[np.isfinite(rem_h)]
                if np.count_nonzero(rem_h > track.pose.bottom + DEPTH_MM) < MIN_PIXELS:
                    self._identity_changes.add(name)
                    self._drop(name)
                    absorbed.add(name)
                    break
        return absorbed

    def reject_grip_identity(self, name: str, verdict: Verdict) -> None:
        """잘못 집은 후보와 같은 종류의 이름에는 이전 검사 기록을 이어 쓰지 않는다."""
        grip = self._grip
        if grip is None or grip.name != name or verdict.check is Check.YES:
            return
        kinds = {d.kind for n, d in grip.detections.items() if n != name
                 and n in self._tracks and n not in self._still and not self._turned(n)
                 and (n not in self._seen or _shifted(d.pose, self._seen[n].pose))}
        if verdict.check is Check.UNKNOWN and not kinds:
            return
        kinds.add(grip.origin.kind)
        kinds.update(grip.detections[n].kind for n in verdict.neighbors if n in grip.detections)
        table_involved = grip.origin.zone == "table" or self._tracks[name].zone == "table"

        def _table_untouched(n: str, track: Track) -> bool:
            if table_involved or track.zone != "table" or n not in grip.detections:
                return False
            if n in self._still or (self._turned(n) and self._only_turned(n)):
                return True
            return n in self._seen and not _shifted(grip.detections[n].pose, self._seen[n].pose)

        added = {n for n, track in self._tracks.items()
                 if track.kind in kinds and n not in self._identity_changes and not _table_untouched(n, track)}
        self._identity_changes.update(added)
        if verdict.check is Check.UNKNOWN:
            grip.rejected.update(added)
        else:
            grip.rejected.clear()

    def person_identity_changes(self, removed: tuple[str, ...]) -> None:
        """사람이 닿을 수 있던 같은 종류의 이름은 다시 검사한다. 제거된 이름은 잇지 않는다."""
        by_kind: dict[str, list[str]] = {}
        for name, track in self._tracks.items():
            by_kind.setdefault(track.kind, []).append(name)
        self._identity_changes.update(name for group in by_kind.values() if len(group) > 1
                                      for name in group if name not in removed)

    def take_identity_changes(self) -> set[str]:
        changed, self._identity_changes = self._identity_changes, set()
        return changed

    def _remember_bare(self, frame: Observation):
        """팔에 가려지는 트레이·턴테이블이 비어 있던 것을 기억한다. 벨트는 늘 보이고 상자가 움직이므로 기억하지 않는다."""
        height, z = frame.surface.height, frame.work_area.z
        belt = frame.surface.region(frame.work_area)
        if self._bare is None or self._bare.shape != height.shape:
            self._bare = np.zeros(height.shape, bool)
        self._bare |= height <= z + DEPTH_MM
        for hidden in (belt, *(d.mask for d in frame.detections)):
            if hidden is not None:
                self._bare &= ~hidden

    def area_known_empty(self, region: Region) -> bool:
        """직전 관측이나 누적 빈 바닥 기억으로 region이 비어 있음을 이미 확인했는가."""
        frame = self._frame
        if frame is None or not frame.valid:
            return False
        pixels = frame.surface.region(region)
        if pixels is None:
            return False
        empty = frame.surface.height <= region.z + DEPTH_MM
        if self._bare is not None and self._bare.shape == empty.shape:
            empty |= self._bare
        return bool(empty[pixels].mean() >= KEEP_FRACTION)

    def _at_goal(self, found: Detection) -> bool:
        grip = self._grip
        if grip.goal is None:
            return False
        distance = np.linalg.norm(found.pose.center - grip.goal.center)
        return distance <= min(MATCH_MM, np.linalg.norm(found.pose.center - grip.origin.pose.center))

    def _bind_still(self, frame, before, seen):
        """깊이가 그대로인 상자를 그 자리의 같은 종류 검출에 묶고 {이름: 검출 번호 또는 -1}을 만든다."""
        if before is None or self._shift is not None or not before.surface.same_camera(frame.surface):
            return
        for name, old in seen.items():
            if name in self._tracks and not self._turned(name) and _keeps_depth(before, frame, old.mask):
                overlap, j = max(((np.count_nonzero(old.mask & new.mask) / np.count_nonzero(old.mask), j)
                                  for j, new in enumerate(frame.detections)
                                  if (new.kind, new.zone) == (old.kind, old.zone) and new.mask is not None
                                  and j not in self._still.values()), default=(0, -1))
                self._still[name] = j if overlap >= .5 else -1  # -1: 종류를 다르게 봤거나 놓쳤다.
        # 같은 종류가 줄지어 한 칸 밀려도 깊이는 그대로다. 움직인 상자가 이 자리를 지나갔을 수 있으면 묶지 않는다.
        moved = [d for n, d in seen.items() if n not in self._still
                 and (self._grip is None or n != self._grip.name)]
        spare = [d for j, d in enumerate(frame.detections) if j not in self._still.values()]
        for name in tuple(self._still):
            if any(a.kind == b.kind == seen[name].kind and _passes(a.pose, seen[name].pose, b.pose)
                   for a in moved for b in spare):
                del self._still[name]

    def _turned(self, name) -> bool:
        """집은 뒤 턴테이블과 함께 돌아 집기 전 자리와 비교할 수 없는 상자인가."""
        grip = self._grip
        return (grip is not None and grip.turned is not None and name != grip.name
                and grip.detections.get(name, self._tracks[name]).zone == "table")

    def _only_turned(self, name) -> bool:
        """집은 뒤 턴테이블과 함께 돌기만 했는가. 돌아도 중심축까지의 거리와 높이는 그대로다."""
        old, new, pivot = self._grip.detections[name].pose, self._seen.get(name), self._grip.turned
        if new is None or new.zone != "table":
            return False
        reach = [np.linalg.norm(p.center[:2] - pivot[:2]) for p in (old, new.pose)]
        return abs(reach[1] - reach[0]) <= POSITION_MM and abs(new.pose.top - old.top) <= POSITION_MM

    def _anchors(self, name):
        """이 상자가 있을 수 있는 (중심, 구역, 오차 없이 허용할 거리, 한계 거리, 추가 비용)."""
        track, grip = self._tracks[name], self._grip
        if grip is None or grip.before is None or name not in grip.detections or self._turned(name):
            slack = self._uncertainty.get(name, 0.0)
            pose, zone = track.pose, track.zone
            if zone == "hand":
                pose, zone = grip.origin.pose, grip.origin.zone
            return [(pose.center, zone, slack, MATCH_MM + slack, 0.0)]
        old = grip.detections[name]
        anchors = [(old.pose.center, old.zone, 0.0, MATCH_MM + TOUCH_MM, 0.0)]
        if grip.goal is not None and old.kind == grip.origin.kind:
            anchors.append((grip.goal.center, self._tracks[grip.name].zone, 0.0, MATCH_MM,
                            0.0 if name == grip.name else WRONG_BOX_COST))
        return anchors

    def _match(self, names, frame, before, seen):
        self._bind_still(frame, before, seen)
        shift, grip = self._shift, self._grip
        offsets = {0.0}
        if shift is not None:
            low, high = shift.distance - shift.uncertainty, shift.distance + shift.uncertainty
            offsets = {low, high, shift.distance, 0.0}
        still_taken = {j for j in self._still.values() if j >= 0}
        grip_taken = set()
        if grip is not None and grip.before is not None and before.surface.same_camera(frame.surface):
            # 집기 전부터 있던 물체와 목표를 받치던 상자는 집기 전 상자가 옮겨 온 것이 아니다.
            grip_taken = {j for j, d in enumerate(frame.detections)
                          if not (grip.turned is not None and d.zone == "table")
                          and (_supports(d.pose, grip.origin.pose) or _keeps_depth(before, frame, d.mask))}
        candidates = []
        for name in names:
            track = self._tracks[name]
            start = shift.origins.get(name) if shift is not None else None
            anchors = (self._anchors(name) if start is None
                       else [(start.center, track.zone, 0.0, MATCH_MM, 0.0)])
            bound = self._still.get(name, -1)
            row = [(bound, np.zeros(3), 0.0, 0.0, 0.0)] if bound >= 0 else []
            skip = still_taken | (grip_taken if grip is not None and name in grip.detections else set())
            for j, found in enumerate(frame.detections):
                if found.kind != track.kind or j in skip:
                    continue
                for center, zone, slack, reach, extra in anchors:
                    if found.zone != zone:
                        continue
                    delta = found.pose.center - center
                    if start is not None and hypot(delta[1], delta[2]) <= MATCH_MM:
                        offsets.add(float(np.clip(delta[0], low, high)))
                        if delta[0] * shift.distance >= 0:
                            offsets.add(float(delta[0]))
                    row.append((j, delta, slack, reach, extra))
            miss = max((reach - slack) / MATCH_MM for _, _, slack, reach, _ in anchors) + MISS_COST
            if bound < 0 and name in self._still and (grip is None or name != grip.name):
                miss = 0.0  # 그 자리에 있으므로 검출되지 않은 것이 설명된다.
            candidates.append((start, miss, row))

        def options(offset):
            rows, misses = [], []
            for start, miss, row in candidates:
                dx = offset if start is not None else 0.0
                costs = {}
                for j, (x, y, z), slack, reach, extra in row:
                    distance = hypot(x - dx, y, z)
                    if distance <= reach:
                        # 명령에 가까운 이동이라도 관측한 상자를 설명하지 못하면 관측과 맞는 쪽을 우선한다.
                        explained = STALL_COST + AMBIGUITY_COST if start is not None else 0.0
                        costs[j] = min(costs.get(j, np.inf), max(0, distance - slack) / MATCH_MM + extra - explained)
                rows.append(list(costs.items()))
                if start is not None:
                    corners = start.footprint() + [offset, 0]
                    past = shift.exit_x is not None and corners[:, 0].min() >= shift.exit_x
                    if past or frame.surface.outside(np.column_stack((corners, np.full(4, start.top)))):
                        miss = 0.0  # 출구나 시야를 벗어난 상자는 보이지 않는 것이 설명된다.
                misses.append(miss)
            cost = STALL_COST if shift is not None and not low <= offset <= high else 0.0
            return rows, misses, cost

        plans = [options(offset) for offset in sorted(offsets)]
        totals = [_assign(rows, misses)[0] + cost for rows, misses, cost in plans]
        ceiling = min(totals) + AMBIGUITY_COST
        rows, misses, _ = plans[totals.index(min(totals))]
        _, assigned, ambiguous, detections = _assign(rows, misses)
        for total, (rows, misses, cost) in zip(totals, plans):
            if total > ceiling:
                continue
            _, choices, close_rows, close_detections = _assign(rows, misses, ceiling - cost)
            ambiguous |= close_rows
            detections |= close_detections
            for i, (chosen, choice) in enumerate(zip(assigned, choices)):
                if chosen != choice:
                    ambiguous.add(i)
                    detections.update((chosen, choice))
        return assigned, ambiguous, detections

    def reidentify(self, observed_tick: int, name: str):
        """흐름이 신원을 독립적으로 확인한 현재 검출을 다시 확실하게 표시한다."""
        frame = self._fresh(name)
        track = self._tracks[name]
        if frame is None or observed_tick != frame.tick or name not in self._seen or track.zone == "hand":
            raise ValueError("마지막 이동 뒤의 관측에서 본 상자만 다시 식별할 수 있습니다.")
        self._tracks[name] = replace(track, certain=True)

    def belt_move(self, tick: int, distance: float, uncertainty: float, *, exit_x: float | None = None):
        """벨트의 공통 X축 이동(mm)과 오차 한계, 알려진 출구 경계를 반영한다."""
        if (not np.isfinite([distance, uncertainty]).all() or uncertainty < 0
                or (exit_x is not None and not np.isfinite(exit_x))):
            raise ValueError("벨트 이동·오차·출구 경계는 유한해야 하고 오차는 0 이상이어야 합니다.")
        self._move(tick)
        self._end_grip()
        if self._grip is not None:
            self._grip.before = None
        peers = frozenset(self._tracks)
        before = self._shift or _BeltShift(
            {n: t.pose for n, t in self._tracks.items() if t.zone == "belt"}, 0.0, 0.0, None)
        self._shift = _BeltShift(before.origins, before.distance + distance, before.uncertainty + uncertainty,
                                 before.exit_x if exit_x is None else exit_x)
        for name, track in self._tracks.items():
            if track.zone != "belt":
                continue
            if track.source == "observed" and not track.occluded:
                self._travel[name] = _Travel(track.pose, 0.0, peers)
            if (travel := self._travel.get(name)) is not None:
                self._travel[name] = replace(travel, lower_mm=travel.lower_mm + distance - uncertainty)
            pose = replace(track.pose, center=track.pose.center + [distance, 0, 0])
            self._tracks[name] = replace(track, pose=pose, source="predicted")

    def arm_touch(self, tick: int, names: tuple[str, ...]):
        """팔에 의해 움직일 수 있는 상자와 이웃의 추정 오차를 넓힌다."""
        tracks = [self._tracks[n] for n in names]
        self._move(tick)
        self._end_grip()
        for name, track in zip(names, tracks):
            if self._shift is not None:
                self._shift.origins.pop(name, None)
            self._uncertainty[name] = max(self._uncertainty.get(name, 0), TOUCH_MM)
            self._travel.pop(name, None)
            self._before_turn.pop(name, None)
            self._tracks[name] = replace(track, source="predicted")

    def grip(self, tick: int, name: str, hand: np.ndarray, relative: np.ndarray):
        """집기 전 장면을 보관하고 손 기준 상자 변환(4×4)을 기록한다."""
        if self._grip is not None and self._grip.goal is None:
            raise ValueError("이미 집기 결과를 추적 중입니다.")
        origin = self._tracks[name]
        before = self._fresh(name) if name in self._seen and origin.certain else None
        detections = dict(self._seen) if before is not None else {}
        self._move(tick)
        self._travel.pop(name, None)
        self._before_turn.pop(name, None)
        if self._shift is not None:
            self._shift.origins.pop(name, None)
        self._grip = _Grip(name, before, detections, origin, np.array(relative, copy=True), bare=self._bare)
        self._bare = None  # 옮긴 결과를 확인하기 전에는 무엇이 어디에 떨어졌는지 모른다.
        self.move_hand(tick, hand)

    def move_hand(self, tick: int, hand: np.ndarray):
        """손의 작업 셀 변환(4×4)에서 손 안 계획 자세를 갱신한다."""
        grip = self._held()
        self._move(tick)
        track = self._tracks[grip.name]
        transform = hand @ grip.relative
        pose = replace(track.pose, center=transform[:3, 3], rot=transform[:3, :3])
        self._tracks[grip.name] = replace(track, pose=pose, zone="hand", source="hand", occluded=True)

    def grip_contact(self, tick: int, *, empty_jaw: bool):
        """움직임 뒤에 그리퍼가 빈손 각으로 닫혔으면 놓친 것으로 기록한다."""
        grip = self._held()
        if tick > self._last_motion and tick >= self._last_frame:
            grip.dropped |= empty_jaw

    def place(self, tick: int, name: str, pose: Box, zone: Zone = "belt"):
        """놓을 계획 자세를 기록하고 집기 전 영상에서 그 자리가 비어 있었는지 본다."""
        grip = self._held()
        if grip.name != name:
            raise ValueError("손에 든 상자만 놓을 수 있습니다.")
        self._move(tick)
        grip.goal = _copy(pose, id=name)
        if grip.before is not None:
            self._before_turn[name] = grip.detections[name]
            grip.goal_empty = self._was_empty(grip)
        self._tracks[name] = replace(self._tracks[name], pose=grip.goal, zone=zone, source="predicted")

    @staticmethod
    def _was_empty(grip) -> bool:
        """놓을 상자의 윗면을 지나는 시선이 집기 전에 대부분 받침면까지 닿았는가."""
        surface, target = grip.before.surface, grip.detections[grip.name]
        pixels = surface.region(_footprint(grip.goal, grip.goal.top))
        empty = surface.height <= grip.goal.bottom + DEPTH_MM
        if grip.bare is not None:
            empty |= grip.bare
        if target.mask is not None and target.pose.bottom <= grip.goal.bottom + DEPTH_MM:
            empty |= target.mask  # 같은 받침에 있던 목표 밑에는 다른 상자가 없다.
        return pixels is not None and bool(empty[pixels].mean() >= KEEP_FRACTION)

    def turntable_rotate(self, tick: int, pivot, radians: float):
        """턴테이블 위 자세를 작업 셀의 수직축 주위로 회전시켜 예측한다. 다른 곳의 집기·놓기 기록은 그대로 둔다."""
        if tick < max(self._last_motion, self._last_frame):
            raise ValueError("이동 틱은 장부의 최신 틱보다 빠를 수 없습니다.")
        scene = self._frame
        on_table = {n: t for n, t in self._tracks.items() if t.zone == "table"}
        still = {n for n in on_table if self._fresh(n) is not None}
        self._last_turn = tick
        if self._grip is not None:
            self._grip.turned = np.asarray(pivot, float)
            if self._grip.goal is not None and self._grip.name in on_table:
                self._grip = None
        c, s = np.cos(radians), np.sin(radians)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pivot = np.asarray(pivot)
        for name, track in on_table.items():
            self._before_turn.pop(name, None)
            if name in still and track.certain and name in self._seen:
                self._before_turn[name] = self._seen[name]
            if self._bare is not None and scene is not None:
                reach = np.linalg.norm(track.pose.footprint() - pivot[:2], axis=1).max() + FOOTPRINT_MARGIN_MM
                turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                circle = np.column_stack((pivot[0] + reach * np.cos(turn), pivot[1] + reach * np.sin(turn)))
                swept = scene.surface.raster(np.vstack([np.column_stack((circle, np.full(24, z)))
                                                        for z in (pivot[2], track.pose.top)]), clip=True)
                self._bare = np.zeros_like(self._bare) if swept is None else self._bare & ~swept
            center = pivot + rotation @ (track.pose.center - pivot)
            pose = replace(track.pose, center=center, rot=rotation @ track.pose.rot)
            self._tracks[name] = replace(track, pose=pose, source="predicted")

    def _fresh(self, name: str | None = None) -> Observation | None:
        """마지막 이동 뒤의 유효한 관측. 턴테이블 위 상자에게는 마지막 회전 뒤여야 한다."""
        frame, last = self._frame, self._last_motion
        if name is not None and self._tracks[name].zone == "table":
            last = max(last, self._last_turn)
        return frame if frame is not None and frame.valid and frame.tick > last else None

    def _observed(self, name: str) -> Detection | None:
        track = self._tracks[name]
        return self._seen.get(name) if track.certain and not track.occluded else None

    def confirm_placed(self, name: str) -> Verdict:
        """목표만 떠났고 놓을 자리에 있는지 본다. 앞의 것은 한 번 확인한 뒤 아무 사건이 없었다면 그 답을 다시 쓴다."""
        lift, place, grip = self.confirm_lift(name), self.confirm_place(name), self._grip
        if grip is not None and grip.name == name:
            if lift.check is Check.YES:
                grip.lifted = self._events, lift
            elif lift.check is Check.UNKNOWN and grip.lifted is not None and grip.lifted[0] == self._events:
                lift = grip.lifted[1]
        for check in (Check.NO, Check.UNKNOWN):
            failed = [v for v in (lift, place) if v.check is check]
            if failed:
                return Verdict(check, " ".join(v.reason for v in failed), lift.neighbors if lift.check is Check.NO else ())
        if grip.bare is not None:  # 목표만 옮겨졌으므로 놓은 자리 밖은 집기 전에 본 대로다.
            self._bare |= grip.bare & ~self._frame.surface.silhouette(grip.goal)
        if grip.rejected:
            self._identity_changes.difference_update(grip.rejected)
            grip.rejected.clear()
        return Verdict(Check.YES, f"{lift.reason} {place.reason}", lift.neighbors, _copy(self._seen[name].pose))

    def confirm_lift(self, name: str) -> Verdict:
        """목표가 원래 자리를 떠났고 집기 전에 있던 다른 상자가 모두 설명되는지 확인한다."""
        grip, frame = self._grip, self._fresh()
        if grip is not None and grip.name == name and grip.dropped:
            return Verdict(Check.NO, "운반 도중 그리퍼가 빈손 각으로 닫혔습니다.")
        if frame is None or grip is None or grip.name != name or grip.before is None:
            return Verdict(Check.UNKNOWN, "집기 전후의 유효한 관측이 필요합니다.")
        if not grip.before.surface.same_camera(frame.surface) or any(d.mask is None for d in grip.detections.values()):
            return Verdict(Check.UNKNOWN, "같은 카메라의 전후 깊이 영상과 상자 화소가 필요합니다.")
        before, after = grip.before.surface, frame.surface
        old, new = before.height, after.height
        target, found = grip.detections[name], self._seen.get(name)
        # 가까이 옮긴 목표는 원래 화소를 다시 덮을 수 있으므로 놓을 자리에서 본 상자가 우선한다.
        if name in self._still and (found is None or not self._at_goal(found)):
            return Verdict(Check.NO, "목표가 집기 전 자리에 있습니다.")
        others = [n for n in grip.detections if n != name and not self._turned(n)]
        moved = tuple(n for n in others if n in self._seen and _shifted(grip.detections[n].pose, self._seen[n].pose))
        revealed_support = {n for n in others if n in self._still and not grip.detections[n].sure
                            and n in self._seen and _supports(self._seen[n].pose, target.pose)}
        suspects = tuple(n for n in moved if n not in revealed_support and _carried_with(
            target.pose, None if found is None else found.pose, grip.detections[n].pose, self._seen[n].pose))
        # 일부만 보인 상자는 윤곽이 달라 보이는 것만으로 옮겨졌다고 하지 않는다. 자기 화소의 깊이가 그대로면 모른다고 한다.
        carried = tuple(n for n in suspects
                        if n not in self._still or grip.detections[n].sure and self._seen[n].sure)
        if carried:
            return Verdict(Check.NO, "집기 전에 있던 이웃이 목표와 함께 옮겨졌습니다.", carried)
        absent = [n for n in others if n not in self._still and n not in self._seen]
        gone = tuple(n for n in absent if np.mean((old - new)[grip.detections[n].mask] > DEPTH_MM) >= .5)
        if gone:
            return Verdict(Check.NO, "집기 전에 있던 이웃이 사라졌습니다.", gone)
        if absent or suspects or self._unsure.intersection(others) or any(
                not self._seen[n].sure for n in moved if n not in self._still):
            return Verdict(Check.UNKNOWN, "이웃이 가려졌거나 움직인 이웃을 구분할 수 없습니다.")
        if not all(self._only_turned(n) for n in grip.detections if n != name and self._turned(n)):
            return Verdict(Check.UNKNOWN, "턴테이블 위 상자가 돌기만 했는지 확인할 수 없습니다.")
        if not self._tracks[name].certain:
            return Verdict(Check.UNKNOWN, "집기 대상의 이름을 구분할 수 없습니다.")
        if found is not None and not self._at_goal(found):
            return Verdict(Check.NO, "목표가 집기 전 자리 가까이에 있습니다.")
        if found is None and grip.goal is not None and self._tracks[name].zone == "belt":
            return Verdict(Check.UNKNOWN, "벨트의 놓을 자리에서 목표를 찾지 못했습니다.")
        if any(n not in grip.detections and not (grip.turned is not None and d.zone == "table") and not _supports(d.pose, target.pose)
               and not _keeps_depth(grip.before, frame, d.mask) for n, d in self._seen.items()):
            return Verdict(Check.UNKNOWN, "작업 영역에 집기 전에 없던 상자가 새로 관측됩니다.")

        area, z = before.region(grip.before.work_area), grip.before.work_area.z
        if area is None:
            return Verdict(Check.UNKNOWN, "작업 영역 전체가 카메라 시야에 들어와야 합니다.")
        area = np.logical_or.reduce([area, target.mask, *(grip.detections[n].mask for n in others)])
        # 제자리인 상자는 깊이 변화를 설명하지 않는다. 옮긴 상자와 움직인 이웃만 자기 높이까지 설명한다.
        left = [(d, d.pose.top) for d in (target, *(grip.detections[n] for n in moved))]
        if before.has_blob(area & (old - new > DEPTH_MM) & ~before.explained(left), z, rim=True):
            return Verdict(Check.NO, "설명되지 않는 물체가 사라졌습니다.")
        arrived = [(self._seen[n], min(self._seen[n].pose.top, grip.detections[n].pose.top)) for n in moved]
        if found is not None:
            arrived.append((found, found.pose.top))
        if after.has_blob(area & (new - old > DEPTH_MM) & ~after.explained(arrived), z, rim=True):
            return Verdict(Check.UNKNOWN, "작업 영역에 설명되지 않는 물체나 팔이 있습니다.")
        if after.has_blob(area & ~(np.isfinite(old) & np.isfinite(new)), z):
            return Verdict(Check.UNKNOWN, "작업 영역에 상자를 가릴 수 있는 깊이 결측이 있습니다.")
        # 목표가 있던 자리에는 받침 높이까지의 물체와 이웃만 남아야 한다.
        rest = [self._seen.get(n, grip.detections[n]) for n in others]
        rest = after.explained(arrived + [(d, d.pose.top) for d in rest])
        if after.has_blob(target.mask & (new > target.pose.bottom + DEPTH_MM) & ~rest, z, rim=True):
            return Verdict(Check.UNKNOWN, "목표가 있던 자리에 설명되지 않는 높이가 남아 있습니다.")
        support = target.mask & (np.abs(new - target.pose.bottom) <= DEPTH_MM)
        if target.pose.bottom > z + DEPTH_MM and not after.holds(support, target.pose):
            return Verdict(Check.UNKNOWN, "목표를 받치던 물체가 보이지 않습니다.")
        # 집기 전 윗면에서 드러난 면까지가 상자 하나의 높이여야 한다. 겹쳐 하나로 보인 두 상자가 함께 옮겨진 것을 여기서 가린다.
        level = target.pose.tilt <= FLAT_RAD and np.count_nonzero(support) >= MIN_PIXELS
        if level and abs(float(np.median(new[support])) - target.pose.bottom) > SUPPORT_MM:
            return Verdict(Check.UNKNOWN, "사라진 높이가 상자 하나의 높이와 다릅니다.")
        if not level and not target.sure:
            return Verdict(Check.UNKNOWN, "집기 전 종류가 불확실했고 받치던 면으로도 확인할 수 없습니다.")
        return Verdict(Check.YES, "목표만 원래 자리를 떠났고 다른 상자는 모두 확인됩니다.", moved)

    def confirm_place(self, name: str) -> Verdict:
        """집기 전에 비어 있던 목적지에서 옮긴 상자와 계획한 놓기 자세를 확인한다."""
        frame, grip = self._fresh(name), self._grip
        if frame is None or grip is None or grip.name != name or grip.goal is None or grip.before is None:
            return Verdict(Check.UNKNOWN, "집기 전과 놓은 뒤의 유효한 관측이 필요합니다.")
        if frame.surface.clear(_footprint(grip.goal, grip.goal.bottom)):
            return Verdict(Check.NO, "놓으려던 자리에 받침면이 드러나 있습니다.")
        found = self._observed(name)
        if found is None or not grip.goal_empty:
            why = ("놓인 상자가 다 보이지 않거나 이름을 구분할 수 없습니다." if found is None
                   else "놓기 전에 그 자리가 비어 있었는지 확인할 수 없습니다.")
            return Verdict(Check.UNKNOWN, why)
        if not found.sure:
            return Verdict(Check.UNKNOWN, "놓인 상자의 종류를 하나로 정할 수 없습니다.")
        if not _same_pose(grip.goal, found.pose):
            return Verdict(Check.NO, "관측한 상자가 계획한 놓기 자세에서 벗어났습니다.")
        return Verdict(Check.YES, "비어 있던 목적지에서 종류와 놓기 자세가 일치합니다.")

    def confirm_arrival(self, name: str, center) -> Verdict:
        """안착 후 관측한 상자 중심을 목적지와 비교한다."""
        frame, found = self._fresh(name), self._observed(name)
        if frame is None or found is None or not found.sure:
            return Verdict(Check.UNKNOWN, "이동 뒤 이름이 확실한 상자의 윗면이 보여야 합니다.")
        if np.linalg.norm(found.pose.center - center) > POSITION_MM:
            return Verdict(Check.NO, "관측한 상자가 목적지에 도달하지 않았습니다.")
        return Verdict(Check.YES, "관측한 상자 중심이 목적지 허용 범위 안입니다.")

    def confirm_exit(self, name: str, exit_region: Region) -> Verdict:
        """전진 배출 뒤 대상이 사라졌는지 출구와 이전 위치 사이에서 확인한다."""
        frame, travel = self._fresh(), self._travel.get(name)
        if name in self._identity_changes:
            return Verdict(Check.UNKNOWN, "배출할 상자의 이전 이름을 이어 쓸 수 없습니다.")
        if frame is None or travel is None or not self._tracks[name].certain:
            return Verdict(Check.UNKNOWN, "배출 전 자세와 정지 후 새 관측이 필요합니다.")
        if self._observed(name) is not None:
            return Verdict(Check.NO, "배출 뒤에도 상자가 관측됩니다.")
        origin, exit_x = travel.origin.footprint(), exit_region.polygon[:, 0].max()
        corners = np.vstack((origin, exit_region.polygon))
        (x0, y0), y1 = corners.min(axis=0), corners[:, 1].max()
        sweep = Region(np.array([[x0, y0], [exit_x, y0], [exit_x, y1], [x0, y1]]), exit_region.z)
        if origin[:, 0].min() + travel.lower_mm - FOOTPRINT_MARGIN_MM < exit_x:
            return Verdict(Check.UNKNOWN, "이동 거리의 하한으로는 상자 전체의 출구 통과를 보장할 수 없습니다.")
        peers = [found for n in travel.peers - {name}
                 if n in self._tracks and (found := self._observed(n)) is not None]
        if name in self._seen or not frame.surface.clear(sweep, peers=peers):
            return Verdict(Check.UNKNOWN, "마지막 위치부터 출구까지 빈 벨트를 확인할 수 없습니다.")
        if any(t.kind == self._tracks[name].kind and (n not in travel.peers or not t.certain)
               for n, t in self._tracks.items()):
            return Verdict(Check.UNKNOWN, "같은 종류의 다른 상자와 이름을 구분할 수 없습니다.")
        return Verdict(Check.YES, "상자 전체가 출구를 넘을 이동량이고 배출 경로에 상자가 없습니다.")

    def remove(self, tick: int, name: str, exit_region: Region) -> Verdict:
        """배출이 확인된 상자를 장부에서 제거한다."""
        result = self.confirm_exit(name, exit_region)
        if result.check is Check.YES:
            if tick < max(self._last_motion, self._last_frame):
                raise ValueError("제거 틱은 확인 관측보다 빠를 수 없습니다.")
            self._drop(name)
        return result

    def _drop(self, name: str):
        for records in (self._tracks, self._uncertainty, self._travel, self._before_turn, self._partial_mask):
            records.pop(name, None)
        self._partial.discard(name)
        if self._shift is not None:
            self._shift.origins.pop(name, None)

    def forget(self, tick: int, name: str):
        """사람이 치운 상자를 지운다. 손이 다른 상자를 건드렸을 수 있으므로 집기 전 영상과도 더 비교하지 않는다."""
        self._move(tick)
        self._drop(name)
        if self._grip is not None:
            if self._grip.name == name or self._grip.goal is not None:
                self._grip = None
            else:
                self._grip.detections.pop(name, None)

    def confirm_empty(self, belt: Region) -> Verdict:
        """연속한 서로 다른 두 관측에서 전체 벨트가 빈 상태인지 확인한다."""
        frame, prev = self._fresh(), self._empty_prev
        if frame is None:
            return Verdict(Check.UNKNOWN, "마지막 이동 뒤의 유효한 관측이 필요합니다.")
        if frame.detections:
            return Verdict(Check.NO, "셀에서 상자가 관측됩니다.")
        if self._tracks or prev is None or not prev.valid or prev.tick <= self._last_motion:
            return Verdict(Check.UNKNOWN, "남아 있는 장부 항목 또는 두 장의 빈 관측을 확인해야 합니다.")
        if not all(obs.surface.clear(belt) for obs in (prev, frame)):
            return Verdict(Check.UNKNOWN, "두 관측 모두에서 벨트 전체가 보여야 합니다.")
        return Verdict(Check.YES, "서로 다른 두 관측에서 벨트 전체가 비어 있습니다.")

    def seen_near_plan(self, name: str) -> bool:
        """놓은 상자가 계획한 자리나 집기 전 자리 가까이에 확실한 종류와 이름으로 보이는가."""
        grip, found = self._grip, self._observed(name)
        if self._fresh(name) is None or grip is None or grip.name != name or grip.goal is None or found is None:
            return False
        return found.sure and min(np.linalg.norm(found.pose.center - p.center) for p in (grip.goal, grip.origin.pose)) <= MATCH_MM

    def confirm_top_changed(self, name: str) -> Verdict:
        """전후 윗면 치수 또는 영상으로 식별된 면을 비교한다."""
        frame, before, after = self._fresh(name), self._before_turn.get(name), self._observed(name)
        if frame is None or before is None or after is None or not (before.sure and after.sure):
            return Verdict(Check.UNKNOWN, "같은 상자의 전후 윗면을 확인할 수 없습니다.")
        if before.top_label is not None and after.top_label is not None:
            if before.top_label == after.top_label:
                return Verdict(Check.NO, "전후 영상에서 같은 윗면 표지가 관측됩니다.")
            return Verdict(Check.YES, "전후 영상에서 서로 다른 윗면 표지가 관측됩니다.")
        if np.max(np.abs(np.subtract(before.pose.dims[:2], after.pose.dims[:2]))) > DIMENSION_MM:
            return Verdict(Check.YES, "새 관측에서 윗면 치수가 달라졌습니다.")
        return Verdict(Check.UNKNOWN, "같은 단면 치수에서는 영상 표지로 윗면을 구분해야 합니다.")
