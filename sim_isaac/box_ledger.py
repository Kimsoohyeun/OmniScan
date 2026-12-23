"""상자 계획 자세와 공정 확인용 관측을 따로 보관한다. 거리와 깊이 단위는 mm다."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from typing import Callable, Literal

import numpy as np

from cell_logic import Box

MATCH_MM = 35.0  # 기존 상부 인지 추적의 기본 대응 거리. 실측 필요.
TOUCH_MM = 55.0  # 밀거나 쓰러진 상자의 추가 위치 불확실성. 실측 필요.
MISS_COST = 1.25  # 문턱 안의 유일한 후보를 미검출보다 우선한다. 실측 필요.
AMBIGUITY_COST = 0.45  # 무차원 대응 비용 차이. 쌓인 상자가 무너지는 경우를 포함한다. 실측 필요.
POSITION_MM = 8.0  # 정지 후 중심점 차이 허용값. 실측 필요.
DIMENSION_MM = 5.0  # 윗면 치수 차이 허용값. 실측 필요.
YAW_RAD = np.deg2rad(12)  # 놓기·이웃 확인에서 긴 변의 방향 허용값. 실측 필요.
DEPTH_MM = 12.0  # 넓은 영역의 극값을 쓴다. 600 mm 합성 깊이 잡음(약 2.2 mm)의 약 5배. 실측 필요.
FOOTPRINT_MARGIN_MM = 5.0  # 상부 인지의 상자 가장자리 위치 오차 여유. 실측 필요.
MIN_PIXELS = 9  # 투영 영역의 최소 유효 픽셀 수. 실측 필요.

Zone = Literal["belt", "table", "storage"]


class Check(Enum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"

    def __bool__(self):
        raise TypeError("Check는 YES, NO, UNKNOWN 중 하나와 명시적으로 비교하세요.")


@dataclass(frozen=True)
class Verdict:
    check: Check
    reason: str
    neighbors: tuple[str, ...] = ()  # 원래 자리에서 함께 사라졌거나 들린 이웃 후보


@dataclass(frozen=True)
class Detection:
    kind: str
    pose: Box
    zone: Zone = "belt"
    top_label: str | None = None  # 영상으로 구별한 윗면의 비교 가능한 표지


@dataclass(frozen=True)
class Region:
    polygon: np.ndarray  # 반시계 또는 시계 방향의 볼록한 바닥 영역 (N, 2)
    z: float


Surface = Callable[[Region], tuple[float, float] | None]


@dataclass(frozen=True)
class Observation:
    tick: int
    detections: tuple[Detection, ...]
    surface: Surface  # 영역의 관측 높이 최솟값·최댓값. 결측 또는 시야 밖이면 None.
    valid: bool = True


def depth_surface(depth: np.ndarray, camera: dict) -> Surface:
    """perception.camera의 보정값과 영상 평면 깊이(mm)로 영역 조회 함수를 만든다."""
    depth = np.array(depth, copy=True)
    eye, rotation = np.array(camera["eye"]), np.array(camera["R"])
    center = np.array([camera["cx"], camera["cy"]])
    focal = np.array([camera["fx"], camera["fy"]])
    height, width = depth.shape

    def read(region: Region) -> tuple[float, float] | None:
        points = np.column_stack((region.polygon, np.full(len(region.polygon), region.z)))
        projected = (points - eye) @ rotation.T
        if np.any(projected[:, 2] <= 0):
            return None
        polygon = projected[:, :2] / projected[:, 2:] * focal + center
        low, high = polygon.min(axis=0), polygon.max(axis=0)
        if np.any(low < 0) or np.any(high > [width, height]):
            return None
        x0, y0 = np.floor(low).astype(int)
        x1, y1 = np.ceil(high).astype(int)
        y, x = np.mgrid[y0:y1, x0:x1]
        pixels = np.stack((x + 0.5, y + 0.5), axis=-1)
        edges = np.roll(polygon, -1, axis=0) - polygon
        offsets = pixels[..., None, :] - polygon
        cross = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
        inside = np.all(cross >= 0, axis=-1) | np.all(cross <= 0, axis=-1)
        values = depth[y0:y1, x0:x1][inside]
        if len(values) < MIN_PIXELS or not np.all(np.isfinite(values) & (values > 0)):
            return None
        rays_xy = (pixels[inside] - center) / focal
        heights = eye[2] + values * (rays_xy @ rotation[:2, 2] + rotation[2, 2])
        return float(heights.min()), float(heights.max())

    return read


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
    jaw_empty: bool | None = None  # 손의 접촉 후보 상태. 집기 성공의 증거로 쓰지 않는다.


@dataclass
class _Grip:
    name: str
    before: dict[str, Track]
    origin: Track
    relative: np.ndarray
    top_label: str | None
    verified: bool = False
    dropped: bool = False
    contact_tick: int = -1


@dataclass(frozen=True)
class _Travel:
    origin: Box
    lower_mm: float
    peers: frozenset[str]


def _copy(box: Box, **changes) -> Box:
    return replace(box, center=box.center.copy(), rot=box.rot.copy(), **changes)


def _zone_surface(frame: Observation, region: Region, *, allow_lower=False) -> bool:
    heights = frame.surface(region)
    if heights is None:
        return False
    low, high = heights
    # 더 높은 설명되지 않는 깊이는 팔 가림 또는 미검출 물체일 수 있다.
    return (np.isfinite(low) and abs(high - region.z) <= DEPTH_MM
            and (allow_lower or abs(low - region.z) <= DEPTH_MM))


def _footprint(box: Box, z: float, margin: float = 0) -> Region:
    axes = np.array(box.axes())
    local = (box.footprint() - box.center[:2]) @ axes.T
    half = np.maximum(np.abs(local).max(axis=0) + margin, 0)
    polygon = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    return Region(polygon @ axes + box.center[:2], z)


def _visible(frame: Observation, box: Box) -> bool:
    return _zone_surface(frame, _footprint(box, box.top, -FOOTPRINT_MARGIN_MM))


def _same_pose(a: Box, b: Box) -> bool:
    if np.linalg.norm(a.center - b.center) > POSITION_MM:
        return False
    if np.max(np.abs(np.subtract(a.dims, b.dims))) > DIMENSION_MM:
        return False
    # 대칭인 윗면은 90도, 그 외는 180도 차이가 같은 윤곽이다.
    period = np.pi / 2 if abs(a.dims[0] - a.dims[1]) <= DIMENSION_MM else np.pi
    return abs((a.yaw - b.yaw + period / 2) % period - period / 2) <= YAW_RAD


def _assign(rows: list[list[tuple[int, float]]]) -> tuple[list[int], set[int], set[int]]:
    """검출 비트마스크로 최저비용 대응과 근소한 모든 대안에서 달라지는 행을 찾는다."""
    @lru_cache(maxsize=None)
    def best(i, used):
        if i == len(rows):
            return 0.0, -1
        return min((cost + best(i + 1, used | bit)[0], j)
                   for j, cost, bit in options[i] if not used & bit)

    options = [[(-1, MISS_COST, 0)] + [(j, cost, 1 << j) for j, cost in row] for row in rows]
    ceiling = best(0, 0)[0] + AMBIGUITY_COST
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
    return chosen, ambiguous, uncertain_detections


class BoxLedger:
    """한 제어 틱 순서로 이동 사건과 상부 관측을 받는다."""

    def __init__(self):
        self._tracks: dict[str, Track] = {}
        self._seen: dict[str, Detection] = {}
        self._uncertainty: dict[str, float] = {}
        self._last_motion = self._scene_motion = self._last_frame = -1
        self._frame: Observation | None = None
        self._empty_prev: Observation | None = None
        self._next_name = 0
        self._grip: _Grip | None = None
        self._place: dict[str, tuple[Box, bool]] = {}
        self._before_turn: dict[str, Detection] = {}
        self._travel: dict[str, _Travel] = {}

    def _move(self, tick: int, *, scene=True):
        if tick < max(self._last_motion, self._last_frame):
            raise ValueError("이동 틱은 장부의 최신 틱보다 빠를 수 없습니다.")
        self._last_motion = tick
        if scene:
            self._scene_motion = tick

    def box(self, name: str) -> Track:
        """계획에 사용할 자세와 근거, 마지막 관측 틱과 이름 번호를 읽는다."""
        track = self._tracks[name]
        return replace(track, pose=_copy(track.pose))

    def pile(self) -> list[Box]:
        """가려진 상자까지 포함하여 벨트 위 계획 자세를 돌려준다."""
        poses = [_copy(t.pose) for t in self._tracks.values() if t.zone == "belt"]
        grip = self._grip
        if grip is not None and grip.origin.zone == "belt" and (not grip.verified or grip.dropped):
            poses.append(_copy(grip.origin.pose))
        return poses

    def observe(self, frame: Observation) -> tuple[str, ...]:
        """이동 뒤 새 프레임을 반영하고 검출 순서대로 이름을 돌려준다."""
        if frame.tick <= max(self._last_motion, self._last_frame):
            return ()
        self._empty_prev = self._frame if self._frame is not None and not self._frame.detections else None
        self._frame, self._last_frame = frame, frame.tick
        self._seen = {}
        if not frame.valid:
            self._tracks = {n: replace(t, occluded=True) for n, t in self._tracks.items()}
            return ()
        names = list(self._tracks)
        rows = []
        for name in names:
            track = self._tracks[name]
            ref = self._grip.origin if track.zone == "hand" else track
            uncertainty = self._uncertainty.get(name, 0.0)
            row = []
            for j, found in enumerate(frame.detections):
                if found.kind != ref.kind or found.zone != ref.zone:
                    continue
                distance = np.linalg.norm(found.pose.center - ref.pose.center)
                if track.source == "predicted" and name in self._travel:
                    start = self._travel[name].origin
                    distance = min(distance, np.linalg.norm(found.pose.center - start.center))
                if distance <= MATCH_MM + uncertainty:
                    row.append((j, max(0, distance - uncertainty) / MATCH_MM))
            rows.append(row)
        assigned, ambiguous, uncertain_detections = _assign(rows)
        detected_names = {}
        for i, (name, j) in enumerate(zip(names, assigned)):
            track = self._tracks[name]
            if i in ambiguous and track.certain:
                track = replace(track, certain=False, epoch=track.epoch + 1)
            if j < 0:
                self._tracks[name] = replace(track, occluded=True)
                continue
            found = frame.detections[j]
            detected_names[j] = name
            self._seen[name] = replace(found, pose=_copy(found.pose, id=name))
            track = replace(track, observed_tick=frame.tick)
            if track.zone != "hand":
                track = replace(track, pose=self._seen[name].pose, source="observed")
                self._uncertainty.pop(name, None)
            self._tracks[name] = replace(track, occluded=not _visible(frame, found.pose))
        for j, found in enumerate(frame.detections):
            if j in detected_names:
                continue
            name = f"track{self._next_name}"
            self._next_name += 1
            pose = _copy(found.pose, id=name)
            self._seen[name] = replace(found, pose=pose)
            certain = j not in uncertain_detections
            self._tracks[name] = Track(pose, found.kind, found.zone, "observed", frame.tick,
                                       occluded=not _visible(frame, pose), certain=certain)
            detected_names[j] = name
        if self._grip is not None:
            check = self.confirm_lift(self._grip.name).check
            if check is not Check.UNKNOWN:
                self._grip.verified = check is Check.YES
        return tuple(detected_names[j] for j in range(len(frame.detections)))

    def belt_move(self, tick: int, distance: float, uncertainty: float):
        """벨트의 X축 추정 이동(mm)과 양쪽 오차 한계(mm)를 반영한다."""
        if not np.isfinite([distance, uncertainty]).all() or uncertainty < 0:
            raise ValueError("벨트 이동과 오차는 유한해야 하고 오차는 0 이상이어야 합니다.")
        self._move(tick)
        peers = frozenset(self._tracks)
        for name, track in self._tracks.items():
            if track.zone != "belt":
                continue
            if track.source == "observed" and not track.occluded:
                self._travel[name] = _Travel(track.pose, 0.0, peers)
            if name in self._travel:
                travel = self._travel[name]
                self._travel[name] = replace(travel, lower_mm=travel.lower_mm + distance - uncertainty)
            self._uncertainty[name] = self._uncertainty.get(name, 0) + uncertainty
            pose = replace(track.pose, center=track.pose.center + [distance, 0, 0])
            self._tracks[name] = replace(track, pose=pose, source="predicted")

    def arm_touch(self, tick: int, names: tuple[str, ...]):
        """팔에 의해 움직일 수 있는 상자와 이웃의 추정 오차를 넓힌다."""
        tracks = [self._tracks[n] for n in names]
        self._move(tick)
        for name, track in zip(names, tracks):
            self._uncertainty[name] = max(self._uncertainty.get(name, 0), TOUCH_MM)
            self._travel.pop(name, None)
            self._place.pop(name, None)
            self._before_turn.pop(name, None)
            self._tracks[name] = replace(track, source="predicted")

    def grip(self, tick: int, name: str, hand: np.ndarray, relative: np.ndarray):
        """집기 전 장면을 보관하고 손 기준 상자 변환(4×4)을 기록한다."""
        if self._grip is not None:
            raise ValueError("이미 집기 결과를 추적 중입니다.")
        origin = self._tracks[name]
        prior = self._fresh()
        before = dict(self._tracks) if prior is not None and name in self._seen and not origin.occluded else {}
        label = self._seen[name].top_label if before else None
        self._move(tick)
        self._travel.pop(name, None)
        self._place.pop(name, None)
        self._before_turn.pop(name, None)
        self._grip = _Grip(name, before, origin, np.array(relative, copy=True), label)
        self.move_hand(tick, hand)

    def move_hand(self, tick: int, hand: np.ndarray):
        """손의 작업 셀 변환(4×4)에서 손 안 계획 자세를 갱신한다."""
        grip = self._grip
        if grip is None:
            raise ValueError("추적 중인 집기가 없습니다.")
        self._move(tick, scene=False)
        track = self._tracks[grip.name]
        transform = hand @ grip.relative
        pose = replace(track.pose, center=transform[:3, 3], rot=transform[:3, :3])
        self._tracks[grip.name] = replace(track, pose=pose, zone="hand", source="hand",
                                          occluded=True, jaw_empty=None)

    def grip_contact(self, tick: int, *, empty_jaw: bool):
        """움직임 뒤의 빈손 각 또는 접촉 후보를 기록한다."""
        grip = self._grip
        if grip is None:
            raise ValueError("추적 중인 집기가 없습니다.")
        if tick <= max(self._last_motion, grip.contact_tick) or tick < self._last_frame:
            return
        grip.contact_tick = tick
        grip.dropped |= empty_jaw
        self._tracks[grip.name] = replace(self._tracks[grip.name], jaw_empty=empty_jaw)

    def place(self, tick: int, name: str, pose: Box, zone: Zone = "belt"):
        """놓을 계획 자세를 기록하고 집기와 목적지의 사전 증거를 연결한다."""
        grip = self._grip
        if grip is None or grip.name != name:
            raise ValueError("추적 중인 상자만 놓을 수 있습니다.")
        prior = self._frame
        clear = (grip.verified and not grip.dropped and prior is not None and prior.valid
                 and prior.tick > self._scene_motion
                 and _zone_surface(prior, _footprint(pose, pose.bottom)))
        self._move(tick)
        self._before_turn.pop(name, None)
        if name in grip.before:
            self._before_turn[name] = Detection(grip.origin.kind, grip.origin.pose, grip.origin.zone, grip.top_label)
        pose = _copy(pose, id=name)
        self._place[name] = pose, clear
        self._tracks[name] = replace(self._tracks[name], pose=pose, zone=zone,
                                     source="predicted", jaw_empty=None)
        self._grip = None

    def turntable_rotate(self, tick: int, pivot, radians: float):
        """턴테이블 위 자세를 작업 셀의 수직축 주위로 회전시켜 예측한다."""
        scene = self._fresh()
        self._move(tick)
        c, s = np.cos(radians), np.sin(radians)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pivot = np.asarray(pivot)
        for name, track in self._tracks.items():
            if track.zone != "table":
                continue
            self._before_turn.pop(name, None)
            if scene is not None and name in self._seen:
                self._before_turn[name] = self._seen[name]
            center = pivot + rotation @ (track.pose.center - pivot)
            pose = replace(track.pose, center=center, rot=rotation @ track.pose.rot)
            self._tracks[name] = replace(track, pose=pose, source="predicted")

    def _fresh(self) -> Observation | None:
        frame = self._frame
        return frame if frame is not None and frame.valid and frame.tick > self._last_motion else None

    def _observed(self, name: str) -> Detection | None:
        track = self._tracks[name]
        return self._seen.get(name) if track.certain and not track.occluded else None

    def confirm_lift(self, name: str) -> Verdict:
        """목표의 원래 자리가 비고 이웃이 제자리에 있는지 확인한다."""
        grip, frame = self._grip, self._fresh()
        if grip is not None and grip.name == name and grip.dropped:
            return Verdict(Check.NO, "운반 도중 그리퍼가 빈손 각으로 닫혔습니다.")
        if grip is None or grip.name != name or frame is None or name not in grip.before:
            return Verdict(Check.UNKNOWN, "집기 전후의 유효한 관측이 필요합니다.")
        before = grip.before[name]
        target = self._observed(name)
        if target is not None and _same_pose(before.pose, target.pose):
            return Verdict(Check.NO, "목표가 집기 전 자리에 있습니다.")
        missing, moved, unclear = [], [], False
        for other, track in grip.before.items():
            if other == name:
                continue
            found = self._observed(other)
            if found is not None:
                if found.pose.center[2] > track.pose.center[2] + POSITION_MM:
                    missing.append(other)
                elif not _same_pose(track.pose, found.pose):
                    moved.append(other)
            elif (self._tracks[other].certain
                  and _zone_surface(frame, _footprint(track.pose, track.pose.bottom), allow_lower=True)):
                missing.append(other)
            else:
                unclear = True
        if missing:
            return Verdict(Check.NO, "이웃도 원래 자리에서 사라졌거나 위로 움직였습니다.", tuple(missing))
        if moved:
            return Verdict(Check.NO, "집는 동안 이웃 상자 위치가 달라졌습니다.")
        if (unclear or self._tracks.keys() - grip.before.keys() or name in self._seen
                or not self._tracks[name].certain
                or not _zone_surface(frame, _footprint(before.pose, before.pose.bottom), allow_lower=True)):
            return Verdict(Check.UNKNOWN, "목표의 받침면이나 이웃의 위치를 확인할 수 없습니다.")
        return Verdict(Check.YES, "목표 자리에서 받침 높이가 보이고 이웃은 모두 제자리에 있습니다.")

    def confirm_place(self, name: str) -> Verdict:
        """목적지에서 해당 종류와 계획한 놓기 자세를 확인한다."""
        frame, expected = self._fresh(), self._place.get(name)
        if frame is None or expected is None:
            return Verdict(Check.UNKNOWN, "놓은 뒤의 유효한 관측이 필요합니다.")
        pose, clear = expected
        if _zone_surface(frame, _footprint(pose, pose.bottom)):
            return Verdict(Check.NO, "놓으려던 자리에 받침면이 드러나 있습니다.")
        found = self._observed(name)
        if found is None or not clear:
            return Verdict(Check.UNKNOWN, "놓인 상자의 시야, 이름 또는 놓기 전 빈자리를 확인할 수 없습니다.")
        if any(n != name and t.kind == found.kind and self._observed(n) is None
               for n, t in self._tracks.items()):
            return Verdict(Check.UNKNOWN, "같은 종류의 다른 상자 위치가 확인되지 않습니다.")
        if not _same_pose(pose, found.pose):
            return Verdict(Check.NO, "관측한 상자가 계획한 놓기 자세에서 벗어났습니다.")
        return Verdict(Check.YES, "빈자리였던 목적지에서 종류와 놓기 자세가 일치합니다.")

    def confirm_arrival(self, name: str, center) -> Verdict:
        """안착 후 관측한 상자 중심을 목적지와 비교한다."""
        frame, found = self._fresh(), self._observed(name)
        if frame is None or found is None:
            return Verdict(Check.UNKNOWN, "이동 뒤 이름이 확실한 상자의 윗면이 보여야 합니다.")
        if np.linalg.norm(found.pose.center - center) > POSITION_MM:
            return Verdict(Check.NO, "관측한 상자가 목적지에 도달하지 않았습니다.")
        return Verdict(Check.YES, "관측한 상자 중심이 목적지 허용 범위 안입니다.")

    def confirm_exit(self, name: str, exit_region: Region) -> Verdict:
        """전진 배출 뒤 대상이 사라졌는지 출구와 이전 위치 사이에서 확인한다."""
        frame, travel = self._fresh(), self._travel.get(name)
        if frame is None or travel is None or not self._tracks[name].certain:
            return Verdict(Check.UNKNOWN, "배출 전 자세와 정지 후 새 관측이 필요합니다.")
        found = self._observed(name)
        if found is not None:
            return Verdict(Check.NO, "배출 뒤에도 상자가 관측됩니다.")
        origin = travel.origin
        exit_x = exit_region.polygon[:, 0].max()
        x0, y0 = np.minimum(origin.footprint().min(axis=0), exit_region.polygon.min(axis=0))
        x1, y1 = exit_region.polygon.max(axis=0)
        y1 = max(y1, origin.footprint()[:, 1].max())
        sweep = Region(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), exit_region.z)
        if origin.footprint()[:, 0].min() + travel.lower_mm - POSITION_MM < exit_x:
            return Verdict(Check.UNKNOWN, "이동 거리의 하한으로는 상자 전체의 출구 통과를 보장할 수 없습니다.")
        if name in self._seen or not _zone_surface(frame, sweep):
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
            for records in (self._tracks, self._uncertainty, self._travel, self._place, self._before_turn):
                records.pop(name, None)
        return result

    def confirm_empty(self, belt: Region) -> Verdict:
        """연속한 서로 다른 두 관측에서 전체 벨트가 빈 상태인지 확인한다."""
        frame, prev = self._fresh(), self._empty_prev
        if frame is None:
            return Verdict(Check.UNKNOWN, "마지막 이동 뒤의 유효한 관측이 필요합니다.")
        if frame.detections:
            return Verdict(Check.NO, "셀에서 상자가 관측됩니다.")
        if self._tracks or prev is None or not prev.valid or prev.tick <= self._last_motion:
            return Verdict(Check.UNKNOWN, "남아 있는 장부 항목 또는 두 장의 빈 관측을 확인해야 합니다.")
        if not all(_zone_surface(obs, belt) for obs in (prev, frame)):
            return Verdict(Check.UNKNOWN, "두 관측 모두에서 벨트 전체가 보여야 합니다.")
        return Verdict(Check.YES, "서로 다른 두 관측에서 벨트 전체가 비어 있습니다.")

    def confirm_top_changed(self, name: str) -> Verdict:
        """전후 윗면 치수 또는 영상으로 식별된 면을 비교한다."""
        frame, before, after = self._fresh(), self._before_turn.get(name), self._observed(name)
        if (frame is None or before is None or after is None
                or (name in self._place and not self._place[name][1])):
            return Verdict(Check.UNKNOWN, "같은 상자의 전후 윗면을 확인할 수 없습니다.")
        if before.top_label is not None and after.top_label is not None:
            if before.top_label == after.top_label:
                return Verdict(Check.NO, "전후 영상에서 같은 윗면 표지가 관측됩니다.")
            return Verdict(Check.YES, "전후 영상에서 서로 다른 윗면 표지가 관측됩니다.")
        if np.max(np.abs(np.subtract(before.pose.dims[:2], after.pose.dims[:2]))) > DIMENSION_MM:
            return Verdict(Check.YES, "새 관측에서 윗면 치수가 달라졌습니다.")
        return Verdict(Check.UNKNOWN, "같은 단면 치수에서는 영상 표지로 윗면을 구분해야 합니다.")
