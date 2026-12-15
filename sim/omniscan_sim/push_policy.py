"""어디를 어느 방향으로 밀지 정하는 규칙.

인지 결과(`Observation`)만 보고 밀기 후보를 좋은 순서로 낸다. 시뮬레이터를 쓰지 않는다.
정책은 두 가지다. 규칙 기반 v0와, 비교 기준으로 쓰는 무작위 밀기.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .config import Config
from .geometry import support_extent
from .grasp_model import FingerSlots
from .interfaces import BoxObservation, Observation, PushAction

PUSHABLE_REASONS = ("blocked", "tilted", "too_wide")  # 밀어서 나아질 수 있는 파지 불가 사유


@dataclass(frozen=True)
class PushParams:
    height: float
    tool_half_depth: float
    tool_half_width: float
    approach_gap: float
    max_travel: float
    min_travel: float
    clear_gap: float
    grasp_min_width: float
    grasp_max_width: float
    finger_reach: float  # 손가락이 내려갈 자리의 길이(여유 + 두께)
    finger_width: float
    keep_y: float
    work_zone: tuple[tuple[float, float], tuple[float, float]]
    slots: FingerSlots | None = None  # 손가락이 내려갈 자리. 없으면 finger_reach × finger_width를 양쪽에 쓴다
    walled: bool = False  # 작업 구역이 벽으로 둘러싸여 있는가(고정 트레이)
    wall_overlap: float = 0.010  # 면의 끝에 걸쳐 밀 때 푸셔가 그 면에 걸치는 폭
    wall_angle: float = math.radians(20.0)  # 벽에 붙은 박스의 끝면을 밀 때 안쪽으로 트는 각
    wall_tolerance: float = 0.002  # 벽에 닿은 박스의 위치 오차 허용

    @classmethod
    def from_config(cls, cfg: Config) -> "PushParams":
        push, grasp = cfg.push, cfg.grasp
        pusher = cfg.get("pusher")
        plate = bool(pusher) and float(pusher.plate_width) > 0.0
        return cls(
            height=float(push.height),
            tool_half_depth=float(pusher.tool_half_depth) if plate else float(push.tool_half_depth),
            tool_half_width=float(pusher.plate_width) / 2.0 if plate else float(push.tool_half_width),
            approach_gap=float(push.approach_gap),
            max_travel=float(push.max_travel),
            min_travel=float(push.min_travel),
            clear_gap=float(push.clear_gap),
            grasp_min_width=float(grasp.min_width),
            grasp_max_width=float(grasp.max_width),
            finger_reach=float(grasp.finger_clearance) + float(grasp.finger_thickness),
            finger_width=float(grasp.finger_width),
            keep_y=float(push.keep_y),
            work_zone=(tuple(cfg.work_zone.x_range), tuple(cfg.work_zone.y_range)),
            slots=FingerSlots.from_config(cfg),
            walled=str(cfg.get("layout") or "belt") == "tray",
            wall_overlap=float(push.get("wall_overlap") or 0.010),
            wall_angle=math.radians(float(push.get("wall_angle") or 20.0)),
        )


def _half(box: BoxObservation) -> np.ndarray:
    return np.array(box.size[:2]) / 2.0


def _bottom(box: BoxObservation) -> float:
    return box.position[2] - box.size[2] / 2.0


def _same_layer(a: BoxObservation, b: BoxObservation) -> bool:
    """두 박스의 높이 범위가 겹치는가(밀 때 서로 부딪힐 수 있는가)."""
    return _bottom(a) < b.top_height - 0.004 and _bottom(b) < a.top_height - 0.004


class PushPolicy(ABC):
    name: str = "policy"

    def __init__(self, params: PushParams):
        self.params = params

    @abstractmethod
    def propose(self, obs: Observation) -> list[PushAction]:
        """밀기 후보를 좋은 순서로 낸다. 팔이 닿지 않으면 다음 후보를 쓴다."""

    # ---- 두 정책이 함께 쓰는 계산 ----
    def targets(self, obs: Observation) -> list[BoxObservation]:
        """밀 대상: 파지 불가이고, 위에 얹힌 박스가 없어 푸셔가 닿는 박스."""
        return [b for b in obs.boxes if not b.graspable and not b.has_box_on_top and b.reason in PUSHABLE_REASONS]

    def start_point(self, box: BoxObservation, direction: np.ndarray) -> np.ndarray:
        """박스의 뒤쪽(미는 방향의 반대쪽)에서 푸셔가 내려올 자리."""
        extent = support_extent(_half(box), box.yaw, direction)
        return np.array(box.position[:2]) - direction * (extent + self.params.approach_gap + self.params.tool_half_depth)

    def start_is_free(self, obs: Observation, start: np.ndarray, direction: np.ndarray, push_z: float) -> bool:
        """푸셔가 내려올 자리에 다른 물체가 없는가(높이 지도로 확인)."""
        p = self.params
        half = (p.tool_half_depth + 0.004, p.tool_half_width + 0.004)
        yaw = math.atan2(direction[1], direction[0])
        return obs.heightmap.max_height_in_rect(start, half, yaw) < push_z - 0.003

    def inside_zone(self, points: np.ndarray, tolerance: float = 0.0) -> bool:
        """점들이 모두 작업 구역 안에 있는가."""
        zone_x, zone_y = self.params.work_zone
        points = np.atleast_2d(points)
        return bool(
            points[:, 0].min() >= zone_x[0] - tolerance and points[:, 0].max() <= zone_x[1] + tolerance
            and points[:, 1].min() >= zone_y[0] - tolerance and points[:, 1].max() <= zone_y[1] + tolerance
        )

    def tool_fits(self, start: np.ndarray, direction: np.ndarray) -> bool:
        """푸셔가 내려올 자리가 벽 안쪽인가. 벽이 없는 작업 구역이면 따지지 않는다."""
        p = self.params
        if not p.walled:
            return True
        across = np.array([-direction[1], direction[0]])
        signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
        corners = start + signs[:, :1] * direction * p.tool_half_depth + signs[:, 1:] * across * p.tool_half_width
        return self.inside_zone(corners)

    def make_action(self, box: BoxObservation, direction: np.ndarray, travel: float, start: np.ndarray | None = None) -> PushAction:
        start = self.start_point(box, direction) if start is None else start
        return PushAction(
            start=(float(start[0]), float(start[1])),
            direction=(float(direction[0]), float(direction[1])),
            distance=float(self.params.approach_gap + travel),
            height=float(_bottom(box) + self.params.height),
            target_id=box.id,
        )


class _Rect:
    """예측 계산용 회전 직사각형. 꼭짓점과 축을 미리 구해 둔다."""

    __slots__ = ("box", "center", "half", "axes", "moved")

    def __init__(self, box: BoxObservation):
        self.box = box
        self.center = np.array(box.position[:2], dtype=float)
        self.half = _half(box)
        c, s = math.cos(box.yaw), math.sin(box.yaw)
        self.axes = np.array([[c, s], [-s, c]])  # 길이 방향, 폭 방향
        self.moved = False

    def corners(self, shrink: float = 0.0) -> np.ndarray:
        h = self.half - shrink
        signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
        return self.center + (signs * h) @ self.axes


def _overlap(corners_a: np.ndarray, axes_a: np.ndarray, corners_b: np.ndarray, axes_b: np.ndarray) -> bool:
    for axis in (*axes_a, *axes_b):
        pa, pb = corners_a @ axis, corners_b @ axis
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


class RuleBasedPushPolicy(PushPolicy):
    """규칙 기반 v0: 한 번 밀었을 때의 결과를 간단히 예측해 가장 나은 밀기를 고른다.

    후보: 푸셔가 닿는 박스마다 네 옆면의 법선 방향 × 몇 가지 거리.
    - 푸셔가 내려올 자리(대상의 뒤쪽)가 비어 있어야 한다.
    - 예측: 대상 박스가 미는 방향으로 곧게 가고, 가는 길에 닿는 박스는 함께 밀려간다.
      옆에 붙어 있기만 한 박스는 제자리에 남는다(마찰로 딸려 가는 것은 무시).
    - 밀려간 박스가 작업 구역이나 두 팔이 닿는 띠를 벗어나면 그 앞에서 멈춘다.
    - 예측한 배치에서 파지 가능해지는 박스(양옆에 손가락 틈이 생기는 박스)가 많은 밀기를 고른다.
      같으면 적게 움직이는 쪽을 고른다. 파지 가능해지는 박스가 없으면 이웃과 가장 많이 어긋나는 밀기를 낸다.
    - 작업 구역에 벽이 있으면(고정 트레이): 박스와 푸셔가 벽을 넘지 않게 하고, 푸셔가 함께 미는 박스와
      벽을 따라 미끄러지는 것까지 예측한다. 벽이 손가락 자리를 막은 박스는 끝면을 안쪽으로 비스듬히 밀어
      벽에서 떼어 낸다(`_wall_release`).
    """

    name = "rule"
    TRAVEL_STEP = 0.01
    WALL_SCORE = 5.0  # 벽에서 떼어 내는 밀기의 점수. 파지 가능한 박스를 만드는 밀기(10 이상)보다 낮고 나머지보다 높다
    OFFSET_PENALTY = 0.3  # 면의 가운데가 아니라 끝에 걸쳐 미는 후보에서 깎는 점수
    PIN_PENALTY = 2.0  # 박스의 한 면을 벽 쪽에 가둘 때마다(푸셔가 그 뒤로 못 들어가게 될 때마다) 깎는 점수

    def propose(self, obs: Observation) -> list[PushAction]:
        p = self.params
        pushable = [b for b in obs.boxes if not b.has_box_on_top and b.reason != "occluded"]
        scored: list[tuple[float, PushAction]] = []
        for box in pushable:
            layer = [o for o in obs.boxes if o.id == box.id or _same_layer(box, o)]
            push_z = _bottom(box) + p.height
            for quarter in range(4):
                angle = box.yaw + quarter * math.pi / 2.0
                direction = np.array([math.cos(angle), math.sin(angle)])
                if not p.walled:
                    start = self.start_point(box, direction)
                    if not self.start_is_free(obs, start, direction, push_z):
                        continue
                    for travel, rects in self._predict(box, direction, layer):
                        clear = sum(1 for r in rects if not r.box.has_box_on_top and self._grasp_clear(r, rects))
                        movers = sum(r.moved for r in rects)
                        if clear:
                            score = 10.0 * clear - 0.5 * movers - travel
                        else:
                            score = travel / movers  # 적은 박스를 멀리 옮길수록 이웃과 많이 어긋난다
                        scored.append((score, self.make_action(box, direction, travel)))
                    continue
                # 벽이 있는 트레이: 면의 가운데뿐 아니라 한쪽 끝에 걸쳐 미는 것도 후보에 넣는다.
                # 푸셔가 박스보다 넓으면 가운데를 밀 때 옆 박스까지 함께 밀리기 때문이다.
                across = np.array([-direction[1], direction[0]])
                edge = _half(box)[1 - quarter % 2] + p.tool_half_width - p.wall_overlap
                for lateral in (0.0, edge, -edge):
                    start = self.start_point(box, direction) + across * lateral
                    if not self.tool_fits(start, direction) or not self.start_is_free(obs, start, direction, push_z):
                        continue
                    for travel, rects in self._predict(box, direction, layer, start):
                        clear = sum(1 for r in rects if not r.box.has_box_on_top and self._grasp_clear(r, rects))
                        movers = sum(r.moved for r in rects)
                        pins = sum(max(0, self._pinned(r) - self._pinned(_Rect(r.box))) for r in rects if r.moved)
                        if clear:
                            score = 10.0 * clear - 0.5 * movers - travel - self.PIN_PENALTY * pins
                        else:
                            score = travel / movers - 0.1 * pins
                        if lateral:
                            score -= self.OFFSET_PENALTY  # 끝에 걸쳐 밀면 박스가 돌아 예측이 덜 맞는다
                        scored.append((score, self.make_action(box, direction, travel, start)))
            for order, action in enumerate(self._wall_release(obs, box, push_z)):
                scored.append((self.WALL_SCORE - 0.01 * order, action))
        scored.sort(key=lambda item: -item[0])
        return [action for _, action in scored]

    def _slide_along_walls(self, rects: list[_Rect]) -> bool:
        """벽을 넘어간 박스를 벽 안쪽으로 되돌린다(벽을 따라 미끄러진 것으로 본다).

        되돌리는 거리가 한 걸음의 절반을 넘으면 벽을 향해 미는 것이므로 거짓을 돌려준다.
        """
        zone_x, zone_y = self.params.work_zone
        for rect in rects:
            if not rect.moved:
                continue
            corners = rect.corners()
            shift = np.array([
                max(0.0, zone_x[0] - corners[:, 0].min()) - max(0.0, corners[:, 0].max() - zone_x[1]),
                max(0.0, zone_y[0] - corners[:, 1].min()) - max(0.0, corners[:, 1].max() - zone_y[1]),
            ])
            if np.abs(shift).max() > 0.5 * self.TRAVEL_STEP:
                return False
            rect.center = rect.center + shift
        return True

    def _pinned(self, rect: _Rect) -> int:
        """박스의 네 옆면 가운데, 벽에 가까워 푸셔가 그 뒤로 내려올 수 없는 면의 수."""
        p = self.params
        count = 0
        for axis, half in zip(rect.axes, rect.half):
            for sign in (1.0, -1.0):
                direction = sign * axis
                start = rect.center - direction * (half + p.approach_gap + p.tool_half_depth)
                count += not self.tool_fits(start, direction)
        return count

    def _wall_release(self, obs: Observation, box: BoxObservation, push_z: float) -> list[PushAction]:
        """벽이 손가락 자리를 막은 박스를 벽에서 떼어 내는 밀기.

        벽과 박스 사이에는 푸셔가 들어가지 못해 안쪽으로 곧게 밀 수 없다. 대신 박스의 끝면을
        벽과 나란한 방향에서 안쪽으로 `wall_angle`만큼 비스듬히 민다. 푸셔와 끝면 사이의 마찰이
        박스를 안쪽으로 끌고 간다. 마찰이 받쳐 주는 각(마찰계수 0.4면 약 22도)보다 크게 틀면 미끄러진다.
        """
        p = self.params
        if not p.walled or box.graspable or not p.grasp_min_width <= box.size[1] <= p.grasp_max_width:
            return []
        along = np.array([math.cos(box.yaw), math.sin(box.yaw)])  # 길이 방향
        across = np.array([-along[1], along[0]])  # 폭 방향 = 집는 방향
        center, half = np.array(box.position[:2]), _half(box)
        reach = max(p.slots.fixed_reach, p.slots.jaw_reach)
        tilt = math.tan(p.wall_angle)
        actions = []
        for side in (1.0, -1.0):
            if self.inside_zone(center + side * across * (half[1] + reach)):
                continue  # 이쪽 옆면은 벽에 막혀 있지 않다
            inward = -side * across
            # 푸셔가 박스보다 넓으면 벽을 넘지 않게 안쪽으로 옮겨 댄다.
            swept = p.tool_half_width * math.cos(p.wall_angle) + p.tool_half_depth * math.sin(p.wall_angle)
            lateral = max(0.0, swept + 0.009 - half[1])
            for end in (1.0, -1.0):
                direction = -end * along + inward * tilt
                direction = direction / np.linalg.norm(direction)
                back = p.approach_gap + p.tool_half_depth + p.tool_half_width * math.sin(p.wall_angle)
                start = center + end * along * (half[0] + back) + inward * lateral
                if not self.tool_fits(start, direction) or not self.start_is_free(obs, start, direction, push_z):
                    continue
                travel, rect = 0.0, _Rect(box)
                while travel + self.TRAVEL_STEP <= p.max_travel + 1e-9:
                    rect.center = rect.center + direction * self.TRAVEL_STEP
                    if not self.inside_zone(rect.corners(), p.wall_tolerance):
                        break
                    travel += self.TRAVEL_STEP
                if travel >= p.min_travel - 1e-9:
                    actions.append(self.make_action(box, direction, travel, start))
        actions.sort(key=lambda a: -a.distance)
        return actions

    def _allowed(self, rect: _Rect, origin_y: float) -> bool:
        """박스가 그 자리에 가도 되는가: 작업 구역 안이고, 두 팔이 닿는 띠 밖으로 더 나가지 않는다."""
        zone_x, zone_y = self.params.work_zone
        corners = rect.corners()
        slack = self.params.wall_tolerance if self.params.walled else 0.0  # 벽에 닿은 박스는 벽을 따라 밀 수 있게 한다
        if corners[:, 0].min() < zone_x[0] - slack or corners[:, 0].max() > zone_x[1] + slack:
            return False
        if corners[:, 1].min() < zone_y[0] - slack or corners[:, 1].max() > zone_y[1] + slack:
            return False
        center_y = sum(zone_y) / 2.0
        offset = abs(rect.center[1] - center_y)
        return offset <= self.params.keep_y or offset <= abs(origin_y - center_y) + 1e-9

    def _predict(self, target: BoxObservation, direction: np.ndarray, layer: list[BoxObservation], start: np.ndarray | None = None):
        """대상을 밀었을 때의 배치를 거리별로 예측한다. (거리, 직사각형 목록)을 차례로 낸다.

        `start`를 주면(벽이 있는 트레이) 푸셔가 지나가며 함께 미는 박스와, 벽을 따라 미끄러지는 것도 따진다.
        """
        p = self.params
        rects = [_Rect(b) for b in layer]
        origin_y = {r.box.id: r.center[1] for r in rects}
        next(r for r in rects if r.box.id == target.id).moved = True
        tool_axes = np.array([direction, [-direction[1], direction[0]]])
        tool_signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float) * np.array([p.tool_half_depth, p.tool_half_width])
        travel, results = 0.0, []
        while travel + self.TRAVEL_STEP <= p.max_travel + 1e-9:
            for r in rects:
                if r.moved:
                    r.center = r.center + direction * self.TRAVEL_STEP
            tool = None
            if start is not None:
                tool = start + direction * (p.approach_gap + travel + self.TRAVEL_STEP) + tool_signs @ tool_axes
            # 움직이는 박스나 푸셔에 닿은 박스는 함께 밀려간다.
            grew = True
            while grew:
                grew = False
                for r in rects:
                    if r.moved:
                        continue
                    hit = any(m.moved and _overlap(m.corners(0.001), m.axes, r.corners(), r.axes) for m in rects)
                    if hit or (tool is not None and _overlap(tool, tool_axes, r.corners(0.001), r.axes)):
                        r.moved = True
                        r.center = r.center + direction * self.TRAVEL_STEP
                        grew = True
            if start is not None and not self._slide_along_walls(rects):
                break
            if not all(self._allowed(r, origin_y[r.box.id]) for r in rects if r.moved):
                break
            travel += self.TRAVEL_STEP
            if travel >= p.min_travel - 1e-9:
                snapshot = []
                for r in rects:
                    copy = _Rect(r.box)
                    copy.center, copy.moved = r.center.copy(), r.moved
                    snapshot.append(copy)
                results.append((travel, snapshot))
        return results

    def _grasp_clear(self, rect: _Rect, rects: list[_Rect]) -> bool:
        """예측한 배치에서 이 박스의 집는 방향 양옆에 손가락이 들어갈 틈이 있는가."""
        p = self.params
        box = rect.box
        if box.tilt > math.radians(15.0):
            return False
        slots = p.slots or FingerSlots(p.finger_reach, p.finger_width, p.finger_reach, p.finger_width)
        signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
        others = [o for o in rects if o is not rect]
        for width, along in ((box.size[1], 1), (box.size[0], 0)):  # 폭 방향으로 집기, 길이 방향으로 집기
            if not p.grasp_min_width <= width <= p.grasp_max_width:
                continue
            axis = rect.axes[along]
            axes = np.array([axis, [-axis[1], axis[0]]])
            for flip in (1.0,) if slots.symmetric else (1.0, -1.0):  # 고정 손가락을 어느 쪽에 둘지
                blocked = False
                for finger, half in slots.rects(rect.center, axis, width, flip):
                    corners = finger + (signs * np.array(half)) @ axes
                    if any(_overlap(corners, axes, o.corners(), o.axes) for o in others):
                        blocked = True
                    elif p.walled and not self.inside_zone(corners):
                        blocked = True  # 손가락 자리에 벽이 있다
                    if blocked:
                        break
                if not blocked:
                    return True
        return False


class RandomPushPolicy(PushPolicy):
    """무작위 밀기: 대상 박스와 방향, 거리를 무작위로 고른다. 규칙 기반 정책의 비교 기준이다.

    푸셔가 내려올 자리가 비어 있어야 한다는 조건만 규칙 기반 정책과 같다.
    """

    name = "random"

    def __init__(self, params: PushParams, seed: int = 0):
        super().__init__(params)
        self.rng = np.random.default_rng(seed)

    def propose(self, obs: Observation) -> list[PushAction]:
        p = self.params
        targets = self.targets(obs)
        actions: list[PushAction] = []
        if not targets:
            return actions
        for _ in range(60):
            box = targets[int(self.rng.integers(0, len(targets)))]
            angle = float(self.rng.uniform(-math.pi, math.pi))
            direction = np.array([math.cos(angle), math.sin(angle)])
            travel = float(self.rng.uniform(p.min_travel, p.max_travel))
            start = self.start_point(box, direction)
            if not self.start_is_free(obs, start, direction, _bottom(box) + p.height):
                continue
            actions.append(self.make_action(box, direction, travel))
            if len(actions) >= 8:
                break
        return actions


def make_policy(name: str, cfg: Config, seed: int = 0) -> PushPolicy:
    params = PushParams.from_config(cfg)
    if name == "rule":
        return RuleBasedPushPolicy(params)
    if name == "random":
        return RandomPushPolicy(params, seed)
    raise ValueError(f"알 수 없는 밀기 정책: {name}")
