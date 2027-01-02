"""작업 셀의 판단 규칙. Isaac Sim과 실제 장비가 함께 쓸 수 있게 numpy만 쓴다.

- 집을 수 있는지: 위에 다른 박스가 없고, 손가락 두 개가 내려갈 자리가 비어 있어야 한다 (계획서 6.2의 3번)
- 어디를 밀지: 박스마다 네 방향으로 밀어 보는 계산을 해서, 집을 수 있는 박스가 가장 많아지는 밀기를 고른다
- 면 보여주기: 든 박스의 면이 검사 카메라를 똑바로 보게 하는 팔 자세를 찾는다 (계획서 6.3)
- 판정: 바코드와 외관으로 정상, 파손, 신상품, 바코드 훼손, 판단 보류를 나눈다 (계획서 3.1)

길이 mm, 각도 rad. 박스 좌표계는 box_model.py와 같다 (x 길이, y 폭, z 높이).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

# 계획서 6.2: 손끝 두께 + 좌표 오차 + 깊이 오차. 오차를 약 10mm로 보고 고정 손가락 20, 움직이는 손가락 30에서 시작한다
FIXED_CLEAR = 20.0
MOVING_CLEAR = 30.0
FINGER_SPAN = 22.0  # 박스 길이 방향으로 손가락이 차지하는 폭 (17mm + 여유)
MAX_TILT = math.radians(15)
GRASP_SHIFTS = (0, 5, -5, 10, -10, 15, -15, 20, -20, 25, -25)  # 박스 가운데에서 벗어나 잡는 거리 후보
PUSH_DISTANCES = (30.0, 45.0)  # 계획서 6.2의 5번: 3~5cm만 밀고 다시 본다
PUSH_GAP = 8.0  # 박스 면에서 이만큼 떨어진 곳에 푸셔를 내린다
PUSH_OVERLAP_BASE = 1.0  # 떨어져 있던 이웃에 대한 기존 겹침 한도 (mm)
PUSH_OVERLAP_SLACK = 0.5  # 맞닿은 이웃을 따라 밀 때 인지 오차 여유 (mm)
PUSH_OVERLAP_LIMIT = 3.0  # 처음 겹침이 이보다 크면 인지 오차로 보지 않는다. 늘린 허용값도 이 값을 넘지 않는다 (mm)
WALL_MARGIN = 3.0
WALL_PUSH_CLEAR = 7.0  # 트레이 벽 위로 밀 때 벽 윗면에서 푸셔 기준점까지 높이 (기준점이 바닥보다 4mm 위라 벽 위로 3mm 뜸)
MIN_PUSH_CONTACT = 10.0  # 벽 위로 밀 때 푸셔 기준점이 박스 윗면보다 최소 이만큼 아래여야 한다 (접촉 높이 14mm 이상)
TIP_CLEAR = 5.0  # 낮은 박스를 잡을 때 손끝과 박스 바닥 사이에 남길 높이. 잡는 깊이를 이만큼 얕게 한다


@dataclass
class Box:
    """박스 하나의 관측. 지금은 시뮬레이션 정답으로 채운다."""

    id: str
    product: int
    center: np.ndarray  # (3,)
    rot: np.ndarray  # (3, 3) 박스 축 -> 작업 셀 축
    size: tuple[float, float, float]
    barcode: str = "top"
    # footprint 캐시. 계획은 같은 박스의 발자국을 수만 번 묻는다. replace()로 만든 새 박스는 비운 채로 시작한다 (init=False)
    _fp: tuple | None = field(default=None, init=False, repr=False, compare=False)  # (center, rot, 발자국)

    @property
    def top(self) -> float:
        return float(self.center[2] + np.abs(self.rot[2]) @ np.asarray(self.size) / 2)

    @property
    def bottom(self) -> float:
        return float(self.center[2] - np.abs(self.rot[2]) @ np.asarray(self.size) / 2)

    @property
    def tilt(self) -> float:
        """수직에 가장 가까운 박스 축이 수직에서 벗어난 각. 옆으로 눕힌(굴린) 박스도 반듯하면 0이다."""
        return float(math.acos(np.clip(np.abs(self.rot[2]).max(), -1, 1)))

    @property
    def lying(self) -> tuple[int, int, int]:
        """지금 놓인 자세에서 (길이, 폭, 높이)가 되는 박스 축 번호. 끝면으로 선 박스는 높이가 박스의 x축이 된다."""
        up = int(np.argmax(np.abs(self.rot[2])))
        a, b = (i for i in range(3) if i != up)
        return (a, b, up) if self.size[a] >= self.size[b] else (b, a, up)

    @property
    def dims(self) -> tuple[float, float, float]:
        """지금 놓인 자세에서 본 (수평으로 긴 쪽, 짧은 쪽, 높이)."""
        return tuple(float(self.size[i]) for i in self.lying)

    @property
    def yaw(self) -> float:
        """수평으로 긴 쪽의 방향각. 누운 박스에서는 박스 길이 방향이다."""
        a = self.lying[0]
        return float(math.atan2(self.rot[1, a], self.rot[0, a]))

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """바닥에 놓인 박스의 (길이 방향, 폭 방향) 수평 단위 벡터."""
        a = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        return a, np.array([-a[1], a[0]])

    def footprint(self) -> np.ndarray:
        """위에서 본 네 꼭짓점 (4, 2). 기울어진 박스도 꼭짓점 8개를 내려 둘러싼 사각형으로 본다.
        계산할 때의 center, rot과 같으면 앞 결과를 돌려준다 (제자리에서 바꾼 박스는 다시 계산, 돌려준 배열은 읽기 전용)."""
        if self._fp is not None and np.array_equal(self._fp[0], self.center) and np.array_equal(self._fp[1], self.rot):
            return self._fp[2]
        a, b = self.axes()
        half = np.asarray(self.size) / 2
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        flat = (corners @ self.rot.T)[:, :2]
        u, v = flat @ a, flat @ b
        c = self.center[:2]
        fp = np.array([c + a * x + b * y for x, y in ((u.min(), v.min()), (u.max(), v.min()), (u.max(), v.max()), (u.min(), v.max()))])
        fp.flags.writeable = False
        self._fp = (np.array(self.center, copy=True), np.array(self.rot, copy=True), fp)
        return fp


@dataclass(frozen=True)
class Grasp:
    box_id: str
    point: np.ndarray  # 잡는 점: 박스 폭의 가운데, 윗면에서 깊이만큼 아래가 아니라 잡는 높이
    finger_yaw: float  # 고정 손가락 -> 움직이는 손가락 방향
    shift: float  # 잡는 면을 따라 가운데에서 벗어난 거리
    end_width: float | None = None  # 끝면 집기에서 두 손가락 사이로 들어오는 박스 길이


@dataclass(frozen=True)
class Push:
    box_id: str
    start: np.ndarray  # 푸셔 면의 가운데가 처음 내려오는 자리 (x, y)
    direction: np.ndarray  # 단위 벡터
    distance: float  # 박스가 움직일 거리
    gain: float  # 민 뒤 집을 수 있는 박스가 몇 개 늘어나는가. 1보다 작으면 다음 밀기를 위한 준비 밀기 (pushes의 lookahead)
    height: float = 0.0  # 푸셔 기준 높이 (z). 0이면 호출 쪽 기본 높이를 쓴다
    fork_gap: float | None = None  # 포크 밀기 때 두 손가락 사이 벌림
    turned: bool = False  # 포크 밀기 때 손목을 180도 돌려 움직이는 턱을 반대쪽에 둔다

    @property
    def end(self) -> np.ndarray:
        return self.start + self.direction * (self.distance + PUSH_GAP)


@dataclass
class Tray:
    half: float  # 트레이 안쪽 반폭
    floor: float  # 바닥 높이
    wall_top: float


def _sep_axis_overlap(p: np.ndarray, q: np.ndarray, margin: float = 0.0) -> bool:
    """볼록 다각형 두 개가 겹치는가 (분리축 정리). margin만큼 넓혀서 본다."""
    for poly in (p, q):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-edge[1], edge[0]]) / (np.linalg.norm(edge) + 1e-12)
            a, b = p @ n, q @ n
            if a.max() + margin <= b.min() or b.max() + margin <= a.min():
                return False
    return True


def _overlap_depth(p: np.ndarray, q: np.ndarray) -> float:
    """모든 분리축 중 가장 작은 겹침 깊이. 음수면 떨어져 있다."""
    edges = np.concatenate([np.roll(poly, -1, axis=0) - poly for poly in (p, q)])
    axes = np.column_stack((-edges[:, 1], edges[:, 0])) / (np.linalg.norm(edges, axis=1)[:, None] + 1e-12)
    a, b = p @ axes.T, q @ axes.T
    return float(np.minimum(a.max(axis=0) - b.min(axis=0), b.max(axis=0) - a.min(axis=0)).min())


def push_allowances(boxes: list[Box], floor: float) -> dict[frozenset, float]:
    """밀 때 허용할 겹침을 기본값(PUSH_OVERLAP_BASE)보다 늘릴 박스 쌍 {두 id: mm}.
    바닥에 나란히 놓인 박스는 실제로 겹칠 수 없으므로 조금 겹쳐 보이면 인지 오차다.
    기대거나 얹힌 박스는 위에서 보면 정말로 겹쳐 있으므로 늘리지 않는다."""
    flat = [b for b in boxes if b.tilt <= MAX_TILT and b.bottom <= floor + 5]
    out = {}
    for a, b in itertools.combinations(flat, 2):
        depth = _overlap_depth(a.footprint(), b.footprint())
        if PUSH_OVERLAP_BASE - PUSH_OVERLAP_SLACK < depth <= PUSH_OVERLAP_LIMIT:
            out[frozenset((a.id, b.id))] = min(depth + PUSH_OVERLAP_SLACK, PUSH_OVERLAP_LIMIT)
    return out


def rect(center, along, across, half_along: float, half_across: float) -> np.ndarray:
    c = np.asarray(center, float)
    return np.array([c + along * x + across * y for x, y in
                     ((-half_along, -half_across), (half_along, -half_across), (half_along, half_across), (-half_along, half_across))])


def covered(box: Box, boxes: list[Box]) -> bool:
    """다른 박스가 위에 얹혀 있는가."""
    return any(o.id != box.id and o.bottom > box.top - 8 and _sep_axis_overlap(box.footprint(), o.footprint(), -2)
               for o in boxes)


def _blocked(poly: np.ndarray, low: float, boxes: list[Box], skip: str, tray: Tray) -> bool:
    """손가락이나 푸셔가 차지할 자리(poly, 아래 끝 높이 low)에 다른 박스나 트레이 벽이 있는가."""
    if low < tray.wall_top and (np.abs(poly) > tray.half - WALL_MARGIN).any():
        return True
    return any(o.id != skip and o.top > low + 1 and _sep_axis_overlap(poly, o.footprint()) for o in boxes)


def grip_depth(box: Box, depth: float) -> float:
    """윗면에서 손끝까지 내려갈 깊이. 박스가 낮으면 손끝이 바닥에 닿지 않게 얕게 잡는다."""
    return min(depth, box.dims[2] - TIP_CLEAR)


def grasps(box: Box, boxes: list[Box], tray: Tray, depth: float, tip_to_grip: float, max_tilt: float = MAX_TILT,
           clear: tuple[float, float] | None = None, *, end_max: float = 0.0,
           end_clear: float = 20.0, finger_span: float = FINGER_SPAN,
           guide: tuple[float, float] | None = None) -> list[Grasp]:
    """이 박스를 위에서 집을 수 있는 방법. 좋은 것부터. 집을 수 없으면 빈 목록.
    잡는 점은 윗면에서 grip_depth만큼 내려간 손끝보다 tip_to_grip(so101.GRIP_DEPTH) 위다.
    clear: 박스 면에서 (고정 손가락 쪽, 움직이는 손가락 쪽)으로 비어 있어야 하는 폭 (mm). None이면 FIXED_CLEAR, MOVING_CLEAR.
    guide: 벨트 옆 가이드의 (|y|, 윗면 높이 z). 손끝이 이 높이보다 낮으면 손가락 자리가 |y|를 넘지 못한다."""
    if box.tilt > max_tilt or covered(box, boxes):
        return []
    low, candidates = _grasp_candidates(box, tray, depth, tip_to_grip, clear, end_max, end_clear, finger_span, guide)
    return [g for g, fingers in candidates if not any(_blocked(p, low, boxes, box.id, tray) for p in fingers)]


def _grasp_candidates(box, tray, depth, tip_to_grip, clear, end_max, end_clear, finger_span, guide):
    """다른 박스와 무관한 집기 자세와 두 손가락 자리."""
    fixed_clear, moving_clear = clear or (FIXED_CLEAR, MOVING_CLEAR)
    along, across = box.axes()
    length, width, _ = box.dims
    low = box.top - grip_depth(box, depth)
    out = []
    frames = [(along, across, length, width, fixed_clear, moving_clear, None)]
    if length - width < 1:  # 끝면으로 선 박스는 위에서 보면 정사각형이라 어느 두 면을 잡아도 같다
        frames.append((across, along, length, width, fixed_clear, moving_clear, None))
    elif length <= end_max:
        frames.append((across, along, width, length, end_clear, end_clear, length))
    for frame, shift, sign in itertools.product(frames, GRASP_SHIFTS, (1, -1)):
        along, across, face_len, opening, fixed_clear, moving_clear, end_width = frame
        if abs(shift) + finger_span / 2 > face_len / 2:
            continue
        mid = box.center[:2] + along * shift
        fixed = mid - sign * across * (opening / 2 + fixed_clear / 2)
        moving = mid + sign * across * (opening / 2 + moving_clear / 2)
        fingers = (rect(fixed, along, across, finger_span / 2, fixed_clear / 2),
                   rect(moving, along, across, finger_span / 2, moving_clear / 2))
        if low < tray.wall_top and any((np.abs(p) > tray.half - WALL_MARGIN).any() for p in fingers):
            continue
        if guide and low < guide[1] and any(np.abs(poly[:, 1]).max() > guide[0] for poly in fingers):
            continue
        yaw = math.atan2(sign * across[1], sign * across[0])
        out.append((Grasp(box.id, np.array([*mid, low + tip_to_grip]), yaw, shift, end_width), fingers))
    return low, out


class GraspGeometryCache:
    """한 번의 밀기 탐색에서 자세가 같은 박스 쌍의 집기 방해를 재사용한다."""

    def __init__(self, tray, tip_to_grip, clear, end_max, end_clear, finger_span, guide):
        self.geometry = (tray, tip_to_grip, clear, end_max, end_clear, finger_span, guide)
        self.candidates = {}
        self.clear_masks = {}
        self.poses = {}

    def _pose(self, b):
        # 가상 밀기로 만든 박스도 id와 좌표·자세가 정확히 같으면 결과를 공유한다.
        key = (b.id, b.center.dtype, b.center.tobytes(), b.rot.dtype, b.rot.tobytes(), tuple(b.size))
        pose = self.poses.get(key)
        if pose is None:
            self.poses[key] = pose = (len(self.poses), b.footprint(), b.bottom, b.top)
        return pose

    def grasps(self, b, boxes, depth):
        if b.tilt > MAX_TILT:
            return []
        pose, footprint, _, top = self._pose(b)
        key = (pose, depth)
        if key not in self.candidates:
            tray, tip_to_grip, *settings = self.geometry
            self.candidates[key] = _grasp_candidates(b, tray, depth, tip_to_grip, *settings)
        low, candidates = self.candidates[key]
        full = available = (1 << len(candidates)) - 1
        for other in boxes:
            if not available:
                break
            if other.id == b.id:
                continue
            neighbor, fp, bottom, neighbor_top = self._pose(other)
            pair = (key, neighbor)
            if pair not in self.clear_masks:
                mask = full
                if bottom > top - 8 and _sep_axis_overlap(footprint, fp, -2):
                    mask = 0
                elif neighbor_top > low + 1:
                    for i, (_, fingers) in enumerate(candidates):
                        if any(_sep_axis_overlap(p, fp) for p in fingers):
                            mask &= ~(1 << i)
                self.clear_masks[pair] = mask
            available &= self.clear_masks[pair]
        return [g for i, (g, _) in enumerate(candidates) if available & (1 << i)]


def moved(box: Box, offset: np.ndarray) -> Box:
    return replace(box, center=box.center + np.array([*offset, 0.0]))


def pushes(boxes: list[Box], tray: Tray, depth: float, tip_to_grip: float, blade: tuple[float, float],
           push_height: float, bounds=None, graspable=None, distances=PUSH_DISTANCES, lookahead: int = 0,
           first: bool = False, keep_zero: bool = False, *, fork_thickness: float = 0.0,
           allowances: dict[frozenset, float] | None = None, expired=None, on_candidate=None) -> list[Push]:
    """집을 수 있는 박스를 늘리는 밀기 후보. 좋은 것부터. blade는 푸셔 (폭, 두께).
    bounds: 민 뒤 박스가 있어야 할 (x 최소, x 최대, y 최소, y 최대). None이면 트레이 안 (가운데 기준 ±half).
    graspable(box, boxes): 집을 수 있는가. 없으면 grasps가 있는가로 본다 (손가락 바깥에 푸셔 판이 있는 팔은 그 자리도 봐야 한다).
    distances: 밀 거리 후보.
    lookahead: 바로 늘어나는 밀기가 없을 때 몇 수 더 내다볼지. 1이면 '이 밀기 뒤에 집을 수 있는 박스를 늘리는 밀기가 생기는' 준비
    밀기를 돌려준다 (gain은 다음 밀기 gain의 절반, 1 미만). 밀고 나서 다시 보고 계획하므로 첫 밀기만 돌려준다.
    first: 집기가 늘어나는 밀기를 하나 찾으면 바로 돌려준다 (lookahead 안쪽에서 '있는가'만 볼 때).
    keep_zero: 집기가 늘지 않는 밀기(gain 0)도 돌려준다. 학습한 점수 모델이 후보 전체에 순위를 매길 때 쓴다.
    allowances: 맞닿은 박스 쌍의 겹침 허용값 (push_allowances). 몇 수 앞을 볼 때 처음 배치의 값을 그대로 넘겨 수마다 커지지 않게 한다.
    expired, on_candidate: 시간이 제한되면 지금까지의 후보를 돌려주고, 후보를 찾을 때마다 호출 쪽에서 미리 검증할 수 있게 알린다."""
    if allowances is None:
        allowances = push_allowances(boxes, tray.floor)
    plate_width, blade_t = blade
    if graspable is None:
        graspable = lambda b, layout: bool(grasps(b, layout, tray, depth, tip_to_grip))  # noqa: E731
    before = sum(graspable(b, boxes) for b in boxes)
    out = []

    def add(candidate):
        out.append(candidate)
        if on_candidate is not None:
            on_candidate(candidate)

    def ordered():
        return sorted(out, key=lambda p: (p.height > push_height, -p.gain, p.distance))

    prep = {}  # gain 0인 밀기: (박스, 방향, 거리) -> (Push, 민 뒤 배치). 푸셔를 옆으로 옮긴 후보(slide)는 민 뒤 배치가 같아 하나만 둔다
    for box in boxes:
        if box.tilt > MAX_TILT or covered(box, boxes) or box.bottom > tray.floor + 5:
            continue
        if any(o.bottom > box.top - 8 and _sep_axis_overlap(box.footprint(), o.footprint(), -2) for o in boxes if o.id != box.id):
            continue
        neighbors = [(o.footprint(), allowances.get(frozenset((box.id, o.id)), PUSH_OVERLAP_BASE))
                     for o in boxes if o.id != box.id and o.bottom < box.top - 8]
        along, across = box.axes()
        length, width, _ = box.dims
        heights = [push_height]
        over_wall = tray.wall_top + WALL_PUSH_CLEAR
        if tray.wall_top > push_height and box.top >= over_wall + MIN_PUSH_CONTACT:
            heights.append(over_wall)
        for axis, normal_len, face_len in ((along, length, width), (across, width, length)):
            for sign in (1, -1):
                d = sign * axis
                side = np.array([-d[1], d[0]])
                face = box.center[:2] - d * normal_len / 2
                if fork_thickness:
                    fork_gap = min(plate_width, face_len - 2 * fork_thickness)
                    if fork_gap < 0:
                        continue
                    blade_w = 2 * fork_thickness + fork_gap
                    slides = (0.0,)
                else:
                    fork_gap = None
                    blade_w = plate_width
                    slack = abs(blade_w - face_len) / 2
                    slides = sorted({0.0, slack, -slack}, key=abs)
                for slide in slides:
                    behind = face - d * (PUSH_GAP + blade_t / 2) + side * slide
                    for dist in distances:
                        if expired is not None and expired():
                            return ordered()
                        after = moved(box, d * dist)
                        # 처음부터 맞닿아 있던 이웃을 따라 미끄러지는 것은 허용하고, 새로 파고드는 것만 막는다
                        fp = after.footprint()
                        outside = (np.abs(fp) > tray.half - WALL_MARGIN).any() if bounds is None else \
                            (fp[:, 0] < bounds[0]).any() or (fp[:, 0] > bounds[1]).any() or (fp[:, 1] < bounds[2]).any() or (fp[:, 1] > bounds[3]).any()
                        if outside or any(_sep_axis_overlap(fp, other, -allowed) for other, allowed in neighbors):
                            continue
                        sweep = rect(behind + d * (dist + PUSH_GAP) / 2, d, side, (dist + PUSH_GAP + blade_t) / 2, blade_w / 2)
                        clear_heights = [h for h in heights if not _blocked(sweep, h - 4 if fork_thickness else h, boxes, box.id, tray)]
                        if not clear_heights:
                            continue
                        layout = [after if b.id == box.id else b for b in boxes]
                        gain = sum(graspable(b, layout) for b in layout) - before
                        if gain > 0:
                            for h in clear_heights:
                                add(Push(box.id, behind + d * blade_t / 2, d, dist, gain, h, fork_gap))
                            if first:
                                return out
                        elif keep_zero and gain == 0:
                            add(Push(box.id, behind + d * blade_t / 2, d, dist, 0, clear_heights[0], fork_gap))
                        elif lookahead > 0 and gain == 0:
                            prep.setdefault((box.id, sign, axis is along, dist),
                                            (Push(box.id, behind + d * blade_t / 2, d, dist, 0, clear_heights[0], fork_gap), layout))
    if not out and lookahead > 0:
        for step, layout in prep.values():
            if expired is not None and expired():
                break
            nxt = pushes(layout, tray, depth, tip_to_grip, blade, push_height, bounds, graspable, distances, lookahead - 1, first=True, fork_thickness=fork_thickness,
                         allowances=allowances, expired=expired)
            if nxt:
                add(replace(step, gain=nxt[0].gain / 2))
    return ordered()


@dataclass
class Decision:
    kind: str  # pick, push, empty, stuck
    grasp: Grasp | None = None
    push: Push | None = None
    options: list = field(default_factory=list)


def decide(boxes: list[Box], tray: Tray, depth: float, tip_to_grip: float, blade, push_height: float) -> Decision:
    """계획서 6.2의 동작 순서: 집을 수 있는 박스가 있으면 가장 위의 것을, 없으면 밀 곳을 고른다."""
    if not boxes:
        return Decision("empty")
    pickable = [(b, g) for b in boxes if (g := grasps(b, boxes, tray, depth, tip_to_grip))]
    if pickable:
        box, options = max(pickable, key=lambda x: (round(x[0].top), -abs(x[1][0].shift)))
        return Decision("pick", options[0], options=options)
    candidates = pushes(boxes, tray, depth, tip_to_grip, blade, push_height)
    if candidates:
        return Decision("push", push=candidates[0], options=candidates)
    return Decision("stuck")


# ---- 면 보여주기 ----
LOOK = {  # 손목 카메라로 볼 면: 이름 -> 그 면이 보는 작업 셀 방향
    "up": (0, 0, 1),
    "far": (0, -1, 0),
    "near": (0, 1, 0),
    "plus_x": (1, 0, 0),
    "minus_x": (-1, 0, 0),
}
FACE_KO = {"top": "윗면", "bottom": "바닥면", "front": "끝면", "back": "끝면", "side": "긴 옆면", "side2": "긴 옆면"}
_FACE_NORMALS = {  # box_model.FACES의 u x v 바깥 법선과 같다
    "top": np.array([0.0, 0.0, 1.0]),
    "bottom": np.array([0.0, 0.0, -1.0]),
    "front": np.array([1.0, 0.0, 0.0]),
    "back": np.array([-1.0, 0.0, 0.0]),
    "side": np.array([0.0, 1.0, 0.0]),
    "side2": np.array([0.0, -1.0, 0.0]),
}


def face_normal(box: Box, face: str) -> np.ndarray:
    """작업 셀 좌표계에서 박스 face 면의 바깥 법선 벡터."""
    return box.rot @ _FACE_NORMALS[face]


def face_toward(box: Box, direction) -> str:
    """작업 셀의 direction을 가장 똑바로 보는 박스 면 이름."""
    d = np.asarray(direction, float)
    return max(_FACE_NORMALS, key=lambda f: float((box.rot @ _FACE_NORMALS[f]) @ d))


def rollable_faces(box: Box) -> list[str]:
    """벨트 방향(x)을 축으로 굴려 위로 올릴 수 있는 면 (바깥 법선이 x축에 수직인 면)."""
    return [f for f in _FACE_NORMALS if abs(float(face_normal(box, f)[0])) < 0.5]


def face_frame(face: str, size) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """박스 좌표계에서 면의 (가운데, 법선, 가로 방향, (가로, 세로) 길이). box_model.FACES와 같은 방향."""
    from box_model import FACES

    u, v = (np.asarray(a, float) for a in FACES[face])
    n = np.cross(u, v)
    s = np.asarray(size, float)
    return n * s / 2, n, u, (float(np.abs(u) @ s), float(np.abs(v) @ s))


def camera_view(eye, look, up_hint, point, normal, hfov_deg: float, res, bar_mm: float = 0.33):
    """점이 카메라 화면 어디에 어떤 크기로 보이는가. 화면 밖이거나 뒷면이면 None.

    반환: (픽셀 좌표 u, v, 막대당 픽셀, 면을 비스듬히 보는 각(도), 거리)
    """
    eye, look = np.asarray(eye, float), np.asarray(look, float)
    right = np.cross(look, up_hint)
    right /= np.linalg.norm(right)
    down = np.cross(look, right)
    ray = np.asarray(point, float) - eye
    depth = float(ray @ look)
    dist = float(np.linalg.norm(ray))
    angle = math.degrees(math.acos(np.clip(-ray @ np.asarray(normal) / dist, -1, 1)))
    if depth <= 0 or angle >= 89:
        return None
    w, h = res
    focal = w / 2 / math.tan(math.radians(hfov_deg / 2))
    u, v = w / 2 + focal * (ray @ right) / depth, h / 2 + focal * (ray @ down) / depth
    return u, v, focal / depth * bar_mm * math.cos(math.radians(angle)), angle, dist


def project(eye, look, up_hint, points, hfov_deg: float, res) -> np.ndarray:
    """작업 셀의 점들 (N, 3) -> 픽셀 좌표 (N, 2)."""
    eye, look = np.asarray(eye, float), np.asarray(look, float)
    right = np.cross(look, up_hint)
    right /= np.linalg.norm(right)
    down = np.cross(look, right)
    focal = res[0] / 2 / math.tan(math.radians(hfov_deg / 2))
    ray = np.asarray(points, float) - eye
    depth = ray @ look
    return np.stack([res[0] / 2 + focal * (ray @ right) / depth, res[1] / 2 + focal * (ray @ down) / depth], axis=1)


@dataclass(frozen=True)
class ShowPose:
    q: np.ndarray
    point: np.ndarray
    px_per_bar: float
    angle: float
    dist: float


def show_pose(arm, tcp, box_in_grip: np.ndarray, size, face: str, cam: dict, keep_above: float,
              keep_out: list[tuple[np.ndarray, float, float]], min_px: float = 2.2, min_dist: float = 150.0,
              max_roll: float = 10.0, grid=None, pose_clear=None) -> ShowPose | None:
    """든 박스의 face가 카메라를 가장 똑바로 보는 팔 자세.

    box_in_grip: 잡는 점 좌표계에서 본 박스 자세 (4, 4). cam: eye, look, up, hfov, res
    keep_above: 박스의 가장 낮은 꼭짓점이 이보다 높아야 한다. keep_out: 박스가 들어가면 안 되는 원기둥 (가운데, 반지름, 윗면)
    pose_clear: 자세와 든 박스의 자세를 받아 고정물과 떨어졌는지 검사하는 함수.
    max_roll: 잡는 점 y축(두 손가락을 잇는 선과 그리퍼 방향에 수직)이 수평에서 벗어나도 되는 각(도).
      40mm를 잡으면 움직이는 턱이 기울어 선으로 닿으므로, 박스는 두 손가락을 잇는 선을 축으로 쉽게 돈다.
      y축이 수평이면 박스 무게가 그 축을 돌리지 않는다 (Isaac에서 이 제한 없이 38도 돌아감)
    grid: 잡는 점을 찾을 (x 값들, y 값들, z 값들). None이면 트레이 배치에 맞춘 범위 (카메라 앞 120~300mm)
    """
    roll_limit = math.sin(math.radians(max_roll))
    c_box, n_box, _, (fw, fh) = face_frame(face, size)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2
    best = None
    eye = np.asarray(cam["eye"], float)
    if grid is None:
        grid = (np.arange(eye[0] + 120, eye[0] + 300, 15.0), np.arange(-40, 161, 20.0), np.arange(keep_above + 20, eye[2] + 40, 15.0))
    for x in grid[0]:
        for y in grid[1]:
            for z in grid[2]:
                for pitch in range(-45, 91, 15):
                    for spin in range(-180, 180, 30):
                        q = arm.solve((x, y, z), math.radians(pitch), math.radians(spin), tcp)
                        if q is None:
                            continue
                        grip = arm.grip(q, tcp)
                        if abs(grip[2, 1]) > roll_limit:
                            continue
                        box = grip @ box_in_grip
                        world = corners @ box[:3, :3].T + box[:3, 3]
                        if world[:, 2].min() < keep_above:
                            continue
                        if any(np.hypot(*(world[:, :2] - c).T).min() < r and world[:, 2].min() < top for c, r, top in keep_out):
                            continue
                        center = box[:3, :3] @ c_box + box[:3, 3]
                        normal = box[:3, :3] @ n_box
                        view = camera_view(cam["eye"], cam["look"], cam["up"], center, normal, cam["hfov"], cam["res"])
                        if view is None or view[2] < min_px or view[4] < min_dist:
                            continue
                        px = project(cam["eye"], cam["look"], cam["up"], world, cam["hfov"], cam["res"])
                        if px.min() < 20 or px[:, 0].max() > cam["res"][0] - 20 or px[:, 1].max() > cam["res"][1] - 20:
                            continue
                        if best is None or view[3] < best.angle:
                            if pose_clear is not None and not pose_clear(q, box):
                                continue
                            best = ShowPose(q, np.array([x, y, z]), view[2], view[3], view[4])
    return best


@dataclass(frozen=True)
class ViewPose:
    q: np.ndarray
    eye: np.ndarray
    look: np.ndarray
    angle: float  # 면을 비스듬히 보는 각(도)
    dist: float
    px_per_bar: float


def _inside_box(points: np.ndarray, center, rot, half) -> np.ndarray:
    local = (np.asarray(points, float) - center) @ rot
    return np.all(np.abs(local) < half, axis=1)


def view_pose(arm, cam: dict, point, normal, corners, body: dict, keep_out: list, floor: float,
              dists=(140.0, 160.0, 180.0), max_angle: float = 35.0, min_px: float = 3.0, bars_across_tilt: bool = False,
              aims=((0.5, 0.5),), hidden=None, prefer: float = 0.0, own=None, yaws=(0.0,), step=(5, 15)) -> ViewPose | None:
    """팔에 단 카메라로 point를 보는 팔 자세 중 면을 보는 각이 prefer(도, 0이면 똑바로)에 가장 가까운 것 (같으면 가까운 것).

    cam: 링크 좌표의 eye, target, up과 hfov, resolution (설정 파일의 카메라 항목). eye에서 화면의 aim 자리를 지나는 광선 위
    d 떨어진 점을 잡는 점 대신 point에 맞춰 푼다. aims: point를 둘 화면 자리 후보 (가로, 세로 비율).
    corners: 화면 안에 들어와야 할 점들 (보려는 면을 촘촘히 나눈 점). hidden: 손가락이 가리는 화면 자리를 참으로 둔 배열
    (세로, 가로, 크기는 자유). 카메라가 손에 붙어 있어 늘 같은 자리다. corners가 하나라도 그 자리에 오면 뺀다.
    body: 링크 이름 -> 그 링크에서 본 몸체 점들 (N, 3). keep_out: 몸체 점이 들어가면 안 되는 직육면체 (가운데, 회전, 반쪽 크기).
    floor: 몸체 점이 이보다 높아야 한다. own: 같은 팔의 몸통 (링크 이름 -> [(가운데, 반쪽 크기)], 링크 좌표). gripper_link의 점만 본다. 손을 어깨 쪽으로 접어
    가까운 면을 볼 때 카메라가 자기 어깨 안으로 들어가는 자세를 뺀다.
    bars_across_tilt: 바코드 막대가 기우는 축과 나란하면(긴 옆면의 세로 막대를 위에서 내려다볼 때) 막대 간격은 줄지 않는다.
    yaws: 그리퍼를 팔 평면 밖으로 돌리는 각 후보 (rad). 5축은 0만 풀린다. step: pitch, spin을 훑는 간격 (도).
    """
    eye_l, target_l = np.asarray(cam["eye"], float), np.asarray(cam["target"], float)
    look_l = (target_l - eye_l) / np.linalg.norm(target_l - eye_l)
    up_l = np.asarray(cam["up"], float)
    w, h = cam["resolution"]
    focal = w / 2 / math.tan(math.radians(cam["hfov"] / 2))
    right_l = np.cross(look_l, up_l)
    right_l /= np.linalg.norm(right_l)
    down_l = np.cross(look_l, right_l)
    point, normal = np.asarray(point, float), np.asarray(normal, float)
    best, best_key = None, None
    for au, av in aims:
        ray_l = look_l + right_l * (au - 0.5) * w / focal + down_l * (av - 0.5) * h / focal
        ray_l /= np.linalg.norm(ray_l)
        for d in dists:
            tcp = eye_l + ray_l * d
            for pitch in range(-30, 151, step[0]):
                for spin in range(-180, 180, step[1]):
                    for yaw in yaws:
                        q = arm.solve(point, math.radians(pitch), math.radians(spin), tcp, yaw)
                        if q is None:
                            continue
                        links = arm.links(q)
                        g = links["gripper_link"]
                        eye, look, ray = g[:3, :3] @ eye_l + g[:3, 3], g[:3, :3] @ look_l, g[:3, :3] @ ray_l
                        angle = math.degrees(math.acos(np.clip(-ray @ normal, -1, 1)))
                        if angle > max_angle:
                            continue
                        depth = d * float(ray_l @ look_l)  # 카메라 축 방향 거리 (막대 크기는 이것으로 정해진다)
                        px_bar = focal / depth * 0.33 * (1.0 if bars_across_tilt else math.cos(math.radians(angle)))
                        if px_bar < min_px:
                            continue
                        key = (round(abs(angle - prefer) / 5), d)
                        if best_key is not None and key >= best_key:
                            continue
                        pts = np.vstack([np.asarray(p, float) @ links[name][:3, :3].T + links[name][:3, 3] for name, p in body.items()])
                        if pts[:, 2].min() < floor or any(_inside_box(pts, *k).any() for k in keep_out):
                            continue
                        frames = {"base_link": arm.base, **links}
                        hand = np.asarray(body["gripper_link"], float) @ g[:3, :3].T + g[:3, 3]
                        if any((np.abs((hand - frames[n][:3, 3]) @ frames[n][:3, :3] - c) < half).all(axis=1).any()
                               for n, parts in (own or {}).items() for c, half in parts):
                            continue
                        px = project(eye, look, g[:3, :3] @ up_l, corners, cam["hfov"], cam["resolution"])
                        if px.min() < 0.04 * w or px[:, 0].max() > 0.96 * w or px[:, 1].max() > h - 0.04 * w:
                            continue
                        if hidden is not None and hidden[(px[:, 1] / h * hidden.shape[0]).astype(int), (px[:, 0] / w * hidden.shape[1]).astype(int)].any():
                            continue
                        best, best_key = ViewPose(q, eye, ray, angle, d, px_bar), key
    return best


# ---- 판정 (계획서 3.1) ----
def judge(code: str | None, db: dict[str, int], appearance: tuple[int | None, float | None], normal_threshold: float,
          damaged: bool = False, *, appearance_unavailable: bool = False) -> dict:
    """바코드 결과와 외관 비교로 판정한다.

    appearance: (외관이 가장 비슷한 등록 상품, 유사도). 유사도가 normal_threshold 이상이면 '비슷함'으로 본다.
    damaged: 바코드 면을 등록 사진과 자리별로 비교해 파손 자국을 찾았는가 (surface_check). 전체 유사도로는 파손이 드러나지 않는다.
    appearance_unavailable: 흑백 입력 등으로 외관 비교 자체가 불가능한가. 참이거나 유사도가 None이면
      조용히 normal이나 item_damage로 바꾸지 않고 hold로 남긴다(확인된 파손은 item_damage, 미등록 바코드는 new_product).
    """
    similar, score = appearance
    unavailable = appearance_unavailable or score is None
    if code is not None and code in db:
        product = db[code]
        if damaged:
            return {"result": "item_damage", "product": product}
        if unavailable:
            return {"result": "hold", "product": product, "reason": "appearance_unavailable"}
        if similar == product and score >= normal_threshold:
            return {"result": "normal", "product": product}
        return {"result": "item_damage", "product": product}
    if code is not None:
        return {"result": "new_product", "product": None, "code": code}
    if unavailable:
        return {"result": "hold", "product": None, "reason": "appearance_unavailable"}
    if similar is not None and score >= normal_threshold:
        return {"result": "barcode_damage", "product": similar}
    return {"result": "hold", "product": None}


SIZE_TOL = 5.0  # 크기가 이만큼 안이면 같은 상품 후보로 본다 (mm, 세 변 각각)


class Gallery:
    """외관 등록 목록. 특징 벡터를 상품 번호, 박스 크기와 함께 모아 두고 가장 비슷한 것을 찾는다.

    상품이 10종으로 늘자 다른 상품끼리도 유사도가 0.75까지 나왔다. 위 카메라(깊이)로 잰 박스 크기가 맞는 상품만 후보로 둔다."""

    def __init__(self) -> None:
        self.features: list[np.ndarray] = []
        self.labels: list[int] = []
        self.sizes: list[tuple | None] = []

    def add(self, feature: np.ndarray, label: int, size=None) -> None:
        self.features.append(feature / np.linalg.norm(feature))
        self.labels.append(label)
        self.sizes.append(tuple(sorted(size)) if size is not None else None)

    def copy(self) -> Gallery:
        g = Gallery()
        g.features, g.labels, g.sizes = list(self.features), list(self.labels), list(self.sizes)
        return g

    def nearest(self, feature: np.ndarray, size=None) -> tuple[int | None, float]:
        """size를 주면 크기가 SIZE_TOL 안에서 맞는 등록만 본다."""
        keep = [k for k, s in enumerate(self.sizes)
                if size is None or s is None or np.all(np.abs(np.array(s) - sorted(size)) <= SIZE_TOL)]
        if not keep:
            return None, 0.0
        sims = np.stack([self.features[k] for k in keep]) @ (feature / np.linalg.norm(feature))
        k = int(np.argmax(sims))
        return self.labels[keep[k]], float(sims[k])


def self_test() -> None:
    """설정의 더미 배치로 규칙을 확인한다."""
    eye = np.eye(3)

    def box(i, x, y, z, yaw_deg):
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        return Box(str(i), i, np.array([x, y, z]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), (80, 40, 40))

    tray = Tray(100, 60, 80)
    kw = dict(depth=22, tip_to_grip=14.3, blade=(60, 6), push_height=70)
    alone = [box(0, 0, 0, 80, 0)]
    assert decide(alone, tray, **kw).kind == "pick"
    pair = [box(0, -25, -22, 80, 0), box(1, -25, 18, 80, 0)]  # 긴 면끼리 붙음
    assert not grasps(pair[0], pair, tray, 22, 14.3) and not grasps(pair[1], pair, tray, 22, 14.3)
    low = Box("9", 9, np.array([0, 0, 72.5]), eye, (60, 40, 25))  # 바닥 60, 높이 25인 납작한 박스
    g = grasps(low, [low], tray, 22, 14.3)[0]
    assert abs(g.point[2] - (85 - 20 + 14.3)) < 1e-6  # 손끝이 바닥에서 5mm 위에 오게 20mm만 내려간다
    d = decide(pair, tray, **kw)
    assert d.kind == "push" and d.push.height == 70, d
    near_wall = [box(0, -32.2, -18.8, 80, 30), box(1, -34.6, 28.2, 80, 24)]  # 벽 가까이 기울어 붙은 두 박스
    d = decide(near_wall, tray, **kw)
    assert d.kind == "push" and d.push.box_id == "1" and d.push.height > tray.wall_top and d.push.gain == 2, d
    flush = [box(0, -78, 0, 80, 90)]  # 긴 면이 벽에 붙은 박스: 벽 위로 밀어 떼어 낸다
    d = decide(flush, tray, **kw)
    assert d.kind == "push" and d.push.height > tray.wall_top, d
    low_flush = [Box("9", 9, np.array([-78.0, 0.0, 72.5]), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), (80, 40, 25))]
    assert decide(low_flush, tray, **kw).kind == "stuck"  # 벽 위로 5mm만 나오는 낮은 박스는 벽 위로 밀지 않는다
    no_wall = Tray(1e4, 60, 60)
    assert all(p.height == 70 for p in pushes(pair, no_wall, 22, 14.3, (60, 6), 70))
    stacked = pair + [box(2, -10, 0, 120, 25)]
    d = decide(stacked, tray, **kw)
    assert d.kind == "pick" and d.grasp.box_id == "2", d
    assert judge("1", {"1": 1}, (1, 0.9), 0.8)["result"] == "normal"
    assert judge("1", {"1": 1}, (1, 0.5), 0.8)["result"] == "item_damage"
    assert judge("9", {"1": 1}, (1, 0.9), 0.8)["result"] == "new_product"
    assert judge(None, {"1": 1}, (1, 0.9), 0.8)["result"] == "barcode_damage"
    assert judge(None, {"1": 1}, (None, 0.0), 0.8)["result"] == "hold"
    assert judge("1", {"1": 1}, (1, 0.9), 0.8, damaged=True)["result"] == "item_damage"
    assert judge("1", {"1": 1}, (None, None), 0.8)["result"] == "hold"
    assert judge("1", {"1": 1}, (1, 0.9), 0.8, appearance_unavailable=True)["result"] == "hold"
    assert judge("1", {"1": 1}, (None, None), 0.8, damaged=True)["result"] == "item_damage"
    assert judge("9", {"1": 1}, (None, None), 0.8)["result"] == "new_product"
    assert judge(None, {"1": 1}, (None, None), 0.8)["result"] == "hold"
    gal = Gallery()
    gal.add(np.array([1.0, 0]), 1, (80, 40, 40))
    gal.add(np.array([0.9, 0.1]), 2, (60, 40, 25))
    assert gal.nearest(np.array([0.9, 0.1]), (40, 80, 40))[0] == 1 and gal.nearest(np.array([1.0, 0]), (40, 25, 60))[0] == 2
    del eye
    print("통과: 혼자 있는 박스는 집고, 붙은 두 박스는 밀고, 위에 얹힌 박스를 먼저 집는다. 판정표 5가지 확인")


if __name__ == "__main__":
    self_test()
