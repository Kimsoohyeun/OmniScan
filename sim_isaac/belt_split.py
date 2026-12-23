"""고정한 손끝과 벨트의 직선 이송으로 상자를 분리하는 평면 계획."""

from dataclasses import dataclass
import math

import numpy as np

from cell_logic import Box, _sep_axis_overlap, moved, rect

DISTANCES = (20.0, 30.0, 40.0, 50.0, 60.0)
END_MARGIN = 5.0
CONTACT_TILT = math.radians(15)


@dataclass(frozen=True)
class BeltSplit:
    box_id: str
    contact: np.ndarray
    distance: float  # +x / -x 이송 (mm)
    offsets: dict[str, float]
    gain: int
    turned: bool = False  # 손목을 180도 돌려 움직이는 턱을 반대쪽에 둔다


def contact_distance(poly, obstacle, direction):
    """poly가 +direction x 방향으로 진행할 때 장애물과 처음 부딪히는 거리."""
    enter, leave = 0.0, math.inf
    for shape in (poly, obstacle):
        for edge in np.diff(shape[:3], axis=0):
            axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            a, b = poly @ axis, obstacle @ axis
            speed = direction * axis[0]
            if abs(speed) < 1e-9:
                if min(a.max(), b.max()) - max(a.min(), b.min()) <= 0.5:
                    return math.inf
                continue
            near, far = sorted(((b.min() - a.max()) / speed, (b.max() - a.min()) / speed))
            enter, leave = max(enter, near), min(leave, far)
            if enter >= leave - 1e-6:
                return math.inf
    return enter


def split_options(boxes: list[Box], *, bounds, floor, gate_size, eligible, layer0, reaches_gate, reaches_box, pickable,
                  side_ledge: float = 0.0, hand_turn=lambda *args: False, expired=None):
    """다른 상자를 관통하지 않고 집을 수 있는 상자가 늘어나는 분리만 제안한다.
    hand_turn(접촉점, 방향, 상자 id, 이동): 손 전체가 상자를 치지 않는 손목 방향 (BeltSplit.turned). 없으면 None.
    side_ledge: 상자가 벨트 옆으로 이만큼(mm)까지 나와도 중심이 벨트 안이면 벨트를 탄다고 본다. 막대는 늘 벨트 안에 세운다."""
    if len(boxes) < 2 or any(not layer0(b) or b.bottom < floor - 5 for b in boxes):
        return []  # 받침과 함께 움직일지 알 수 없는 적층은 제외한다.
    x_min, x_max, half_width = bounds
    span, gate_width = gate_size
    footprints = {b.id: b.footprint() for b in boxes}
    # 벨트는 x로만 움직이므로 옆으로 나온 폭은 분리 뒤에도 같다.
    if any(np.abs(footprints[b.id][:, 1]).max() > half_width + side_ledge or abs(b.center[1]) > half_width for b in boxes):
        return []
    reachable = {}
    before = pickable(boxes)
    candidates = []
    for direction in (1, -1):
        for box in boxes:
            if expired is not None and expired():
                break
            if box.id not in eligible or box.tilt > CONTACT_TILT or abs(math.remainder(box.yaw, math.pi)) > CONTACT_TILT:
                continue
            # 면에서 1mm 띄워 내린다. 손끝은 면 중앙을 겨누고 다른 상자와 10mm의 삽입 여유를 둔다.
            face = float((footprints[box.id][:, 0] * direction).max() * direction)
            contact = np.array([face + direction, box.center[1]])
            gate = rect(contact + [direction * span / 2, 0], np.array([1, 0]), np.array([0, 1]),
                        span / 2, gate_width / 2)
            clearance = rect(contact + [direction * (span + 10) / 2, 0], np.array([1, 0]), np.array([0, 1]),
                             (span + 10) / 2, gate_width / 2)
            if (gate[:, 0].min() < x_min or gate[:, 0].max() > x_max
                    or np.abs(gate[:, 1]).max() > half_width
                    or any(_sep_axis_overlap(clearance, footprints[o.id]) for o in boxes if o.id != box.id)
                    or not reaches_gate(contact, direction)):
                continue
            gate_limits = {b.id: contact_distance(footprints[b.id], gate, direction) for b in boxes}
            if gate_limits[box.id] > 10:
                continue
            spacing = {(b.id, o.id): contact_distance(footprints[b.id], footprints[o.id], direction)
                       for b in boxes for o in boxes if b.id != o.id}
            for distance in DISTANCES:
                if expired is not None and expired():
                    break
                travel = {b.id: min(distance, gate_limits[b.id]) for b in boxes}
                # 막대에 멈춘 상자의 뒤쪽까지 제약을 전파한다.
                for _ in boxes:
                    updated = travel.copy()
                    for (rear, front), gap in spacing.items():
                        updated[rear] = min(updated[rear], gap + travel[front])
                    if updated == travel:
                        break
                    travel = updated
                if max(travel.values()) < 20 or travel[box.id] >= distance:
                    continue
                offsets = {name: direction * dx for name, dx in travel.items()}
                layout = [moved(b, np.array([offsets[b.id], 0.0])) for b in boxes]
                if any((fp := b.footprint())[:, 0].min() < x_min + END_MARGIN
                       or fp[:, 0].max() > x_max - END_MARGIN for b in layout):
                    continue
                turned = hand_turn(contact, direction, box.id, offsets)
                if turned is None:
                    continue
                gain = len(pickable(layout)) - len(before)
                if gain <= 0:
                    continue
                if not reachable:
                    reachable = {b.id: reaches_box(b) for b in boxes if b.id in eligible}
                if any(reachable.get(b.id, False) and not reaches_box(b) for b in layout if offsets[b.id]):
                    continue
                stops_behind = sum(travel[name] < min(distance, gate_limits[name]) - 0.5 for name in travel)
                candidates.append((stops_behind, BeltSplit(box.id, contact, direction * distance, offsets, gain, turned)))
    candidates.sort(key=lambda entry: (entry[0], -entry[1].gain, abs(entry[1].distance)))
    return [p for _, p in candidates]
