"""물리 엔진 없이 일렬 배치의 셀 포트를 실행한다."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
from pathlib import Path
import sys

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.append(_HERE)

from arm_motion import ArmMotion
from box_model import barcode_scale
from ground_truth_cell import GroundTruthConfirmation
from cell_logic import Box, _sep_axis_overlap
from config import box_size, known_products, product_size
from incline import belt_center, desk_z, flip_edge_y, geometry, input_area, resting_z, side_guides, table_z, tray_z
from mock_render import Frame, Solid, fixtures, textures
from so101 import (FIXED_FINGER_X, PUSHER_X, So101, collision_boxes, finger_spec,
                   finger_tip_z, hand_parts, jaw_angle, jaw_origin, rot_z, rpy_matrix)

MODE = "모의 셀(물리 없음)"
FAULTS = {
    "놓침": "pick", "함께 들림": "pick", "다른 상자를 집음": "pick",
    "운반 중 놓침": "carry", "놓은 자리 어긋남": "place", "벨트가 덜 감": "belt", "굴림 실패": "roll", "빈 영상": "shoot",
}


@dataclass(frozen=True)
class Fault:
    kind: str
    name: str
    occurrence: int = 1
    other: str | None = None

    def __post_init__(self):
        if self.kind not in FAULTS or self.occurrence < 1:
            raise ValueError(f"잘못된 모의 실패 설정: {self}")


@dataclass
class Held:
    center: np.ndarray  # 그리퍼 링크 좌표
    rot: np.ndarray
    stop: float
    up_axis: int
    on_plate: bool
    grasp_z: float  # 쥘 때 상자 중심 높이 (mm)
    attached: bool = False
    carried: bool = False


def _camera(eye, target, hfov, res, up=(0, 0, 1), near=10):
    eye = np.asarray(eye, float)
    look = np.asarray(target, float) - eye
    look /= np.linalg.norm(look)
    return dict(eye=eye, look=look, up=np.asarray(up, float), hfov=hfov, res=tuple(res), near=near)


def _align_up(rot, up):
    """가장 가까운 면을 받침과 평행하게 하되 그 면의 수평 방향을 유지한다."""
    axis = int(np.argmax(np.abs(rot[2])))
    current = rot[:, axis] * np.sign(rot[2, axis])
    cross = np.cross(current, up)
    x, y, z = cross
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (np.eye(3) + skew + skew @ skew / (1 + current @ up)) @ rot


class MockArm(ArmMotion):
    def __init__(self, name, cell):
        self.cell = cell
        cfg = cell.cfg[name]
        kin = So101(cfg["axis_xy"], cfg["facing"], cell.z0 + cell.cfg["arm_riser"], finger_trim=cell.trim)
        super().__init__(name, kin, cfg["park_pan"], cell.tick)
        self.actual = self.target.copy()
        self.links = kin.links(self.actual[:-1])
        self.held: dict[str, Held] = {}
        self._pick_checked = False
        self._blade = []
        if blade := cfg.get("pusher"):
            width, thick, height = blade
            center = np.array([PUSHER_X - thick / 2, 0, finger_tip_z(cell.trim) + height / 2])
            self._blade.append(("pusher", center, np.eye(3), np.array([thick, width, height]) / 2))

    def joints(self):
        return self.actual.copy()

    def _send(self):
        prev = self.links["gripper_link"]
        moving = not np.array_equal(self.target[:-1], self.actual[:-1])
        if moving:
            self.links = self.kin.links(self.target[:-1])
        hand = self.links["gripper_link"]
        jaw = float(self.target[-1])
        if jaw < self.actual[-1] and not self.held and not self._pick_checked:
            self.cell.grasp(self, hand, jaw)
        if moving and self.held:
            self.cell.carry(self, hand)
        elif moving:
            self.cell.push(self, prev, hand)
        loose = [n for n, h in self.held.items() if not h.attached and jaw > h.stop + math.radians(0.7)]
        # 함께 든 상자는 아래 것부터 내려야 위 상자가 그 위에 남는다.
        for held, name in [(self.held.pop(n), n) for n in sorted(loose, key=lambda n: self.cell._boxes[n].bottom)]:
            self.cell.land(name, previous_up=held.up_axis if held.on_plate else None)
        self.actual[:] = self.target
        self.actual[-1] = max((jaw, *(h.stop for h in self.held.values() if not h.attached)))

    def _record(self, motion, *, merge=False):
        self.cell.record(motion, coalesce=("arm", self.name) if merge else None,
                         arm=self.name, goal=self.target.round(10).tolist())

    def move(self, q, speed=1.0):
        super().move(q, speed)
        self._record("move")

    def follow(self, path, mm_per_s, length_mm, *, on_tick=None):
        super().follow(path, mm_per_s, length_mm, on_tick=on_tick)
        self._record("follow")

    def hold(self, q, grip=None):
        super().hold(q, grip)
        self._record("hold", merge=True)

    def gripper(self, angle, seconds=0.5):
        self._pick_checked = False
        super().gripper(angle, seconds)
        self._record("gripper")

    def pads(self):
        return [p for p in hand_parts(round(float(self.actual[-1]), 5), self.cell.trim, self.cell.thickness)
                if p[0] in ("pad", "jaw_pad")] + self._blade


class MockCell(GroundTruthConfirmation):
    """60Hz 제어 시계, 기하 접촉, 규칙 기반 안착."""

    parking_yaw = 90.0

    def __init__(self, cfg, faults=(), *, falls_off=False):
        """falls_off: 가운데가 벨트 끝을 넘은 상자를 실물처럼 떨어뜨려 셀 밖으로 보내고 fallen에 적는다."""
        self.cfg = cfg
        self.falls_off, self.fallen = falls_off, []
        self.z0 = cfg["plane_height"]
        self.trim, self.thickness = finger_spec(cfg)
        self.ticks = 0
        self.recorder = None
        self.movies, self.jobs = [], []
        self.observed, self.track_bodies = {}, {}
        self.commands = []
        self._last_group = None
        self._last_turn_tick = -2
        self._turn_command = None
        self._faults = tuple(faults)
        self._counts = {}
        self._fired = set()
        self._belt = 0.0
        self._riders = []
        self._belt_bounds = self._bounds(cfg["belt"])
        self._input_bounds = self._bounds(input_area(cfg))
        self._guides = [(np.array([[x - l / 2, y - w / 2], [x + l / 2, y - w / 2], [x + l / 2, y + w / 2], [x - l / 2, y + w / 2]]),
                         math.copysign(abs(y) - w / 2, y), z + h / 2) for (x, y, z), (l, w, h) in side_guides(cfg["belt"], self.z0)]
        self._turn = self.turn_angle = 0.0
        self._done = 0
        self.arms = {name: MockArm(name, self) for name in ("arm1", "arm2")}
        self.meta, self.park_slot, self._boxes = {}, {}, {}
        self._active = []
        self.hidden_names = []
        self._fixed = fixtures(cfg)
        for arm in self.arms.values():
            base = arm.kin.base
            x, y = (base[:3, :3] @ [21, 0, 0] + base[:3, 3])[:2]
            h = self.z0 + cfg["arm_riser"]
            self._fixed.append(Solid((x, y, h / 2), (112, 90, h)))
        self._backgrounds = {}
        self._cameras, self._mounted = {}, {}
        self._setup_cameras()
        px, py = cfg["pile_zone_xy"]
        for i, entry in enumerate(cfg["pile"]):
            name = f"pile{i}"
            size = box_size(cfg, entry)
            yaw, pitch = map(math.radians, (entry["yaw"], entry.get("pitch_deg", 0.0)))
            rot = rpy_matrix(0, pitch, yaw)
            bottom = entry.get("z", entry.get("layer", 0) * cfg["box"]["size"][2])
            half_z = np.abs(rot[2]) @ size / 2
            self._add_box(name, entry, size, (px + entry["xy"][0], py + entry["xy"][1], self.z0 + bottom + half_z + 1), rot)
        for name in self._active:
            b = self.box(name)
            if b.tilt < 1e-6:
                self._lower(b)

        if cfg.get("equipment_profile") != "basic":
            known = known_products(cfg)
            sizes = {p: product_size(cfg, p) for p in known}
            new = sorted({b["product"] for b in cfg["pile"]} - set(known))
            # LineCell.extra_boxes와 같은 순서라 보관 자리도 같다.
            extras = [(f"ref{p}", p, "top") for p in known]
            extras += [(f"ref{p}s", p, "side") for p in known if sizes[p][1] != sizes[p][2]]
            extras += [(f"hidden{p}", p, "none") for p in dict.fromkeys([*new, 0])]
            if "inspect" in cfg["cameras"]:
                extras += [(f"ref{p}e", p, "front") for p, (x, y, z) in sizes.items()
                           if len({x, y, z}) > 1 and barcode_scale(y, z) is not None]
            for k, (name, p, face) in enumerate(extras):
                self.park_slot[name] = k
                if face == "none":
                    self.hidden_names.append(name)
                self._add_box(name, dict(product=p, barcode=face), product_size(cfg, p),
                              self.parking(k, p), rot_z(math.radians(self.parking_yaw)))

    def _add_box(self, name, entry, size, xyz, rot):
        keys = ("product", "barcode", "damage", "damage_face")
        self.meta[name] = {k: entry[k] for k in keys if k in entry} | {"size": tuple(size)}
        self._boxes[name] = Box(name, entry["product"], np.asarray(xyz, float), rot, tuple(size), entry["barcode"])
        if name.startswith("pile"):
            self._active.append(name)

    def record(self, action, *, coalesce=None, **data):
        row = dict(action=action, **data)
        if coalesce is not None and self._last_group == coalesce:
            self.commands[-1] = row
        else:
            self.commands.append(row)
        self._last_group = coalesce
        return row

    def _fault(self, event, name):
        key = event, name
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        for i, fault in enumerate(self._faults):
            if i not in self._fired and FAULTS[fault.kind] == event and fault.name in (name, "*") and fault.occurrence == count:
                self._fired.add(i)
                self.record("fault", kind=fault.kind, name=name, occurrence=count)
                return fault
        return None

    @staticmethod
    def _bounds(belt):
        x = belt_center(belt)
        return x - belt["length"] / 2, x + belt["length"] / 2, belt["width"] / 2

    def _on_belt(self, b, margin=0, *, feed=False):
        lo, hi, half = self._input_bounds if feed else self._belt_bounds
        x, y = b.center[:2]
        return lo - margin <= x <= hi + margin and abs(y) <= half + margin

    def box(self, name):
        if name in self.observed and name not in self.track_bodies:
            return self.observed[name]
        return self._boxes[self.track_bodies.get(name, name)]

    def pile(self):
        return [self._boxes[n] for n in self._active
                if self._on_belt(self._boxes[n], 10, feed=True) and self._boxes[n].center[2] < self.z0 + 200]

    def parking(self, k, product=None):
        x = 360 + 55 * (k % 7)
        h = product_size(self.cfg, product)[2] if product is not None else self.cfg["box"]["size"][2]
        return x, -365 + 170 * (k // 7), resting_z(self.cfg, x, h)

    def teleport(self, name, xyz, yaw=0.0, roll=0.0):
        self.teleport_pose(name, xyz, rpy_matrix(roll, 0, yaw))

    def teleport_pose(self, name, xyz, rot):
        name = self.track_bodies.get(name, name)
        for arm in self.arms.values():
            arm.held.pop(name, None)
        self._boxes[name] = replace(self._boxes[name], center=np.array(xyz, float), rot=np.array(rot, float))

    def put_away(self, name):
        x = 300 + 70 * (self._done % 6)
        y = 330 + 60 * (self._done // 6)
        self.teleport(name, (x, y, resting_z(self.cfg, x, self.box(name).size[2])), math.pi / 2)
        self._done += 1
        self._lower_stack()

    @contextmanager
    def clear_pile_for_reference_photos(self):
        poses = {name: self._boxes[name] for name in self._active}
        try:
            for name, b in poses.items():
                self.teleport_pose(name, b.center + [2000, 0, -1000], b.rot)
            yield
        finally:
            self._boxes.update(poses)
            self.wait(1)

    @staticmethod
    def _center_in(b, xy, size):
        return all(abs(b.center[i] - xy[i]) <= size[i] / 2 for i in (0, 1))

    def _on_table(self, b):
        table = self.cfg.get("turntable")
        return table and np.linalg.norm(b.center[:2] - table["center_xy"]) <= table["diameter"] / 2

    def _on_slope(self, b):
        """상자 가운데가 뒤집기 받침의 경사 위에 있는가 (벨트 쪽 평탄부는 뺀다)."""
        plate = self.cfg.get("flip_plate")
        return bool(plate and self._center_in(b, plate["center_xy"], plate["size"])
                    and b.center[1] <= flip_edge_y(self.cfg))

    def _plate_pitch(self, b):
        return math.radians(self.cfg["flip_plate"].get("incline", 0)) if self._on_slope(b) else 0.0

    def _surface(self, b):
        x, y = b.center[:2]
        iso = self.cfg.get("isolation", {})
        rail, drop = self.cfg["belt"].get("side_rail_mm", (0, 0))
        if rail and self._on_belt(b, rail, feed=True) and abs(y) > self._belt_bounds[2]:
            return self.z0 - drop  # 가운데가 고무면을 벗어나면 낮은 강재 턱에 걸친다
        if self._on_belt(b, min(self.cfg["belt"].get("side_ledge_mm", 0), 10), feed=True):
            return self.z0
        if self._on_table(b):
            return table_z(self.cfg)
        if any(self._center_in(b, t["xy"], iso["size"]) for t in iso.get("trays", ())):
            return tray_z(self.cfg)
        plate = self.cfg.get("flip_plate")
        if plate and self._center_in(b, plate["center_xy"], plate["size"]):
            beta = math.radians(plate.get("incline", 0))
            # 가장 낮은 꼭짓점의 y에서 판 높이를 잰다.
            edge = flip_edge_y(self.cfg)
            local_low = -np.sign(b.rot[2]) * np.asarray(b.size) / 2
            return self.z0 + max(0.0, edge - y - b.rot[1] @ local_low) * math.tan(beta)
        return desk_z(self.cfg, x)

    def _held_names(self):
        return {name for arm in self.arms.values() for name in arm.held}

    def _support(self, b, excluded, dropped=False):
        """바로 아래 받침의 높이. 막 놓은 상자는 그 자리를 먼저 차지한 상자 속으로 들어가지 않고 위에 얹힌다."""
        z = self._surface(b)
        for name in self._active:
            if name == b.id or name in excluded:
                continue
            o = self._boxes[name]
            below = o.top <= b.bottom + 4 or (dropped and o.center[2] <= b.center[2] + 4)
            if below and z < o.top and _sep_axis_overlap(b.footprint(), o.footprint(), -1.5):
                z = o.top
        for rect, _, top in self._guides:  # 옆 가이드 위에 놓이면 그 높이에 걸린다
            if z < top and _sep_axis_overlap(b.footprint(), rect, -0.5):
                z = top
        return z

    def _guide_push(self, b):
        """낮게 있는 상자가 옆 가이드를 파고든 y 방향 깊이만큼 되돌릴 거리. 닿지 않으면 0."""
        for rect, inner, top in self._guides:
            points = b.footprint()
            if b.bottom < top - 0.5 and _sep_axis_overlap(points, rect, 0.0):
                side = math.copysign(1.0, inner)
                return min(0.0, abs(inner) - (points[:, 1] * side).max()) * side
        return 0.0

    def _supporters(self, name):
        """이 상자를 받치고 있는 상자들. 받침의 받침까지 넣는다."""
        found, todo = set(), [name]
        while todo:
            b = self._boxes[todo.pop()]
            below = {n for n in self._active if n not in found and n != b.id and self._boxes[n].top <= b.bottom + 4
                     and self._boxes[n].top > b.bottom - 4 and _sep_axis_overlap(b.footprint(), self._boxes[n].footprint(), -1.5)}
            found |= below
            todo += below
        return found

    def _lower(self, b, excluded=(), dropped=False):
        dz = self._support(b, excluded, dropped) + 1 - b.bottom
        self._boxes[b.id] = replace(b, center=b.center + [0, 0, dz]) if abs(dz) > 1e-6 else b

    def _lower_stack(self):
        held = self._held_names()
        for b in sorted((self._boxes[n] for n in self._active if n not in held), key=lambda b: b.bottom):
            if self.z0 + 3 < b.bottom < self.z0 + 180 and self._on_belt(b, feed=True):
                self._lower(b, held)

    def land(self, name, *, previous_up=None):
        b = self._boxes[name]
        beta = self._plate_pitch(b)
        angle = math.acos(min(1.0, abs(b.rot[2, previous_up]))) if previous_up is not None else 0
        roll = angle > math.radians(26)
        fault = self._fault("roll" if roll else "place", name)
        rot = b.rot
        if roll:
            # 속 물건 없이 직사각형 단면의 무게중심이 모서리를 지나는 각을 쓴다.
            lateral = np.abs(b.rot[1]).copy()
            lateral[previous_up] = -1
            side = int(np.argmax(lateral))
            threshold = math.atan2(b.size[side], b.size[previous_up])
            target_up = previous_up if fault or angle < threshold else side
            plate_rot = rpy_matrix(-beta, 0, 0)
            if target_up != int(np.argmax(np.abs((plate_rot.T @ rot)[2]))):
                direction = math.copysign(1.0, rot[1, previous_up] * rot[2, previous_up])
                correction = direction if target_up == previous_up else -direction
                rot = rpy_matrix(correction * math.pi / 2, 0, 0) @ rot
        tilt = rpy_matrix(-beta, 0, 0)
        rot = tilt @ _align_up(tilt.T @ rot, np.array([0.0, 0.0, 1.0]))
        center = b.center + ([0, 22, 0] if fault and not roll else np.zeros(3))
        self._lower(replace(b, center=center, rot=rot), self._held_names(), dropped=True)
        self._lower_stack()

    def settle_box(self, name):
        self._lower(self.box(name), self._held_names())

    def _bind(self, arm, name, hand, stop, attached=False):
        b = self._boxes[name]
        inv = hand[:3, :3].T
        arm.held[name] = Held(inv @ (b.center - hand[:3, 3]), inv @ b.rot, stop,
                              int(np.argmax(np.abs(b.rot[2]))), self._on_slope(b), float(b.center[2]), attached)

    def attach(self, arm, name):
        name = self.track_bodies.get(name, name)
        self._bind(arm, name, arm.links["gripper_link"], -math.inf, attached=True)

    def release(self, name):
        name = self.track_bodies.get(name, name)
        for arm in self.arms.values():
            if (held := arm.held.get(name)) and held.attached:
                del arm.held[name]
                self.land(name)

    def grasp(self, arm, hand, jaw):
        inv = hand[:3, :3].T
        tip = finger_tip_z(self.trim)
        held = self._held_names()
        candidates = []
        for name, b in self._boxes.items():
            if name in held or np.max(np.abs(b.center - hand[:3, 3])) > 170:
                continue
            at = inv @ (b.center - hand[:3, 3])
            rot = inv @ b.rot
            half = np.abs(rot) @ b.size / 2
            lo, hi = at - half, at + half
            # 손가락 끝 8mm 이상이 옆면에 닿고, 손가락 가운데가 상자 안에 있고, 면과 20도 안으로 나란해야 쥔다.
            if not (lo[1] < 0 < hi[1] and lo[2] < tip + 16 and hi[2] > tip + 8 and np.abs(rot[0]).max() > 0.94):
                continue
            if not FIXED_FINGER_X - 6 <= lo[0] <= FIXED_FINGER_X + 9:
                continue
            if hi[0] - FIXED_FINGER_X > 68:
                continue
            stop = jaw_angle(float(hi[0] - FIXED_FINGER_X), self.trim)
            if jaw <= stop <= arm.actual[-1] + math.radians(2):
                score = abs(lo[0] - FIXED_FINGER_X) + abs(at[1]) * 0.08
                candidates.append((score, name, stop))
        if not candidates:
            return
        _, name, stop = min(candidates)
        arm._pick_checked = True
        fingers = [(hand[:3, :3] @ p + hand[:3, 3], hand[:3, :3] @ rot, half - 3) for _, p, rot, half in arm.pads()]
        if any(self._hits(self._boxes[n], 0.0, pad) for pad in fingers for n in self._active if n != name and n not in held):
            return  # 손가락 자리에 다른 상자가 있으면 실제로는 내려가지 못한다.
        fault = self._fault("pick", name)
        if fault and fault.kind == "놓침":
            return
        if fault and fault.kind in ("함께 들림", "다른 상자를 집음"):
            others = [n for n in self._active if n != name and n not in held]
            # 목표를 받치는 상자만 빼 가면 목표가 그 자리로 그대로 내려앉는다. 실제로는 일어날 수 없다.
            below = self._supporters(name) if fault.kind == "다른 상자를 집음" else ()
            other = fault.other or min((n for n in others if n not in below),
                                       key=lambda n: np.linalg.norm(self.box(n).center - self.box(name).center), default=None)
            if other in others:
                self._bind(arm, other, hand, stop)
                if fault.kind == "다른 상자를 집음":
                    return
        self._bind(arm, name, hand, stop)

    def carry(self, arm, hand):
        for name, held in list(arm.held.items()):
            b = self._boxes[name]
            if not (held.carried or held.attached) and b.center[2] - held.grasp_z > 40:  # 시험 들기(30mm)를 넘었다
                held.carried = True
                if self._fault("carry", name):
                    del arm.held[name]
                    self.land(name)
                    continue
            self._boxes[name] = replace(b, center=hand[:3, :3] @ held.center + hand[:3, 3], rot=hand[:3, :3] @ held.rot)
        if len(self._active) > 1:
            self._lower_stack()

    def push(self, arm, prev, hand):
        delta = hand[:3, 3] - prev[:3, 3]
        if abs(delta[2]) > 0.3 * np.linalg.norm(delta[:2]) or np.linalg.norm(delta[:2]) < 1e-5 or hand[2, 2] < 0.96:
            return
        if hand[2, 3] + finger_tip_z(self.trim) > self.z0 + 150:
            return
        held = self._held_names()
        boxes = [self._boxes[n] for n in self._active if n not in held and self._on_belt(self._boxes[n], 10, feed=True)]
        moved = set()
        for _, p, rot, half in arm.pads():
            now = hand[:3, :3] @ p + hand[:3, 3]
            old = prev[:3, :3] @ p + prev[:3, 3]
            step = now - old
            for b in boxes:
                if b.id in moved or np.max(np.abs(now - b.center)) > 110:
                    continue
                inv = b.rot.T
                extent = np.asarray(b.size) / 2 + np.abs(inv @ hand[:3, :3] @ rot) @ half
                rel, before = inv @ (now - b.center), inv @ (old - b.center)
                if np.all(np.abs(rel) < extent) and np.any(np.abs(before) >= extent - 0.4):
                    now_at = replace(b, center=b.center + [step[0], step[1], 0])
                    self._boxes[b.id] = replace(now_at, center=now_at.center + [0, self._guide_push(now_at), 0])
                    moved.add(b.id)
        if moved:
            self._lower_stack()

    def belt_run(self, direction):
        held = self._held_names()
        self._riders = [n for n in self._active if n not in held and self._on_belt(self._boxes[n], 3)]
        fault = next((f for n in self._riders if (f := self._fault("belt", n))), None)
        self._belt = direction * self.cfg["belt"]["speed"] / 60 * (0.12 if fault else 1)
        arm = self.arms["arm1"]
        hand = arm.links["gripper_link"]
        self._gate = [(hand[:3, :3] @ p + hand[:3, 3], hand[:3, :3] @ rot, half)
                      for _, p, rot, half in arm.pads()
                      if hand[2, 3] + finger_tip_z(self.trim) < self.z0 + 50 and hand[2, 2] > 0.96]
        self.record("belt", direction=direction)

    def belt_stop(self):
        self._belt = 0.0
        self.record("belt", direction=0)

    def _belt_tick(self):
        """벨트 한 틱. 손끝이나 가이드에 걸려 선 상자가 있으면, 뒤따라와 닿은 상자와 그 위에 얹힌 상자도 함께 선다."""
        held = self._held_names()
        shift = np.array([self._belt, 0.0, 0.0])
        way = math.copysign(1.0, self._belt)
        stopped = []
        for n in sorted(self._riders, key=lambda n: (round(self._boxes[n].bottom), -way * self._boxes[n].center[0])):
            b = self._boxes[n]
            if n in held or not self._on_belt(b, 3) or b.bottom < self.z0 - 3:
                continue
            ahead = replace(b, center=b.center + shift)
            if any(self._hits(b, shift, pad) for pad in self._gate) \
                    or self._guide_push(ahead) and not self._guide_push(b) \
                    or any(self._runs_into(b, ahead, o) for o in stopped):
                stopped.append(b)
                continue
            self._boxes[n] = ahead
            if self.falls_off and ahead.center[0] > self._belt_bounds[1]:
                self.teleport(n, (1000 + 100 * len(self.fallen), 0, self.z0 - 500))
                self.fallen.append(n)

    @staticmethod
    def _runs_into(b, ahead, o):
        """한 틱 움직이면 멈춘 상자 o에 새로 파고들거나, o 위에 얹혀 있는가."""
        if abs(b.bottom - o.top) < 4:
            return _sep_axis_overlap(b.footprint(), o.footprint(), -1.5)
        return b.bottom < o.top and o.bottom < b.top and _sep_axis_overlap(ahead.footprint(), o.footprint(), -0.5) \
            and not _sep_axis_overlap(b.footprint(), o.footprint(), -0.5)

    @staticmethod
    def _hits(b, shift, pad):
        center, rot, half = pad
        if np.max(np.abs(center - b.center)) > 110:
            return False
        ext = np.asarray(b.size) / 2 + np.abs(b.rot.T @ rot) @ half
        return bool(np.all(np.abs(b.rot.T @ (center - b.center - shift)) < ext))

    def turn_to(self, deg):
        if (table := self.cfg.get("turntable")) and self._turn != deg:
            center = np.array([*table["center_xy"], table_z(self.cfg)])
            rot = rot_z(math.radians(deg - self._turn))
            held = self._held_names()
            for b in self._boxes.values():
                if b.id not in held and abs(b.bottom - center[2]) < 4 and self._on_table(b):
                    self._boxes[b.id] = replace(b, center=center + rot @ (b.center - center), rot=rot @ b.rot)
        if self._last_turn_tick + 1 == self.ticks and self._turn_command is not None:
            self._turn_command["goal"] = float(deg)
        else:
            self._turn_command = self.record("turn", goal=float(deg))
        self._last_turn_tick = self.ticks
        self._turn = deg

    def tick(self):
        if self._belt:
            self._belt_tick()
        if self.recorder is not None:
            self.recorder.on_tick()
        self.ticks += 1
        for listener in (*self.movies, *self.jobs):
            listener.on_tick()

    def wait(self, seconds):
        n = round(seconds * 60)
        if not (self._belt or self.recorder or self.movies or self.jobs):
            self.ticks += n
            return
        for _ in range(n):
            self.tick()

    def _setup_cameras(self):
        cfg = self.cfg
        offset = np.array([0, 0, self.z0])
        for name, c in cfg["cameras"].items():
            if "mount" in c:
                self._cameras[name] = _camera(c["eye"], c["target"], c["hfov"], c["resolution"], c["up"]) | {"mount": c["mount"]}
            elif "eye" in c:
                self.add_fixed_camera(name, c["eye"] + offset, c["target"] + offset,
                                      c["hfov"], c["resolution"], up=c.get("up", (0, 0, 1)))
                self._cameras[name]["near"] = c.get("clip_near", 0.01) * 1000
        if mounted := cfg.get("test_top_mount"):
            # 흐름은 camera_model의 설계값만 알고, 영상은 어긋난 실제 장착 자리에서 찍힌다.
            c = cfg["cameras"]["top"] | mounted
            self._mounted["top"] = _camera(c["eye"] + offset, c["target"] + offset, c["hfov"], c["resolution"],
                                           c.get("up", (0, 0, 1)))

        views = {"overview": cfg["view"] | {"hfov": 50}}
        views.update({f"movie_{n}": v for n, v in cfg.get("movie_views", {}).items()})
        for n, v in views.items():
            self.add_fixed_camera(n, v["eye"] + offset, v["target"] + offset, v["hfov"], (1280, 720), up=(0, 0, 1))
        if self.belt_slope()["downhill_deg"]:
            x = belt_center(cfg["belt"])
            up = -np.array(self.belt_slope()["gravity"])
            self.add_fixed_camera("belt_side", (x, -900, self.z0), (x, 0, self.z0), 34, (1280, 480), up=up)
        if cfg.get("advance_for_room"):
            x, y = cfg["pile_zone_xy"]
            self.add_fixed_camera("pile_side", (x - 110, y - 390, self.z0 + 135),
                                  (x, y, self.z0 + 45), 39, (960, 640), up=(0, 0, 1))

    def add_fixed_camera(self, name, eye, target, hfov, resolution, *, up):
        self._cameras[name] = _camera(eye, target, hfov, resolution, up)
        self._backgrounds = {key: value for key, value in self._backgrounds.items() if key[0] != name}

    def has_camera(self, name):
        return name in self._cameras

    def camera_model(self, cam):
        camera = self._cameras[cam].copy()
        if mount := camera.pop("mount", None):
            hand = self.arms[mount].links["gripper_link"]
            for k in ("eye", "look", "up"):
                camera[k] = hand[:3, :3] @ camera[k]
            camera["eye"] += hand[:3, 3]
        return camera

    def shoot(self, cam, depth=False, segment=False, subframes=16, res=None):
        camera = dict(self._mounted.get(cam) or self.camera_model(cam))
        camera["res"] = key_res = tuple(res or camera["res"])
        self.record("shoot", camera=cam, res=key_res, depth=depth, segment=segment)
        labels = {}
        if self._fault("shoot", cam):
            frame = Frame(camera)
            frame.rgb[:] = 0
            return frame.result(depth, segment, labels)
        key = cam, key_res
        fixed = "mount" not in self._cameras[cam]
        background = self._backgrounds.get(key)
        if background is None:
            background = Frame(camera)
            for solid in self._fixed:
                background.draw(solid)
            if fixed:
                if len(self._backgrounds) == 4:
                    del self._backgrounds[next(iter(self._backgrounds))]
                self._backgrounds[key] = background
        frame = Frame(camera, background) if fixed else background
        for i, (name, b) in enumerate(self._boxes.items(), 1):
            m = self.meta[name]
            tex = textures(b.product, b.size, b.barcode, m.get("damage"), m.get("damage_face"))
            frame.draw(Solid(b.center, b.size, rot=b.rot, instance=i, textures=tex))
            labels[i] = f"/World/Boxes/{name}/Mesh"
        for arm in self.arms.values():
            jaw = np.eye(4)
            jaw[:3, :3] = rot_z(float(arm.actual[-1]))
            links = arm.links | {"moving_jaw_so101_v1_link": arm.links["gripper_link"] @ jaw_origin() @ jaw}
            color = (196, 199, 204) if arm.name == "arm1" else (56, 59, 65)
            for link, parts in collision_boxes(self.trim, self.thickness).items():
                t = links[link]
                instance = len(labels) + 1
                labels[instance] = f"/World/{arm.name}/{link}/Mesh"
                for _, center, size, _ in parts:
                    frame.draw(Solid(t[:3, :3] @ center + t[:3, 3], size, color, t[:3, :3], instance))
            t = links["gripper_link"]
            for _, center, rot, half in arm._blade:
                frame.draw(Solid(t[:3, :3] @ center + t[:3, 3], 2 * half, color, t[:3, :3] @ rot))

        return frame.result(depth, segment, labels)

    def belt_slope(self):
        return geometry(self.cfg["belt"], self.z0)

    def close(self, exit_code=0):
        """모의 셀에는 종료할 외부 장비가 없다."""


def main(argv=None):
    import argparse
    from copy import deepcopy
    import json

    if __package__:  # flow_line과 같은 방식. 꾸러미로 부르면 부른 쪽이 가진 flow를 함께 쓴다
        from . import flow_line
    else:
        import flow_line
    from config import OUT, load_config

    flow = flow_line.flow

    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser(prog="mock_cell.py", description=MODE, add_help=False,
                                     parents=[deepcopy(flow.parser), deepcopy(flow_line._extra)],
                                     conflict_handler="resolve")
    parser.set_defaults(config="workcell_line.yaml")
    opts = parser.parse_args(argv)
    argv = [part for arg in argv for part in (arg.split("=", 1) if arg.startswith("--config=") else (arg,))]
    if "--config" not in argv:
        argv = [*argv, "--config", opts.config]
    if not opts.out:
        argv = [*argv, "--out", str(OUT / "mock_cell")]
    flow_line.configure_cli(argv)
    cfg = load_config(opts.config)
    cell = MockCell(cfg, [Fault(**f) for f in cfg.get("mock_faults", [])])

    class MockLineFlow(flow_line.LineFlow):
        def db_cache_path(self):
            # 매 실행의 등록 촬영도 명령 기록에 포함하고 Isaac 캐시와 분리한다.
            return flow.OUT / "reference_photos.pkl"

        def wrist_mask_path(self):
            # 매 실행의 손목 마스크도 출력 폴더에 저장하고 Isaac 캐시와 분리한다.
            return flow.OUT / f"{flow_line.wrist_mask_key(self.wrist, flow.CLOSED, (self.finger_trim, self.finger_thickness))}.png"

    flow.log("실행 환경", MODE, cell=MODE)
    try:
        MockLineFlow(cfg, cell=cell).run()
    finally:
        path = flow.OUT / "summary.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            summary["cell"] = MODE
            for i, fault in enumerate(cell._faults):
                if i not in cell._fired:
                    flow.log("실패 넣기", f"일어나지 않음: {fault}", fired=False)
            summary["mock_faults_fired"] = [i in cell._fired for i in range(len(cell._faults))]
            path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        (flow.OUT / "commands.json").write_text(
            json.dumps(dict(cell=MODE, commands=cell.commands), ensure_ascii=False, indent=1), encoding="utf-8")
        flow.open_log().file.close()
        flow._logger = None
        cell.close()


if __name__ == "__main__":
    main()
