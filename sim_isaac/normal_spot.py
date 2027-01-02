"""정상 상자를 내려놓는 책상 위 구역(설정의 normal_spot). 빈 자리와 손가락 방향을 고르고, 팔이 주변 물체와 떨어져 지나가는지 잰다.

벨트 끝 앞에 검사 카메라 집이 있어 상자를 흘려 보낼 수 없는 셀에서 쓴다. Isaac 없이 계산한다. 길이 mm, 각도 rad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from arm_motion import park_q
from arm_stands import stand_blocks
from cell_logic import Box, _sep_axis_overlap
from incline import flip_edge_y, in_normal_spot, side_guides, spot_z
from place_path import CLEAR_ABOVE, release_offset
from so101 import collision_boxes, finger_spec, hand_parts, jaw_angle, rot_z, rpy_matrix

CLEAR = 5.0  # 팔·손·든 상자가 주변 물체와 이미 놓인 상자에서 떨어져야 하는 거리
RELEASE_MORE = 15.0  # 놓을 때 상자 폭보다 더 벌리는 간격. 고정 손가락 쪽 6mm, 움직이는 손가락 쪽 9mm
GRID = 5.0  # 놓을 자리를 찾는 간격
YAW_STEP = 10  # 손가락 방향을 찾는 간격 (도)


@dataclass(frozen=True)
class Block:
    """팔이 피해야 하는 고정물 하나."""

    name: str
    center: np.ndarray
    size: np.ndarray
    rot: np.ndarray


def upright(name, x, y, top, bottom=0.0) -> Block:
    lo, hi = np.array([x[0], y[0], bottom], float), np.array([x[1], y[1], top], float)
    return Block(name, (lo + hi) / 2, hi - lo, np.eye(3))


def blocks(cfg) -> list[Block]:
    """정상 자리 둘레의 고정물: normal_spot.keep_out(검사 카메라 집, 컨베이어), 뒤집기 받침, 벨트 옆 가이드."""
    z0 = cfg["plane_height"]
    out = [upright(k["name"], k["x"], k["y"], z0 + k["top_mm"]) for k in cfg["normal_spot"].get("keep_out", ())]
    if plate := cfg.get("flip_plate"):
        (x, y), (length, depth) = plate["center_xy"], plate["size"]
        out.append(upright("뒤집기 받침", (x - length / 2, x + length / 2), (y - depth / 2, y + depth / 2), z0))
        beta = math.radians(plate.get("incline", 0))
        far, edge = y - depth / 2, flip_edge_y(cfg)
        if beta and edge > far:
            rot, run = rpy_matrix(-beta, 0, 0), edge - far
            mid = np.array([x, (edge + far) / 2, z0 + run * math.tan(beta) / 2])
            out.append(Block("뒤집기 받침 경사", mid - 5 * rot[:, 2], np.array([length, run / math.cos(beta), 10.0]), rot))
    out += [Block("벨트 옆 가이드", np.array(c, float), np.array(s, float), np.eye(3)) for c, s in side_guides(cfg["belt"], z0)]
    return out


def gaps(parts, others) -> np.ndarray:
    """부품 (중심, 회전, 반 크기)과 물체 (중심, 회전, 크기)가 떨어진 거리 (부품 수, 물체 수). 겹치면 음수다.
    분리축으로 재므로 실제 거리보다 크게 나오지 않는다."""
    if not parts or not others:
        return np.full((len(parts), len(others)), np.inf)
    pc, pr, ph = (np.array(v, float) for v in zip(*parts))
    oc, orot, oh = (np.array(v, float) for v in zip(*((o.center, o.rot, np.asarray(o.size, float) / 2) for o in others)))
    shape = (len(pc), len(oc))
    pa = np.broadcast_to(pr[:, None], (*shape, 3, 3))
    oa = np.broadcast_to(orot[None], (*shape, 3, 3))
    cross = np.cross(pa[..., :, :, None], oa[..., :, None, :], axis=2).reshape(*shape, 3, 9)
    axes = np.concatenate([pa, oa, cross], axis=3)
    norm = np.linalg.norm(axes, axis=2, keepdims=True)
    axes = np.where(norm > 1e-6, axes / np.maximum(norm, 1e-6), 0.0)
    reach = np.einsum("pi,poia->poa", ph, np.abs(np.einsum("poji,poja->poia", pa, axes))) \
        + np.einsum("oi,poia->poa", oh, np.abs(np.einsum("poji,poja->poia", oa, axes)))
    apart = np.abs(np.einsum("poj,poja->poa", oc[None] - pc[:, None], axes)) - reach
    return np.where(norm[:, :, 0] > 1e-6, apart, -np.inf).max(axis=2)


@dataclass(frozen=True)
class Spot:
    """고른 자리: 상자 가운데와 길이 방향, 손가락 방향, 그 자리까지 내려놓고 빠지는 동안의 가장 좁은 틈."""

    xy: tuple[float, float]
    yaw: float
    finger_yaw: float
    gap: float


@dataclass(frozen=True)
class Held:
    """손에 든 상자: 두 손가락 사이 폭, 바닥에서 잡는 점까지, 잡는 점 좌표계에서 본 자세 (4, 4), 상자."""

    width: float
    height: float
    in_grip: np.ndarray
    box: Box

    @property
    def turn(self) -> float:
        axis = self.box.lying[0]
        return math.atan2(self.in_grip[1, axis], self.in_grip[0, axis])


class SpotPlanner:
    """Arm 2가 든 상자를 정상 구역에 놓는 자리와 경로를 고른다."""

    def __init__(self, cfg, kin, grip_offset) -> None:
        self.cfg, self.kin, self.grip_offset = cfg, kin, grip_offset
        self.trim, self.thickness = finger_spec(cfg)
        self.floor = spot_z(cfg)
        self.area = cfg["normal_spot"]["area_x"], cfg["normal_spot"]["area_y"]
        self.blocks = blocks(cfg)
        self.park_q = park_q(kin, cfg["arm2"]["park_pan"])
        self._known: dict = {}
        # 지나가는 높이: 든 상자 바닥이 구역 둘레의 가장 높은 물체보다 위
        self.over = max([cfg["plane_height"], *(b.center[2] + (np.abs(b.rot) @ b.size / 2)[2] for b in self.blocks)])
        # 받침 옆으로 지나갈 수 있으므로 받침의 높이를 정상 자리의 수직 진입 높이에 더하지 않는다.
        self.blocks += stand_blocks(cfg, "arm1") + stand_blocks(cfg, "arm2")
        boxes = collision_boxes(self.trim, self.thickness)
        self.links = [(n, np.array(c, float), np.eye(3), np.array(s, float) / 2)
                      for n in ("upper_arm_link", "lower_arm_link", "wrist_link") for _, c, s, _ in boxes[n]]
        wrist = (cfg.get("cameras") or {}).get("wrist")
        # 손목 카메라와 그 받침 (flow_line.arm2_body와 같은 상자)
        self.camera = [("gripper_link", np.array(c, float), np.eye(3), np.array(s, float) / 2)
                       for c, s in ((wrist["eye"], (34, 34, 34)), ((2.5, 55, -7), (36, 67, 44)))] if wrist else []

    def body(self, q, gap: float) -> list:
        """이 자세에서 팔이 차지하는 상자들 (중심, 회전, 반 크기). gap: 두 손가락 사이."""
        links = self.kin.links(q)
        hand = [("gripper_link", c, r, h) for _, c, r, h in hand_parts(jaw_angle(gap, self.trim), self.trim, self.thickness)]
        return [(links[n][:3, :3] @ c + links[n][:3, 3], links[n][:3, :3] @ r, h) for n, c, r, h in (*self.links, *hand, *self.camera)]

    def path_gap(self, poses, others, held: Held | None = None) -> tuple[float, str]:
        """poses: [(관절각, 벌린 간격, 상자를 들고 있는가)]. 지나는 동안 others와 가장 가까웠던 거리와 그 물체 이름."""
        parts = []
        for q, gap, holding in poses:
            parts += self.body(q, gap)
            if holding:
                t = self.kin.grip(q, self.grip_offset(held.width)) @ held.in_grip
                parts.append((t[:3, 3], t[:3, :3], np.asarray(held.box.size, float) / 2))
        d = gaps(parts, others)
        if not d.size:
            return math.inf, ""
        k = int(np.argmin(d.min(axis=0)))
        return float(d[:, k].min()), getattr(others[k], "name", None) or others[k].id

    def _point(self, held: Held, xy, finger_yaw: float) -> np.ndarray:
        """상자를 xy에 놓는 순간의 잡는 점."""
        return np.array([*xy, self.floor + held.box.dims[2] / 2 + 1.0]) - rot_z(finger_yaw) @ held.in_grip[:3, 3]

    def lowering(self, held: Held, xy, finger_yaw: float):
        """바로 위에서 내려놓고 손을 빼는 관절각. 닿지 않으면 None. 반환: (자세들, 놓은 자리의 상자)."""
        turn, point = rot_z(finger_yaw), self._point(held, xy, finger_yaw)
        goal = point + turn @ held.in_grip[:3, 3]
        carry = self.over + CLEAR_ABOVE + held.height
        tcp = self.grip_offset(held.width)
        poses = []
        for z in np.linspace(point[2], carry, max(2, math.ceil((carry - point[2]) / 10) + 1)):
            q = self.kin.solve_down([*point[:2], z], finger_yaw, tcp)
            if q is None:
                return None
            poses.append((q, held.width, True))
        out = release_offset(self.kin, self.grip_offset, point, finger_yaw, held.width)
        if out is None:
            return None
        for z in np.linspace(point[2], point[2] + self.rise(), 9):
            q = self.kin.solve_down([*point[:2], z], finger_yaw, out)
            if q is None:
                return None
            poses.append((q, held.width + RELEASE_MORE, False))
        return poses, replace(held.box, center=goal, rot=turn @ held.in_grip[:3, :3])

    def rise(self) -> float:
        """놓은 뒤 손끝이 둘레 물체보다 위로 나올 때까지 곧게 드는 높이."""
        return self.over + CLEAR_ABOVE - self.floor

    def poses(self, held: Held, xy, finger_yaw: float):
        """내려놓고 손을 뺀 뒤 대기 자세로 돌아가는 관절각들. 닿지 않으면 None. 반환: (자세들, 놓은 자리의 상자)."""
        found = self.lowering(held, xy, finger_yaw)
        if found is None:
            return None
        poses, box = found
        q, gap, _ = poses[-1]
        return poses + [(q + (self.park_q - q) * u, gap, False) for u in np.linspace(0.1, 1.0, 10)], box

    def _free(self, held: Held, xy, finger_yaw: float, others) -> float | None:
        """이 자리에 놓는 동안 others와 가장 가까운 거리. 닿지 않거나 CLEAR보다 가까우면 None."""
        # 상자를 내려놓는 순간이 가장 비좁다. 대부분 이 자세 하나로 걸러진다
        q = self.kin.solve_down(self._point(held, xy, finger_yaw), finger_yaw, self.grip_offset(held.width))
        if q is None or self.path_gap([(q, held.width, True)], others, held)[0] < CLEAR:
            return None
        found = self.poses(held, xy, finger_yaw)
        gap = self.path_gap(found[0], others, held)[0] if found else -math.inf
        return gap if gap >= CLEAR else None

    def _rings(self, held: Held) -> list[list[tuple[tuple[float, float], float]]]:
        """상자 전체가 구역 안에 들어가는 (자리, 손가락 방향)을 어깨에서 먼 것부터 10mm씩 묶는다."""
        length, width, _ = held.box.dims
        area, axis, rings = np.array(self.area, float).T, self.kin.axis[:2], {}
        for deg in range(0, 360, YAW_STEP):
            yaw = math.radians(deg)
            c, s = abs(math.cos(yaw + held.turn)), abs(math.sin(yaw + held.turn))
            half = np.array([length * c + width * s, length * s + width * c]) / 2
            lo, hi = np.ceil((area[0] + half) / GRID) * GRID, area[1] - half
            for x in np.arange(lo[0], hi[0] + 1e-6, GRID):
                for y in np.arange(lo[1], hi[1] + 1e-6, GRID):
                    rings.setdefault(round(math.dist((x, y), axis) / 10), []).append(((float(x), float(y)), yaw))
        return [rings[k] for k in sorted(rings, reverse=True)]

    def _fixed_gap(self, held: Held, xy, finger_yaw: float) -> float | None:
        """고정물만 볼 때의 틈. 같은 크기를 비슷하게 쥔 상자는 한 번만 계산한다."""
        grip = (tuple(np.round(held.box.dims)), round(held.width), round(held.height), round(math.degrees(held.turn) / 5),
                tuple(np.round(held.in_grip[:3, 3] / 4)))
        key = (grip, xy, finger_yaw)
        if key not in self._known:
            self._known[key] = self._free(held, xy, finger_yaw, self.blocks)
        return self._known[key]

    def inside(self, box: Box) -> bool:
        """상자 가운데가 구역 안에 있는가."""
        return in_normal_spot(self.cfg, box.center[:2])

    def find(self, held: Held, placed=()) -> Spot | None:
        """놓을 자리. 어깨에서 먼 안쪽부터 채우고, 거리가 비슷하면 틈이 넓은 쪽을 고른다. 없으면 None."""
        near = [replace(b, size=tuple(float(s) + 2 * CLEAR for s in b.size)).footprint() for b in placed]
        for ring in self._rings(held):
            best = None
            for xy, yaw in ring:
                foot = replace(held.box, center=np.array([*xy, 0.0]), rot=rot_z(yaw) @ held.in_grip[:3, :3]).footprint()
                if any(_sep_axis_overlap(foot, n) for n in near) or self._fixed_gap(held, xy, yaw) is None:
                    continue
                gap = self._free(held, xy, yaw, [*self.blocks, *placed])  # 실제로 쥔 자세와 이미 놓인 상자로 다시 잰다
                if gap is not None and (best is None or gap > best.gap):
                    best = Spot(xy, math.remainder(yaw + held.turn, 2 * math.pi), yaw, gap)
            if best is not None:
                return best
        return None
