"""팔 받침의 셀 좌표 충돌체. 높이는 책상 윗면에서 잰다(mm)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np

from place_path import arc_points
from so101 import rot_z

LEGACY_WIDTH = 112.0
LEGACY_DEPTH = 90.0
STAND_CLEAR = 5.0  # 상자·손과 받침 사이 최소 여유 (mm)
LIFT_SPARE = 0.5  # 받침을 넘는 높이에 더하는 값. 관절 계산 오차로 여유가 4.999mm가 되지 않게 한다


@dataclass(frozen=True)
class StandBlock:
    """받침의 직육면체 하나(셀 좌표의 각 축 최솟값·최댓값)."""

    name: str
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    @cached_property
    def center(self) -> np.ndarray:
        return np.mean((self.x, self.y, self.z), axis=1)

    @cached_property
    def size(self) -> np.ndarray:
        bounds = np.array((self.x, self.y, self.z))
        return bounds[:, 1] - bounds[:, 0]

    @cached_property
    def rot(self) -> np.ndarray:
        return np.eye(3)

    def keep_out(self, margin: float = 0.0) -> tuple:
        return self.center, self.rot, self.size / 2 + margin

    def distance_xy(self, xy) -> float:
        """주어진 점에서 받침의 수평 단면까지 가장 짧은 거리."""
        x, y = xy
        return math.hypot(max(self.x[0] - x, x - self.x[1], 0.0), max(self.y[0] - y, y - self.y[1], 0.0))


def stand_blocks(cfg: dict, arm: str, base: np.ndarray | None = None) -> list[StandBlock]:
    """설정한 받침을 읽는다. 설정이 없으면 base가 주어진 경우에만 예전 장면의 받침을 돌려준다."""
    if cfg.get("arm_stands") is not None:
        return [StandBlock(row["name"], tuple(row["x"]), tuple(row["y"]), tuple(row["z"]))
                for row in cfg["arm_stands"][arm]]
    if base is None:
        return []
    x, y = (base[:3, :3] @ [21, 0, 0] + base[:3, 3])[:2]
    dx, dy = LEGACY_WIDTH / 2, LEGACY_DEPTH / 2
    return [StandBlock(arm, (x - dx, x + dx), (y - dy, y + dy), (0, cfg["plane_height"] + cfg["arm_riser"]))]


def box_xy_gaps(centers_xy: np.ndarray, rots: np.ndarray, half: np.ndarray,
                blocks: list[StandBlock]) -> np.ndarray:
    """여러 자세의 3D 상자와 받침 블록 사이의 2D(XY) 분리축 거리 (자세 수, 블록 수). 겹치면 음수다."""
    if len(centers_xy) == 0 or not blocks:
        return np.full((len(centers_xy), len(blocks)), np.inf)
    bc = np.array([[b.center[0], b.center[1]] for b in blocks], float)
    bh = np.array([[b.size[0] / 2, b.size[1] / 2] for b in blocks], float)
    out = np.full((len(centers_xy), len(blocks)), -np.inf)
    for idx in range(len(centers_xy)):
        c, b_axes = centers_xy[idx], rots[idx][:2, :]
        axes = [[1.0, 0.0], [0.0, 1.0]]
        for k in range(3):
            vx, vy = float(b_axes[0, k]), float(b_axes[1, k])
            norm = math.hypot(vx, vy)
            if norm > 0.1:
                axes.append([-vy / norm, vx / norm])
        axis_arr = np.array(axes, float)
        proj_box = np.abs(axis_arr @ (b_axes * half[None, :])).sum(axis=1)
        proj_blk = np.abs(axis_arr) @ bh.T
        dist = np.abs(axis_arr @ (bc - c[None, :]).T)
        out[idx] = (dist - proj_box[:, None] - proj_blk).max(axis=0)
    return out


def stand_clear_z(blocks: list[StandBlock], kin, tcp: np.ndarray, box_size, box_in_grip: np.ndarray,
                  start, point, finger_yaw: float, start_q: np.ndarray | None = None,
                  margin: float = STAND_CLEAR) -> float | None:
    """상자를 들고 지나는 호 경로와 제자리 회전이 받침 근처를 지나면, 상자 바닥이 넘어야 할 최소 높이(윗면 + 여유).
    경로가 어느 받침과도 margin 이상 떨어져 있으면 None."""
    if not blocks:
        return None
    start_p, end_p = np.asarray(start, float), np.asarray(point, float)
    pts = [start_p, *arc_points(kin, start_p, end_p), end_p]
    r_goal = rot_z(finger_yaw)
    off = (r_goal @ box_in_grip[:3, 3])[:2]
    box_rot = r_goal @ box_in_grip[:3, :3]
    centers = [p[:2] + off for p in pts]
    rots = [box_rot] * len(pts)
    if start_q is not None:
        # 시작 자리에서 손목을 돌릴 때 관절 보간으로 상자가 옆으로 스윙하며 받침에 가까워질 수 있다.
        q_turn = kin.solve_down(start_p, finger_yaw, tcp)
        if q_turn is not None and np.max(np.abs(q_turn - start_q)) > 0.05:
            for u in np.linspace(0.0, 1.0, 9):
                t = kin.grip(start_q + (q_turn - start_q) * u, tcp) @ box_in_grip
                centers.append(t[:2, 3])
                rots.append(t[:3, :3])
        else:
            cur_pose = kin.grip(start_q, tcp)
            cur_yaw = math.atan2(cur_pose[1, 0], cur_pose[0, 0])
            diff = math.remainder(finger_yaw - cur_yaw, 2 * math.pi)
            if abs(diff) > 0.05:
                for u in np.linspace(0.0, 1.0, 9):
                    r_u = rot_z(cur_yaw + diff * u)
                    centers.append(start_p[:2] + (r_u @ box_in_grip[:3, 3])[:2])
                    rots.append(r_u @ box_in_grip[:3, :3])
    d = box_xy_gaps(np.asarray(centers, float), np.asarray(rots, float), np.asarray(box_size, float) / 2, blocks)
    hit = [b.z[1] for j, b in enumerate(blocks) if float(d[:, j].min()) < margin]
    return max(hit) + margin + LIFT_SPARE if hit else None
