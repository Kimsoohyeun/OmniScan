"""손(손바닥, 두 손가락, 움직이는 턱)이 움직이는 동안 상자와 겹치는 깊이. Isaac 없이 계산한다.

수직으로 내려다보는 손만 다룬다. 손과 상자의 상대 이동이 직선이면 상자를 그 선분만큼 늘인 볼록체로 보고
한 번에 비교하므로 중간 자세를 나눠 검사하지 않아도 된다.
"""

import numpy as np

from so101 import rot_z

# 대상이 아닌 상자와 허용하는 겹침 (mm). 막대에 멈춘 상자는 손에 닿은 채로 서고 contact_distance가 0.5mm까지의 스침을 닿지 않은 것으로 본다
NEIGHBOR_TOL = 0.5
# 대상 상자의 옆면과 허용하는 겹침 (mm). 상자가 비스듬하면 (벨트 분리는 15도까지) 계획한 접촉점보다 옆으로 나온 턱에 조금 먼저
# 닿는다. 실제로는 그만큼 일찍 멈추는 것이라 벨트 정지 여유(5mm)보다 훨씬 작게만 허용한다. 위에서 누르는 손바닥·턱 뿌리는 NEIGHBOR_TOL로 본다
TARGET_TOL = 1.0
LIFT = 70.0  # 손이 내려오기 시작하고 다시 올라가는 높이 (기준점에서 mm)


def place_hand(parts, point, yaw: float, tcp):
    """gripper_link 좌표의 손 모양을 tcp가 point에 오게 놓는다."""
    turn = rot_z(yaw)
    return [(name, turn @ (center - tcp) + point, turn @ rot, half) for name, center, rot, half in parts]


def overlap(part, box, motion=(0.0, 0.0, 0.0)) -> float:
    """상자가 손에 대해 motion만큼 곧게 움직이는 동안의 가장 깊은 겹침 (mm). 떨어져 있으면 음수다 (분리축 정리)."""
    _, center, rot, half = part
    motion = np.asarray(motion, float)
    b_rot, b_half = np.asarray(box.rot, float), np.asarray(box.size, float) / 2
    axes = [rot, b_rot, np.cross(rot[:, :, None], b_rot[:, None, :], axis=0).reshape(3, 9)]
    if motion.any():
        axes += [np.cross(motion, rot, axisb=0).T, np.cross(motion, b_rot, axisb=0).T]
    axes = np.hstack(axes)
    norm = np.linalg.norm(axes, axis=0)
    axes = axes[:, norm > 1e-6] / norm[norm > 1e-6]
    reach = half @ np.abs(rot.T @ axes) + b_half @ np.abs(b_rot.T @ axes) + np.abs(motion @ axes) / 2
    return float((reach - np.abs((box.center + motion / 2 - center) @ axes)).min())


def worst_overlap(hand, moves) -> float:
    """moves: [(상자, 상자가 손에 대해 움직이는 거리)]. 상자가 없으면 -inf."""
    return max((overlap(part, box, motion) for box, motion in moves for part in hand), default=-np.inf)
