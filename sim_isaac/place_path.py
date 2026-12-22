"""Isaac 없이 계산하는 팔 운반·놓기 경로."""

import math

import numpy as np

from so101 import FIXED_GAP, rot_z

CLEAR_ABOVE = 15.0
BELT_CLEAR = 40.0


def release_offset(kin, grip_offset, point, finger_yaw, width):
    """고정 손가락을 조금 벌리고 위로 25mm 뺄 수 있는 TCP."""
    for gap in (FIXED_GAP, FIXED_GAP * 2 / 3, FIXED_GAP / 3):
        tcp = grip_offset(width + 2 * gap)
        if all(kin.solve_down(point + [0, 0, up], finger_yaw, tcp) is not None for up in range(0, 30, 5)):
            return tcp
    return None


def arc_points(kin, start, end, step: float = 5.0) -> list[np.ndarray]:
    """팔 어깨 축을 중심으로 각도, 반지름, 높이를 고르게 바꾸며 가는 경로. 직선이 어깨 근처를 지나 닿지 않을 때 쓴다.
    어깨는 뒤로 돌지 못하므로(±110도) 더 멀어도 늘 팔 앞쪽으로 돈다."""
    axis = np.asarray(kin.axis, float)[:2]
    start, end = np.asarray(start, float), np.asarray(end, float)
    a0, a1 = (kin.facing + math.remainder(math.atan2(*(p[:2] - axis)[::-1]) - kin.facing, 2 * math.pi) for p in (start, end))
    r0, r1 = (float(np.linalg.norm(p[:2] - axis)) for p in (start, end))
    turn = a1 - a0
    length = math.hypot((r0 + r1) / 2 * abs(turn), r1 - r0, end[2] - start[2])
    n = max(1, math.ceil(length / step))
    out = []
    for i in range(1, n + 1):
        u = i / n
        a, r = a0 + turn * u, r0 + (r1 - r0) * u
        out.append(np.array([axis[0] + r * math.cos(a), axis[1] + r * math.sin(a), start[2] + (end[2] - start[2]) * u]))
    return out


def high_place_candidates(kin, tcp, release, start, cur_yaw, goal, yaw, held, offset, turns, want):
    """도달 가능한 내리기·빼기·운반 경로를 높은 순으로 고른다."""
    candidates = []
    min_z = min(float(start[2]), float(goal[2]))
    for turn in turns:
        finger_yaw = math.remainder(yaw - held + turn, 2 * math.pi)
        point = goal - rot_z(finger_yaw) @ offset
        release_tcp = release(point, finger_yaw)
        if release_tcp is None:
            continue
        solve = lambda p, fy=finger_yaw: kin.solve_down(p, fy, tcp)  # noqa: E731
        if solve(point) is None:
            continue
        c_start, c_end = want, want
        floor_start = min(float(start[2]), float(point[2]) + 10.0)
        while c_start > floor_start and solve([*start[:2], c_start]) is None:
            c_start -= 5
        while c_end > point[2] + 10 and solve([*point[:2], c_end]) is None:
            c_end -= 5
        lift, above = np.array([*start[:2], c_start]), np.array([*point[:2], c_end])
        while (solve(lift) is None or solve(above) is None
               or any(solve(p) is None for p in arc_points(kin, lift, above))):
            if c_end > point[2] + 10 and c_end >= c_start:
                c_end -= 5
            elif c_start > min_z + 5:
                c_start -= 5
            elif c_end > point[2] + 10:
                c_end -= 5
            else:
                lift = None
                break
            lift, above = np.array([*start[:2], c_start]), np.array([*point[:2], c_end])
        if lift is None:
            continue
        dyaw = abs(math.remainder(finger_yaw - cur_yaw, 2 * math.pi))
        candidates.append((finger_yaw, point, release_tcp, solve, lift, above, dyaw))
    # 벨트 위 다른 박스를 건드리지 않도록 충분히 높게 지나갈 수 있는 손가락 방향을 먼저 고르고, 높이가 같으면 덜 돌리는 방향을 쓴다
    # (예: x=105에서 fy=+90도는 z=105mm까지만 닿아 2층 더미를 밀어 버리지만 fy=-90도/0도는 z=160~170mm까지 올라간다)
    candidates.sort(key=lambda c: (-round(min(c[4][2], c[5][2]) / 5), -round(c[4][2] / 5), c[6]))
    return candidates
