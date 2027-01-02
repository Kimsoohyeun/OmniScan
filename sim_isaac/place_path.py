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


def _descend_heights(hi: float, lo: float, step: float = 5.0) -> list[float]:
    """hi에서 lo까지 step 간격으로 내린 높이 목록. lo는 끝에 포함한다."""
    if hi < lo - 1e-9:
        return []
    out = []
    z = hi
    while z > lo + 1e-6:
        out.append(z)
        z -= step
    out.append(lo)
    return out


def stand_place_candidates(kin, tcp, release, start, start_q, cur_yaw, goal, yaw, held,
                           box_size, box_in_grip, held_h: float, turns, want: float, side_z: float,
                           stands, *, prefer_high: bool = False):
    """받침 설정이 있을 때 경로가 지나는 받침 윗면 위로 넘어가는 운반·놓기 후보를 고른다.
    받침을 넘는 높이에 닿지 못하는 손가락 방향은 후보에서 뺀다. 하나도 남지 않으면 부르는 쪽이 Unreachable을 낸다
    (받침에 부딪힐 것을 알면서 낮게 지나가지 않는다)."""
    from arm_stands import stand_clear_z

    offset = box_in_grip[:3, 3]
    min_z = min(float(start[2]), float(goal[2]))
    candidates = []
    for turn in turns:
        finger_yaw = math.remainder(yaw - held + turn, 2 * math.pi)
        point = goal - rot_z(finger_yaw) @ offset
        release_tcp = release(point, finger_yaw)
        if release_tcp is None:
            continue
        solve = lambda p, fy=finger_yaw: kin.solve_down(p, fy, tcp)  # noqa: E731
        if solve(point) is None:
            continue
        stand_bottom = stand_clear_z(stands, kin, tcp, box_size, box_in_grip, start, point, finger_yaw, start_q=start_q)
        stand_carry = None if stand_bottom is None else stand_bottom + held_h
        cand_want = want if stand_carry is None else max(want, stand_carry)
        floor_z = max(float(point[2]) + 10.0, side_z)
        dyaw = abs(math.remainder(finger_yaw - cur_yaw, 2 * math.pi))

        def arc_ok(z_start: float, z_end: float) -> bool:
            lift_p, above_p = np.array([*start[:2], z_start]), np.array([*point[:2], z_end])
            return (solve(lift_p) is not None and solve(above_p) is not None
                    and all(solve(p) is not None for p in arc_points(kin, lift_p, above_p)))

        found = None
        for z in _descend_heights(cand_want, floor_z if stand_carry is None else max(floor_z, stand_carry)):
            if arc_ok(z, z):
                found = (np.array([*start[:2], z]), np.array([*point[:2], z]))
                break
        if found is None and prefer_high:
            c_start, c_end = cand_want, cand_want
            floor_start = min(float(start[2]), float(point[2]) + 10.0)
            while c_start > floor_start and solve([*start[:2], c_start]) is None:
                c_start -= 5
            while c_end > point[2] + 10 and solve([*point[:2], c_end]) is None:
                c_end -= 5
            while not arc_ok(c_start, c_end):
                if c_end > point[2] + 10 and c_end >= c_start:
                    c_end -= 5
                elif c_start > min_z + 5:
                    c_start -= 5
                elif c_end > point[2] + 10:
                    c_end -= 5
                else:
                    c_start = None
                    break
            if c_start is not None and (stand_carry is None or min(c_start, c_end) >= stand_carry - 1e-6):
                found = (np.array([*start[:2], c_start]), np.array([*point[:2], c_end]))
        if found is None:
            continue
        lift, above = found
        candidates.append((finger_yaw, point, release_tcp, solve, lift, above, dyaw))
    if prefer_high:
        candidates.sort(key=lambda c: (-round(min(c[4][2], c[5][2]) / 5), -round(c[4][2] / 5), c[6]))
    else:
        candidates.sort(key=lambda c: c[6])
    return candidates
