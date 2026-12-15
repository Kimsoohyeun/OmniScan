"""고정 트레이 + 한 팔 구조에서 Arm 1이 닿는 범위를 계산해 트레이 크기와 팔 위치를 정한다.

도구 축을 아래로 둔 자세(위에서 내려 밀고 집는 자세)로 그리퍼 끝이 닿는지를 역기구학으로 따진다.
표준 SO-101 모델의 관절 한계만 본 계산값이다. 충돌, 팔 처짐, 서보 오차는 들어 있지 않다.
사용법: 레포 루트에서 `python sim/scripts/reach_tray.py`
"""

from __future__ import annotations

import argparse
import math
import sys

import _bootstrap  # noqa: F401

import numpy as np

from omniscan_sim.config import load_config
from omniscan_sim.ik import ArmKinematics, ArmMount

STEP = 0.0025  # 반지름을 훑는 간격
BASE_HEIGHTS = (0.0, 0.025, 0.05, 0.065, 0.08, 0.10, 0.125)  # 베이스 바닥이 트레이 바닥보다 높은 정도
WIDTHS = (0.16, 0.18, 0.20, 0.22, 0.24)  # 비교할 트레이 안쪽 가로


def reach_interval(kin: ArmKinematics, rel_z: float, margin: float) -> tuple[float, float] | None:
    """그리퍼 끝이 베이스보다 `rel_z`만큼 높을 때 닿는 거리(어깨 회전축 기준)의 범위."""
    radii = np.arange(0.02, 0.34, STEP)
    ok = [kin.solve(np.array([kin.pan_origin[0] + r, kin.pan_origin[1], rel_z]), max_iter=150, limit_margin=margin).success for r in radii]
    hits = np.nonzero(ok)[0]
    return None if not len(hits) else (float(radii[hits[0]]), float(radii[hits[-1]]))


def ring(table: dict[float, tuple[float, float] | None], base_height: float, low: float, high: float) -> tuple[float, float] | None:
    """베이스 높이가 정해졌을 때, 그리퍼 끝 높이 low~high 전체에서 닿는 거리의 범위."""
    inner, outer = 0.0, math.inf
    for rel_z, interval in table.items():
        if low - base_height - 1e-9 <= rel_z <= high - base_height + 0.005:
            if interval is None:
                return None
            inner, outer = max(inner, interval[0]), min(outer, interval[1])
    return None if inner >= outer else (inner, outer)


def max_depth(inner: float, outer: float, width: float) -> float:
    """가까운 안쪽 벽을 어깨축에서 `inner`에 둘 때, 먼 모서리까지 닿는 트레이의 최대 세로."""
    return math.sqrt(max(0.0, outer**2 - (width / 2.0) ** 2)) - inner


def coverage(kin: ArmKinematics, mount: ArmMount, points, height: float, yaws=(None,), symmetric: bool = True, margin: float = 0.0) -> float:
    total = reached = 0
    for x, y in points:
        for yaw in yaws:
            base_yaw = None if yaw is None else mount.yaw_to_base(yaw)
            reached += kin.solve(mount.to_base([x, y, height]), yaw=base_yaw, yaw_symmetric=symmetric, max_iter=120, limit_margin=margin).success
            total += 1
    return reached / total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="tray")
    args = parser.parse_args()
    cfg = load_config(args.config)
    kin = ArmKinematics()
    low, high = float(cfg.grasp.floor_clearance), float(cfg.motion.approach_height)
    margins = (0.0, math.radians(5.0))

    print("모두 표준 SO-101 모델의 관절 한계로 계산한 값이다. 실측이 아니다.\n")
    print("1. 그리퍼 끝 높이(베이스 바닥 기준)별로 닿는 거리. 거리는 어깨 회전축에서 잰 수평 거리(mm)")
    print(f"   {'끝 높이':>8}  {'관절 한계 그대로':>18}  {'한계에서 5도 여유':>18}")
    tables: list[dict] = [{}, {}]
    for rel_mm in range(-140, 101, 10):
        rel = rel_mm / 1000.0
        cells = []
        for table, margin in zip(tables, margins):
            table[rel] = reach_interval(kin, rel, margin)
            cells.append("닿지 않음" if table[rel] is None else f"{table[rel][0] * 1000:5.0f} ~ {table[rel][1] * 1000:3.0f}")
        print(f"   {rel_mm:>+6d}mm  {cells[0]:>20}  {cells[1]:>20}")

    print(f"\n2. 베이스 높이별로, 그리퍼 끝 높이 {low * 1000:.0f}~{high * 1000:.0f}mm(집는 높이~더미 위를 지나는 높이) 전체에서 닿는 거리(mm)")
    print("   그리고 가까운 안쪽 벽을 그 안쪽 한계에 붙였을 때, 트레이 가로별로 먼 모서리까지 닿는 최대 세로(mm)")
    header = "".join(f"{'가로 ' + str(int(w * 1000)):>10}" for w in WIDTHS)
    for label, table in (("관절 한계 그대로", tables[0]), ("한계에서 5도 여유", tables[1])):
        print(f"   [{label}]")
        print(f"   {'베이스 높이':>10}  {'닿는 거리':>14}{header}")
        for base_height in BASE_HEIGHTS:
            found = ring(table, base_height, low, high)
            if found is None:
                print(f"   {base_height * 1000:>8.0f}mm  {'닿지 않음':>14}")
                continue
            depths = "".join(f"{max_depth(found[0], found[1], w) * 1000:>12.0f}" for w in WIDTHS)
            print(f"   {base_height * 1000:>8.0f}mm  {found[0] * 1000:6.0f} ~ {found[1] * 1000:3.0f}{depths}")

    # 설정한 배치의 확인
    arm = cfg.arms.arm1
    mount = ArmMount(tuple(float(v) for v in arm.base_pos), math.radians(float(arm.base_yaw)))
    axis = mount.to_world([kin.pan_origin[0], kin.pan_origin[1], 0.0])
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    slot = cfg.scan_slot
    tray_points = [(x, y) for x in np.linspace(*zone_x, 9) for y in np.linspace(*zone_y, 9)]
    slot_points = [(slot.center[0] + dx, slot.center[1] + dy) for dx in (-0.02, 0.0, 0.02) for dy in (-0.02, 0.0, 0.02)]
    corners = [(x, y) for x in zone_x for y in zone_y]
    far = max(math.hypot(x - axis[0], y - axis[1]) for x, y in corners)
    near = min(abs(y - axis[1]) for y in zone_y)
    print(f"\n3. 설정 파일({args.config})의 배치 확인")
    print(f"   트레이 안쪽 {1000 * (zone_x[1] - zone_x[0]):.0f} × {1000 * (zone_y[1] - zone_y[0]):.0f}mm, 벽 높이 {1000 * float(cfg.tray.wall_height):.0f}mm")
    print(f"   어깨 회전축: 트레이 중심에서 ({1000 * axis[0]:.0f}, {1000 * axis[1]:.0f})mm, 베이스 높이 {1000 * float(arm.base_pos[2]):.0f}mm")
    print(f"   가까운 안쪽 벽까지 {near * 1000:.0f}mm, 먼 모서리까지 {far * 1000:.0f}mm, 놓을 자리까지 {1000 * math.hypot(slot.center[0] - axis[0], slot.center[1] - axis[1]):.0f}mm")
    heights = (low, float(cfg.push.height), 0.05, high)
    ok = True
    print(f"   {'':<28}" + "".join(f"{h * 1000:>7.0f}mm" for h in heights))
    for label, points in (("트레이 안쪽 81곳", tray_points), ("벨트의 놓을 자리 9곳", slot_points)):
        values = [coverage(kin, mount, points, h) for h in heights]
        ok = ok and all(v == 1.0 for v in values)
        print(f"   {label:<24}" + "".join(f"{v * 100:>8.0f}%" for v in values))
    grasp_yaws = [math.radians(a) for a in (0, 45, 90, 135)]
    any_yaw = coverage(kin, mount, tray_points, low, grasp_yaws)
    one_way = coverage(kin, mount, tray_points, float(cfg.push.height), [math.radians(a) for a in range(0, 360, 45)], symmetric=False)
    ok = ok and any_yaw == 1.0
    print(f"   집는 높이에서 그리퍼를 네 방향(0·45·90·135도)으로 돌려 닿는 비율: {any_yaw * 100:.0f}%")
    print(f"   납작 푸셔처럼 한쪽 면만 쓸 때, 여덟 방향 가운데 닿는 비율: {one_way * 100:.0f}%")
    print("   설정한 배치의 도달 조건: " + ("충족" if ok else "미충족"))

    # sim_isaac/workcell.yaml의 임시 치수(트레이 200×200, 어깨축이 중심에서 160mm, 베이스와 바닥이 같은 높이)
    print("\n4. 참고: sim_isaac의 임시 치수(트레이 200×200mm, 어깨축이 트레이 중심에서 160mm)")
    isaac_points = [(x, y) for x in np.linspace(-0.10, 0.10, 9) for y in np.linspace(-0.10, 0.10, 9)]
    print(f"   먼 모서리까지 {1000 * math.hypot(0.10, 0.26):.0f}mm. 베이스 높이별로 트레이 안쪽 81곳에 닿는 비율")
    print(f"   {'베이스 높이':>10}" + "".join(f"{h * 1000:>7.0f}mm" for h in heights))
    for base_height in (0.0, 0.05, 0.08):
        isaac = ArmMount((0.0, -0.160 - float(kin.pan_origin[0]), base_height), math.radians(90.0))
        values = [coverage(kin, isaac, isaac_points, h) for h in heights]
        print(f"   {base_height * 1000:>8.0f}mm" + "".join(f"{v * 100:>8.0f}%" for v in values))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
