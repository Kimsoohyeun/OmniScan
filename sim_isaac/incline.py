"""벨트에 고정한 좌표계에서 수평 책상과 중력을 표현한다."""

import math


def geometry(belt, height):
    angle = math.radians(float(belt.get("downhill_deg", 0)))
    if not math.isfinite(angle) or abs(angle) >= math.pi / 2:
        raise ValueError("벨트 경사각을 확인하세요.")
    rise = belt["length"] * math.sin(angle)
    clearance = height - abs(math.tan(angle)) * belt["length"] / 2
    if clearance <= 0:
        raise ValueError("벨트 끝이 책상에 닿습니다. 중앙 높이와 경사를 확인하세요.")
    return dict(drop_mm=rise, gravity=(math.sin(angle), 0., -math.cos(angle)),
                thickness_mm=clearance, downhill_deg=math.degrees(angle))


def belt_center(belt):
    return belt.get("center_x", belt.get("start_x", 0) + belt["length"] / 2)


def input_area(cfg):
    """인식·낙하 확인 범위. 고정 투입대가 있어도 구동 벨트 치수는 유지한다."""
    belt = cfg["belt"]
    extra = cfg.get("feed_stage_mm", 0)
    return belt | {"center_x": belt_center(belt) - extra / 2, "length": belt["length"] + extra}


def desk_z(cfg, x):
    """검사 장치가 있는 셀은 검사대와 팔 받침 아래에 수평 상판을 둔다."""
    belt = cfg["belt"]
    slope = math.tan(math.radians(belt.get("downhill_deg", 0)))
    offset = 380 * abs(slope) if "inspect" in cfg.get("cameras", {}) else 0
    return (x - belt_center(belt)) * slope - offset


def resting_z(cfg, x, height, half_width=25):
    return max(desk_z(cfg, x - half_width), desk_z(cfg, x + half_width)) + height / 2 + 1
