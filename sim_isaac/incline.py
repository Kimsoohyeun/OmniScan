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


def flip_edge_y(cfg):
    """뒤집기 받침의 경사가 시작하는 y. flip_plate.edge_y가 없으면 벨트 앞쪽 가장자리에서 시작한다."""
    plate = cfg.get("flip_plate") or {}
    return float(plate.get("edge_y", -cfg["belt"]["width"] / 2))


GUIDE_THICKNESS = 4.0  # 옆 가이드 판 두께 (mm). cad/specs.GUIDE_THICKNESS와 같다


def side_rails(belt, height):
    """고무면 옆 강재 턱 [(중심, 크기)]. belt.side_rail_mm = [폭, 고무면보다 낮은 깊이]가 없으면 빈 목록."""
    if not (rail := belt.get("side_rail_mm")):
        return []
    width, drop = rail
    y, thick = belt["width"] / 2 + width / 2, 20.0
    return [((belt_center(belt), side * y, height - drop - thick / 2), (belt["length"], width, thick)) for side in (-1, 1)]


def side_guides(belt, height):
    """붙인 자리를 아는 옆 가이드 [(중심, 크기)]. belt.guide_x_mm = {front: [x, x], back: [x, x]}가 없으면 빈 목록.
    앞(front)은 뒤집기 받침이 있는 -y 쪽이다. 안쪽 면의 자리와 윗면 높이는 belt.guide_mm을 쓴다."""
    if not (spans := belt.get("guide_x_mm")):
        return []
    gap, rise = belt["guide_mm"]
    y, tall = belt["width"] / 2 + gap + GUIDE_THICKNESS / 2, rise + 20.0
    return [(((lo + hi) / 2, side * y, height + rise - tall / 2), (hi - lo, GUIDE_THICKNESS, tall))
            for name, side in (("front", -1), ("back", 1)) for lo, hi in [spans[name]]]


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
