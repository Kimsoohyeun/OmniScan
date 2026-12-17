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
