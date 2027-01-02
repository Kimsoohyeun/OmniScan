"""합판 받침 솔리드와 간섭 검사.

실행: python -m sim_isaac.cad.plywood_check
"""

from itertools import combinations
import json
import sys

from build123d import Axis, Compound, Face, Plane, extrude

from . import arms, assembly, specs
from .geometry import axial_cylinder, box, cylinder
from .plywood import (ARM_BOLT, ARM_HOLE_D, BOARD, BELT_ON_BOARD, BRACKET, BRACKET_BOLT, BRACKET_HOLE, LOCK_NUT_H, M4_HEAD_H,
                      SOCKET_D, STANDS, THICKNESS, WALL_HEIGHT, WASHER_T)

EAR_SEAT = {"white": specs.ARM1_EAR_THICKNESS + WASHER_T, "black": 16.6}  # 받침 윗면에서 볼트 길이를 재는 자리까지


def _solid(block):
    (x0, x1), (y0, y1), (z0, z1) = block.x, block.y, block.z
    return box(x1 - x0, y1 - y0, z1 - z0, (x0 + x1) / 2, (y0 + y1) / 2, z0)


def _bracket(stand, side, along):
    """꺾쇠와 볼트. 벽 볼트는 안쪽, 바닥 볼트는 위쪽으로 튀어나온 만큼만 그린다."""
    leg, width, t = BRACKET
    sign = 1 if side in ("오른쪽", "뒤") else -1
    inner = THICKNESS - BRACKET_BOLT + t  # 음수: 안쪽 면을 지나 튀어나온 길이
    metal = (box(leg, width, t, leg / 2) + box(t, width, leg, t / 2)
             + cylinder(9, M4_HEAD_H, BRACKET_HOLE, 0, t) + axial_cylinder(9, M4_HEAD_H, t, 0, BRACKET_HOLE, "x"))
    nut = axial_cylinder(8.1, -inner, -THICKNESS + inner, 0, BRACKET_HOLE, "x")
    angle = {"오른쪽": 0, "뒤": 90, "왼쪽": 180, "앞": 270}[side]
    edge = (stand.box_x if side in ("왼쪽", "오른쪽") else stand.box_y)[sign > 0]
    at = (edge, along, 0) if side in ("왼쪽", "오른쪽") else (along, edge, 0)
    return tuple(shape.rotate(Axis.Z, angle).translate(at) for shape in (metal, nut))


def solids(stand):
    """이름 → 솔리드. 나사는 합판·각재 안에 묻히므로 뺀다."""
    top = _solid(stand.top)
    for x, y in stand.holes:
        top -= cylinder(ARM_HOLE_D, THICKNESS + 0.2, x, y, WALL_HEIGHT - 0.1)
    parts = {"윗판": top}
    parts.update((f"{wall.name} 옆판", _solid(wall)) for wall in stand.walls)
    parts.update((batten.block.name, _solid(batten.block)) for batten in stand.battens)
    for index, (side, along) in enumerate(stand.brackets, 1):
        parts[f"꺾쇠 {index}"], parts[f"꺾쇠 너트 {index}"] = _bracket(stand, side, along)
    end = specs.ARM_Z + EAR_SEAT[stand.key] - ARM_BOLT[stand.key]
    for index, (x, y) in enumerate(stand.holes, 1):
        parts[f"팔 볼트 {index}"] = cylinder(4, WALL_HEIGHT - end, x, y, end)
        parts[f"팔 너트 {index}"] = cylinder(12, WASHER_T + LOCK_NUT_H, x, y, WALL_HEIGHT - WASHER_T - LOCK_NUT_H)
    return parts


def fused(stand):
    return Compound(children=[shape for shape in solids(stand).values()])


def _volume(first, second):
    return assembly._overlap_volume(first, second)


def outside_printed(stand):
    """출력용 받침의 바깥 윤곽을 벗어난 부피를 높이 구간별로 잰다."""
    printed = arms.arm(stand.key == "white").shape
    parts, rows = solids(stand), []
    # 출력용 받침은 플랜지, 기둥, 상판이 각각 같은 단면으로 올라간다.
    for low, high in ((0, 15), (15, specs.ARM_TOP_BOTTOM), (specs.ARM_TOP_BOTTOM, specs.ARM_Z)):
        section = printed & Plane.XY.offset((low + high) / 2)
        outline = [extrude(Face(face.outer_wire()), (high - low) / 2, both=True) for face in section.faces()]
        slab = box(400, 400, high - low, z=low)
        for name, shape in parts.items():
            piece = shape & slab
            if not piece:
                continue
            for solid in outline:
                piece = piece - solid if piece else piece
            volume = piece.volume if piece else 0
            if volume > 0.02:
                b = piece.bounding_box()
                rows.append({"z": (low, high), "part": name, "mm3": volume,
                             "x": (b.min.X, b.max.X), "y": (b.min.Y, b.max.Y)})
    return rows


def verify_stand(stand):
    results, parts = [], solids(stand)

    def clear(name, first, second):
        volume = _volume(first, second)
        results.append({"check": f"{stand.name} {name}", "intersection_mm3": volume, "passed": volume < 0.02})

    for first, second in combinations(parts, 2):
        if {first[:4], second[:4]} != {"팔 볼트", "팔 너트"} or first[-1] != second[-1]:
            clear(f"{first} × {second}", parts[first], parts[second])
    fixed = {name: shape for name, shape in parts.items() if "팔" not in name}
    for index, (x, y) in enumerate(stand.holes, 1):
        path = cylinder(SOCKET_D, WALL_HEIGHT, x, y)
        for name, shape in fixed.items():
            clear(f"{index}번 Ø14 소켓 통로 × {name}", path, shape)
        ring = cylinder(specs.ARM_WASHER_D, 0.1, x, y) - cylinder(ARM_HOLE_D, 0.1, x, y)
        for z, face in ((WALL_HEIGHT, "아래"), (specs.ARM_Z - 0.1, "위")):
            missing = ring.volume - _volume(ring.translate((0, 0, z)), parts["윗판"])
            results.append({"check": f"{stand.name} {index}번 Ø12 와셔 {face} 자리", "missing_mm3": missing,
                            "passed": abs(missing) < 0.02})
    bounds = parts["윗판"].bounding_box()
    results.append({"check": f"{stand.name} 착좌면", "actual_mm": bounds.max.Z, "expected_mm": specs.ARM_Z,
                    "passed": abs(bounds.max.Z - specs.ARM_Z) < 0.001})
    sweep = cylinder(2 * (((80 / 2) ** 2 + (40 / 2) ** 2) ** 0.5 + 5), 40, y=specs.TABLE_CENTER_Y, z=specs.TABLE_Z)
    placed = {name: shape.translate((*stand.origin, 0)) for name, shape in parts.items()}
    for name, shape in placed.items():
        clear(f"{name} × 회전 상자", shape, sweep)
    return results


def verify_board():
    """바닥에 놓이는 모든 부품이 바닥판 안에 드는지 본다."""
    parts = assembly.layout_parts(specs.CRADLE_LIFT[0], arm1=fused(STANDS[0]), arm2=fused(STANDS[1]))
    boxes = [shape.bounding_box() for shape in parts.values()]
    on_floor = [b for b in boxes if b.min.Z < 1]
    low = [min(getattr(b.min, a) for b in on_floor) + o for a, o in zip("XY", BELT_ON_BOARD)]
    high = [size - o - max(getattr(b.max, a) for b in on_floor) for a, o, size in zip("XY", BELT_ON_BOARD, BOARD)]
    return [{"check": f"바닥판 {side} 여유", "actual_mm": value, "minimum_mm": 20, "passed": value >= 20}
            for side, value in zip(("왼쪽", "앞", "오른쪽", "뒤"), (*low, *high))]


def verify():
    return ([row for stand in STANDS for row in verify_stand(stand)] + verify_board()
            + assembly.verify_layout(arm1=fused(STANDS[0]), arm2=fused(STANDS[1])))


def main():
    results = verify()
    failed = [row for row in results if not row["passed"]]
    for stand in STANDS:
        for row in outside_printed(stand):
            print(f"{stand.name} Z{row['z'][0]}~{row['z'][1]} {row['part']}: 출력용 받침 밖 {row['mm3']:.0f} mm³, "
                  f"X {row['x'][0]:.1f}~{row['x'][1]:.1f}, Y {row['y'][0]:.1f}~{row['y'][1]:.1f}")
    for row in verify_board():
        print(row["check"], round(row["actual_mm"], 1), "mm")
    print(f"검사 {len(results)}건, 실패 {len(failed)}건")
    print(json.dumps(failed, ensure_ascii=False, indent=1))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
