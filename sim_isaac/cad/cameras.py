"""카메라 수용부, 광축 위치와 고정구."""

from math import cos, radians, sin

from build123d import Axis

from .geometry import Hole, Model, axial_cylinder, box, cylinder, prism
from .specs import (ACRYLIC_RECESS, ACRYLIC_Z, ASSIST_ANGLE, ASSIST_SHIFT, ASTRA_M6_Y,
                    LENS_Z, MAST_EAR_SPAN, MAST_FLANGE, MAST_FOOTPRINT, MAST_HINGE_Z, MAST_M4_X,
                    MAST_M4_Y, MAST_RISER_HEIGHT, MAST_RISER_NUT_SLOT, MAST_RISER_NUT_Z,
                    MAST_TOP_Z, OV5640, TRAY_BOARD_Y, TRAY_HINGE, TRAY_KNUCKLE_WIDTH)


def assist(_):
    angle = ASSIST_ANGLE
    # 기판 법선이 수평에서 40° 아래를 보도록 기판을 +X축 회전한다.
    plate = Model(box(38, 40, 4))
    plate.bore(18, (0, 0, 0), "z", 4)
    for x in (-14, 14):
        for y in (-14, 14):
            plate.bore(2.6, (x, y, 0), "z", 4)
    for x in (-12.5, 12.5):
        for y in (-17.3, 17.3):
            plate.shape -= box(4.0, 2.0, 4.2, x, y, -0.1)
    shift = ASSIST_SHIFT
    frame = plate.shape.rotate(Axis.X, -angle).translate(shift)
    base = Model(box(45, 43, 5))
    for x in (-19.75, 19.75):
        base.shape += prism([(x-1.25, -16, 4), (x-1.25, 16, 4), (x-1.25, -8, 38.5)],
                            2.5, (1, 0, 0))
    base.shape += frame
    for x in (-13, 13):
        base.bore("M4", (x, -16, 0), "z", 5)

    def transform(point):
        x, y, z = point
        c, s = cos(radians(angle)), sin(radians(angle))
        return x, y*c + z*s + shift[1], -y*s + z*c + shift[2]

    base.holes += [Hole(hole.diameter, transform(hole.start), transform(hole.end))
                   for hole in plate.holes]
    base.wall("바닥 플랜지", (0, -17, 0), (0, -17, 5))
    return base


def inspection(_):
    width, depth, recess = ACRYLIC_RECESS
    shape = box(81, 81, 65) - box(63, 63, 59, z=4)
    shape -= box(width, depth, recess + 0.1, z=ACRYLIC_Z - recess)
    for x in (-33, 33):
        for y in (-20, 20):
            shape += box(2.8, 7, 0.4, x, y, z=ACRYLIC_Z - 3.4)
    for x in (-width / 2, width / 2):
        for y in (-depth / 2, depth / 2):
            shape -= cylinder(3, recess + 0.1, x, y, ACRYLIC_Z - recess)
    # 옆 구멍으로 보드·케이블에 접근한다. 개구부 위쪽을 45°로 올린다.
    shape -= prism([(-31.8, -41, 5), (31.8, -41, 5), (31.8, -41, 31),
                    (11, -41, 52), (-11, -41, 52), (-31.8, -41, 31)],
                   11, (0, 1, 0))
    shape -= box(13, 11, 9, y=36, z=4)
    board_width, board_depth, board_height = OV5640
    deck = LENS_Z - board_height - 0.5
    for x in (-27, 27):
        shape += box(12, 14, 4, x=x, z=deck - 4)
        shape += box(7, 14, deck - 1, x=x, z=1)
        for y in (-5, 5):
            shape -= box(4.2, 3, 8, x=x+0.5, y=y, z=deck - 8)
    shape += box(board_width - 6, board_depth + 2, 3, z=deck - 3)
    # 짧은 끝 USB 커넥터와 케이블이 빠지도록 좌우 Z 15~30, Y ±9 홈을 바깥까지 관통한다.
    for x in (-36, 36):
        shape -= box(9.2, 18, 15, x=x, z=15)
    model = Model(shape)
    model.wall("아크릴 자리 옆벽", (width/2, 0, 63), (40.5, 0, 63))
    model.wall("USB 홈 위 옆벽", (31.5, 0, 45), (40.5, 0, 45))
    model.wall("하우징 바닥", (0, -20, 0), (0, -20, 4))
    return model


def astra(_):
    shape = box(176, 66, 6, y=7) + box(50, 8, 50, y=-22)
    for x in (-23, 19):
        shape += prism([(x, -19, 5.5), (x, -19, 25), (x, -7, 5.5)], 4, (1, 0, 0))
    for x in (-86, 86):
        shape += box(4, 8, 13, x=x, y=ASTRA_M6_Y, z=5.5)
    # V홈과 밴드 통로는 평판 뒷면. 네 모서리의 M4 체결부는 평탄하다.
    shape -= prism([(-9, -26.01, 6), (0, -21.5, 6), (9, -26.01, 6)], 44.1, (0, 0, 1))
    for z in (17, 33):
        shape -= box(50.2, 2, 4.3, y=-25.1, z=z - 2.15)
    model = Model(shape)
    for x in (-14, 14):
        for z in (11, 39):
            model.bore("M4", (x, -26, z), "y", 8)
    model.bore("M6", (0, ASTRA_M6_Y, 0), "z", 6)
    model.wall("카메라 받침판", (30, 10, 0), (30, 10, 6))
    model.wall("V홈 뒤 평판", (0, -21.5, 25), (0, -18, 25))
    return model


def mast(_):
    inner, outer = MAST_EAR_SPAN
    ear_thickness = outer - inner
    ear_center = (inner + outer) / 2
    shape = box(*MAST_FOOTPRINT, MAST_FLANGE) + box(22, 20, MAST_TOP_Z - 6, z=6)
    for x in (-ear_center, ear_center):
        shape += axial_cylinder(18, ear_thickness, x - ear_thickness / 2, 0, MAST_HINGE_Z, "x")
        shape += box(ear_thickness, 18, MAST_HINGE_Z - MAST_TOP_Z + 1, x=x, z=MAST_TOP_Z - 1)
    for x in (-9, 5):
        shape += prism([(x, -22, 6), (x, -9, 50), (x, -9, 6)], 4, (1, 0, 0))
    model = Model(shape)
    _bore_mast_base(model, MAST_FLANGE)
    for x in (-outer, inner):
        model.bore("M4", (x, 0, MAST_HINGE_Z), "x", ear_thickness)
    model.wall("바닥 플랜지", (0, -17, 0), (0, -17, MAST_FLANGE))
    model.wall("기둥 중앙", (-11, 0, 100), (11, 0, 100))
    return model


def _bore_mast_base(model, thickness):
    for x in MAST_M4_X:
        for y in MAST_M4_Y:
            model.bore("M4", (x, y, 0), "z", thickness)


def mast_riser(_):
    width, depth = MAST_FOOTPRINT
    slot_w, slot_h, inner_reach = MAST_RISER_NUT_SLOT
    model = Model(box(width, depth, MAST_RISER_HEIGHT))
    _bore_mast_base(model, MAST_RISER_HEIGHT)
    outer_x = width / 2 + 0.1
    for x in MAST_M4_X:
        sign = 1 if x > 0 else -1
        inner_x = x - sign * inner_reach
        sx0, sx1 = min(inner_x, sign * outer_x), max(inner_x, sign * outer_x)
        for y in MAST_M4_Y:
            for z0 in MAST_RISER_NUT_Z:
                model.shape -= box(sx1 - sx0, slot_w, slot_h,
                                   x=(sx0 + sx1) / 2, y=y, z=z0)
    model.wall("높이받침 중앙", (0, 0, 0), (0, 0, MAST_RISER_HEIGHT))
    model.wall("아래 너트 홈 바닥", (MAST_M4_X[1], MAST_M4_Y[1] + 3.0, 0),
               (MAST_M4_X[1], MAST_M4_Y[1] + 3.0, MAST_RISER_NUT_Z[0]))
    model.wall("위 너트 홈 윗벽", (MAST_M4_X[1], MAST_M4_Y[1] + 3.0, MAST_RISER_NUT_Z[1] + slot_h),
               (MAST_M4_X[1], MAST_M4_Y[1] + 3.0, MAST_RISER_HEIGHT))
    model.wall("너트 홈 바깥 Y벽", (MAST_M4_X[1], MAST_M4_Y[1] + slot_w / 2, MAST_RISER_NUT_Z[0] + slot_h / 2),
               (MAST_M4_X[1], depth / 2, MAST_RISER_NUT_Z[0] + slot_h / 2))
    return model


def camera_tray(_):
    hinge_y, hinge_z = TRAY_HINGE
    knuckle = TRAY_KNUCKLE_WIDTH
    shape = box(68, 19, 3, y=TRAY_BOARD_Y - 0.5) + box(68, 2, 5, y=5)
    # 아래쪽 목으로 연결해 기판과 케이블타이가 놓이는 면을 비운다.
    shape += box(knuckle, 18, 3, y=-4)
    shape += axial_cylinder(14, knuckle, -knuckle / 2, hinge_y, hinge_z, "x")
    model = Model(shape)
    model.bore("M4", (-knuckle / 2, hinge_y, hinge_z), "x", knuckle)
    for x in (-26, 26):
        for y in (7.5, 21):
            model.shape -= box(4.4, 2.4, 3.2, x, y, -0.1)
    model.wall("기판 받침", (20, TRAY_BOARD_Y, 0), (20, TRAY_BOARD_Y, 3))
    return model


def on_table_hinge(shape, downward, hinge_z=MAST_HINGE_Z):
    """기판의 +Z 면이 상판을 향하게 세운다. downward는 수평 기준 하향각이다."""
    hinge_y, local_z = TRAY_HINGE
    return (shape.translate((0, -hinge_y, -local_z))
            .rotate(Axis.X, 90 + downward).translate((0, 0, hinge_z)))
