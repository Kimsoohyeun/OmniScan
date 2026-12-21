"""카메라 수용부, 광축 위치와 고정구."""

from math import cos, radians, sin

from build123d import Axis

from .geometry import Hole, Model, axial_cylinder, box, cylinder, prism
from .specs import ACRYLIC_RECESS, ACRYLIC_Z, LENS_Z, OV5640


def assist(_):
    angle = 50
    # 기판 법선이 수평에서 40° 아래를 보도록 기판을 +X축 회전한다.
    plate = Model(box(36, 36, 4))
    plate.bore(18, (0, 0, 0), "z", 4)
    for x in (-14, 14):
        for y in (-14, 14):
            plate.bore(2.6, (x, y, 0), "z", 4)
    shift = (0, 2, 21)
    frame = plate.shape.rotate(Axis.X, -angle).translate(shift)
    base = Model(box(42, 43, 5))
    for x in (-17, 17):
        base.shape += prism([(x-1.25, -16, 4), (x-1.25, 16, 4), (x-1.25, -8, 35.5)],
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
    model = Model(shape)
    model.wall("아크릴 자리 옆벽", (width/2, 0, 63), (40.5, 0, 63))
    model.wall("하우징 바닥", (0, -20, 0), (0, -20, 4))
    return model


def astra(_):
    shape = box(174, 52, 6) + box(50, 8, 50, y=-22)
    for x in (-23, 19):
        shape += prism([(x, -19, 5.5), (x, -19, 25), (x, -3, 5.5)], 4, (1, 0, 0))
    for x in (-85, 85):
        shape += box(4, 8, 13, x=x, y=17, z=5.5)
    # V홈과 밴드 통로는 평판 뒷면. 네 모서리의 M4 체결부는 평탄하다.
    shape -= prism([(-9, -26.01, 6), (0, -21.5, 6), (9, -26.01, 6)], 44.1, (0, 0, 1))
    for z in (17, 33):
        shape -= box(50.2, 2, 4.3, y=-25.1, z=z - 2.15)
    model = Model(shape)
    for x in (-14, 14):
        for z in (11, 39):
            model.bore("M4", (x, -26, z), "y", 8)
    model.bore("M6", (0, 8, 0), "z", 6)
    model.wall("카메라 받침판", (30, 10, 0), (30, 10, 6))
    model.wall("V홈 뒤 평판", (0, -21.5, 25), (0, -18, 25))
    return model


def mast(_):
    shape = box(50, 48, 7) + box(22, 20, 185, z=6)
    for x in (-9, 9):
        shape += axial_cylinder(18, 4, x-2, 0, 193, "x")
        shape += box(4, 18, 10, x=x, z=185)
    for x in (-9, 5):
        shape += prism([(x, -22, 6), (x, -9, 50), (x, -9, 6)], 4, (1, 0, 0))
    model = Model(shape)
    for x in (-18, 18):
        for y in (-17, 17):
            model.bore("M4", (x, y, 0), "z", 7)
    for x in (-11, 7):
        model.bore("M4", (x, 0, 193), "x", 4)
    model.wall("기둥 중앙", (-11, 0, 100), (11, 0, 100))
    return model


def camera_tray(_):
    shape = box(68, 19, 3, y=2.5) + box(68, 2, 5, y=11)
    shape += axial_cylinder(14, 12, -6, -5, 7, "x")
    model = Model(shape)
    model.bore("M4", (-6, -5, 7), "x", 12)
    for x in (-26, 26):
        for y in (-4, 7):
            model.shape -= box(4.4, 3, 3.2, x, y, -0.1)
    model.wall("기판 받침", (20, 2, 0), (20, 2, 3))
    return model
