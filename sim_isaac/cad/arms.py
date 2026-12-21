"""푸셔, 비교 게이지, 팔 받침과 작은 손목 부품."""

from build123d import Axis, fillet
from math import atan2, degrees

from .geometry import Hole, Model, box, cylinder, double_d, prism, slot
from .specs import ARM_TOWER_INBOARD, ARM_Z, TABLE_Z, BEARING_RING_IDS, CLEARANCE, FINGER_GAUGE, MOTOR_FLATS


def finger_gauge(_):
    gauge = box(66, 16, 3)
    for index, height in enumerate(FINGER_GAUGE):
        gauge += box(6.02, 16, height, -30 + index * 6)
    model = Model(gauge & box(66, 16, 10))
    model.wall("게이지 중앙", (0.5, 0, 0), (0.5, 0, 8.4))
    return model


def bearing_gauge(_):
    model = Model(box(92, 32, 7))
    for x, diameter in zip((-30, 0, 30), BEARING_RING_IDS):
        model.bore(diameter, (x, 0, 0), "z", 7)
    model.wall("게이지 가운데 옆벽", (0, 11.075, 3.5), (0, 16, 3.5))
    return model


def motor_gauge(_):
    model = Model(box(38, 15, 9))
    for x, flat in zip((-12, 0, 12), MOTOR_FLATS):
        model.shape -= double_d(flat, 7.1, x, z=2)
    model.wall("D컷 홈 바닥", (0, 0, 0), (0, 0, 2))
    return model


def hole_gauge(_):
    model = Model(box(48, 14, 4))
    for x, size in zip((-17, -6, 6, 17), CLEARANCE):
        model.bore(size, (x, 0, 0), "z", 4)
    model.wall("게이지 판", (0.4, -1.1, 0), (0.4, -1.1, 4))
    return model


def pusher(thickness):
    # 삽입은 +Y에서 시작한다. 턱은 양쪽 끝의 마지막 3 mm만 덮는다.
    shape = box(40, 6, 24, y=-11) + box(32, 23, 17, y=2.5, z=4)
    junction = [edge for edge in shape.edges().filter_by(Axis.X)
                if abs(edge.center().Y + 8) < 0.01 and 3 < edge.center().Z < 5]
    shape = fillet(junction, radius=3)
    slot_floor = 8
    shape -= prism([(-11.75, -8, slot_floor), (11.75, -8, slot_floor),
                    (16.5, 14.1, slot_floor), (-16.5, 14.1, slot_floor)],
                   thickness, (0, 0, 1))
    shape -= box(27, 24, 8, y=3, z=slot_floor + thickness - 1.5)
    shape -= box(17, 18, 0.5, y=3, z=slot_floor - 0.5)
    for y in (-3, 6):
        shape -= box(40.2, 4, 1.55, y=y, z=3.95)
    model = Model(shape)
    model.wall("푸셔 판", (0, -14, 16), (0, -8, 16))
    model.wall("폼테이프 아래", (0, 2, 4), (0, 2, 7.5))
    return model


def pad(angle):
    from math import radians, tan

    rise = 8 * tan(radians(angle))
    # 양 끝의 5 mm는 접착과 내구를 위한 평평한 부분이다.
    shape = prism([(-6.5, -9, 0), (-6.5, 9, 0), (-6.5, 9, 8),
                   (-6.5, 4, 8), (-6.5, -4, 8 - rise), (-6.5, -9, 8 - rise)],
                  13, (1, 0, 0))
    model = Model(shape)
    model.wall("패드 얇은 끝", (0, -7, 0), (0, -7, 8 - rise))
    return model


def arm(white):
    width, depth = (158, 158) if white else (128, 122)
    flange_w, flange_d = (204, 204) if white else (176, 172)
    mid_height = ARM_Z - 24.4
    shell = (box(width, depth, mid_height, z=14.5)
             - box(width - 10, depth - 10, mid_height + 0.2, z=14.4))
    # 두 대각선이 X자 하중 경로를 만든다. 가로·세로 리브로 상판의
    # 브리지 구획도 40 mm 이하로 나눈다.
    diagonal_length = (width * width + depth * depth) ** 0.5
    for angle in (-1, 1):
        rib = box(diagonal_length, 4, mid_height, z=14.5)
        rib = rib.rotate(Axis.Z, angle * degrees(atan2(depth - 5, width - 5)))
        shell += rib & box(width, depth, mid_height, z=14.5)
    for x in (-48, -16, 16, 48):
        shell += box(4, depth, mid_height, x=x, z=14.5)
    for y in (-48, -16, 16, 48):
        shell += box(width, 4, mid_height, y=y, z=14.5)
    if white:
        top = box(166, 166, 10, z=115)
    else:
        top = box(138, 121, 10, y=-12.5, z=115)
        # 케이스 앞면은 열고 뒤·좌·우만 막는다.
        top += box(3, 87, 4.2, -57.5, 0, 124.8) + box(3, 87, 4.2, 57.5, 0, 124.8)
        top += box(118, 3, 4.2, y=45.3, z=124.8)
        # 전면 벽을 물려 상판 아래 클램프 물림 폭을 확보한다.
        shell -= box(129, 12, 21, y=-58, z=94)
        shell += box(128, 5, 22, y=-49.5, z=93)
    shell = shell & box(width, depth, mid_height, z=14.5)
    # 턴테이블 쪽만 좁혀 책상부터 회전판 윗면까지 접촉을 없앤다.
    inward = 1 if white else -1
    limit = ARM_TOWER_INBOARD
    trim = box(100, flange_d + 1, ARM_Z, x=inward * (limit + 50), z=-0.1)
    inner_wall = box(5, depth, mid_height, x=inward * (limit - 2.5), z=14.5)
    shell = (shell - trim) + inner_wall
    if not white:
        shell &= box(width, 109, mid_height, y=-6.5, z=14.5)
        back = box(width, 5, mid_height, y=45.5, z=14.5)
        shell += back - trim
    # 내측 상판 돌출부는 회전 높이 위에서 측면 리브로 지지한다.
    inner_edge = 82 if white else 68
    for y in (-32, 32):
        shell += prism([(inward * (limit - 1), y-2, TABLE_Z + 1),
                        (inward * inner_edge, y-2, 115.2),
                        (inward * (limit - 1), y-2, 115.2)], 4, (0, 1, 0))
    well_depth = depth - 10 if white else 99
    well_y = 0 if white else -6.5
    flange = box(flange_w, flange_d, 15) - box(width - 10, well_depth, 15.2, y=well_y, z=-0.1)
    flange = (flange - trim) + box(5, depth, 15, x=inward * (limit - 2.5))
    model = Model(flange + shell + top)
    for x in (-inward * (flange_w / 2 - 10), inward * (limit - 10)):
        for y in (-flange_d / 2 + 10, flange_d / 2 - 10):
            model.bore("M5", (x, y, 0), "z", 15)
    if white:
        for index in range(4):
            angle = index * 90
            model.shape -= slot(4.5, 8.5, 65, 0, 114.2, 11).rotate(Axis.Z, angle)
            model.shape -= box(25, 22, 18, 69, 0, 97.1).rotate(Axis.Z, angle)
            centers = ((65, 0), (0, 65), (-65, 0), (0, -65))
            x, y = centers[index]
            model.holes.append(Hole(4.5, (x, y, 115), (x, y, 125), "xy"[index % 2]))
    model.wall("플랜지", (0, -flange_d / 2 + 4, 0), (0, -flange_d / 2 + 4, 15))
    model.wall("상판", (8, 0, 115), (8, 0, 125))
    return model


def clip(diameter):
    z = diameter / 2 + 3
    # 원형 클립의 축은 Y, 바닥 고정용 귀 두 개는 좌우로 돌출된다.
    from .geometry import axial_cylinder

    shape = box(diameter + 14, 12, 3)
    shape += axial_cylinder(diameter + 4, 12, 0, -6, z, "y")
    shape -= axial_cylinder(diameter, 12.2, 0, -6.1, z, "y")
    shape -= box(diameter * 0.63, 12.2, diameter, z=z)
    shape -= box(diameter + 4.2, 12.2, 2, z=diameter + 5)
    model = Model(shape)
    for x in (-(diameter / 2 + 4.5), diameter / 2 + 4.5):
        model.shape -= box(2.6, 4.4, 3.2, x=x, z=-0.1)
    model.wall("클립 왼쪽 어깨", (-diameter / 2 - 2, 0, z), (-diameter / 2, 0, z))
    return model
