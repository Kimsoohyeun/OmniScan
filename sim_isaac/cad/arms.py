"""비교 게이지, 팔 받침과 작은 손목 부품."""

from math import cos, radians, sin

from build123d import Axis, Plane

from . import specs
from .geometry import Model, box, cylinder, double_d, prism, slot
from .specs import BEARING_RING_IDS, CLEARANCE, FINGER_GAUGE, MOTOR_FLATS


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


def ear_slot(angles, diameter, z, height):
    """반지름 72~75 mm에서 원형 공구가 지나가는 장공 또는 원호 포락체."""
    inner, outer = specs.ARM1_HOLE_RADII
    first, last = angles
    radial = slot(diameter, outer - inner + diameter, (inner + outer) / 2, 0, z, height)
    sweep = radial.rotate(Axis.Z, first)
    if first != last:
        # 원호 구간의 내·외측은 동심원이고 끝 두 곳은 반지름 방향 캡슐이다.
        a, b = radians(first), radians(last)
        wedge = prism([(0, 0, z), (120 * cos(a), 120 * sin(a), z),
                       (120 * cos(b), 120 * sin(b), z)], height, (0, 0, 1))
        sector = (cylinder(2 * outer + diameter, height, z=z)
                  - cylinder(2 * inner - diameter, height, z=z)) & wedge
        sweep = sweep + sector + radial.rotate(Axis.Z, last)
    return sweep


def ear_slot_angles():
    travel = specs.ARM1_ARC_TRAVEL
    return (tuple((angle - travel, angle + travel) for angle in specs.ARM1_ARC_CENTERS)
            + tuple((angle, angle) for angle in specs.ARM1_SPARE_ANGLES))


def _rect(x_min, x_max, y_min, y_max, z, height):
    return box(x_max - x_min, y_max - y_min, height,
               (x_min + x_max) / 2, (y_min + y_max) / 2, z)


def _white_tower(height):
    def wall(x_min, x_max, y_min, y_max):
        return _rect(x_min, x_max, y_min, y_max, 0, height)

    # 바깥 벽은 축 방향 예비 장공을 피하고 M5 공구 쪽을 국소적으로 물린다.
    # 상류 모서리는 바닥 플랜지 릴리프를 따른다.
    tower = (wall(-83.5, -79.5, -82, -57) + wall(-86.5, -79.5, -61, -57)
             + wall(-86.5, -82.5, -61, 86)
             + wall(-85.5, 38, 82.5, 86.5) + wall(34, 58, 79.5, 83.5)
             + wall(-83.5, -63, -82, -78) + wall(-63, -59, -86.5, -78)
             + wall(-63, 38, -86.5, -82.5) + wall(34, 58, -83.5, -79.5))
    tower += wall(53, 58, -28.5, 28.5)
    # 내측 벽을 소켓이 지나는 두 구간에서 안으로 물린다.
    # 길이 방향으로 남기는 상판 아래 브리지 구간은 44.5 mm다.
    for sign in (-1, 1):
        relief = (wall(24.5, 28.5, 24.5, 77) + wall(24.5, 58, 24.5, 28.5)
                  + wall(24.5, 58, 73, 77) + wall(53, 58, 73, 83.5))
        tower += relief if sign > 0 else relief.mirror(Plane.XZ)
    for x in (-65, -44, -22, 22):
        front = -82 if x < -63 else -86.5
        tower += wall(x - 1.5, x + 1.5, front, 86.5)
    # 소켓 통로에 끊긴 두 리브가 혼자 서지 않게 바깥벽과 묶는다.
    for y in (-14, 14):
        tower += wall(-83, -22, y - 1.5, y + 1.5)
    return tower


def _black_tower(height):
    front = specs.ARM2_TOP_FRONT
    tower = (_rect(-58, 64, front, 48, 0, height)
             - _rect(-54, 60, front + 4, 43, -0.1, height + 0.2))
    for x in (-12, 19):
        tower += _rect(x - 1.5, x + 1.5, front, 48, 0, height)
    return tower


def arm(white):
    flange_w, flange_d = (204, 204) if white else (176, 172)
    inward = 1 if white else -1
    limit = specs.ARM_TOWER_INBOARD
    trim = box(100, flange_d + 1, 15.2, x=inward * (limit + 50), z=-0.1)
    # 바닥판 안쪽 구멍은 기둥 안쪽에만 둔다.
    well = (_rect(-74, 74, -74, 74, -0.1, 15.2) if white
            else _rect(-59, 59, specs.ARM2_TOP_FRONT + 4, 43, -0.1, 15.2))
    flange = box(flange_w, flange_d, 15) - well
    flange = (flange - trim) + box(5, 158 if white else 122, 15, x=inward * (limit - 2.5))
    if white:
        edge_x, edge_y = specs.ARM1_NOTCH
        flange -= box(100, 100, 15.2, x=edge_x - 50, y=edge_y - 50, z=-0.1)
        tower = _white_tower(specs.ARM_TOP_BOTTOM)
        top = _rect(-86.5, specs.ARM1_TOP_INBOARD, -86.5, 86.5,
                    specs.ARM_TOP_BOTTOM, specs.ARM_TOP_THICKNESS)
    else:
        front = specs.ARM2_TOP_FRONT
        tower = _black_tower(specs.ARM_TOP_BOTTOM)
        top = _rect(-69, 69, front, 48, specs.ARM_TOP_BOTTOM, specs.ARM_TOP_THICKNESS)
        top += box(3, 87, 4.2, -57.5, 0, 124.8) + box(3, 87, 4.2, 57.5, 0, 124.8)
        top += box(118, 3, 4.2, y=45.3, z=124.8)
    model = Model(flange + tower + top)
    if white:
        for angles in ear_slot_angles():
            model.shape -= ear_slot(angles, CLEARANCE["M4"], specs.ARM_TOP_BOTTOM - 0.05,
                                    specs.ARM_TOP_THICKNESS + 0.1)
            model.shape -= ear_slot(angles, specs.ARM_SOCKET_D + 0.2, -0.05,
                                    specs.ARM_TOP_BOTTOM + 0.05)
        model.wall("외벽", (-86.5, 0, 70), (-82.5, 0, 70), minimum=4)
        model.wall("리브", (-23.5, 0, 70), (-20.5, 0, 70), minimum=3)
    else:
        for x, y in specs.ARM2_MOUNT_HOLES:
            model.bore(specs.ARM2_MOUNT_HOLE_D, (x, y, specs.ARM_TOP_BOTTOM), "z", specs.ARM_TOP_THICKNESS)
            model.shape -= cylinder(specs.ARM_SOCKET_D + 0.2, specs.ARM_TOP_BOTTOM + 0.05, x, y, -0.05)
        model.wall("뒷벽", (0, 43, 70), (0, 48, 70), minimum=4)
        model.wall("리브", (-13.5, 0, 70), (-10.5, 0, 70), minimum=3)
    for x in (-inward * (flange_w / 2 - 10), inward * (limit - 10)):
        for y in (-flange_d / 2 + 10, flange_d / 2 - 10):
            hole_x, hole_y = specs.ARM1_MOVED_M5 if white and x < 0 and y < 0 else (x, y)
            model.bore("M5", (hole_x, hole_y, 0), "z", 15)
    model.wall("플랜지", (0, -flange_d / 2 + 4, 0), (0, -flange_d / 2 + 4, 15))
    model.wall("상판", (8, 0, specs.ARM_TOP_BOTTOM), (8, 0, specs.ARM_Z))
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
