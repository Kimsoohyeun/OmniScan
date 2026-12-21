"""동축 구동 하우징, 탈착 베어링 링, 홈 센서 조립체."""

from build123d import Axis

from .geometry import Hole, Model, box, cylinder, double_d, hex_prism, prism, slot
from .specs import (BEARING_BORE, BEARING_CENTERS, BEARING_RING_FLANGE,
                    BEARING_RING_PILOT, MOTOR_D_DEPTH, MOTOR_EAR_PITCH,
                    MOTOR_FACE, MOTOR_OFFSET, TABLE_HEIGHT)


def platter(_):
    radius = 60
    rim = cylinder(120, TABLE_HEIGHT) - cylinder(114, TABLE_HEIGHT + 0.2, z=-0.1)
    shape = rim + cylinder(120, 4.1, z=15.9) + cylinder(27, 20)
    for angle in range(0, 360, 45):
        shape += box(48, 3, 16.5, x=35).rotate(Axis.Z, angle)
    shape += box(24, 9, 6, y=53)
    shape -= box(21, 7, 6.1, y=45.4, z=-0.1)
    shape -= hex_prism(13.2, 7.6, 12.5)
    model = Model(shape)
    model.bore(8.5, (0, 0, 0), "z", 12.5)
    for x in (-7, 7):
        model.bore("M3", (x, 53, 0), "z", 6)
    model.wall("회전판 둘레", (0, -radius, 8), (0, -radius + 3, 8))
    model.wall("상판", (16, -12, 15.9), (16, -12, 20))
    return model


def housing(_):
    lower_mount = BEARING_CENTERS[0] + 3.5
    upper_mount = BEARING_CENTERS[1] - 3.5
    shape = box(122, 129, 5, y=12.5) - cylinder(32, 5.2, y=-MOTOR_OFFSET, z=-0.1)
    for x in (-43, 43):
        shape += box(13, 34, 53, x=x, y=-6, z=4.5)
        shape += prism([(x-6.5, -46, 4), (x-6.5, -22, 40), (x-6.5, -22, 4)],
                       13, (1, 0, 0))
    motor_plate = (box(86, 34, 4.5, y=-MOTOR_OFFSET, z=MOTOR_FACE)
                   - cylinder(9.4, 1.8, z=MOTOR_FACE-0.1)
                   - cylinder(23, 0.8, z=MOTOR_FACE+3.8))
    shape += motor_plate
    shape += box(91, 29, upper_mount - lower_mount, y=-3, z=lower_mount)
    shape += cylinder(34, upper_mount - lower_mount, z=lower_mount)
    for x in (-43, 43):
        shape += box(12, 26, 7, x=x, y=-4, z=51)
    shape += box(44, 18, 50, y=54, z=4)
    shape += box(17, 32, 47, y=38, z=4.5)
    # 후방에서 센서 높이를 잡는다. 회전면과 3 mm 이상 이격한다.
    shape += box(44, 15, 22, y=72.5, z=50) + box(44, 9, 8, y=62, z=48)
    shape -= cylinder(BEARING_BORE, upper_mount - lower_mount + 0.2, z=lower_mount-0.1)
    model = Model(shape)
    for x in (-MOTOR_EAR_PITCH/2, MOTOR_EAR_PITCH/2):
        model.bore("M4", (x, -MOTOR_OFFSET, MOTOR_FACE), "z", 4.5)
    model.bore(6.0, (0, 0, MOTOR_FACE + 1.7), "z", 2.1)
    for x in (-54, 54):
        for y in (-44, 61):
            model.bore("M4", (x, y, 0), "z", 5)
    for x in (-15, 15):
        model.bore("M3", (x, 65, 65), "y", 15)
    for x in (-29, 29):
        for y in (49, 65):
            model.shape -= box(4.2, 6, 5.2, x=x, y=y, z=-0.1)
    model.wall("모터 고정판", (5, -13, MOTOR_FACE), (5, -13, MOTOR_FACE + 4.5))
    model.wall("베어링 소켓", (0, -17, 57), (0, -BEARING_BORE/2, 57))
    return model


def ring(bore):
    # 두꺼운 플랜지에서 베어링을 지지한다. Ø22.8은 베어링을 둘러싸는
    # 벽이 아니라 Ø23 소켓과 위치를 맞추는 2 mm 길이의 파일럿이다.
    shape = cylinder(BEARING_RING_PILOT, 2.1) + cylinder(BEARING_RING_FLANGE, 7, z=2)
    shape -= cylinder(bore, 7.1, z=2)
    model = Model(shape)
    model.bore(19.8, (0, 0, 0), "z", 2)
    model.wall("파일럿 방사 두께", (9.9, 0, 1), (11.4, 0, 1))
    model.wall("베어링 삽입부 방사 두께", (bore/2, 0, 5), (15, 0, 5))
    return model


def coupler(flat):
    model = Model(cylinder(22, 16) - double_d(flat, MOTOR_D_DEPTH + 0.1, z=-0.1))
    model.shape -= hex_prism(13.2, 6.7, 9.4)
    model.wall("축 홈과 너트 트랩 사이", (0, 0, 7), (0, 0, 9.4))
    return model


def sensor(_):
    model = Model(box(38, 27, 4) + box(38, 4, 16, y=11.5))
    for y in (-9, 8.5):
        model.shape += box(36, 2.5, 6, y=y)
    model.shape -= slot(3.4, 9, -8, 0, -0.1, 4.2)
    model.holes.append(Hole(3.4, (-8, 0, 0), (-8, 0, 4), "x"))
    for x in (-15, 15):
        model.bore("M3", (x, 9.5, 9), "y", 4)
    model.wall("센서 PCB 받침", (8, 0, 0), (8, 0, 4))
    return model


def flag_mount(_):
    model = Model(box(22, 8, 9))
    for x in (-7, 7):
        model.bore("M3", (x, 0, 0), "z", 9)
    model.bore("M3", (0, -4, 4.5), "y", 8)
    model.wall("감지편 체결 블록", (2.5, 0, 0), (2.5, 0, 9))
    return model


def flag(_):
    # 설치 기준에서 감지편 끝은 상판 아래 6.5 mm까지 내려온다.
    shape = box(20, 4, 7.5, z=5)
    shape += prism([(-8, -2, 0), (8, -2, 0), (10, -2, 2),
                    (10, -2, 6.0), (-10, -2, 6.0), (-10, -2, 2)], 2, (0, 1, 0))
    model = Model(shape)
    cut = slot(3.4, 6, 0, 0, -2.1, 4.2)
    model.shape -= cut.rotate(Axis.Z, 90).rotate(Axis.X, 90).translate((0, 0, 9))
    model.holes.append(Hole(3.4, (0, -2, 9), (0, 2, 9), "z"))
    model.wall("감지편", (0, -2, 3), (0, 0, 3), minimum=2)
    return model
