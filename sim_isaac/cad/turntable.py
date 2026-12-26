"""동축 구동 하우징, 탈착 베어링 링, 홈 센서 조립체."""

from build123d import Axis

from .geometry import Hole, Model, box, cone, cylinder, double_d, hex_prism, prism, slot
from .specs import (BEARING_BORE, BEARING_CENTERS, BEARING_RING_FLANGE,
                    BEARING_RING_PILOT, BEARING_THICKNESS, CLEARANCE, COUPLER_HEIGHT,
                    COUPLER_NUT_FLOOR,
                    FLAG_HEIGHT, FLAG_MOUNT_BOLT_Z, FLAG_MOUNT_DEPTH, FLAG_MOUNT_HEIGHT,
                    FLAG_MOUNT_Y, FLAG_RADIUS, FLAG_THICKNESS, FLAG_TOP_EXTEND, FLAG_TRAVEL,
                    M3_SINK, M8_HEAD_SEAT_Z, MOTOR_D_DEPTH, MOTOR_EAR_PITCH, MOTOR_FACE, MOTOR_OFFSET,
                    SENSOR_BACK_Y, SENSOR_MOUNT_Z, SENSOR_Y, SENSOR_Z, SPACER_ID, SPACER_OD,
                    TABLE_BOTTOM, TABLE_HEIGHT)


def platter(_):
    radius = 60
    rim = cylinder(120, TABLE_HEIGHT) - cylinder(114, TABLE_HEIGHT + 0.2, z=-0.1)
    shape = rim + cylinder(120, 4.1, z=15.9) + cylinder(27, 20)
    for angle in range(0, 360, 45):
        shape += box(48, 3, 16.5, x=35).rotate(Axis.Z, angle)
    shape += box(24, 9, 6, y=FLAG_MOUNT_Y)
    shape -= box(21, 7, 6.1, y=45.4, z=-0.1)
    head_seat = M8_HEAD_SEAT_Z - TABLE_BOTTOM
    shape -= hex_prism(13.2, TABLE_HEIGHT - head_seat + 0.1, head_seat)
    model = Model(shape)
    model.bore(8.5, (0, 0, 0), "z", head_seat)
    for x in (-7, 7):
        model.bore("M3", (x, FLAG_MOUNT_Y, 0), "z", 6)
    model.wall("회전판 둘레", (0, -radius, 8), (0, -radius + 3, 8))
    model.wall("상판", (16, -12, 15.9), (16, -12, 20))
    return model


def housing(_):
    lower_mount = BEARING_CENTERS[0] + BEARING_THICKNESS / 2
    upper_mount = BEARING_CENTERS[1] - BEARING_THICKNESS / 2
    # 아래에서 모터가 곧게 들어오고 M4 공구와 전선이 통과하도록 바닥판 개구부를 연다.
    shape = (box(122, 129, 5, y=12.5)
             - cylinder(32, 5.2, y=-MOTOR_OFFSET, z=-0.1)
             - slot(14, MOTOR_EAR_PITCH + 14, 0, -MOTOR_OFFSET, -0.1, 5.2)
             - box(22, 44.5, 5.2, y=-30.0, z=-0.1))
    for x in (-43, 43):
        shape += box(13, 34, 53, x=x, y=-6, z=4.5)
        shape += prism([(x-6.5, -46, 4), (x-6.5, -22, 40), (x-6.5, -22, 4)],
                       13, (1, 0, 0))
    motor_plate = (box(86, 34, 4.5, y=-MOTOR_OFFSET, z=MOTOR_FACE)
                   - cylinder(9.4, 1.8, z=MOTOR_FACE-0.1)
                   - cylinder(23, 0.8, z=MOTOR_FACE+3.8))
    for x in (-MOTOR_EAR_PITCH / 2, MOTOR_EAR_PITCH / 2):
        motor_plate += cylinder(13, 3.5, x=x, y=-MOTOR_OFFSET, z=MOTOR_FACE + 4.5)
        motor_plate -= hex_prism(7.3, 3.6, MOTOR_FACE + 4.5).translate((x, -MOTOR_OFFSET, 0))
    shape += motor_plate
    # 브리지 모서리가 홈 센서 감지편 날(R 47~49) 회전 반경 밖에 남도록 폭 86, Y -15~+11로 정리한다.
    shape += box(86, 26, upper_mount - lower_mount, y=-2, z=lower_mount)
    shape += cylinder(34, upper_mount - lower_mount, z=lower_mount)
    for x in (-43, 43):
        shape += box(12, 26, 7, x=x, y=-4, z=51)
    shape += box(44, 18, 46.5, y=52.5, z=4)
    shape += box(17, 32, 46, y=38, z=4.5)
    # 후방에서 센서 높이를 잡는다. 회전면과 3 mm 이상 이격한다.
    sensor_face = SENSOR_Y + SENSOR_BACK_Y
    shape += box(44, 80 - sensor_face, 22, y=(80 + sensor_face) / 2, z=50)
    # +Y 쪽은 지지벽 전폭을 45°로 연결한다.
    shape += prism([(-22, sensor_face, 32.5), (-22, 80, 51), (-22, sensor_face, 51)], 44, (1, 0, 0))
    shape -= cylinder(BEARING_BORE, upper_mount - lower_mount + 0.2, z=lower_mount-0.1)
    model = Model(shape)
    for x in (-MOTOR_EAR_PITCH/2, MOTOR_EAR_PITCH/2):
        model.bore("M4", (x, -MOTOR_OFFSET, MOTOR_FACE), "z", 4.5)
    model.bore(6.0, (0, 0, MOTOR_FACE + 1.7), "z", 2.1)
    for x in (-54, 54):
        for y in (-44, 61):
            model.bore("M4", (x, y, 0), "z", 5)
    for x in (-15, 15):
        model.bore("M3", (x, sensor_face, SENSOR_Z + SENSOR_MOUNT_Z), "y", 80 - sensor_face)
    for x in (-29, 29):
        for y in (49, 65):
            model.shape -= box(4.2, 6, 5.2, x=x, y=y, z=-0.1)
    model.wall("모터 고정판", (5, -13, MOTOR_FACE), (5, -13, MOTOR_FACE + 4.5))
    model.wall("M4 너트 자리 벽",
               (MOTOR_EAR_PITCH / 2, -MOTOR_OFFSET + 4.25, MOTOR_FACE + 6.2),
               (MOTOR_EAR_PITCH / 2, -MOTOR_OFFSET + 6.5, MOTOR_FACE + 6.2))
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
    model = Model(cylinder(22, COUPLER_HEIGHT) - double_d(flat, MOTOR_D_DEPTH + 0.1, z=-0.1))
    model.shape -= hex_prism(13.2, COUPLER_HEIGHT - COUPLER_NUT_FLOOR + 0.1, COUPLER_NUT_FLOOR)
    model.wall("축 홈과 너트 트랩 사이", (0, 0, 7), (0, 0, COUPLER_NUT_FLOOR))
    return model


def spacer(length):
    model = Model(cylinder(SPACER_OD, length))
    model.bore(SPACER_ID, (0, 0, 0), "z", length)
    model.wall("내륜 받침 두께", (SPACER_ID / 2, 0, length / 2),
               (SPACER_OD / 2, 0, length / 2))
    return model


def sensor(_):
    model = Model(box(38, 27, 4) + box(38, 4, 16, y=11.5))
    for y in (-8.5, 8.5):
        model.shape += box(36, 2.5, 6, y=y)
    model.shape -= slot(3.4, 9, -8, 0, -0.1, 4.2)
    model.holes.append(Hole(3.4, (-8, 0, 0), (-8, 0, 4), "x"))
    for x in (-15, 15):
        model.bore("M3", (x, 9.5, SENSOR_MOUNT_Z), "y", 4)
    model.wall("센서 PCB 받침", (8, 0, 0), (8, 0, 4))
    return model


def flag_mount(_):
    model = Model(box(22, FLAG_MOUNT_DEPTH, FLAG_MOUNT_HEIGHT))
    sink, straight = M3_SINK
    cone_height = (sink - CLEARANCE["M3"]) / 2
    for x in (-7, 7):
        model.bore("M3", (x, 0, 0), "z", FLAG_MOUNT_HEIGHT)
        # 회전할 때 머리가 센서 다리에 닿지 않도록 바닥 쪽에 90° 접시머리를 묻는다.
        model.shape -= cylinder(sink, straight + 0.05, x, 0, -0.05)
        model.shape -= cone(sink, CLEARANCE["M3"], cone_height, x, 0, straight)
        model.holes[-1] = Hole(CLEARANCE["M3"], (x, 0, straight + cone_height), (x, 0, FLAG_MOUNT_HEIGHT))
        model.wall(f"접시머리 홈 가장자리 x={x}", (x, sink / 2, straight / 2),
                   (x, FLAG_MOUNT_DEPTH / 2, straight / 2), minimum=0.9)
    model.bore("M3", (0, -FLAG_MOUNT_DEPTH / 2, FLAG_MOUNT_BOLT_Z), "y", FLAG_MOUNT_DEPTH)
    model.wall("감지편 체결 블록", (2.5, 0, 0), (2.5, 0, FLAG_MOUNT_HEIGHT))
    return model


def flag(_):
    # 회전 중에도 센서 홈에서 방사 방향 2 mm 폭을 유지한다.
    outer = FLAG_RADIUS + FLAG_THICKNESS / 2
    inner = FLAG_RADIUS - FLAG_THICKNESS / 2
    total_height = FLAG_HEIGHT + FLAG_TOP_EXTEND
    arc = cylinder(2 * outer, 6, y=-outer) - cylinder(2 * inner, 6.2, y=-outer, z=-0.1)
    blade = prism([(-8, -4, 0), (8, -4, 0), (10, -4, 2),
                   (10, -4, 6), (-10, -4, 6), (-10, -4, 2)], 4, (0, 1, 0))
    shape = box(20, 4, total_height - 5, y=-2, z=5) + (arc & blade)
    # 상판 보스(Y=48.9)와 겹치지 않도록 위로 올라가는 상단 뒷면을 0.3 mm 도피시킨다.
    step_z = FLAG_HEIGHT - FLAG_TRAVEL - 0.1
    shape -= prism([(-10.1, -0.3, step_z), (-10.1, 0.01, step_z - 0.3),
                    (-10.1, 0.01, total_height + 0.1), (-10.1, -0.3, total_height + 0.1)],
                   20.2, (1, 0, 0))
    model = Model(shape)
    bolt_z = FLAG_HEIGHT - FLAG_MOUNT_HEIGHT + FLAG_MOUNT_BOLT_Z
    slot_length = 3.4 + 2 * FLAG_TRAVEL
    cut = slot(3.4, slot_length, 0, 0, -0.1, 4.2)
    model.shape -= cut.rotate(Axis.Z, 90).rotate(Axis.X, 90).translate((0, 0, bolt_z))
    model.holes.append(Hole(3.4, (0, -4, bolt_z), (0, 0, bolt_z), "z"))
    model.wall("감지편", (0, -FLAG_THICKNESS, 3), (0, 0, 3), minimum=FLAG_THICKNESS)
    model.wall("장공 아래 벽", (0, -3, 5), (0, -3, bolt_z - slot_length / 2))
    model.wall("장공 위 벽", (0, -3, bolt_z + slot_length / 2), (0, -3, total_height))
    return model
