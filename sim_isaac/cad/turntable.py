"""동축 구동 하우징, 탈착 베어링 링, 홈 센서 조립체."""

from build123d import Axis

from .geometry import Hole, Model, box, cylinder, double_d, hex_prism, prism, slot
from .specs import (BEARING_BORE, BEARING_CENTERS, BEARING_RING_FLANGE,
                    BEARING_RING_PILOT, BEARING_THICKNESS, CLEARANCE, COUPLER_HEIGHT,
                    COUPLER_NUT_FLOOR, FLAG_BOTTOM_Z, FLAG_HALF_WIDTH, FLAG_RADIUS,
                    FLAG_ROOT_THICKNESS, FLAG_ROOT_Z, FLAG_THICKNESS, FLAG_TIP_HALF_WIDTH,
                    M8_HEAD_SEAT_Z, MOTOR_D_DEPTH, MOTOR_EAR_PITCH, MOTOR_FACE,
                    MOTOR_OFFSET, SENSOR_BACK_Y, SENSOR_MOUNT_X, SENSOR_MOUNT_Z,
                    SENSOR_NUT_POCKET_AF, SENSOR_NUT_POCKET_Y, SENSOR_PCB_Z,
                    SENSOR_SLOT_TRAVEL, SENSOR_TIE_X, SENSOR_Y, SENSOR_Z, SPACER_ID,
                    SPACER_OD, TABLE_BOTTOM, TABLE_HEIGHT)


def platter(_):
    radius = 60
    rim = cylinder(120, TABLE_HEIGHT) - cylinder(114, TABLE_HEIGHT + 0.2, z=-0.1)
    shape = rim + cylinder(120, 4.1, z=15.9) + cylinder(27, 20)
    for angle in range(0, 360, 45):
        shape += box(48, 3, 16.5, x=35).rotate(Axis.Z, angle)
    # +Y 리브를 가로지르는 일체형 감지편 날(Z62~69.5 두께 2, Z69.5~천장 두께 4). 뒤집어 출력 시 서포트 없음.
    blade_bottom = FLAG_BOTTOM_Z - TABLE_BOTTOM
    root_bottom = FLAG_ROOT_Z - TABLE_BOTTOM
    bevel = FLAG_HALF_WIDTH - FLAG_TIP_HALF_WIDTH
    inner = FLAG_RADIUS - FLAG_THICKNESS / 2
    outer = FLAG_RADIUS + FLAG_THICKNESS / 2
    root_inner = FLAG_RADIUS - FLAG_ROOT_THICKNESS / 2
    root_outer = FLAG_RADIUS + FLAG_ROOT_THICKNESS / 2
    blade_arc = (cylinder(2 * outer, root_bottom - blade_bottom + 0.1, z=blade_bottom)
                 - cylinder(2 * inner, root_bottom - blade_bottom + 0.3, z=blade_bottom - 0.1))
    blade_clip = prism([(-FLAG_TIP_HALF_WIDTH, 40, blade_bottom),
                        (FLAG_TIP_HALF_WIDTH, 40, blade_bottom),
                        (FLAG_HALF_WIDTH, 40, blade_bottom + bevel),
                        (FLAG_HALF_WIDTH, 40, root_bottom + 0.1),
                        (-FLAG_HALF_WIDTH, 40, root_bottom + 0.1),
                        (-FLAG_HALF_WIDTH, 40, blade_bottom + bevel)], 15, (0, 1, 0))
    root_height = 16.5 - root_bottom
    root_arc = (cylinder(2 * root_outer, root_height, z=root_bottom)
                - cylinder(2 * root_inner, root_height + 0.2, z=root_bottom - 0.1))
    root_clip = box(2 * FLAG_HALF_WIDTH, 15, root_height + 0.2, y=47.5, z=root_bottom - 0.1)
    shape += (blade_arc & blade_clip) + (root_arc & root_clip)
    head_seat = M8_HEAD_SEAT_Z - TABLE_BOTTOM
    shape -= hex_prism(13.2, TABLE_HEIGHT - head_seat + 0.1, head_seat)
    model = Model(shape)
    model.bore(8.5, (0, 0, 0), "z", head_seat)
    model.wall("회전판 둘레", (0, -radius, 8), (0, -radius + 3, 8))
    model.wall("상판", (16, -12, 15.9), (16, -12, 20))
    model.wall("감지편 날", (0, inner, (blade_bottom + root_bottom) / 2),
               (0, outer, (blade_bottom + root_bottom) / 2), minimum=FLAG_THICKNESS)
    model.wall("감지편 뿌리", (0, root_inner, root_bottom / 2),
               (0, root_outer, root_bottom / 2), minimum=FLAG_ROOT_THICKNESS)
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
    # 받침이 −2 mm 내려가도 케이블타이가 지나갈 2 mm를 남기도록 가운데 기둥 윗면을 Z46으로 낮춘다.
    shape += box(44, 18, 42, y=52.5, z=4)
    shape += box(17, 32, 41.5, y=38, z=4.5)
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
    mount_z = SENSOR_Z + SENSOR_MOUNT_Z
    for x in SENSOR_MOUNT_X:
        model.bore("M4", (x, sensor_face, mount_z), "y", SENSOR_NUT_POCKET_Y - sensor_face)
        # 뒷면 육각 홈은 꼭짓점이 위(+Z)로 가게 회전한다.
        pocket = hex_prism(SENSOR_NUT_POCKET_AF, 80.1 - SENSOR_NUT_POCKET_Y).rotate(Axis.X, -90)
        model.shape -= pocket.translate((x, SENSOR_NUT_POCKET_Y, mount_z))
    for x in (-29, 29):
        for y in (49, 65):
            model.shape -= box(4.2, 6, 5.2, x=x, y=y, z=-0.1)
    model.wall("모터 고정판", (5, -13, MOTOR_FACE), (5, -13, MOTOR_FACE + 4.5))
    model.wall("M4 너트 자리 벽",
               (MOTOR_EAR_PITCH / 2, -MOTOR_OFFSET + 4.25, MOTOR_FACE + 6.2),
               (MOTOR_EAR_PITCH / 2, -MOTOR_OFFSET + 6.5, MOTOR_FACE + 6.2))
    model.wall("센서 볼트 벽", (14, sensor_face, 70), (14, SENSOR_NUT_POCKET_Y, 70))
    model.wall("센서 육각 홈 윗벽", (14, 77, 69.5), (14, 77, 72))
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
    # 원점 = 광센서 홈 중심(턴테이블 x0, y48), z0 = 받침 바닥. 서포트 없이 바닥면 출력.
    shape = box(49, 25.25, SENSOR_PCB_Z, x=-4.5, y=0.875) + box(40, 4, 21.5, y=11.5)
    # 기판(x -28.1~3.9, y ±7)을 잡아 주는 옆 턱(z 6.2)과 끝막이(x 4.3~6.3, z 6.2).
    for sign in (-1, 1):
        shape += box(35.3, 2.0, 6.2, x=-11.35, y=sign * 8.25)
    shape += box(2.0, 18.5, 6.2, x=5.3)
    # 납땜 돌기 자리(평평한 받침 x -25~-3만 남기고 2.5 mm 파냄).
    shape -= box(4.1, 14.5, 2.6, x=-27.05, z=2.5)
    shape -= box(7.3, 14.5, 2.6, x=0.65, z=2.5)
    # 케이블타이 관통 구멍(턱을 끊고 바닥판까지 관통).
    for tx in SENSOR_TIE_X:
        for sign in (-1, 1):
            shape -= box(4.0, 2.2, 6.6, x=tx, y=sign * 8.35, z=-0.1)
    model = Model(shape)
    slot_height = CLEARANCE["M4"] + 2 * SENSOR_SLOT_TRAVEL
    for x in SENSOR_MOUNT_X:
        cut = (slot(CLEARANCE["M4"], slot_height, 0, 0, -0.1, 4.2)
               .rotate(Axis.Z, 90).rotate(Axis.X, -90).translate((x, 9.5, SENSOR_MOUNT_Z)))
        model.shape -= cut
        model.holes.append(Hole(CLEARANCE["M4"], (x, 9.5, SENSOR_MOUNT_Z), (x, 13.5, SENSOR_MOUNT_Z), "z"))
    model.wall("센서 PCB 평탄 받침", (-14, 0, 0), (-14, 0, SENSOR_PCB_Z))
    model.wall("납땜 자리 바닥", (0, 0, 0), (0, 0, 2.5))
    model.wall("받침 뒷벽", (0, 9.5, SENSOR_MOUNT_Z), (0, 13.5, SENSOR_MOUNT_Z))
    model.wall("장공 위 뒷벽", (14, 11.5, SENSOR_MOUNT_Z + slot_height / 2), (14, 11.5, 21.5))
    model.wall("타이 구멍 앞벽", (-7.1, -11.75, 2.5), (-7.1, -9.45, 2.5))
    return model
