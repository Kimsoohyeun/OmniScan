"""명목 치수의 고정 간섭과 축 방향 누적 치수 확인."""

from itertools import combinations, product
from math import hypot, sqrt

from build123d import Axis

from . import arms, cameras, conveyor, specs, turntable
from .geometry import axial_cylinder, box, cone, cylinder, double_d, hex_prism, prism, slot


def verify_assembly(*, arm_stands=None):
    results = []

    def clearance(name, first, second):
        volume = _overlap_volume(first, second)
        results.append({"check": name, "intersection_mm3": volume, "passed": volume < 0.02})

    def height(name, actual, expected):
        results.append({"check": name, "actual_mm": actual, "expected_mm": expected,
                        "passed": abs(actual - expected) <= 0.02})

    housing = turntable.housing(0).shape
    pilot_offset = specs.BEARING_THICKNESS / 2 + 2
    ring = turntable.ring(22.15).shape
    upper_ring = ring.translate((0, 0, specs.BEARING_CENTERS[1] - pilot_offset))
    lower_ring = ring.rotate(Axis.X, 180).translate((0, 0, specs.BEARING_CENTERS[0] + pilot_offset))
    platter = turntable.platter(0).shape.translate((0, 0, specs.TABLE_BOTTOM))
    # 28BYJ-48 공개 도면 기준 명목 치수(몸통 Ø28×19, 귀 42×7×1, 배선 커버 17×17.5×19, 보스 Ø9×1.5, 축 Ø5×8.5).
    motor_body = cylinder(28, 19, y=-specs.MOTOR_OFFSET, z=specs.MOTOR_FACE-19)
    motor_ears = slot(7, 42, 0, -specs.MOTOR_OFFSET, specs.MOTOR_FACE - 1, 1)
    motor_cover = box(17, 17.5, 19, y=-specs.MOTOR_OFFSET - 17.5 / 2, z=specs.MOTOR_FACE - 19)
    motor_boss = cylinder(9, 1.5, z=specs.MOTOR_FACE)
    shaft = double_d(3.0, 10 - 1.5, z=specs.MOTOR_FACE+1.5, diameter=5.0)
    clearance("28BYJ-48 몸통과 하우징", housing, motor_body)
    clearance("28BYJ-48 고정 귀와 하우징", housing, motor_ears)
    clearance("28BYJ-48 배선 커버와 하우징", housing, motor_cover)
    clearance("28BYJ-48 편심 돌출부와 하우징", housing, motor_boss)
    clearance("28BYJ-48 출력축과 하우징", housing, shaft)
    # 아래에서 곧게(+Z) 넣는 연속 삽입 경로 및 귀·커버·몸통 각 1 mm 여유 포락체.
    motor_insert_path = (cylinder(28, specs.MOTOR_FACE, y=-specs.MOTOR_OFFSET, z=0)
                         + slot(7, 42, 0, -specs.MOTOR_OFFSET, 0, specs.MOTOR_FACE)
                         + box(17, 17.5, specs.MOTOR_FACE, y=-specs.MOTOR_OFFSET - 17.5 / 2, z=0)
                         + cylinder(9, specs.MOTOR_FACE + 1.5, z=0)
                         + double_d(3.0, specs.MOTOR_FACE + 10, z=0, diameter=5.0))
    clearance("28BYJ-48 아래 삽입 경로와 하우징", housing, motor_insert_path)
    motor_margin_path = (cylinder(30, specs.MOTOR_FACE, y=-specs.MOTOR_OFFSET, z=0)
                         + slot(9, 44, 0, -specs.MOTOR_OFFSET, 0, specs.MOTOR_FACE)
                         + box(19, 18.5, specs.MOTOR_FACE, y=-specs.MOTOR_OFFSET - 18.5 / 2, z=0))
    clearance("28BYJ-48 아래 삽입 1 mm 여유 포락체와 하우징", housing, motor_margin_path)
    wire_exit = box(15, 27, 5, y=-specs.MOTOR_OFFSET - 17.5 - 27 / 2, z=0)
    clearance("28BYJ-48 전선 배출 홈과 하우징", housing, wire_exit)
    for x in (-specs.MOTOR_EAR_PITCH / 2, specs.MOTOR_EAR_PITCH / 2):
        tool = cylinder(12, specs.MOTOR_FACE, x=x, y=-specs.MOTOR_OFFSET, z=0)
        clearance(f"28BYJ-48 M4 볼트 공구 경로와 하우징 (x={x:+.1f})", housing, tool)
        bolt = cylinder(4, 10, x=x, y=-specs.MOTOR_OFFSET, z=specs.MOTOR_FACE - 1)
        clearance(f"28BYJ-48 M4 고정 볼트와 하우징 (x={x:+.1f})", housing, bolt)
        nut = (hex_prism(7, 3.2, specs.MOTOR_FACE + 4.5) - cylinder(4, 3.4, z=specs.MOTOR_FACE + 4.4))
        nut = nut.translate((x, -specs.MOTOR_OFFSET, 0))
        clearance(f"28BYJ-48 M4 너트와 하우징 (x={x:+.1f})", housing, nut)
    clearance("회전 상판과 하우징", platter, housing)
    clearance("위 링의 파일럿과 하우징", upper_ring, housing)
    clearance("아래 링의 파일럿과 하우징", lower_ring, housing)
    for flat in specs.MOTOR_FLATS:
        coupler = turntable.coupler(flat).shape.translate((0, 0, specs.COUPLER_BOTTOM))
        clearance(f"D컷 {flat:.1f} 커플러와 모터 출력축", coupler, shaft)
        clearance(f"D컷 {flat:.1f} 커플러와 하우징", coupler, housing)
    height("D컷 축 끝 간극", specs.COUPLER_BOTTOM + specs.MOTOR_D_DEPTH - (specs.MOTOR_FACE + 10), 1)
    height("턴테이블 상판", platter.bounding_box().max.Z, specs.TABLE_Z)
    height("하우징과 상판 사이 틈 확보", min(specs.TABLE_HOUSING_LIMIT, housing.bounding_box().max.Z),
           housing.bounding_box().max.Z)
    if arm_stands is None:
        arm_stands = (arms.arm(True).shape, arms.arm(False).shape)
    for label, stand, x, center_y in zip(("Arm 1", "Arm 2"), arm_stands, specs.ARM_AXES_X,
                                         (specs.ARM_AXES_Y, specs.ARM2_STAND_Y), strict=True):
        y = center_y - specs.TABLE_CENTER_Y
        stand = stand.translate((x, y, 0))
        clearance(f"{label} 받침과 턴테이블 하우징", stand, housing)
        clearance(f"{label} 받침과 턴테이블 회전판", stand, platter)
        results.append({"check": f"{label} 착좌면", "expected_mm": specs.ARM_Z,
                        "passed": bool(stand.is_inside((x, y, specs.ARM_Z - 0.01)) and
                                       not stand.is_inside((x, y, specs.ARM_Z + 0.01)))})
    results.extend(verify_arm_mounts(*arm_stands))
    height("뒤집기 받침 끝", conveyor.flip(0).shape.bounding_box().max.Z, specs.FLIP_FAR_Z)
    acrylic = box(70, 70, 3, z=specs.ACRYLIC_Z-3)
    inspect_housing = cameras.inspection(0).shape
    clearance("아크릴 판과 검사 카메라 하우징", acrylic, inspect_housing)
    inspect_board = box(*specs.OV5640, z=specs.LENS_Z - specs.OV5640[2])
    clearance("검사 카메라 OV5640과 하우징", inspect_board, inspect_housing)
    for x in (-36, 36):
        usb_pass = box(9.2, 17.8, 14.8, x=x, z=15.1)
        clearance(f"검사 카메라 좌우 USB 관통 홈 (x={x:+d})", usb_pass, inspect_housing)
    def minimum(name, actual, expected):
        results.append({"check": name, "actual_mm": actual, "minimum_mm": expected,
                        "passed": actual >= expected - 0.0001})

    _check_cameras(clearance, minimum)
    _check_bearings(clearance, height, minimum, housing, platter, lower_ring, upper_ring)
    _check_home_sensor(clearance, height, minimum, housing, platter)
    _check_guide(clearance, height, minimum)
    _check_cradles(clearance, height, minimum)
    results.extend(verify_layout())
    _check_reliefs(clearance, minimum)
    return results


def _overlap_volume(first, second):
    a, b = first.bounding_box(), second.bounding_box()
    if any(max(low_a, low_b) >= min(high_a, high_b) - 1e-7 for low_a, low_b, high_a, high_b
           in zip(a.min, b.min, a.max, b.max)):
        return 0.0
    overlap = first & second
    return 0.0 if not overlap else overlap.volume


def verify_arm_mounts(white_stand, black_stand):
    """실물 베이스와 체결 공구의 포락체를 설치 및 받침 좌표에서 확인한다."""
    results = []

    def clear(name, first, second):
        volume = _overlap_volume(first, second)
        results.append({"check": name, "intersection_mm3": volume, "passed": volume < 0.02})

    def supported(name, contact, stand):
        missing = abs(contact.volume - _overlap_volume(contact, stand))
        results.append({"check": name, "missing_mm3": missing, "passed": missing < 0.02})

    radius = hypot(80 / 2, 40 / 2) + 5
    sweep = cylinder(2 * radius, 40, y=specs.TABLE_CENTER_Y, z=specs.TABLE_Z)
    white_origin = (specs.ARM_AXES_X[0], specs.ARM_AXES_Y, 0)
    black_origin = (specs.ARM_AXES_X[1], specs.ARM2_STAND_Y, 0)
    clear("회전 상자와 Arm 1 받침", sweep, white_stand.translate(white_origin))
    clear("회전 상자와 Arm 2 받침", sweep, black_stand.translate(black_origin))
    ear_w = specs.ARM1_EAR_WIDTH
    ear_h = specs.ARM1_EAR_THICKNESS
    cap_center = specs.ARM1_EAR_TIP_RADIUS - ear_w / 2
    ear = (box(cap_center, ear_w, ear_h, x=cap_center / 2, z=specs.ARM_Z)
           + cylinder(ear_w, ear_h, x=cap_center, z=specs.ARM_Z))
    white_base = cylinder(100, ear_h, z=specs.ARM_Z)
    for angle in (0, 90, 180, 270):
        white_base += ear.rotate(Axis.Z, angle)
    travel = specs.ARM1_ARC_TRAVEL
    for angle in (45 - travel, 45, 45 + travel):
        base = white_base.rotate(Axis.Z, angle).translate(white_origin)
        clear(f"회전 상자와 Arm 1 베이스 ({angle}°)", sweep, base)
    (x_min, y_min), (x_max, y_max) = specs.ARM2_BASE_BOUNDS
    black_base = box(x_max - x_min, y_max - y_min, specs.ARM2_BASE_HEIGHT,
                     (x_min + x_max) / 2, (y_min + y_max) / 2, specs.ARM_Z)
    clear("회전 상자와 Arm 2 베이스", sweep, black_base.translate(black_origin))
    clear("Arm 2 베이스와 위치결정 턱", black_base, black_stand)

    bottom = specs.ARM_TOP_BOTTOM
    top = specs.ARM_Z
    thickness = specs.ARM_TOP_THICKNESS
    for angles in arms.ear_slot_angles():
        label = f"Arm 1 {angles[0]}–{angles[1]}°"
        clear(f"{label} M4 장공 정렬",
              arms.ear_slot(angles, specs.CLEARANCE["M4"], bottom, thickness), white_stand)
        clear(f"{label} Ø14 소켓 통로",
              arms.ear_slot(angles, specs.ARM_SOCKET_D, 0, bottom), white_stand)
        for z, face in ((bottom, "아래"), (top - 0.1, "위")):
            bearing = (arms.ear_slot(angles, specs.ARM_WASHER_D, z, 0.1)
                       - arms.ear_slot(angles, specs.CLEARANCE["M4"], z, 0.1))
            supported(f"{label} Ø12 와셔 {face} 착좌면", bearing, white_stand)
    for x, y in specs.ARM2_MOUNT_HOLES:
        label = f"Arm 2 ({x:g}, {y:g})"
        bore = cylinder(specs.ARM2_MOUNT_HOLE_D, thickness, x, y, bottom)
        clear(f"{label} M4 관통 홀 정렬", bore, black_stand)
        clear(f"{label} Ø14 소켓 통로", cylinder(specs.ARM_SOCKET_D, bottom, x, y), black_stand)
        bearing = cylinder(specs.ARM_WASHER_D, 0.1, x, y, bottom) - bore
        supported(f"{label} Ø12 와셔 아래 착좌면", bearing, black_stand)

    axis_y = black_origin[1] + specs.ARM2_BASE_Y_OFFSET - specs.ARM2_BASE_AXIS_X
    results.append({"check": "Arm 2 회전축 Y", "actual_mm": axis_y, "expected_mm": specs.ARM_AXES_Y,
                    "passed": abs(axis_y - specs.ARM_AXES_Y) < 0.001})
    return results


def _check_cameras(clearance, minimum):
    adapter = cameras.astra(0).shape
    astra_body = box(*specs.ASTRA_BODY, y=specs.ASTRA_M6_Y, z=6)
    clearance("Astra S 본체와 직각 어댑터", adapter, astra_body)
    # 카메라 외곽에 요구 여유를 더해 보강판, 클립과 앞끝을 각각 확인한다.
    width, depth, body_height = specs.ASTRA_BODY
    envelope = box(width + 3, depth + 6, body_height, y=specs.ASTRA_M6_Y, z=6)
    clearance("Astra S 좌우 1.5 mm와 전후 3 mm 여유", adapter, envelope)
    minimum("Astra S 받침판 앞끝 여유",
            adapter.bounding_box().max.Y - astra_body.bounding_box().max.Y, 3)

    mast = cameras.mast(0).shape
    tray = cameras.camera_tray(0).shape
    board = box(*specs.OV5640, y=specs.TRAY_BOARD_Y, z=3)
    minimum("기둥 상단부터 힌지 축까지", specs.MAST_HINGE_Z - specs.MAST_TOP_Z, 11)
    for tilt in specs.TABLE_CAMERA_TILTS:
        mounted_tray, mounted_board = (cameras.on_table_hinge(shape, tilt) for shape in (tray, board))
        clearance(f"기둥과 힌지 받침 (하향 {tilt}°)", mast, mounted_tray)
        clearance(f"기둥과 OV5640 (하향 {tilt}°)", mast, mounted_board)
        clearance(f"힌지 받침과 OV5640 (하향 {tilt}°)", mounted_tray, mounted_board)
    pin = axial_cylinder(4, 22, -11, 0, specs.MAST_HINGE_Z, "x")
    clearance("기둥 포크와 M4 힌지 핀", mast, pin)
    clearance("힌지 너클과 M4 힌지 핀", cameras.on_table_hinge(tray, specs.TABLE_CAMERA_TILT), pin)

    def on_assist(shape):
        return shape.rotate(Axis.X, -specs.ASSIST_ANGLE).translate(specs.ASSIST_SHIFT)

    assist = cameras.assist(0).shape
    clearance("보조 카메라 PCB와 브래킷", on_assist(box(32, 32, 6, z=4)), assist)
    for x in (-14, 14):
        for y in (-14, 14):
            # PCB 바깥면에 닿는 Ø6 와셔·너트의 작업 여유.
            access = cylinder(6, 4, x=x, y=y, z=10)
            clearance(f"보조 카메라 M2.5 체결 여유 ({x}, {y})", on_assist(access), assist)


def _check_bearings(clearance, height, minimum, housing, platter, lower_ring, upper_ring):
    thickness = specs.BEARING_THICKNESS
    lower_center, upper_center = specs.BEARING_CENTERS
    lower_bottom = lower_center - thickness / 2
    lower_top = lower_center + thickness / 2
    upper_top = upper_center + thickness / 2

    def annulus(outer, inner, length, z):
        return cylinder(outer, length, z=z) - cylinder(inner, length + 0.2, z=z - 0.1)

    stack = [
        ("커플러", turntable.coupler(3.0).shape.translate((0, 0, specs.COUPLER_BOTTOM))),
        ("하부 내륜 스페이서", turntable.spacer(specs.LOWER_SPACER_LENGTH).shape.translate(
            (0, 0, specs.COUPLER_TOP))),
        ("아래 608ZZ", annulus(22, 8, thickness, lower_bottom)),
        ("베어링 사이 내륜 스페이서", turntable.spacer(specs.BEARING_SPACER_LENGTH).shape.translate(
            (0, 0, lower_top))),
        ("위 608ZZ", annulus(22, 8, thickness, upper_center - thickness / 2)),
        ("상판 내륜 스페이서", turntable.spacer(specs.TOP_SPACER_LENGTH).shape.translate(
            (0, 0, upper_top))),
    ]
    for label, shape in stack:
        for other_label, other_shape in (("하우징", housing), ("아래 링", lower_ring),
                                         ("위 링", upper_ring), ("회전 상판", platter)):
            clearance(f"{label}와 {other_label}", shape, other_shape)
    for (label, shape), (other_label, other_shape) in combinations(stack, 2):
        clearance(f"{label}와 {other_label}", shape, other_shape)

    stack_bounds = [shape.bounding_box() for _, shape in stack] + [platter.bounding_box()]
    for (label, _), lower, upper in zip(stack, stack_bounds, stack_bounds[1:]):
        height(f"{label} 위쪽 축방향 틈", upper.min.Z - lower.max.Z, 0)
    height("커플러 상단부터 상판까지 누적 높이",
           sum(bounds.size.Z for bounds in stack_bounds[1:-1]),
           specs.TABLE_BOTTOM - specs.COUPLER_TOP)
    minimum("스페이서 OD와 608ZZ 내륜 지지면 사이 지름 여유", 12.1 - specs.SPACER_OD, 0.1)
    nut_floor = specs.COUPLER_BOTTOM + specs.COUPLER_NUT_FLOOR
    bolt_end = specs.M8_HEAD_SEAT_Z - specs.M8_BOLT_LENGTH
    height("M8×50 볼트의 너트 트랩 바닥 간극", bolt_end - nut_floor, 1.1)
    height("M8×50 볼트의 명목 물림", specs.COUPLER_TOP - bolt_end, 5.5)
    bolt = cylinder(8, specs.M8_BOLT_LENGTH, z=bolt_end)
    head = hex_prism(13, 5.3, specs.M8_HEAD_SEAT_Z)
    nut = hex_prism(13, specs.COUPLER_TOP - nut_floor, nut_floor) - cylinder(
        8, specs.COUPLER_TOP - nut_floor + 0.2, z=nut_floor - 0.1)
    clearance("M8 육각볼트 머리와 상판 홈", head, platter)
    clearance("M8 강재 육각볼트와 상판 관통홀", bolt, platter)
    clearance("M8 너트와 커플러 너트 트랩", nut, stack[0][1])
    for label, shape in stack:
        clearance(f"M8 강재 육각볼트와 {label}", bolt, shape)


def flag_fasteners():
    """감지편 고정 볼트·머리·너트의 (이름, 솔리드, 회전 포락체 안팎 반지름, 바닥·윗면 Z). 턴테이블 중심 좌표."""
    parts = []
    block_z = specs.TABLE_BOTTOM - specs.FLAG_MOUNT_HEIGHT
    y = specs.FLAG_MOUNT_Y
    # 상판 고정 M3 접시머리. 머리는 90° 원뿔 홈에 앉는다.
    head_d = specs.M3_FLAT_HEAD_D
    sink, straight = specs.M3_SINK
    face = block_z + straight + (sink - head_d) / 2
    nut_z = specs.TABLE_BOTTOM + 6
    for x in (-7, 7):
        reach = hypot(x, y)
        head = cone(head_d, 3, (head_d - 3) / 2, x, y, face)
        shank = cylinder(3, specs.FLAG_PLATE_BOLT, x, y, face)
        nut = hex_prism(5.5, 2.4, nut_z).translate((x, y, 0)) - cylinder(3, 2.6, x, y, nut_z - 0.1)
        corner = 5.5 / sqrt(3)
        parts += [(f"상판 고정 M3 접시머리 x={x}", head, reach - head_d / 2, reach + head_d / 2,
                   face, face + (head_d - 3) / 2),
                  (f"상판 고정 M3×{specs.FLAG_PLATE_BOLT} 볼트 x={x}", shank, reach - 1.5, reach + 1.5,
                   face, face + specs.FLAG_PLATE_BOLT),
                  (f"상판 고정 M3 너트 x={x}", nut, reach - corner, reach + corner, nut_z, nut_z + 2.4)]
    # 감지편을 끝까지 조인 가로 M3 볼트. 너트는 체결블록 바깥 면에 닿는다.
    z = block_z + specs.FLAG_MOUNT_BOLT_Z
    seat = y - specs.FLAG_MOUNT_DEPTH / 2 - 4
    outside = y + specs.FLAG_MOUNT_DEPTH / 2
    end = seat + specs.FLAG_SIDE_BOLT
    corner = 5.5 / sqrt(3)
    nut = (hex_prism(5.5, 2.4).rotate(Axis.X, -90).translate((0, outside, z))
           - axial_cylinder(3, 2.6, 0, outside - 0.1, z, "y"))
    parts += [("감지편 가로 M3 머리", axial_cylinder(5.5, 3, 0, seat - 3, z, "y"),
               seat - 3, hypot(seat, 2.75), z - 2.75, z + 2.75),
              (f"감지편 가로 M3×{specs.FLAG_SIDE_BOLT} 볼트", axial_cylinder(3, specs.FLAG_SIDE_BOLT, 0, seat, z, "y"),
               seat, hypot(end, 1.5), z - 1.5, z + 1.5),
              ("감지편 가로 M3 너트", nut, outside, hypot(outside + 2.4, corner), z - corner, z + corner)]
    return parts


def _check_home_sensor(clearance, height, minimum, housing, platter):
    sensor_y, sensor_z = specs.SENSOR_Y, specs.SENSOR_Z
    bracket = turntable.sensor(0).shape.translate((0, sensor_y, sensor_z))
    pcb = box(*specs.SENSOR_PCB, y=sensor_y, z=sensor_z + 4)
    gate_width, gate_depth, gate_height = specs.SENSOR_GATE
    gate_base = pcb.bounding_box().max.Z
    slot = box(gate_width, specs.SENSOR_SLOT_WIDTH, gate_height, y=sensor_y, z=gate_base)
    gate = box(gate_width, gate_depth, gate_height, y=sensor_y, z=gate_base) - slot

    block_z = specs.TABLE_BOTTOM - specs.FLAG_MOUNT_HEIGHT
    block = turntable.flag_mount(0).shape.translate((0, specs.FLAG_MOUNT_Y, block_z))
    flag_y = specs.FLAG_MOUNT_Y - specs.FLAG_MOUNT_DEPTH / 2
    flag_z = specs.TABLE_BOTTOM - specs.FLAG_HEIGHT
    flag = turntable.flag(0).shape.translate((0, flag_y, flag_z))
    fixed = [("하우징", housing), ("센서 브래킷", bracket), ("ONE022 PCB", pcb), ("ONE022 센서 다리", gate)]
    for (label, shape), (other_label, other_shape) in combinations(fixed, 2):
        clearance(f"{label}와 {other_label}", shape, other_shape)
    for label, shape in (("회전 상판", platter), ("감지편 체결블록", block), ("감지편", flag)):
        for other_label, other_shape in fixed:
            clearance(f"{label}와 {other_label}", shape, other_shape)
    clearance("감지편과 체결블록", flag, block)
    clearance("감지편과 회전 상판", flag, platter)
    clearance("감지편 체결블록과 회전 상판", block, platter)
    flag_bolt = axial_cylinder(3, specs.FLAG_SIDE_BOLT, 0, flag_y - 4, block_z + specs.FLAG_MOUNT_BOLT_Z, "y")
    clearance("감지편과 조절 M3 볼트", flag, flag_bolt)
    clearance("감지편 체결블록과 조절 M3 볼트", block, flag_bolt)
    for x in (-15, 15):
        bracket_bolt = axial_cylinder(3, 22.5, x, sensor_y + 9.5, sensor_z + specs.SENSOR_MOUNT_Z, "y")
        clearance(f"센서 브래킷과 M3 볼트 x={x}", bracket, bracket_bolt)
        clearance(f"하우징 센서 장착면과 M3 볼트 x={x}", housing, bracket_bolt)

    def bore_sweep(inner, outer, base, top):
        return cylinder(2 * outer, top - base, z=base) - cylinder(
            2 * inner, top - base + 0.2, z=base - 0.1)

    inner = specs.FLAG_RADIUS - specs.FLAG_THICKNESS / 2
    outer = specs.FLAG_RADIUS + specs.FLAG_THICKNESS / 2
    # 판과 함께 도는 감지편의 날, 두꺼운 체결부, 체결블록의 회전 포락체.
    blade_sweep = bore_sweep(inner, outer, flag_z, flag_z + 5)
    shank_sweep = bore_sweep(flag_y - 4, hypot(flag_y, 10), flag_z + 5,
                             specs.TABLE_BOTTOM + specs.FLAG_TOP_EXTEND)
    block_sweep = bore_sweep(flag_y, hypot(flag_y + specs.FLAG_MOUNT_DEPTH, 11),
                             block_z, specs.TABLE_BOTTOM)
    for label, swept in (("감지편 날", blade_sweep), ("감지편 체결부", shank_sweep),
                         ("감지편 블록", block_sweep)):
        for other_label, other_shape in fixed:
            clearance(f"{label} 한 바퀴와 {other_label}", swept, other_shape)
    for name, shape, near, far, low, high in flag_fasteners():
        for other_label, other_shape in (("회전 상판", platter), ("감지편 체결블록", block), ("감지편", flag)):
            clearance(f"{name}와 {other_label}", shape, other_shape)
        for other_label, other_shape in fixed:
            clearance(f"{name} 한 바퀴와 {other_label}", bore_sweep(near, far, low, high), other_shape)
        if "접시머리" in name:
            minimum(f"{name}가 블록 바닥 안으로 묻힌 깊이", low - block_z, 0.2)
        elif "가로" in name and "볼트" in name:
            minimum(f"{name}의 너트 밖 나사산", specs.FLAG_SIDE_BOLT - 4 - specs.FLAG_MOUNT_DEPTH - 2.4, 1)
    for offset in (-specs.FLAG_TRAVEL, specs.FLAG_TRAVEL):
        shifted = flag.translate((0, 0, offset))
        tag = f"감지편 ({offset:+.1f} mm)"
        clearance(f"{tag}과 회전 상판", shifted, platter)
        clearance(f"{tag}과 조절 M3 볼트", shifted, flag_bolt)
        for other_label, other_shape in fixed:
            clearance(f"{tag}과 {other_label}", shifted, other_shape)
        shifted_blade = bore_sweep(inner, outer, flag_z + offset, flag_z + 5 + offset)
        shifted_shank = bore_sweep(flag_y - 4, hypot(flag_y, 10), flag_z + 5 + offset,
                                   specs.TABLE_BOTTOM + specs.FLAG_TOP_EXTEND + offset)
        for label, swept in ((f"{tag} 날", shifted_blade), (f"{tag} 체결부", shifted_shank)):
            for other_label, other_shape in fixed:
                clearance(f"{label} 한 바퀴와 {other_label}", swept, other_shape)
        shifted_inserted = slot & shifted
        minimum(f"{tag} 광학 슬롯 삽입 깊이",
                shifted_inserted.bounding_box().size.Z if shifted_inserted else 0, 1)
        minimum(f"{tag} 광학 슬롯 바닥 여유", flag_z + offset - gate_base, 1)

    height("ONE022 슬롯과 감지편의 중심 반경", (inner + outer) / 2, sensor_y)
    minimum("감지편 좌우 중 작은 슬롯 여유",
            min(sqrt(inner**2 - (gate_width / 2)**2) - slot.bounding_box().min.Y,
                slot.bounding_box().max.Y - outer), 1.2)
    inserted_blade = slot & flag
    minimum("광학 슬롯 내부 감지편 삽입 깊이",
            inserted_blade.bounding_box().size.Z if inserted_blade else 0, 1)
    minimum("광학 슬롯 바닥과 감지편 끝 사이 여유", flag_z - gate_base, 1)
    minimum("상판 바닥과 ONE022·브래킷 상단 간격",
            platter.bounding_box().min.Z - max(bracket.bounding_box().max.Z,
                                               gate.bounding_box().max.Z), 2)


def guide_mount_components():
    """X가 벨트 진행 방향인 +Y 쪽 명목 단면. 반대쪽은 Z축 180° 회전이다."""
    side = specs.FRAME_WIDTH / 2
    flange_z = specs.FRAME_FLANGE_TOP_Z
    length = specs.GUIDE_LENGTH + 10
    # 판재 두께와 굽힘 외곽은 사진으로 확정할 수 없어 1.5 mm 판과 1.25 mm 포락체로 근사한다.
    steel = specs.FRAME_FLANGE_THICKNESS
    wall = box(length, steel, specs.FRAME_RAIL_Z - flange_z, y=side - steel / 2, z=flange_z)
    rail_width = (specs.FRAME_WIDTH - specs.BELT_WIDTH) / 2
    rail = box(length, rail_width, steel, y=side - rail_width / 2, z=specs.FRAME_RAIL_Z - steel)
    reach = specs.FRAME_FLANGE_REACH
    flange = box(length, reach + steel, steel,
                 y=side + (reach - steel) / 2, z=specs.FRAME_FLANGE_BOTTOM_Z)
    bend = 1.25
    flange += prism([(-length / 2, side, flange_z), (-length / 2, side + bend, flange_z),
                     (-length / 2, side, flange_z + bend)], length, (1, 0, 0))
    # 사진의 아래 날개 슬롯을 포함한다. 폭 4 mm를 대표값으로 사용한다.
    flange -= box(4, reach + 2, steel + bend + 0.2, y=side + reach / 2,
                  z=specs.FRAME_FLANGE_BOTTOM_Z - 0.1)
    tape_length, tape_depth, tape_width = specs.GUIDE_TAPE
    tape = box(tape_length, tape_depth, tape_width, y=side + tape_depth / 2,
               z=flange_z + specs.GUIDE_TAPE_BOTTOM)
    belt = box(length, specs.BELT_WIDTH, 2, z=specs.BELT_Z - 2)
    guide = conveyor.guide(0).shape.translate((0, side, flange_z))
    return guide, tape, wall + rail, flange, belt


def _check_guide(clearance, height, minimum):
    guide, tape, frame, flange, belt = guide_mount_components()
    guide_bounds = guide.bounding_box()
    rise = guide_bounds.max.Z - belt.bounding_box().max.Z
    height("가이드 정상부와 벨트 높이 차", rise, 8)
    height("가이드 아랫면과 날개 윗면", guide_bounds.min.Z, specs.FRAME_FLANGE_TOP_Z)
    for label, obstacle in (("옆벽·상단 강재 턱", frame), ("아래 날개·굽힘부", flange),
                            ("벨트", belt), ("테이프", tape)):
        clearance(f"가이드와 {label}", guide, obstacle)
    clearance("테이프와 강재 굽힘부", tape, flange)
    # 슬롯 양쪽에 평평하게 남는 날개 받침의 가로 폭이다.
    minimum("날개에 얹히는 가이드 발 폭",
            min(specs.GUIDE_THICKNESS, specs.FRAME_FLANGE_REACH) - specs.GUIDE_BOTTOM_CHAMFER, 2)
    for x in (-30, 30):
        y, z = specs.FRAME_WIDTH / 2 + 2, specs.FRAME_FLANGE_TOP_Z
        contact = flange.is_inside((x, y, z - 0.01)) and guide.is_inside((x, y, z + 0.01))
        minimum(f"슬롯 양쪽 날개 받침 x={x}", int(contact), 1)
    minimum("강재 턱 바깥에 남는 벨트 폭 방향 손끝 공간",
            guide_bounds.min.Y - belt.bounding_box().max.Y, 7.5)
    # 22 mm 깊이와 바닥 위 5 mm 제한, 얕은 집기 14/12 mm는 Stage 1과 같다.
    max_rise = rise + specs.GUIDE_RISE_TOLERANCE
    for box_height, depth in ((25, 14), (25, 12), (30, 14), (40, 22)):
        tip_z = max(5, box_height - depth)
        minimum(f"{box_height} mm 상자 깊이 {depth} mm 집기 손끝 여유", tip_z - max_rise, 1.5)
    # 같은 쪽에 나란히 설치할 때 16번 받침의 190 mm 구간을 비운다.
    flip = conveyor.flip(0).shape
    end_gap = 5
    offset = flip.bounding_box().max.X + specs.GUIDE_LENGTH / 2 + end_gap
    flip = flip.translate((offset, specs.FRAME_WIDTH / 2 + specs.FLIP_RUNOUT, 0))
    clearance("가이드와 뒤집기 받침 (길이 방향 5 mm 간격)", guide, flip)


def _check_cradles(clearance, height, minimum):
    edge = specs.FRAME_WIDTH / 2
    for original, lift, depth, screw_y, screw_z in zip(
            (58, 35), specs.CRADLE_LIFT, specs.CRADLE_DEPTH, (13, 18), (6.5, 8)):
        cradle = conveyor.cradle(lift).shape
        frame = box(specs.FRAME_WIDTH, depth, specs.CRADLE_RIM, z=lift)
        clearance(f"{lift} mm 크래들과 벨트 프레임", cradle, frame)
        height(f"{lift} mm 크래들 설치 시 벨트 윗면", original + lift, specs.BELT_Z)
        # 사진 속 위치와 별도로 나사의 가로 돌출량은 4 mm 포락체로 가정한다.
        head_reach = 4
        head = box(2 * (edge + head_reach), 8, 8, y=screw_y - depth / 2, z=lift + screw_z - 4)
        clearance(f"{lift} mm 크래들과 측면 나사 머리", cradle, head)
        minimum(f"{lift} mm 크래들 나사 바깥쪽 여유",
                specs.CRADLE_INNER_WIDTH / 2 - edge - head_reach, 1)
    # 낮은 쪽 날개가 끝에서 34 mm부터 나온다는 보수적 가정으로 38 mm 받침과 겹쳐 본다.
    depth, lift = specs.CRADLE_DEPTH[1], specs.CRADLE_LIFT[1]
    start = 34
    flange = box(2 * (edge + specs.FRAME_FLANGE_REACH), depth - start, 4,
                 y=start / 2, z=lift)
    clearance("낮은 쪽 크래들과 아래 날개", conveyor.cradle(lift).shape, flange)
    minimum("낮은 쪽 크래들 날개 바깥쪽 여유",
            specs.CRADLE_INNER_WIDTH / 2 - edge - specs.FRAME_FLANGE_REACH, 1)


def layout_parts(upstream_lift, *, arm1=None, arm2=None, flip=None, plate_count=3):
    """설치품을 책상 원점에 놓는다. 교체품과 게이지는 설치품에 포함하지 않는다."""
    half = specs.FRAME_LENGTH / 2
    arm1 = arms.arm(True).shape if arm1 is None else arm1
    arm2 = arms.arm(False).shape if arm2 is None else arm2
    flip = conveyor.flip(0).shape if flip is None else flip
    stack_height = plate_count * specs.MAST_PLATE_THICKNESS
    mast_y, _, _ = specs.table_camera_position(stack_height)
    table_y = specs.TABLE_CENTER_Y
    guide, tape, rail, flange, _ = guide_mount_components()

    parts = {
        "벨트": box(specs.FRAME_LENGTH, specs.BELT_WIDTH, 2, z=specs.BELT_Z - 2),
        "Arm 1 받침": arm1.translate((specs.ARM_AXES_X[0], specs.ARM_AXES_Y, 0)),
        "Arm 2 받침": arm2.translate((specs.ARM_AXES_X[1], specs.ARM2_STAND_Y, 0)),
        "뒤집기 받침": flip.rotate(Axis.Z, 180).translate((*specs.FLIP_ORIGIN, 0)),
        "검사 하우징": cameras.inspection(0).shape.translate((*specs.INSPECTION_CENTER, 0)),
        "검사 아크릴": box(70, 70, 3, *specs.INSPECTION_CENTER, specs.ACRYLIC_Z - 3),
        "턴테이블 하우징": turntable.housing(0).shape.translate((0, table_y, 0)),
        "턴테이블 상판": turntable.platter(0).shape.translate((0, table_y, specs.TABLE_BOTTOM)),
        "홈 센서 브래킷": turntable.sensor(0).shape.translate((0, table_y + specs.SENSOR_Y, specs.SENSOR_Z)),
        "홈 센서 PCB": box(*specs.SENSOR_PCB, y=table_y + specs.SENSOR_Y, z=specs.SENSOR_Z + 4),
        "감지편 체결블록": turntable.flag_mount(0).shape.translate(
            (0, table_y + specs.FLAG_MOUNT_Y, specs.TABLE_BOTTOM - specs.FLAG_MOUNT_HEIGHT)),
        "홈 센서 감지편": turntable.flag(0).shape.translate(
            (0, table_y + specs.FLAG_MOUNT_Y - specs.FLAG_MOUNT_DEPTH / 2,
             specs.TABLE_BOTTOM - specs.FLAG_HEIGHT)),
        "카메라 기둥": cameras.mast(0).shape.translate((0, mast_y, stack_height)),
        "보조 카메라 브래킷": cameras.assist(0).shape.translate((-125, -330, 335)),
        "Astra S 어댑터": cameras.astra(0).shape.translate((0, 60, 650)),
    }
    pilot_offset = specs.BEARING_THICKNESS / 2 + 2
    ring = turntable.ring(22.15).shape
    for name, shape, z in (
        ("턴테이블 아래 링", ring.rotate(Axis.X, 180), specs.BEARING_CENTERS[0] + pilot_offset),
        ("턴테이블 위 링", ring, specs.BEARING_CENTERS[1] - pilot_offset),
        ("턴테이블 D컷 커플러", turntable.coupler(3.0).shape, specs.COUPLER_BOTTOM),
        ("턴테이블 아래 스페이서", turntable.spacer(specs.LOWER_SPACER_LENGTH).shape, specs.COUPLER_TOP),
        ("턴테이블 중간 스페이서", turntable.spacer(specs.BEARING_SPACER_LENGTH).shape,
         specs.BEARING_CENTERS[0] + specs.BEARING_THICKNESS / 2),
        ("턴테이블 위 스페이서", turntable.spacer(specs.TOP_SPACER_LENGTH).shape,
         specs.BEARING_CENTERS[1] + specs.BEARING_THICKNESS / 2),
    ):
        parts[name] = shape.translate((0, table_y, z))
    for name, shape in (("카메라 힌지 받침", cameras.camera_tray(0).shape),
                        ("OV5640", box(*specs.OV5640, y=specs.TRAY_BOARD_Y, z=3))):
        parts[name] = cameras.on_table_hinge(shape, specs.TABLE_CAMERA_TILT).translate((0, mast_y, stack_height))
    plate = cameras.mast_plate(0).shape
    for index in range(plate_count):
        parts[f"기둥 높이판 {index + 1}"] = plate.translate((0, mast_y, index * specs.MAST_PLATE_THICKNESS))
    parts["카메라 하향 배선"] = cylinder(8, specs.MAST_HINGE_Z - 4, y=mast_y + 17,
                                       z=stack_height + specs.MAST_FLANGE)

    for name, xy in zip(("신상품", "파손", "바코드"), specs.TRAY_CENTERS):
        parts[f"{name} 트레이"] = conveyor.tray(0).shape.translate((*xy, 0))
    for index, (diameter, side) in enumerate(product((4, 5, 6, 8), (-1, 1))):
        x = side * (55 + 30 * (index // 2))
        parts[f"케이블 클립 {diameter} {side:+}"] = arms.clip(diameter).shape.translate((x, 295, 0))

    downstream_lift = next(lift for lift in specs.CRADLE_LIFT if lift != upstream_lift)
    for side, label, lift in ((-1, "상류", upstream_lift), (1, "하류", downstream_lift)):
        depth = specs.CRADLE_DEPTH[specs.CRADLE_LIFT.index(lift)]
        parts[f"{label} 크래들"] = conveyor.cradle(lift).shape.rotate(Axis.Z, 90).translate(
            (side * (half - depth / 2), 0, 0))
        # 끝단 아래 위치가 서로 다르므로 좌우 반쪽의 보수적인 강재 포락체를 따로 둔다.
        parts[f"{label} 벨트 프레임"] = box(half, specs.FRAME_WIDTH, specs.FRAME_RAIL_Z - lift,
                                          x=side * half / 2, z=lift)
    for side, label in ((1, "뒤"), (-1, "앞")):
        # 앞 가이드는 뒤집기 받침 시작 X30보다 10 mm 앞에서 끝난다.
        center_x = 0 if side > 0 else -35
        for name, shape in (("가이드", guide), ("테이프", tape), ("옆단면", rail), ("날개", flange)):
            if side < 0:
                shape = shape.rotate(Axis.Z, 180)
            parts[f"{label} {name}"] = shape.translate((center_x, 0, 0))
    return parts


# 대표 강재 포락체와 그 세부 단면은 같은 물체를 두 번 표현한다.
_LAYOUT_CONTACTS = {
    frozenset((f"{end} 벨트 프레임", f"{side} {part}"))
    for end, side, part in product(("상류", "하류"), ("앞", "뒤"), ("옆단면", "날개"))
}


def verify_layout(*, arm1=None, arm2=None, flip=None):
    """크래들 양방향과 높이판 2/3/4장의 모든 설치품 쌍 및 받침 위치 오차."""
    results = []

    def check(label, first, second, parts):
        volume = _overlap_volume(parts[first], parts[second])
        results.append({"check": f"{label} {first} × {second}",
                        "intersection_mm3": volume, "passed": volume < 0.02})

    for upstream, count in product(specs.CRADLE_LIFT, specs.MAST_PLATE_COUNTS):
        parts = layout_parts(upstream, arm1=arm1, arm2=arm2, flip=flip, plate_count=count)
        label = f"배치 상류 {upstream} mm 높이판 {count}장"
        for first, second in combinations(parts, 2):
            if frozenset((first, second)) not in _LAYOUT_CONTACTS:
                check(label, first, second, parts)
        for name in ("Arm 1 받침", "Arm 2 받침", "뒤집기 받침"):
            for dx, dy in product((-3, 3), repeat=2):
                shifted = {**parts, name: parts[name].translate((dx, dy, 0))}
                for other in ("상류 크래들", "하류 크래들"):
                    check(f"{label} ({dx:+}, {dy:+} mm)", name, other, shifted)
    return results


def _check_reliefs(clearance, minimum):
    ax, ay = specs.ARM1_MOVED_M5
    stand = arms.arm(True).shape
    clearance("흰색 팔 위치 변경 M5 공구 Ø16", stand, cylinder(16, 20, ax, ay, 15))
    minimum("흰색 팔 위치 변경 M5 홀 가장자리",
            min(ax + 102, ay - specs.ARM1_NOTCH[1]) - specs.CLEARANCE["M5"] / 2, 7)
    fx, fy = specs.FLIP_MOVED_M4
    minimum("뒤집기 받침 위치 변경 M4 너트 홈 가장자리",
            min(fx + 95, fy - specs.FLIP_NOTCH[1]) - 7.2 / sqrt(3), 7)
    minimum("뒤집기 받침 크래들 위 45° 리브와 평탄부 이음",
            specs.BELT_Z - (specs.FLIP_NOTCH[2] + 13), 5)
