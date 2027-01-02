"""명목 치수의 고정 간섭과 축 방향 누적 치수 확인."""

from itertools import combinations, product
from math import hypot, sqrt

from build123d import Axis

from . import arms, cameras, conveyor, specs, turntable
from .geometry import axial_cylinder, box, cylinder, double_d, hex_prism, prism, slot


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
    def minimum(name, actual, expected):
        results.append({"check": name, "actual_mm": actual, "minimum_mm": expected,
                        "passed": actual >= expected - 0.0001})

    for x in (-specs.MOTOR_EAR_PITCH / 2, specs.MOTOR_EAR_PITCH / 2):
        tool = cylinder(12, specs.MOTOR_FACE, x=x, y=-specs.MOTOR_OFFSET, z=0)
        clearance(f"28BYJ-48 M4 볼트 공구 경로와 하우징 (x={x:+.1f})", housing, tool)
        # 와셔 없음(z0=MOTOR_FACE-1, 끝 Z47)이 위쪽 간섭에 가장 보수적이다.
        bolt_z0 = specs.MOTOR_FACE - 1
        bolt = cylinder(4, specs.M4_BOLT, x=x, y=-specs.MOTOR_OFFSET, z=bolt_z0)
        head = cylinder(specs.M4_HEAD[0], specs.M4_HEAD[1], x=x, y=-specs.MOTOR_OFFSET, z=bolt_z0 - specs.M4_HEAD[1])
        clearance(f"28BYJ-48 M4×{specs.M4_BOLT} 고정 볼트와 하우징 (x={x:+.1f})", housing, bolt)
        clearance(f"28BYJ-48 M4 볼트 머리와 하우징 (x={x:+.1f})", housing, head)
        clearance(f"28BYJ-48 M4×{specs.M4_BOLT} 고정 볼트와 아래 링 (x={x:+.1f})", lower_ring, bolt)
        clearance(f"28BYJ-48 M4×{specs.M4_BOLT} 고정 볼트와 위 링 (x={x:+.1f})", upper_ring, bolt)
        clearance(f"28BYJ-48 M4×{specs.M4_BOLT} 고정 볼트와 회전 상판 (x={x:+.1f})", platter, bolt)
        nut = (hex_prism(*specs.M4_NYLOCK, specs.MOTOR_FACE + 4.5)
               - cylinder(4, specs.M4_NYLOCK[1] + 0.2, z=specs.MOTOR_FACE + 4.4))
        nut = nut.translate((x, -specs.MOTOR_OFFSET, 0))
        clearance(f"28BYJ-48 M4 나일론 너트와 하우징 (x={x:+.1f})", housing, nut)
        clearance(f"28BYJ-48 M4 나일론 너트와 아래 링 (x={x:+.1f})", lower_ring, nut)
        clearance(f"28BYJ-48 M4 나일론 너트와 위 링 (x={x:+.1f})", upper_ring, nut)
        clearance(f"28BYJ-48 M4 나일론 너트와 회전 상판 (x={x:+.1f})", platter, nut)
        # 와셔 1장 포함 기준으로 나일론 너트 밖 나사산 확인.
        minimum(f"28BYJ-48 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산 (x={x:+.1f})",
                (bolt_z0 - specs.M4_WASHER[1] + specs.M4_BOLT) - (specs.MOTOR_FACE + 4.5 + specs.M4_NYLOCK[1]), 0.3)
    for x in (-54, 54):
        for y in (-44, 61):
            base_bolt = cylinder(4, specs.M4_BOLT, x=x, y=y, z=5 + specs.M4_WASHER[1] - specs.M4_BOLT)
            base_head = cylinder(specs.M4_HEAD[0], specs.M4_HEAD[1], x=x, y=y, z=5 + specs.M4_WASHER[1])
            base_washer = cylinder(specs.M4_WASHER[0], specs.M4_WASHER[1], x=x, y=y, z=5)
            clearance(f"하우징 바닥 M4×{specs.M4_BOLT} 볼트 ({x}, {y})", housing, base_bolt)
            clearance(f"하우징 바닥 M4 머리와 와셔 ({x}, {y})", housing, base_head + base_washer)
    minimum(f"하우징 바닥 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산",
            specs.M4_BOLT - (5 + specs.BASE_BOARD_THICKNESS + 2 * specs.M4_WASHER[1] + specs.M4_NYLOCK[1]), 0.3)
    clearance("회전 상판과 하우징", platter, housing)
    clearance("위 링의 파일럿과 하우징", upper_ring, housing)
    clearance("아래 링의 파일럿과 하우징", lower_ring, housing)
    for flat in specs.MOTOR_FLATS:
        coupler = turntable.coupler(flat).shape.translate((0, 0, specs.COUPLER_BOTTOM))
        clearance(f"D컷 {flat:.1f} 커플러와 모터 출력축", coupler, shaft)
        clearance(f"D컷 {flat:.1f} 커플러와 하우징", coupler, housing)
        for x in (-specs.MOTOR_EAR_PITCH / 2, specs.MOTOR_EAR_PITCH / 2):
            bolt = cylinder(4, specs.M4_BOLT, x=x, y=-specs.MOTOR_OFFSET, z=specs.MOTOR_FACE - 1)
            nut = (hex_prism(*specs.M4_NYLOCK, specs.MOTOR_FACE + 4.5)
                   - cylinder(4, specs.M4_NYLOCK[1] + 0.2, z=specs.MOTOR_FACE + 4.4))
            nut = nut.translate((x, -specs.MOTOR_OFFSET, 0))
            clearance(f"D컷 {flat:.1f} 커플러와 모터 M4×{specs.M4_BOLT} (x={x:+.1f})", coupler, bolt)
            clearance(f"D컷 {flat:.1f} 커플러와 모터 M4 나일론 너트 (x={x:+.1f})", coupler, nut)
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
    flip_shape = conveyor.flip(0).shape
    height("뒤집기 받침 끝", flip_shape.bounding_box().max.Z, specs.FLIP_FAR_Z)
    for x in (-82, 82):
        for y in ((specs.FLIP_MOVED_M4[1], 93) if x < 0 else (-13, 93)):
            # 와셔 없음(끝 Z13.0)이 위쪽 간섭에 가장 보수적이다.
            flip_bolt = cylinder(4, specs.M4_BOLT, x=x, y=y, z=-specs.BASE_BOARD_THICKNESS)
            flip_nut = (hex_prism(*specs.M4_NYLOCK, 2).translate((x, y, 0))
                        - cylinder(4, specs.M4_NYLOCK[1] + 0.2, x, y, 1.9))
            clearance(f"뒤집기 받침과 M4×{specs.M4_BOLT} 볼트 ({x}, {y})", flip_shape, flip_bolt)
            clearance(f"뒤집기 받침과 M4 나일론 너트 ({x}, {y})", flip_shape, flip_nut)
    minimum(f"뒤집기 받침 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산",
            (-specs.BASE_BOARD_THICKNESS - specs.M4_WASHER[1] + specs.M4_BOLT) - (2 + specs.M4_NYLOCK[1]), 0.3)
    acrylic = box(70, 70, 3, z=specs.ACRYLIC_Z-3)
    inspect_housing = cameras.inspection(0).shape
    clearance("아크릴 판과 검사 카메라 하우징", acrylic, inspect_housing)
    inspect_board = box(*specs.OV5640, z=specs.LENS_Z - specs.OV5640[2])
    clearance("검사 카메라 OV5640과 하우징", inspect_board, inspect_housing)
    for x in (-36, 36):
        usb_pass = box(9.2, 17.8, 14.8, x=x, z=15.1)
        clearance(f"검사 카메라 좌우 USB 관통 홈 (x={x:+d})", usb_pass, inspect_housing)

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
    riser = cameras.mast_riser(0).shape
    tray = cameras.camera_tray(0).shape
    board = box(*specs.OV5640, y=specs.TRAY_BOARD_Y, z=3)
    minimum("기둥 상단부터 힌지 축까지", specs.MAST_HINGE_Z - specs.MAST_TOP_Z, 11)
    _, ear_outer = specs.MAST_EAR_SPAN
    hinge_bolt = axial_cylinder(4, specs.M4_BOLT, -ear_outer, 0, specs.MAST_HINGE_Z, "x")
    hinge_head = axial_cylinder(specs.M4_HEAD[0], specs.M4_HEAD[1], -ear_outer - specs.M4_HEAD[1],
                                0, specs.MAST_HINGE_Z, "x")
    hinge_washer = (axial_cylinder(specs.M4_WASHER[0], specs.M4_WASHER[1], ear_outer, 0, specs.MAST_HINGE_Z, "x")
                    - axial_cylinder(4, specs.M4_WASHER[1] + 0.2, ear_outer - 0.1, 0, specs.MAST_HINGE_Z, "x"))
    hinge_nylock = (hex_prism(*specs.M4_NYLOCK).rotate(Axis.Y, 90)
                    .translate((ear_outer + specs.M4_WASHER[1], 0, specs.MAST_HINGE_Z))
                    - axial_cylinder(4, specs.M4_NYLOCK[1] + 0.2,
                                     ear_outer + specs.M4_WASHER[1] - 0.1, 0, specs.MAST_HINGE_Z, "x"))
    for tilt in specs.TABLE_CAMERA_TILTS:
        mounted_tray, mounted_board = (cameras.on_table_hinge(shape, tilt) for shape in (tray, board))
        clearance(f"기둥과 힌지 받침 (하향 {tilt}°)", mast, mounted_tray)
        clearance(f"기둥과 OV5640 (하향 {tilt}°)", mast, mounted_board)
        clearance(f"힌지 받침과 OV5640 (하향 {tilt}°)", mounted_tray, mounted_board)
    clearance(f"기둥 포크와 M4×{specs.M4_BOLT} 힌지 볼트", mast, hinge_bolt)
    clearance("기둥 포크와 힌지 M4 머리·와셔·나일론 너트", mast, hinge_head + hinge_washer + hinge_nylock)
    nominal_tray = cameras.on_table_hinge(tray, specs.TABLE_CAMERA_TILT)
    nominal_board = cameras.on_table_hinge(board, specs.TABLE_CAMERA_TILT)
    clearance(f"힌지 너클과 M4×{specs.M4_BOLT} 힌지 볼트", nominal_tray, hinge_bolt)
    clearance("힌지 받침과 힌지 M4 머리·와셔·나일론 너트", nominal_tray, hinge_head + hinge_washer + hinge_nylock)
    clearance("OV5640과 힌지 M4 볼트·너트", nominal_board, hinge_bolt + hinge_head + hinge_washer + hinge_nylock)
    minimum(f"기둥 힌지 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산",
            specs.M4_BOLT - (2 * ear_outer + specs.M4_WASHER[1] + specs.M4_NYLOCK[1]), 0.3)

    # 높이받침(30 mm)과 기둥 바닥 플랜지(9 mm)의 위·아래 M4×25 체결 검사.
    mast_on_riser = mast.translate((0, 0, specs.MAST_RISER_HEIGHT))
    clearance("높이받침과 카메라 기둥", riser, mast_on_riser)
    slot_w, slot_h, _ = specs.MAST_RISER_NUT_SLOT
    low_slot_z, high_slot_z = specs.MAST_RISER_NUT_Z
    low_start = -(specs.BASE_BOARD_THICKNESS + specs.M4_WASHER[1])
    low_end = low_start + specs.M4_BOLT
    high_top = specs.MAST_RISER_HEIGHT + specs.MAST_FLANGE + specs.M4_WASHER[1]
    high_end = high_top - specs.M4_BOLT
    low_end_no_washer = -specs.BASE_BOARD_THICKNESS + specs.M4_BOLT
    high_end_no_washer = specs.MAST_RISER_HEIGHT + specs.MAST_FLANGE - specs.M4_BOLT
    minimum(f"높이받침 위·아래 M4×{specs.M4_BOLT} 끝 간격 (와셔 1장)", high_end - low_end, 0.5)
    minimum(f"높이받침 위·아래 M4×{specs.M4_BOLT} 끝 간격 (와셔 없음)", high_end_no_washer - low_end_no_washer, 0.5)
    minimum(f"높이받침 아래 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산", low_end - (low_slot_z + specs.M4_NYLOCK[1]), 0.3)
    minimum(f"높이받침 위 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산",
            (high_slot_z + slot_h - specs.M4_NYLOCK[1]) - high_end, 0.3)
    for x in specs.MAST_M4_X:
        sign = 1 if x > 0 else -1
        for y in specs.MAST_M4_Y:
            low_bolt = cylinder(4, specs.M4_BOLT, x=x, y=y, z=low_start)
            high_bolt = cylinder(4, specs.M4_BOLT, x=x, y=y, z=high_end)
            high_washer = cylinder(specs.M4_WASHER[0], specs.M4_WASHER[1], x=x, y=y,
                                   z=specs.MAST_RISER_HEIGHT + specs.MAST_FLANGE)
            high_head = cylinder(specs.M4_HEAD[0], specs.M4_HEAD[1], x=x, y=y, z=high_top)
            # 옆면(±X) 삽입 방향에 맞춰 맞변을 Y축에 놓는다(rotation 30°).
            low_nut = (hex_prism(*specs.M4_NYLOCK, low_slot_z).rotate(Axis.Z, 30).translate((x, y, 0))
                       - cylinder(4, specs.M4_NYLOCK[1] + 0.2, x, y, low_slot_z - 0.1))
            high_nut_z = high_slot_z + slot_h - specs.M4_NYLOCK[1]
            high_nut = (hex_prism(*specs.M4_NYLOCK, high_nut_z).rotate(Axis.Z, 30).translate((x, y, 0))
                        - cylinder(4, specs.M4_NYLOCK[1] + 0.2, x, y, high_nut_z - 0.1))
            clearance(f"높이받침 아래 M4×{specs.M4_BOLT} ({x}, {y})", riser, low_bolt)
            clearance(f"높이받침 아래 M4 나일론 너트 ({x}, {y})", riser, low_nut)
            clearance(f"높이받침 위 M4×{specs.M4_BOLT} ({x}, {y})", riser, high_bolt)
            clearance(f"높이받침 위 M4 나일론 너트 ({x}, {y})", riser, high_nut)
            clearance(f"기둥 플랜지 위 M4×{specs.M4_BOLT} ({x}, {y})", mast_on_riser,
                      high_bolt + high_washer + high_head)
            clearance(f"높이받침 위·아래 M4×{specs.M4_BOLT} 비접촉 ({x}, {y})", low_bolt, high_bolt)
            # 나일론 너트를 ±X 바깥면에서 안쪽으로 밀어 넣는 경로.
            outer_x = sign * (specs.MAST_FOOTPRINT[0] / 2)
            for tag, z0 in (("아래", low_slot_z), ("위", high_nut_z)):
                slide = box(abs(outer_x - x), specs.M4_NYLOCK[0], specs.M4_NYLOCK[1],
                            x=(x + outer_x) / 2, y=y, z=z0)
                clearance(f"높이받침 {tag} M4 나일론 너트 옆면 삽입 경로 ({x}, {y})", riser, slide)

    def on_assist(shape):
        return shape.rotate(Axis.X, -specs.ASSIST_ANGLE).translate(specs.ASSIST_SHIFT)

    assist = cameras.assist(0).shape
    assist_pcb = on_assist(box(32, 32, 6, z=4))
    clearance("보조 카메라 PCB와 브래킷", assist_pcb, assist)
    for x in (-14, 14):
        for y in (-14, 14):
            # PCB 바깥면에 닿는 Ø6 와셔·너트의 작업 여유.
            access = cylinder(6, 4, x=x, y=y, z=10)
            clearance(f"보조 카메라 M2.5 체결 여유 ({x}, {y})", on_assist(access), assist)
    for x in (-12.5, 12.5):
        # 32×32 기판 바깥 케이블타이 구멍(4×2 mm)을 통과하는 타이(폭 3.6, 두께 1.3) 경로.
        tie = (box(3.6, 35.9, 1.3, x=x, z=-1.3)
               + box(3.6, 35.9, 1.3, x=x, z=10.0)
               + box(3.6, 1.3, 12.6, x=x, y=-17.3, z=-1.3)
               + box(3.6, 1.3, 12.6, x=x, y=17.3, z=-1.3))
        clearance(f"보조 카메라 케이블타이 경로와 브래킷 (x={x:+.1f})", on_assist(tie), assist)
        clearance(f"보조 카메라 케이블타이 경로와 PCB (x={x:+.1f})", on_assist(tie), assist_pcb)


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

    platter_hub = platter & cylinder(27, 40, z=specs.TABLE_BOTTOM - 20)
    stack_bounds = [shape.bounding_box() for _, shape in stack] + [platter_hub.bounding_box()]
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


def _home_sensor_parts(sensor_z):
    """ONE022 기판·광센서·납땜·커넥터·케이블타이 명목 모형(턴테이블 중심 좌표)."""
    sensor_y = specs.SENSOR_Y
    pcb_len, pcb_w, pcb_t = specs.SENSOR_PCB
    pcb_cx = specs.SENSOR_PCB_CENTER_X
    pcb_right = pcb_cx + pcb_len / 2
    pcb_left = pcb_cx - pcb_len / 2
    opt_x = pcb_right - specs.SENSOR_OPT_OFFSET
    pcb_bottom = sensor_z + specs.SENSOR_PCB_Z
    pcb_top = pcb_bottom + pcb_t
    pcb = box(pcb_len, pcb_w, pcb_t, x=pcb_cx, y=sensor_y, z=pcb_bottom)
    gate_w, gate_d, gate_h = specs.SENSOR_GATE
    gate_floor = specs.SENSOR_GATE_FLOOR
    slot_open = box(gate_w, specs.SENSOR_SLOT_WIDTH, gate_h - gate_floor,
                    x=opt_x, y=sensor_y, z=pcb_top + gate_floor)
    gate = (box(gate_w, gate_d, gate_h, x=opt_x, y=sensor_y, z=pcb_top)
            - box(gate_w + 0.2, specs.SENSOR_SLOT_WIDTH, gate_h - gate_floor + 0.1,
                  x=opt_x, y=sensor_y, z=pcb_top + gate_floor))
    # 납땜 돌기(기판 밑 1.8 mm): 광센서 다리(끝에서 2.6·5.1 mm, 폭 ±5.4)와 헤더 핀(끝에서 30.4 mm).
    solder = (box(4.2, 12.2, 1.8, x=pcb_right - 3.85, y=sensor_y, z=pcb_bottom - 1.8)
              + box(2.0, 10.6, 1.8, x=pcb_right - 30.4, y=sensor_y, z=pcb_bottom - 1.8))
    # 기판 위 SMD 부품(높이 1.8 mm, 광센서 몸통 바깥 구간).
    smd_len = max(1.0, (opt_x - gate_w / 2 - 0.1) - pcb_left)
    smd = box(smd_len, pcb_w - 1.0, 1.8, x=pcb_left + smd_len / 2, y=sensor_y, z=pcb_top)
    # 핀 헤더와 커넥터(기판 −X 끝에서 16 mm, 10×3 단면 기판 위).
    connector = box(16, 10, 3, x=pcb_left - 8, y=sensor_y, z=pcb_top)
    # 케이블타이 2개(기판 위 부품 1.8 + 타이 1.3 mm, 받침 밑 1.3 mm, 구멍 y ±(7.25~9.45) 관통).
    tie_top = pcb_top + 1.8 + 1.3
    tie_bottom = sensor_z - 1.3
    ties = None
    for tx in specs.SENSOR_TIE_X:
        loop = (box(3.6, 17.5, 1.3, x=tx, y=sensor_y, z=tie_bottom)
                + box(3.6, 17.5, 1.3, x=tx, y=sensor_y, z=pcb_top + 1.8)
                + box(3.6, 1.3, tie_top - tie_bottom, x=tx, y=sensor_y - 8.1, z=tie_bottom)
                + box(3.6, 1.3, tie_top - tie_bottom, x=tx, y=sensor_y + 8.1, z=tie_bottom))
        ties = loop if ties is None else ties + loop
    return {
        "pcb": pcb, "gate": gate, "slot": slot_open, "solder": solder,
        "smd": smd, "connector": connector, "ties": ties,
        "opt_x": opt_x, "pcb_top": pcb_top, "slot_floor": pcb_top + gate_floor,
    }


def _check_home_sensor(clearance, height, minimum, housing, platter):
    sensor_y = specs.SENSOR_Y
    mount_z = specs.SENSOR_Z + specs.SENSOR_MOUNT_Z
    bracket_front_y = sensor_y + 9.5
    bolt_start_y = bracket_front_y - specs.M4_WASHER[1]
    head_d, head_h = specs.M4_HEAD
    washer_d, washer_t = specs.M4_WASHER
    pocket_y = specs.SENSOR_NUT_POCKET_Y
    mast_y, _, _ = specs.table_camera_position(specs.MAST_RISER_HEIGHT)
    mast_in_table = cameras.mast(0).shape.translate((0, mast_y - specs.TABLE_CENTER_Y, specs.MAST_RISER_HEIGHT))
    riser_in_table = cameras.mast_riser(0).shape.translate((0, mast_y - specs.TABLE_CENTER_Y, 0))

    def bore_sweep(inner, outer, base, top):
        return cylinder(2 * outer, top - base, z=base) - cylinder(
            2 * inner, top - base + 0.2, z=base - 0.1)

    inner = specs.FLAG_RADIUS - specs.FLAG_THICKNESS / 2
    outer = specs.FLAG_RADIUS + specs.FLAG_THICKNESS / 2
    root_inner = specs.FLAG_RADIUS - specs.FLAG_ROOT_THICKNESS / 2
    root_outer = specs.FLAG_RADIUS + specs.FLAG_ROOT_THICKNESS / 2
    blade_sweep = bore_sweep(inner, outer, specs.FLAG_BOTTOM_Z, specs.FLAG_ROOT_Z)
    root_sweep = bore_sweep(root_inner, root_outer, specs.FLAG_ROOT_Z, specs.TABLE_BOTTOM)
    full_blade_sweep = blade_sweep + root_sweep
    clearance("감지편 날·뿌리 한 바퀴와 하우징", full_blade_sweep, housing)

    # 센서 받침 고정 M4×25 볼트(앞에서 삽입), 뒷면 나일론 너트, 3 mm 육각렌치 경로, 기둥 비접촉.
    front_hardware = None
    bolts_all = None
    wrenches = []
    for x in specs.SENSOR_MOUNT_X:
        shank = axial_cylinder(4, specs.M4_BOLT, x, bolt_start_y, mount_z, "y")
        shank_nowasher = axial_cylinder(4, specs.M4_BOLT, x, bracket_front_y, mount_z, "y")
        washer = (axial_cylinder(washer_d, washer_t, x, bolt_start_y, mount_z, "y")
                  - axial_cylinder(4, washer_t + 0.2, x, bolt_start_y - 0.1, mount_z, "y"))
        head = axial_cylinder(head_d, head_h, x, bolt_start_y - head_h, mount_z, "y")
        nylock = (hex_prism(*specs.M4_NYLOCK).rotate(Axis.X, -90).translate((x, pocket_y, mount_z))
                  - axial_cylinder(4, specs.M4_NYLOCK[1] + 0.2, x, pocket_y - 0.1, mount_z, "y"))
        nut_insert = hex_prism(specs.M4_NYLOCK[0], 20, 0).rotate(Axis.X, -90).translate((x, pocket_y, mount_z))
        # 3 mm 육각렌치 짧은 팔(20 mm, 외접 지름 3.46 mm → Ø3.6 포락체).
        hex_key = axial_cylinder(3.6, 20, x, bolt_start_y - head_h - 20, mount_z, "y")
        wrenches.append((x, hex_key))
        clearance(f"하우징과 센서 M4×{specs.M4_BOLT} 볼트 (x={x:+d})", housing, shank)
        clearance(f"하우징 뒷면 육각 홈과 센서 M4 나일론 너트 (x={x:+d})", housing, nylock)
        clearance(f"하우징 뒷면 센서 나일론 너트 삽입 경로 (x={x:+d})", housing, nut_insert)
        clearance(f"하우징과 센서 M4 3 mm 육각렌치 경로 (x={x:+d})", housing, hex_key)
        clearance(f"감지편 날·뿌리 한 바퀴와 센서 M4 머리·와셔 (x={x:+d})", full_blade_sweep, head + washer)
        clearance(f"회전 상판과 센서 M4 볼트·너트 (x={x:+d})", platter, shank + head + washer + nylock)
        clearance(f"센서 M4×{specs.M4_BOLT} 볼트 끝(와셔 없음)과 카메라 기둥 (x={x:+d})", shank_nowasher, mast_in_table)
        clearance(f"센서 M4×{specs.M4_BOLT} 볼트 끝(와셔 없음)과 카메라 높이받침 (x={x:+d})", shank_nowasher, riser_in_table)
        hw = head + washer
        front_hardware = hw if front_hardware is None else front_hardware + hw
        one = shank + hw + nylock
        bolts_all = one if bolts_all is None else bolts_all + one
    minimum(f"센서 받침 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산",
            (bolt_start_y + specs.M4_BOLT) - (pocket_y + specs.M4_NYLOCK[1]), 0.3)

    # 하우징 바닥 볼트 (-54, 61) 위쪽 렌치 통로(Ø12).
    floor_wrench = cylinder(12, 75, x=-54, y=61, z=5)
    clearance("하우징 바닥 볼트 (-54, 61) 위 렌치 통로와 하우징", floor_wrench, housing)

    base_bracket = turntable.sensor(0).shape
    gate_w = specs.SENSOR_GATE[0]
    for dz in (-specs.SENSOR_SLOT_TRAVEL, 0.0, specs.SENSOR_SLOT_TRAVEL):
        z_now = specs.SENSOR_Z + dz
        tag = f"받침 높이 {dz:+.0f} mm"
        bracket = base_bracket.translate((0, sensor_y, z_now))
        parts = _home_sensor_parts(z_now)
        fixed = [
            ("하우징", housing), ("센서 받침", bracket), ("ONE022 기판", parts["pcb"]),
            ("ONE022 센서 다리", parts["gate"]), ("납땜 돌기", parts["solder"]),
            ("기판 위 SMD", parts["smd"]), ("헤더·커넥터", parts["connector"]), ("케이블타이", parts["ties"]),
        ]
        for (label, shape), (other_label, other_shape) in combinations(fixed, 2):
            clearance(f"{tag} {label}와 {other_label}", shape, other_shape)
        for label, shape in fixed[1:]:
            clearance(f"{tag} 회전 상판과 {label}", platter, shape)
            clearance(f"{tag} 감지편 날·뿌리 한 바퀴와 {label}", full_blade_sweep, shape)
        clearance(f"{tag} 센서 받침과 M4×{specs.M4_BOLT} 볼트·머리·와셔", bracket, bolts_all)
        for label in ("pcb", "gate", "smd", "connector", "ties"):
            clearance(f"{tag} 센서 M4 머리·와셔와 {label}", front_hardware, parts[label])
        for x, hex_key in wrenches:
            for label, shape in fixed[1:]:
                clearance(f"{tag} 센서 3 mm 육각렌치 (x={x:+d})와 {label}", hex_key, shape)
        clearance(f"{tag} 바닥 볼트 (-54, 61) 렌치 통로와 헤더·커넥터", floor_wrench, parts["connector"])
        clearance(f"{tag} 바닥 볼트 (-54, 61) 렌치 통로와 센서 받침", floor_wrench, bracket)

        inserted = parts["slot"] & platter
        depth = inserted.bounding_box().size.Z if inserted else 0.0
        min_depth = 2.6 if dz < 0 else 4.6
        minimum(f"{tag} 광학 슬롯 내부 감지편 삽입 깊이", depth, min_depth)
        min_floor_gap = 0.4 if dz > 0 else 1.0
        minimum(f"{tag} 광학 슬롯 바닥 막대와 감지편 끝 여유",
                specs.FLAG_BOTTOM_Z - parts["slot_floor"], min_floor_gap)
        minimum(f"{tag} 상판 바닥과 센서 받침·광센서 상단 간격",
                specs.TABLE_BOTTOM - max(bracket.bounding_box().max.Z, parts["gate"].bounding_box().max.Z), 1.5)

        if dz == 0.0:
            # 받침에 기판을 단 채 위에서 내려 끼우고 뺄 수 있는지 수직 포락체로 확인한다.
            for label, shape in fixed[1:]:
                bb = shape.bounding_box()
                sweep_up = box(bb.size.X, bb.size.Y, specs.TABLE_BOTTOM - bb.min.Z,
                               x=(bb.min.X + bb.max.X) / 2, y=(bb.min.Y + bb.max.Y) / 2, z=bb.min.Z)
                clearance(f"센서 조립체 위쪽 삽입·분리 경로({label})와 하우징", sweep_up, housing)
            opt_x = parts["opt_x"]
            x_far = max(abs(opt_x - gate_w / 2), abs(opt_x + gate_w / 2))
            x_near = 0.0 if (opt_x - gate_w / 2) <= 0 <= (opt_x + gate_w / 2) else min(
                abs(opt_x - gate_w / 2), abs(opt_x + gate_w / 2))
            slot_bb = parts["slot"].bounding_box()
            side_gap = min(sqrt(max(0.0, inner**2 - x_far**2)) - slot_bb.min.Y,
                           slot_bb.max.Y - sqrt(max(0.0, outer**2 - x_near**2)))
            height("ONE022 슬롯과 감지편의 중심 반경", (inner + outer) / 2, sensor_y)
            minimum("감지편 좌우 중 작은 슬롯 여유", side_gap, 1.2)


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
        floor = specs.CRADLE_BOLT_FLOOR
        for bx in (-40, 40):
            bolt = cylinder(4, specs.M4_BOLT, x=bx, y=0, z=floor + specs.M4_WASHER[1] - specs.M4_BOLT)
            washer = cylinder(specs.M4_WASHER[0], specs.M4_WASHER[1], x=bx, y=0, z=floor)
            head = cylinder(specs.M4_HEAD[0], specs.M4_HEAD[1], x=bx, y=0, z=floor + specs.M4_WASHER[1])
            clearance(f"{lift} mm 크래들과 M4×{specs.M4_BOLT} 볼트·와셔·머리 (x={bx:+d})",
                      cradle, bolt + washer + head)
            clearance(f"{lift} mm 크래들 M4×{specs.M4_BOLT} 머리와 벨트 프레임 (x={bx:+d})", frame, head)
        minimum(f"{lift} mm 크래들 M4×{specs.M4_BOLT} 머리 위 프레임 여유",
                lift - (floor + specs.M4_WASHER[1] + specs.M4_HEAD[1]), 1.0)
    minimum(f"크래들 M4×{specs.M4_BOLT} 나일론 너트 밖 나사산",
            specs.M4_BOLT - (specs.CRADLE_BOLT_FLOOR + specs.BASE_BOARD_THICKNESS
                             + 2 * specs.M4_WASHER[1] + specs.M4_NYLOCK[1]), 0.3)
    # 낮은 쪽 날개가 끝에서 34 mm부터 나온다는 보수적 가정으로 38 mm 받침과 겹쳐 본다.
    depth, lift = specs.CRADLE_DEPTH[1], specs.CRADLE_LIFT[1]
    start = 34
    flange = box(2 * (edge + specs.FRAME_FLANGE_REACH), depth - start, 4,
                 y=start / 2, z=lift)
    clearance("낮은 쪽 크래들과 아래 날개", conveyor.cradle(lift).shape, flange)
    minimum("낮은 쪽 크래들 날개 바깥쪽 여유",
            specs.CRADLE_INNER_WIDTH / 2 - edge - specs.FRAME_FLANGE_REACH, 1)


def layout_parts(upstream_lift, *, arm1=None, arm2=None, flip=None):
    """설치품을 책상 원점에 놓는다. 교체품과 게이지는 설치품에 포함하지 않는다."""
    half = specs.FRAME_LENGTH / 2
    arm1 = arms.arm(True).shape if arm1 is None else arm1
    arm2 = arms.arm(False).shape if arm2 is None else arm2
    flip = conveyor.flip(0).shape if flip is None else flip
    stack_height = specs.MAST_RISER_HEIGHT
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
        "홈 센서 PCB": box(*specs.SENSOR_PCB, x=specs.SENSOR_PCB_CENTER_X,
                            y=table_y + specs.SENSOR_Y, z=specs.SENSOR_Z + specs.SENSOR_PCB_Z),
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
    parts["기둥 높이받침"] = cameras.mast_riser(0).shape.translate((0, mast_y, 0))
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
    """크래들 양방향의 모든 설치품 쌍 및 받침 위치 오차."""
    results = []

    def check(label, first, second, parts):
        volume = _overlap_volume(parts[first], parts[second])
        results.append({"check": f"{label} {first} × {second}",
                        "intersection_mm3": volume, "passed": volume < 0.02})

    for upstream in specs.CRADLE_LIFT:
        parts = layout_parts(upstream, arm1=arm1, arm2=arm2, flip=flip)
        label = f"배치 상류 {upstream} mm"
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
