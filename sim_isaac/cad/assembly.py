"""명목 치수의 고정 간섭과 축 방향 누적 치수 확인."""

from .specs import (ACRYLIC_Z, ARM_AXES_X, ARM_AXES_Y, ARM_Z, BEARING_CENTERS, BELT_Z, CRADLE_LIFT, FLIP_FAR_Z,
                    MOTOR_D_DEPTH, MOTOR_FACE, MOTOR_FLATS, MOTOR_OFFSET, TABLE_BOTTOM,
                    TABLE_CENTER_Y, TABLE_HOUSING_LIMIT, TABLE_Z)


def verify_assembly():
    from build123d import Axis

    from . import arms, cameras, conveyor, turntable
    from .geometry import box, cylinder, double_d

    results = []

    def clearance(name, first, second):
        overlap = first & second
        volume = 0 if not overlap else overlap.volume
        results.append({"check": name, "intersection_mm3": volume, "passed": volume < 0.02})

    def height(name, actual, expected):
        results.append({"check": name, "actual_mm": actual, "expected_mm": expected,
                        "passed": abs(actual - expected) <= 0.02})

    housing = turntable.housing(0).shape
    upper_ring = turntable.ring(22.15).shape.translate((0, 0, BEARING_CENTERS[1] - 5.5))
    lower_ring = turntable.ring(22.15).shape.rotate(Axis.X, 180).translate(
        (0, 0, BEARING_CENTERS[0] + 5.5))
    platter = turntable.platter(0).shape.translate((0, 0, TABLE_BOTTOM))
    # 사진 기준에서 잠정 채택한 모터 몸통·축 명목 치수.
    motor_body = cylinder(28, 19, y=-MOTOR_OFFSET, z=MOTOR_FACE-19)
    motor_boss = cylinder(9, 1.5, z=MOTOR_FACE)
    shaft = double_d(3.0, 10 - 1.5, z=MOTOR_FACE+1.5, diameter=5.0)
    coupler_bottom = MOTOR_FACE + 10 + 1 - MOTOR_D_DEPTH
    clearance("28BYJ-48 몸통과 하우징", housing, motor_body)
    clearance("28BYJ-48 편심 돌출부와 하우징", housing, motor_boss)
    clearance("28BYJ-48 출력축과 하우징", housing, shaft)
    clearance("회전 상판과 하우징", platter, housing)
    clearance("위 링의 파일럿과 하우징", upper_ring, housing)
    clearance("아래 링의 파일럿과 하우징", lower_ring, housing)
    for flat in MOTOR_FLATS:
        coupler = turntable.coupler(flat).shape.translate((0, 0, coupler_bottom))
        clearance(f"D컷 {flat:.1f} 커플러와 모터 출력축", coupler, shaft)
        clearance(f"D컷 {flat:.1f} 커플러와 하우징", coupler, housing)
    height("D컷 축 끝 간극", coupler_bottom + MOTOR_D_DEPTH - (MOTOR_FACE + 10), 1)
    height("턴테이블 상판", platter.bounding_box().max.Z, TABLE_Z)
    height("하우징과 상판 사이 틈 확보", min(TABLE_HOUSING_LIMIT, housing.bounding_box().max.Z),
           housing.bounding_box().max.Z)
    for original, lift in zip((58, 35), CRADLE_LIFT):
        cradle = conveyor.cradle(lift).shape
        frame = box(100, 24, 8, z=lift)
        clearance(f"{lift} mm 크래들과 벨트 프레임", cradle, frame)
        height(f"{lift} mm 크래들 설치 시 벨트 윗면", original + lift, BELT_Z)
    for label, white, x in zip(("Arm 1", "Arm 2"), (True, False), ARM_AXES_X):
        y = ARM_AXES_Y - TABLE_CENTER_Y
        stand = arms.arm(white).shape.translate((x, y, 0))
        clearance(f"{label} 받침과 턴테이블 하우징", stand, housing)
        clearance(f"{label} 받침과 턴테이블 회전판", stand, platter)
        results.append({"check": f"{label} 착좌면", "expected_mm": ARM_Z,
                        "passed": bool(stand.is_inside((x, y, ARM_Z - 0.01)) and
                                       not stand.is_inside((x, y, ARM_Z + 0.01)))})
    height("뒤집기 받침 끝", conveyor.flip(0).shape.bounding_box().max.Z, FLIP_FAR_Z)
    acrylic = box(70, 70, 3, z=ACRYLIC_Z-3)
    clearance("아크릴 판과 검사 카메라 하우징", acrylic, cameras.inspection(0).shape)
    return results
