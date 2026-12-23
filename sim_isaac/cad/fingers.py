"""공식 mm 출력 메시에서 보존 구역과 손끝을 분리한다."""

from hashlib import sha256

from .specs import INVERTED, SIDE, Part

REVISION = "141aea7bcac2744d92998e30268c413202a56f96"
SOURCE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{REVISION}/STL/SO101/Individual"
ORIGINALS = {
    "fixed": ("Wrist_Roll_Follower_SO101.stl",
              "3f47a4b889b95a4c71046bda9ddfc9399d96d80a57ad7fc079700e240323a302"),
    "moving": ("Moving_Jaw_SO101.stl",
               "403763bbab8656cc7ce5ea6374741d0860bd19426b5b4b0041de3a2c1275f90b"),
}
FINGER_TRIM = 18
FIXED_INNER_X = -7.9
FIXED_THICKNESS = 5
FIXED_TOP_Z = 1  # 변경하지 않는 공식 고정 손가락의 설치 좌표 상단


def source_mesh(key, directory):
    import numpy as np
    import trimesh

    basename, digest = ORIGINALS[key]
    path = directory / basename
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"공식 출력 STL 해시 불일치 {basename}")
    mesh = trimesh.load_mesh(path)
    if not mesh.is_volume or not 40 < mesh.extents.max() < 130:
        raise ValueError(f"공식 출력 STL의 닫힌 부피 또는 mm 치수 불일치 {basename}")
    if key == "fixed":
        # 공식 URDF visual origin. STL 좌표만 출력용(mm)에서 변환한다.
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
        mesh.apply_translation([0, -0.218214, 0.949706])
    return mesh


def half_space(axis, value, positive):
    import trimesh

    extents = [400.0] * 3
    extents[axis] = 200
    center = [0.0] * 3
    center[axis] = value + (100 if positive else -100)
    cutter = trimesh.creation.box(extents)
    cutter.apply_translation(center)
    return cutter


def crop(mesh, axis, value, positive=True):
    import trimesh

    return trimesh.boolean.intersection([mesh, half_space(axis, value, positive)], engine="manifold")


def fixed_tip(z_tip):
    # 손목 쪽의 넓은 연결부에서 5 mm 접촉 판으로 이어지는 두 단면.
    import trimesh

    vertices = []
    sections = (
        (-47, -26, -15.5, 7.5),
        (-61, FIXED_INNER_X - FIXED_THICKNESS, FIXED_INNER_X, 7.0),
        (z_tip, FIXED_INNER_X - FIXED_THICKNESS, FIXED_INNER_X, 5.5),
    )
    for z, lo, hi, half in sections:
        vertices.extend(((lo, -half-0.218214, z), (hi, -half-0.218214, z),
                         (hi, half-0.218214, z), (lo, half-0.218214, z)))
    faces = [(0, 1, 2), (0, 2, 3), (8, 10, 9), (8, 11, 10)]
    for first in (0, 4):
        for corner in range(4):
            a, b = first + corner, first + (corner + 1) % 4
            faces.extend(((a, a+4, b+4), (a, b+4, b)))
    return trimesh.Trimesh(vertices=vertices, faces=faces)


def modify(key, directory):
    import trimesh

    original = source_mesh(key, directory)
    if key == "fixed":
        axis, boundary = 2, -48
        cut = crop(original, axis, -48.9)
        proposed = trimesh.boolean.union([cut, fixed_tip(original.bounds[0, axis] + FINGER_TRIM)],
                                         engine="manifold")
    else:
        axis, boundary = 1, -30
        proposed = crop(original, axis, original.bounds[0, axis] + FINGER_TRIM)
    protected_original = crop(original, axis, boundary)
    protected_proposed = crop(proposed, axis, boundary)
    diff = sum(abs(trimesh.boolean.difference([a, b], engine="manifold").volume)
               for a, b in ((protected_original, protected_proposed), (protected_proposed, protected_original)))
    # manifold3d 입력은 단정밀도다. 수치 오차를 초과한 보존 구간 변경은 거부한다.
    if not proposed.is_volume or diff > 0.05:
        raise ValueError(f"{key} STL 불리언 검증 실패. 보호 부피 차이 {diff:.6f} mm³")
    return original, proposed, {"axis": "xyz"[axis], "boundary_mm": boundary,
                                "protected_difference_mm3": diff,
                                "trim_mm": float(proposed.bounds[0, axis] - original.bounds[0, axis])}


FINGER_PARTS = {
    "fixed": Part("03", "fixed", "SO101_고정손가락_18mm단축", (65.2, 52, 87.425),
                  qty=2, fill=50, orientation=INVERTED, small=True, step=False, supports=True),
    "moving": Part("03", "moving", "SO101_움직이는턱_18mm단축", (20.299, 73.989, 48),
                   qty=2, fill=50, orientation=SIDE, small=True, step=False, supports=True),
}


def inspect_candidate(key, path):
    from .geometry import Wall
    from .verify_parts import audit, audit_walls, load_stl

    result = audit(FINGER_PARTS[key], path)
    if key == "fixed":
        # X축 180°와 Z0 정렬을 적용한 기준 단면이다.
        result["finger_tip_wall"] = audit_walls(load_stl(path), [
            Wall("고정 손가락", (-12.9, 0.218214, FIXED_TOP_Z + 75),
                 (-7.9, 0.218214, FIXED_TOP_Z + 75), 5),
        ])
        if not all(section["pass"] for section in result["finger_tip_wall"]):
            result["failures"].append("고정 손가락 5 mm 기준 단면")
            result["passed"] = False
    return result
