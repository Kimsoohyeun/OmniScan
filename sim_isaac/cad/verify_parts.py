"""내보낸 STL·STEP 검사. 형상의 주요 벽은 지정 단면에서 실측한다."""

import argparse
import json
from pathlib import Path

from .specs import PARTS, PRINT_ANGLES

STL_LINEAR_TOLERANCE = 0.025
STL_ANGULAR_TOLERANCE = 0.09
DIMENSION_TOLERANCE = 0.2
VOLUME_FRACTION_LIMIT = 0.01
BUILD_VOLUME = (220, 220, 250)


def load_stl(path):
    import trimesh

    return trimesh.load_mesh(path)


def print_transform(bounds, part):
    import numpy as np
    import trimesh

    angle = np.deg2rad(PRINT_ANGLES[part.orientation])
    transform = trimesh.transformations.rotation_matrix(angle, [1, 0, 0]).round()
    # 90° 단위 회전에서는 설치 좌표의 한 축이 출력 Z축에 대응한다.
    transform[2, 3] = -(bounds @ transform[2, :3]).min()
    return transform


def bed_contact(mesh):
    bottom = ((abs(mesh.triangles[:, :, 2]) < 0.025).all(axis=1)
              & (mesh.face_normals[:, 2] < -0.99))
    return bottom, float(mesh.area_faces[bottom].sum())


def mesh_metrics(mesh, part):
    import numpy as np

    bottom, contact = bed_contact(mesh)
    overhang = (mesh.face_normals[:, 2] < -np.sqrt(0.5) - 1e-6) & ~bottom
    components = mesh.split(only_watertight=False)
    rotation = print_transform(mesh.bounds, part)[:3, :3]
    dimensions = (abs(rotation.T) @ mesh.extents).tolist()
    return {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "connected_components": len(components),
        "material_components": sum(bool(component.volume > 0) for component in components),
        "volume_mm3": float(mesh.volume),
        "bounds_mm": dimensions,
        "max_dimension_error_mm": max(abs(actual - expected)
                                      for actual, expected in zip(dimensions, part.bounds)),
        "print_bounds_mm": mesh.extents.tolist(),
        "print_min_z_mm": float(mesh.bounds[0, 2]),
        "overhang_45_area_fraction": float(mesh.area_faces[overhang].sum() / mesh.area),
        "bed_contact_mm2": contact,
    }


def audit_holes(mesh, holes):
    """홀의 중간과 양 끝에서 원통 중심과 양쪽 곡면을 검사한다."""
    import numpy as np

    checks = []
    for hole in holes:
        start, end = np.asarray(hole.start, dtype=float), np.asarray(hole.end, dtype=float)
        axis = end - start
        axis /= np.linalg.norm(axis)
        if hole.open_side:
            ray = np.cross(axis, np.eye(3)["xyz".index(hole.open_side)])
            ray /= np.linalg.norm(ray)
            directions = np.array([ray, -ray])
        else:
            cross = np.eye(3)[np.argmin(abs(axis))]
            u = np.cross(axis, cross)
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            angles = np.arange(8) * np.pi / 4
            directions = np.cos(angles[:, None]) * u + np.sin(angles[:, None]) * v
        stations = start + np.array([0.15, 0.5, 0.85])[:, None] * (end - start)
        radius = hole.diameter / 2
        inside = (stations[:, None] + directions * (radius - 0.09)).reshape(-1, 3)
        outside = (stations[:, None] + directions * (radius + 0.09)).reshape(-1, 3)
        checks.append({
            "diameter_mm": hole.diameter,
            "axis_start_mm": hole.start,
            "pass": bool(hole.diameter >= 2.5 and not mesh.contains(inside).any()
                         and mesh.contains(outside).all()),
        })
    return checks


def audit_walls(mesh, walls):
    """재료 구간의 두 경계가 실제 메시와 만나는 위치에서 두께를 잰다."""
    import numpy as np

    checks = []
    for wall in walls:
        start, end = np.asarray(wall.start, dtype=float), np.asarray(wall.end, dtype=float)
        axis = end - start
        axis /= np.linalg.norm(axis)
        mid = (start + end) / 2
        origin = mid - axis * 500
        hits, _, _ = mesh.ray.intersects_location([origin], [axis])
        offsets = ((hits - mid) @ axis) if len(hits) else np.array([])
        before, after = offsets[offsets < 0], offsets[offsets > 0]
        thickness = float(after.min() - before.max()) if len(before) and len(after) else 0.0
        occupied = bool(mesh.contains([mid])[0]) if thickness else False
        checks.append({"section": wall.name, "minimum_mm": wall.minimum, "measured_mm": thickness,
                       "pass": occupied and thickness >= wall.minimum - 0.035})
    return checks


def audit(part, stl, step=None, model=None):
    import numpy as np

    mesh = load_stl(stl)
    metrics = mesh_metrics(mesh, part)
    failures = []
    for field in ("watertight", "winding_consistent"):
        if not metrics[field]:
            failures.append(field)
    if metrics["connected_components"] != 1 or metrics["volume_mm3"] <= 0:
        failures.append("단일 양의 부피 메시")
    if metrics["max_dimension_error_mm"] > DIMENSION_TOLERANCE:
        failures.append("STL 바운딩박스")
    if abs(metrics["print_min_z_mm"]) > 1e-5:
        failures.append("STL 출력 바닥 Z0")
    if any(size > limit + 0.001 for size, limit in zip(metrics["print_bounds_mm"], BUILD_VOLUME)):
        failures.append("출력 장비 크기")
    if metrics["bed_contact_mm2"] + 0.05 < 300 and not part.small:
        failures.append("바닥 접촉 면적")
    if part.step:
        import trimesh
        from build123d import import_step

        solid = import_step(step)
        # 독립 재로드, 형상의 유효성 및 같은 허용 오차로 재메싱한 표면 비교.
        exact_size = tuple(solid.bounding_box().size)
        vertices, triangles = solid.tessellate(STL_LINEAR_TOLERANCE, STL_ANGULAR_TOLERANCE)
        step_mesh = trimesh.Trimesh(np.asarray([tuple(vertex) for vertex in vertices]), triangles)
        transform = print_transform(step_mesh.bounds, part)
        step_metrics = mesh_metrics(step_mesh.copy().apply_transform(transform), part)
        installed_stl = mesh.copy().apply_transform(np.linalg.inv(transform))
        ratio = abs(solid.volume - mesh.volume) / solid.volume if solid.volume > 0 else float("inf")
        metrics.update(step_volume_mm3=solid.volume, volume_difference_fraction=ratio,
                       step_bounds_mm=exact_size, step_mesh=step_metrics)
        if (not solid.is_valid or len(solid.solids()) != 1 or
                not step_metrics["watertight"] or not step_metrics["winding_consistent"] or
                step_metrics["connected_components"] != 1 or step_metrics["volume_mm3"] <= 0):
            failures.append("STEP 단일 폐솔리드")
        if max(abs(actual - expected) for actual, expected in zip(exact_size, part.bounds)) > DIMENSION_TOLERANCE:
            failures.append("STEP 바운딩박스")
        if ratio > VOLUME_FRACTION_LIMIT:
            failures.append("STL·STEP 부피 차이")
        for label, derived_mesh in (("stl", installed_stl), ("step", step_mesh)):
            metrics[f"{label}_holes"] = audit_holes(derived_mesh, model.holes)
            metrics[f"{label}_walls"] = audit_walls(derived_mesh, model.walls)
            if not all(check["pass"] for check in metrics[f"{label}_holes"]):
                failures.append(f"{label} 홀 지름")
            if not all(check["pass"] for check in metrics[f"{label}_walls"]):
                failures.append(f"{label} 기준 단면 두께")
    return {"part": part.stem, "passed": not failures, "failures": failures, **metrics}


def main():
    from build123d import import_step

    from .assembly import verify_assembly
    from .fingers import FINGER_PARTS, inspect_candidate, modify
    from .models import build
    from .order import ZIP_FILENAME, part_path, verify_order

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path, help="원본 대비 손가락의 불리언 검증 재실행")
    parser.add_argument("--report", type=Path, help="검증 리포트 경로")
    args = parser.parse_args()
    report, arm_stands = [], {}
    for part in PARTS:
        stl, step = (part_path(args.directory, part, suffix) for suffix in ("stl", "step"))
        report.append(audit(part, stl, step, build(part)))
        if part.key in ("arm1", "arm2"):
            arm_stands[part.key] = import_step(step)
    fingers_ordered = any(part_path(args.directory, part, "stl").exists() for part in FINGER_PARTS.values())
    for key, part in FINGER_PARTS.items():
        candidate = (part_path(args.directory, part, "stl") if fingers_ordered
                     else args.directory / "review" / part.files[0])
        if candidate.exists():
            result = inspect_candidate(key, candidate)
            if args.source is not None:
                try:
                    _, expected, comparison = modify(key, args.source)
                    expected.apply_transform(print_transform(expected.bounds, part))
                    if candidate.read_bytes() != expected.export(file_type="stl"):
                        raise ValueError("손가락 후보가 재생성한 STL과 일치하지 않음")
                    result.update(comparison)
                except (OSError, ValueError, RuntimeError) as error:
                    result["passed"] = False
                    result["failures"].append(str(error))
        else:
            result = {"part": part.stem, "passed": False, "failures": ["공식 STL 후보 파일 없음"]}
        result["required"] = fingers_ordered
        if not result["passed"] and not fingers_ordered:
            print(f"경고 · {part.stem} 발주 보류 · {', '.join(result['failures'])}", flush=True)
        report.append(result)
    report.extend(verify_assembly(arm_stands=(arm_stands["arm1"], arm_stands["arm2"])))
    ordered = [part for part in PARTS if part.ordered]
    if fingers_ordered:
        ordered += FINGER_PARTS.values()
    report.extend(verify_order(args.directory / ZIP_FILENAME, ordered))
    (args.report or args.directory / "verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return int(not all(item["passed"] for item in report if item.get("required", True)))


if __name__ == "__main__":
    raise SystemExit(main())
