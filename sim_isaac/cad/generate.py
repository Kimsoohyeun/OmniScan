"""CAD·발주표 생성. 출력 폴더는 새 경로여야 한다."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from .order import write_order
from .specs import PARTS, PRINT_ANGLES


def export(part, model, directory):
    from build123d import Axis, export_step, export_stl
    from .verify_parts import STL_ANGULAR_TOLERANCE, STL_LINEAR_TOLERANCE

    stl, step = (directory / name for name in part.files)
    angle = PRINT_ANGLES[part.orientation]
    placed = model.shape.rotate(Axis.X, angle) if angle else model.shape
    bed_z = placed.bounding_box().min.Z
    if abs(bed_z) > 1e-10:
        placed = placed.translate((0, 0, -bed_z))
    export_stl(placed, stl, tolerance=STL_LINEAR_TOLERANCE,
               angular_tolerance=STL_ANGULAR_TOLERANCE)
    export_step(model.shape, step)
    return stl, step


def generate(output, source, overview_path=None, renders=True):
    from .assembly import verify_assembly
    from .fingers import FINGER_PARTS, inspect_candidate, modify
    from .models import build
    from .render import finger_sections, overview, part_sheet
    from .verify_parts import audit, load_stl, print_transform

    output.mkdir(parents=True, exist_ok=False)
    review = output / "review"
    review.mkdir()
    render_dir = output / "renders"
    if renders:
        render_dir.mkdir()
    report, rendered, accepted = [], [], []
    for part in PARTS:
        model = build(part)
        stl, step = export(part, model, output)
        result = audit(part, stl, step, model)
        report.append(result)
        print(f"{part.stem} {'통과' if result['passed'] else result['failures']}", flush=True)
        if result["passed"]:
            accepted.append(part)
        mesh = load_stl(stl)
        if renders:
            part_sheet(part, mesh, render_dir / f"{part.stem}.png")
        rendered.append((part, mesh))

    finger_results = []
    for key, part in FINGER_PARTS.items():
        try:
            if source is None:
                raise FileNotFoundError("공식 STL 미지정")
            original, mesh, comparison = modify(key, source)
            filename = review / part.files[0]
            transform = print_transform(mesh.bounds, part)
            placed = mesh.copy().apply_transform(transform)
            placed.export(filename)
            result = inspect_candidate(key, filename)
            result.update(comparison)
            if renders:
                part_sheet(part, placed, render_dir / f"{part.stem}.png",
                           original=original.copy().apply_transform(transform))
                finger_sections(key, original, mesh, render_dir / f"{part.stem}_단면.png")
        except (OSError, ValueError, RuntimeError) as error:
            result = {"part": part.stem, "passed": False, "failures": [str(error)]}
        report.append(result)
        finger_results.append(result)
    if all(result["passed"] for result in finger_results):
        for part in FINGER_PARTS.values():
            copyfile(review / part.files[0], output / part.files[0])
            accepted.append(part)
        finger_status = "공식 SO-101 기반. STL 기준."
    else:
        failed = [result["part"] + " · " + ", ".join(result["failures"]) for result in finger_results
                  if not result["passed"]]
        finger_status = "세트 발주 보류. 기존 공식 손가락과 20° 패드를 사용. " + " / ".join(failed)
        for result in finger_results:
            result["required"] = False
        print(f"경고 · 03번 {finger_status}", flush=True)

    assembly = verify_assembly()
    report.extend(assembly)
    report_path = output / "verification_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                           encoding="utf-8")
    if renders:
        overview(rendered, overview_path or output / "real_workcell_stl_overview.png")
    passed = all(result["passed"] for result in report if result.get("required", True))
    if passed:
        write_order(output, sorted(accepted, key=lambda part: part.number), finger_status)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="고정 리비전의 공식 mm STL 2개가 있는 폴더")
    parser.add_argument("--overview", type=Path)
    args = parser.parse_args()
    return int(not generate(args.output, args.source, args.overview))


if __name__ == "__main__":
    raise SystemExit(main())
