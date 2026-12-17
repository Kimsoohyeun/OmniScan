"""경사 2.7도 두 상자에서 카메라 보정과 관절 오차를 독립 비교한다."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from calibration import extrinsics, fit_camera
from perception import camera
from sensitivity import execute, new_folder
from sim2real import HERE, build_config, prepare


def conditions(base):
    yield "baseline", deepcopy(base)
    actual = deepcopy(base)
    cam = camera(base)
    angle = np.deg2rad(1)
    c, s = np.cos(angle), np.sin(angle)
    rot = cam["R"] @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    eye = cam["eye"] + [10, -5, 5]
    z0 = base["plane_height"]
    actual["test_top_mount"] = extrinsics(eye, rot, z0)
    yield "mount", deepcopy(actual)
    marks = np.array([[x, y, z0] for x in (-180, 0, 180) for y in (-60, 60)])
    measured = (marks - eye) @ rot.T + np.random.default_rng(42).normal(0, 0.5, marks.shape)
    fitted, axes, residual = fit_camera(measured, marks)
    actual["cameras"]["top"].update(extrinsics(fitted, axes, z0))
    actual["fit_residual_mm"] = residual.tolist()
    yield "calibrated", actual
    for name, bias, play in (("zero", 0.5, 0), ("backlash", 0, 1), ("combined", 0.5, 1)):
        cfg = deepcopy(base)
        cfg["arm1"]["joint_error"] = dict(bias_deg=[bias, 0, 0, 0, 0], backlash_deg=[play] * 5)
        yield name, cfg


def check_grid(base):
    """보정에 쓰지 않은 45점에서 위치와 회전 오차를 분리한다. 렌더·분할 오차는 없다."""
    cases = dict(conditions(base))
    nominal = camera(base)
    physical = deepcopy(base)
    physical["cameras"]["top"].update(cases["mount"]["test_top_mount"])
    actual = camera(physical)
    points = np.array([[x, y, base["plane_height"] + z] for x in (-150, -75, 0, 75, 150)
                       for y in (-40, 0, 40) for z in (0, 40, 80)])
    result = {}
    for name, origin, axes, model in (
        ("translation", actual, nominal, nominal),
        ("rotation", nominal, actual, nominal),
        ("mount", actual, actual, nominal),
        ("calibrated", actual, actual, camera(cases["calibrated"])),
    ):
        measured = (points - origin["eye"]) @ axes["R"].T
        delta = measured @ model["R"] + model["eye"] - points
        result[name] = {"max_xy_mm": float(np.linalg.norm(delta[:, :2], axis=1).max()),
                        "max_xyz_mm": float(np.linalg.norm(delta, axis=1).max())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "out/seg/model_v2.pt")
    args = parser.parse_args()
    weights = args.weights.resolve()
    if not weights.is_file():
        parser.error("모델 경로를 확인하세요")
    base = build_config("basic", "pair", True)
    base["belt"]["downhill_deg"] = 2.7
    study = new_folder(HERE / "out/calibration", "pair")
    (study / "grid.json").write_text(json.dumps(check_grid(base), indent=2))
    print(study, flush=True)

    def run(item):
        name, cfg = item
        folder = prepare(study, cfg, name, "model", weights)
        entry = dict(condition=name, factor=name, value=None, run=str(folder.relative_to(study)))
        row = execute(entry, cfg, folder, weights)
        events = map(json.loads, (folder / "flow/log.jsonl").read_text().splitlines())
        first = next(e for e in events if e["kind"] == "인지" and "visible" in e)
        row["first_found"] = first["found"]
        row["first_max_xy_mm"] = max((b["pos_mm"] for b in first["boxes"].values()), default=None)
        (folder / "result.json").write_text(json.dumps(row, indent=2))
        print(name, row["lined_up"], row["first_max_xy_mm"], flush=True)
        return row

    cases = iter(conditions(base))
    rows = [run(next(cases))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows.extend(pool.map(run, cases))
    (study / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
