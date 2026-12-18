"""같은 Isaac 배치에서 마찰·내용물 위치·깊이 잡음을 하나씩 바꿔 실행한다."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

import sim2real
from box_model import box_mass_properties, sample_content
from trial_batch import new_folder

LEVELS = {
    "belt": (0.5, 1.5),
    "com": (-0.8, 0.8),
    "depth": (0.5, 2.0),
}


def conditions(cfg, factors):
    yield "baseline", "", None, deepcopy(cfg)
    yield "baseline-repeat", "", None, deepcopy(cfg)
    for factor in factors:
        for label, value in zip(("low", "high"), LEVELS[factor]):
            variant = deepcopy(cfg)
            if factor == "belt":
                variant["belt"]["friction_scale"] = value
            elif factor == "com":
                variant["content"]["x_offset_fraction"] = value
            else:
                variant["depth_sigma_scale"] = value
            yield f"{factor}-{label}", factor, value, variant


def physical_inputs(cfg):
    rng = np.random.default_rng(cfg["content"]["seed"])
    b, belt = cfg["box"], cfg["belt"]
    scale = belt.get("friction_scale", 1.0)
    boxes = []
    for entry in cfg["pile"]:
        size = cfg["box_types"][entry["type"]]
        content = sample_content(rng, b | {"size": size}, cfg["content"])
        def area(dims):
            x, y, z = dims
            return 2 * (x*y + y*z + z*x)
        mass = box_mass_properties(size, b["wall"], b["shell_mass"] * area(size) / area(b["size"]), content)
        boxes.append({"mass_g": round(1000 * mass.mass_kg, 3), "com_x_mm": round(1000 * float(mass.com_m[0]), 3)})
    return {"belt_static": b["friction_static"] * scale, "belt_dynamic": b["friction_dynamic"] * scale,
            "sigma_scale": cfg.get("depth_sigma_scale", 1.0), "boxes": boxes}


def stationary_drift(events, cfg):
    if not cfg["belt"].get("measure_drift"):
        return None
    records = [e for e in events if e["kind"] == "정지 변위"]
    expected = {f"pile{i}" for i in range(len(cfg["pile"]))}
    if len(records) != 1 or records[0].get("seconds") != 2.0:
        raise ValueError("2초 정지 변위 기록 오류")
    dx = records[0]["dx_mm"]
    if set(dx) != expected or not all(np.isfinite(x) for x in dx.values()):
        raise ValueError("정지 변위 측정 누락 또는 비정상 값")
    return max(map(abs, dx.values()))


def execute(entry, cfg, run, weights):
    print(f"[시작] {entry['condition']} {run}", flush=True)
    with (run / "isaac.log").open("x", encoding="utf-8") as transcript:
        result = subprocess.run(sim2real.command(run, cfg, "model", weights), cwd=run,
                                stdout=transcript, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"Isaac 종료 코드 {result.returncode}")
    summary_path = run / "flow/summary.json"
    if not summary_path.is_file():
        raise ValueError("실행 요약이 없습니다.")
    sim2real.write_sheet(run)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stats = summary["stats"]
    events = [json.loads(line) for line in (run / "flow/log.jsonl").read_text(encoding="utf-8").splitlines()]
    drift = stationary_drift(events, cfg)
    pushes = [ev for ev in events if ev["kind"] == "밀기" and "planned" in ev]
    placed = [sim2real.measurements(f"pile{i}", summary, events) for i in range(len(cfg["pile"]))]
    errors = [r["놓기 오차_mm"] for r in placed if "놓기 오차_mm" in r]
    return {"condition": entry["condition"], "factor": entry["factor"], "value": entry["value"],
            "status": "complete", "max_abs_dx_2s_mm": drift, "lined_up": stats["lined_up_boxes"],
            "remaining": stats["input_boxes"] - stats["lined_up_boxes"],
            "pushes": stats["pushes"], "pick_attempts": stats["stage1_pick_attempts"], "placements": stats["line_picks"],
            "dropped": stats["dropped"], "double_picks": stats["double_picks"],
            "first_push_command_mm": pushes[0]["planned"] if pushes else None,
            "first_push_movement_mm": round(pushes[0]["moved"], 2) if pushes else None,
            "max_last_placement_error_mm": max(errors, default=None), "run": entry["run"], "error": ""}


def run_study(root, case, factors, weights, jobs, downhill_deg=None):
    base = sim2real.build_config("basic", case, with_pusher=(case == "pair"))
    if downhill_deg is not None:
        base["belt"].update(downhill_deg=downhill_deg, measure_drift=True)
        sim2real.geometry(base["belt"], base["plane_height"])
    study = new_folder(root, case)
    pending = []
    print(f"[실험 폴더] {study}", flush=True)
    for condition, factor, value, cfg in conditions(base, factors):
        run = sim2real.prepare(study, cfg, condition, "model", weights)
        entry = {"condition": condition, "factor": factor, "value": value, "run": str(run.relative_to(study)),
                 "inputs": physical_inputs(cfg)}
        pending.append((entry, cfg, run, weights))
    (study / "study.json").write_text(json.dumps({"case": case, "downhill_deg": downhill_deg, "content_seed": base["content"]["seed"],
                                                 "runs": [row[0] for row in pending]}, indent=2) + "\n",
                                     encoding="utf-8")

    def run_one(args):
        entry, _, run, _ = args
        try:
            row = execute(*args)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            row = {k: entry[k] for k in ("condition", "factor", "value", "run")}
            row.update(status="error", error=str(exc))
        (run / "result.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{row['status']}] {entry['condition']} {row.get('lined_up', row['error'])}", flush=True)
        return row

    # 첫 실행에서 공유 SO-101 USD를 준비한 뒤 나머지 조건을 병렬로 실행한다.
    first = run_one(pending[0])
    with ThreadPoolExecutor(max_workers=jobs if first["status"] == "complete" else 1) as pool:
        rows = [first, *pool.map(run_one, pending[1:])]
    fields = ["condition", "factor", "value", "status", "max_abs_dx_2s_mm", "lined_up", "remaining", "pushes", "pick_attempts", "placements",
              "dropped", "double_picks", "first_push_command_mm", "first_push_movement_mm",
              "max_last_placement_error_mm", "run", "error"]
    with (study / "results.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    return all(row["status"] == "complete" for row in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", choices=("pair", "stack"), default="pair")
    ap.add_argument("--factor", choices=LEVELS, action="append", help="지정하지 않으면 세 요인을 모두 실행")
    ap.add_argument("--weights", type=Path, default=sim2real.HERE / "out/seg/model_v2.pt")
    ap.add_argument("--jobs", choices=(1, 2), type=int, default=1)
    ap.add_argument("--downhill-deg", type=float, help="경사각과 동작 전 2초 정지 변위 측정")
    args = ap.parse_args()
    weights = args.weights.resolve()
    if not weights.is_file():
        ap.error("분할 모델 파일을 --weights로 지정하세요.")
    factors = list(dict.fromkeys(args.factor or LEVELS))
    return 0 if run_study(sim2real.HERE / "out/sensitivity", args.case, factors, weights, args.jobs, args.downhill_deg) else 1


if __name__ == "__main__":
    raise SystemExit(main())
