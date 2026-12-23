"""Isaac에서 Stage 1 계획 후보 하나씩을 실제 동작에 넣고 물리 응답을 기록한다.

실행: python sim_isaac/stage1_moves_test.py --out sim_isaac/out/stage1_moves
"""

from __future__ import annotations

import argparse
import math
import sys
from unittest.mock import patch

from isaac_cell import LineCell, RigidPrim

import numpy as np

import flow_line as line
from arm_test import link_path
from arms import Unreachable
from box_model import wxyz_to_matrix
from cell_logic import Push
from config import load_config
from so101 import _jaw_table
from stage1_plan import FORK_HEIGHT, PUSH_GAP

if __name__ == "__main__":
    line.configure_cli(sys.argv[1:])


def distance(vector) -> float:
    return float(np.linalg.norm(vector))


def degrees(angle) -> float:
    return round(math.degrees(angle), 2)


def plan_end(cell, boxes):
    target = boxes[0]
    options = [g for g in cell.arm1_grasps(target, boxes) if g.end_width is not None]
    choice = cell.choose_slot(boxes, [(target, options)]) if options else None
    if choice is None:
        return None
    _, grasps, slot = choice
    grasp = grasps[0]
    pose = cell.grip_offset(grasp.end_width + 2 * line.FIXED_GAP)
    expected = [slot, 0.0, target.center[2]]
    # 첫 후보만 실행한다. 같은 상자로 재계획하는 전체 흐름은 별도 시험한다.
    return pose, expected, {"slot_x_mm": slot, "grasp": grasp.point, "end_width_mm": grasp.end_width}, (
        lambda: cell._stage1_pick(boxes, [], choice=(target, [grasp], slot))
    )


def plan_push(cell, boxes):
    target = boxes[0]
    options = cell.push_options(boxes, [target])
    if not options:
        # 단독 밀기 시험에서는 재집기 증가 조건을 충족할 필요가 없다.
        # 현 위치에서 20mm 떨어진 목표를 같은 포크 경로 검사에 넣는다.
        start = target.center[:2] - [target.size[0] / 2 + PUSH_GAP, 0]
        proposed = Push(target.id, start, np.array([1.0, 0.0]), 20.0, 0, cell.z0 + FORK_HEIGHT, 24.0)
        options = [candidate] if (candidate := cell.fork_push(proposed, boxes)) is not None else []
    if not options:
        return None
    candidate = options[0]
    _, tcp = cell.push_pose(candidate)
    expected = target.center + np.array([*candidate.direction, 0.0]) * candidate.distance
    return tcp, expected, {"distance_mm": candidate.distance, "gap_mm": candidate.fork_gap,
                           "jaw_deg": degrees(cell.push_jaw(candidate)), "start": candidate.start,
                           "end": candidate.end}, lambda: cell.push(candidate)


def plan_split(cell, boxes):
    options = cell.belt_split_options(boxes, boxes)
    if not options:
        return None
    candidate = options[0]
    _, tcp = cell.fork_pose(np.array([-math.copysign(1.0, candidate.distance), 0]), 0, candidate.turned)
    return tcp, None, {"distance_mm": candidate.distance, "offsets_mm": candidate.offsets,
                       "contact": candidate.contact, "gate_box": candidate.box_id,
                       "jaw_deg": degrees(cell.fork_jaw(0))}, lambda: cell.separate_on_belt(candidate)


def run_case(cell, label, layout, planner):
    arm = cell.cell.arms["arm1"]
    for name in cell.input_boxes:
        cell.cell.put_away(name)
    for name, (x, y) in layout.items():
        z = cell.z0 + cell.cell.meta[name]["size"][2] / 2
        cell.cell.teleport_pose(name, [x, y, z], np.eye(3))
    cell.cell.wait(0.5)
    before = {name: cell.cell.box(name) for name in layout}
    plan = planner(cell, list(before.values()))
    if plan is None:
        line.log("동작 시험", f"{label}: 후보 없음", case=label, status="no_candidate", before={
            name: box.center for name, box in before.items()})
        return
    tcp, expected, planned, execute = plan
    link = RigidPrim(link_path(cell.cell.scene.stage, "arm1", "gripper_link"))
    trace = []
    tick = cell.cell.tick
    arm_line = arm.line
    line_count = 0
    peak_move = {name: 0.0 for name in before}
    peak_tilt = {name: 0.0 for name in before}
    jaw_table_deg, jaw_table_mm = _jaw_table(cell.finger_trim)

    def sampled_tick():
        tick()
        for name, initial in before.items():
            box = cell.cell.box(name)
            peak_move[name] = max(peak_move[name], distance((box.center - initial.center)[:2]))
            peak_tilt[name] = max(peak_tilt[name], degrees(box.tilt))

    def sampled_line(solve, start, end, mm_per_s=80.0, *, on_tick=None):
        nonlocal line_count
        line_count += 1
        segment = line_count
        def sample(i, total):
            if on_tick is not None:
                on_tick(i, total)
            if i not in (1, max(1, total // 2), total):
                return
            p, q = (np.asarray(v.numpy(), float).reshape(-1) for v in link.get_world_poses())
            actual = 1000 * p + wxyz_to_matrix(q) @ tcp
            goal = arm.kin.grip(arm.target[:-1], tcp)[:3, 3]
            jaw_deg = degrees(arm.joints()[-1])
            trace.append({"segment": segment, "tick": i, "ticks": total, "tcp_mm": round(distance(actual - goal), 2),
                          "jaw_deg": jaw_deg, "jaw_gap_est_mm": round(float(np.interp(jaw_deg, jaw_table_deg, jaw_table_mm)), 2)})
        arm_line(solve, start, end, mm_per_s, on_tick=sample)

    start_ticks = cell.cell.ticks
    line.log("동작 시험", f"{label}: 첫 후보를 실행", case=label, planned=planned)
    try:
        with patch.object(cell.cell, "tick", sampled_tick), patch.object(arm, "tick", sampled_tick), patch.object(arm, "line", sampled_line):
            with cell.film(f"line_{label}", "movie_line", 16):
                result = execute()
                cell.cell.wait(0.4)
    except Unreachable as error:
        result = f"Unreachable: {error}"
        arm.park()
    after = {name: cell.cell.box(name) for name in layout}
    first = next(iter(before))
    measured = {}
    for name, actual in after.items():
        initial = before[name]
        angle = math.acos(float(np.clip((np.trace(initial.rot.T @ actual.rot) - 1) / 2, -1, 1)))
        measured[name] = {"start": initial.center, "end": actual.center,
                          "delta_mm": actual.center - initial.center, "peak_xy_mm": round(peak_move[name], 2),
                          "rotation_deg": degrees(angle), "tilt_deg": degrees(actual.tilt), "peak_tilt_deg": peak_tilt[name],
                          "top_axis_after": actual.rot[:, 2], "bottom_mm": round(actual.bottom, 2)}
    line.log("동작 시험", f"{label}: {result}", case=label, status="executed", result=result,
             boxes=measured, expected_center=expected,
             final_xy_error_mm=round(distance((after[first].center - expected)[:2]), 2) if expected is not None else None,
             joints=trace, sim_s=round((cell.cell.ticks - start_ticks) / 60, 2))


def main():
    cases = {
        "end_grasp": ({"pile0": (-60, -20.5), "pile2": (-60, 20.5)}, plan_end),
        "fork_25": ({"pile1": (20, 0), "pile2": (5, -42)}, plan_push),
        "fork_40": ({"pile0": (20, 0), "pile2": (5, -42)}, plan_push),
        "belt_split": ({"pile1": (-130, 20.5), "pile3": (-130, -20.5)}, plan_split),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--move", choices=tuple(cases), help="지정한 동작만 실행")
    selected, _ = parser.parse_known_args()
    cfg = load_config("workcell_real_setup.yaml")
    cfg["belt"]["width"] = 150
    cfg["belt"]["length"] = 450
    cfg["pile"] = [
        dict(type=kind, product=product, barcode="top", xy=xy, layer=0, yaw=0)
        for kind, product, xy in [
            ("small", 2, [-30, -21]), ("flat", 5, [100, -41]),
            ("standard", 0, [-30, 21]), ("flat", 5, [100, 41]),
        ]
    ]
    line.args.record_picks = False
    cell = line.LineFlow(cfg)
    for label in (selected.move,) if selected.move else cases:
        layout, planner = cases[label]
        run_case(cell, label, layout, planner)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 1
        raise
    finally:
        LineCell.close(exit_code=exit_code)
