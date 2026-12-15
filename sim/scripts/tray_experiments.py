"""고정 트레이 + 한 팔(Arm 1) 구조의 실험들. `run_tray_eval.py`가 이 함수들을 여러 프로세스로 돌린다.

실험 하나는 `(설정, 조건)`을 받아 결과 dict를 돌려주는 함수다. 같은 입력이면 같은 결과가 나온다.
  pile_job      더미 하나를 끝까지 처리한다 (질문 2, 4)
  rotation_job  박스 하나를 한 번 밀고 돈 각을 잰다 (질문 2)
  gap_job       옆에 이웃 박스를 두고 집어 본다. 손가락 틈이 얼마나 필요한지 잰다 (질문 2)
  wall_job      벽에 붙은 박스를 꺼내 본다 (질문 3)
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import _bootstrap  # noqa: F401

import numpy as np

from omniscan_sim import metrics
from omniscan_sim.config import Config, load_config, set_by_path
from omniscan_sim.interfaces import PushAction
from omniscan_sim.push_policy import PushParams, make_policy
from omniscan_sim.scene import BoxSpec, box_at
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell
from omniscan_sim.task import MODE_DIRECT, MODE_PUSH, MODE_STRICT, SCANNED, PileResult, TaskParams, process_pile

CONFIG_NAME = "tray"
PUSHERS = (0.0, 0.030, 0.060)  # 납작 푸셔의 폭. 0은 닫은 그리퍼 그대로
LEVELS = ("l1_stuck", "l1_covered", "l2_stack")
MODES = (MODE_STRICT, MODE_DIRECT, MODE_PUSH)
LEVEL_LABELS = {"l1_stuck": "1수준 붙음", "l1_covered": "1수준 일부 가려짐", "l2_stack": "2수준 2층"}
MODE_LABELS = {
    MODE_STRICT: "밀지 않음, 판정대로만 집기",
    MODE_DIRECT: "밀지 않고 바로 집기",
    MODE_PUSH: "밀어서 드러낸 뒤 집기",
}
WALLS = ("far", "near", "belt", "back")  # +y(팔 반대쪽), -y(팔 쪽), +x(벨트 쪽), -x
WALL_LABELS = {"far": "팔 반대쪽 벽", "near": "팔 쪽 벽", "belt": "벨트 쪽 벽", "back": "벨트 반대쪽 벽"}
WALL_CASES = ("long_side", "end_on", "corner", "pair", "diagonal")
WALL_CASE_LABELS = {
    "long_side": "긴 옆면이 벽에 붙음",
    "end_on": "끝면이 벽에 붙음(벽과 직각)",
    "corner": "구석(긴 옆면과 끝면이 모두 벽)",
    "pair": "두 개가 나란히, 바깥 것이 벽에 붙음",
    "diagonal": "비스듬히 한 모서리만 벽에 닿음",
}


def pusher_label(plate: float) -> str:
    return "닫은 그리퍼 그대로" if plate <= 0.0 else f"납작 푸셔 {plate * 1000:.0f}mm"


def make_cfg(plate: float, overrides: dict | None = None) -> Config:
    """트레이 설정을 읽고 푸셔 폭을 정한다."""
    merged = copy.deepcopy(overrides or {})
    set_by_path(merged, "pusher.plate_width", float(plate))
    return load_config(CONFIG_NAME, merged)


def _run(cfg: Config, boxes: list[BoxSpec] | None, level: str | None, seed: int, mode: str) -> tuple[PileResult, list[int]]:
    world = SimWorld(cfg, boxes) if boxes is not None else SimWorld.from_density(cfg, level, seed)
    with world:
        world.settle()
        workcell = make_workcell(world)
        policy = make_policy("rule", cfg, seed) if mode == MODE_PUSH else None
        result = process_pile(workcell, policy, TaskParams.from_config(cfg), mode)
        return result, sorted(world.removed)


# ---------------------------------------------------------------- 더미 (질문 2, 4)


def pile_job(job: tuple) -> dict:
    level, seed, mode, plate, overrides = job
    result, _ = _run(make_cfg(plate, overrides), None, level, seed, mode)
    tag = {"pusher": plate, "level": level, "seed": seed, "mode": mode}
    rounds = [e for e in result.events if e["kind"] == "push_round"]
    return {
        "items": [{**tag, **{k: v for k, v in row.items() if k not in ("density", "condition", "seed")}} for row in metrics.item_rows(level, seed, mode, result)],
        "pile": {
            **tag,
            "boxes": len(result.items),
            "placed": result.count(SCANNED),
            "cleared": result.count(SCANNED) == len(result.items),
            "initial_graspable": sum(item.initial_graspable for item in result.items),
            "pushes": result.pushes,
            "push_rounds": result.push_rounds,
            "rounds_ok": sum(e["stop"] == "graspable" for e in rounds),
            "round_boxes_after": sum(e["boxes_after"] for e in rounds),
            "round_pickable_after": sum(e["pickable_after"] for e in rounds),
            "pick_attempts": sum(item.pick_attempts for item in result.items),
            "picked": sum(item.picked for item in result.items),
            "duration": result.duration,
            "stop_reason": result.stop_reason,
        },
        "events": [{**tag, **event} for event in result.events],
    }


# ---------------------------------------------------------------- 밀 때 도는 정도 (질문 2)


def _random_size(cfg: Config, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng([7001, int(seed)])
    ranges = cfg.boxes.size_range
    return tuple(float(rng.uniform(*r)) for r in (ranges.length, ranges.width, ranges.height))


def rotation_job(job: tuple) -> dict:
    """트레이 가운데의 박스 하나를 긴 옆면에서 한 번 민다. 푸셔 중심이 박스 중심에서 `offset`만큼 어긋나 있다."""
    plate, seed, offset, travel, overrides = job
    cfg = make_cfg(plate, overrides)
    size = _random_size(cfg, seed)
    params = PushParams.from_config(cfg)
    out = {"pusher": plate, "seed": seed, "offset": offset, "length": size[0], "width": size[1], "status": "unreachable", "rotation_deg": None, "moved": None}
    # 팔이 닿는 방향을 고른다: 박스를 0도·90도로 놓고 양쪽에서 미는 네 가지 가운데 첫 번째로 되는 것.
    for box_yaw, sign in ((0.0, 1.0), (0.0, -1.0), (math.pi / 2.0, 1.0), (math.pi / 2.0, -1.0)):
        along = np.array([math.cos(box_yaw), math.sin(box_yaw)])
        direction = sign * np.array([-along[1], along[0]])
        start = along * offset - direction * (size[1] / 2.0 + params.approach_gap + params.tool_half_depth)
        action = PushAction(tuple(start), tuple(direction), params.approach_gap + travel, params.height, 0)
        with SimWorld(cfg, [box_at(0, size, 0.0, 0.0, yaw=box_yaw)]) as world:
            world.settle()
            workcell = make_workcell(world)
            if not workcell.pusher.can_push(action):
                continue
            before = workcell.perception.observe().by_id(0)
            outcome = workcell.pusher.push(action)
            after = workcell.perception.observe().by_id(0)
            out["status"] = outcome.status
            if after is not None:
                turn = (after.yaw - before.yaw + math.pi / 2.0) % math.pi - math.pi / 2.0
                out["rotation_deg"] = abs(math.degrees(turn))
                out["moved"] = float(np.dot(np.array(after.position[:2]) - np.array(before.position[:2]), direction))
            return out
    return out


# ---------------------------------------------------------------- 집을 때 필요한 손가락 틈 (질문 2)


def gap_job(job: tuple) -> dict:
    """박스 옆에 같은 크기의 이웃을 `gap`만큼 띄워 놓고, 정한 쪽에 정한 손가락을 넣어 집어 본다.

    side: fixed(고정 손가락 쪽에 이웃), jaw(움직이는 손가락 쪽에 이웃)
    shift: 이웃을 길이 방향으로 어긋나게 한 거리. 0이면 정면으로 마주 본다.
    성공 = 벨트에 놓았고, 그동안 이웃이 5mm 넘게 밀리지 않았다.
    """
    plate, side, width, gap, shift, overrides = job
    cfg = make_cfg(plate, overrides)
    size = (0.065, float(width), 0.032)
    out = {"pusher": plate, "side": side, "width": width, "gap": gap, "shift": shift, "status": "unreachable", "ok": False, "neighbor_moved": None}
    # 박스를 벨트와 나란히 두고 이웃을 +y 또는 -y에 둔다. 팔이 닿는 쪽을 쓴다.
    for where in (1.0, -1.0):
        boxes = [box_at(0, size, 0.0, 0.0), box_at(1, size, shift, where * (width + gap))]
        with SimWorld(cfg, boxes) as world:
            world.settle()
            workcell = make_workcell(world)
            seen = workcell.perception.observe().by_id(0)
            # 집는 방향은 고정 손가락에서 움직이는 손가락을 향한다. 이웃이 고정 손가락 쪽이면 이웃의 반대쪽을 향하게 한다.
            toward = where if side == "jaw" else -where
            box = replace(seen, graspable=True, reason="", grasp_yaw=toward * math.pi / 2.0, grasp_width=width, grasp_reversible=False)
            if not workcell.picker.can_pick(box, workcell.scan_target):
                continue
            neighbor = world.box_pos(1)[:2].copy()
            outcome = workcell.picker.pick_and_place(box, workcell.scan_target)
            moved = float(np.linalg.norm(world.box_pos(1)[:2] - neighbor))
            placed = outcome.status == "placed" and workcell.scan_station.judge(0).success
            out.update(status=outcome.status, ok=bool(placed and moved <= 0.005), neighbor_moved=moved, detail=outcome.detail)
            return out
    return out


# ---------------------------------------------------------------- 벽에 붙은 박스 (질문 3)


def wall_boxes(cfg: Config, case: str, wall: str, seed: int) -> list[BoxSpec]:
    """벽에 붙은 배치를 만든다. 박스 크기와 벽을 따라가는 위치는 시드로 조금씩 바뀐다."""
    rng = np.random.default_rng([7002, WALL_CASES.index(case), WALLS.index(wall), int(seed)])
    ranges = cfg.boxes.size_range
    draw = lambda: tuple(float(rng.uniform(*r)) for r in (ranges.length, ranges.width, ranges.height))  # noqa: E731
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    # 벽의 좌표계: n은 벽에서 트레이 안쪽을 향하고 t는 벽을 따라간다. origin은 벽의 가운데.
    frames = {
        "far": (np.array([0.0, zone_y[1]]), np.array([0.0, -1.0]), np.array([1.0, 0.0]), (zone_x[1] - zone_x[0]) / 2.0),
        "near": (np.array([0.0, zone_y[0]]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), (zone_x[1] - zone_x[0]) / 2.0),
        "belt": (np.array([zone_x[1], 0.0]), np.array([-1.0, 0.0]), np.array([0.0, 1.0]), (zone_y[1] - zone_y[0]) / 2.0),
        "back": (np.array([zone_x[0], 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), (zone_y[1] - zone_y[0]) / 2.0),
    }
    origin, normal, tangent, half_span = frames[wall]
    wall_yaw = math.atan2(tangent[1], tangent[0])
    touch = 0.0005  # 벽과 박스 사이에 두는 아주 작은 틈
    size = draw()
    length, width = size[0], size[1]

    def place(box_id, box_size, along, out, yaw):
        center = origin + tangent * along + normal * out
        return box_at(box_id, box_size, float(center[0]), float(center[1]), yaw=yaw)

    slide = float(rng.uniform(-1.0, 1.0)) * max(0.0, half_span - length / 2.0 - 0.03)
    if case == "long_side":
        return [place(0, size, slide, width / 2.0 + touch, wall_yaw)]
    if case == "end_on":
        return [place(0, size, slide, length / 2.0 + touch, wall_yaw + math.pi / 2.0)]
    if case == "corner":
        end = 1.0 if rng.integers(0, 2) else -1.0
        return [place(0, size, end * (half_span - length / 2.0 - touch), width / 2.0 + touch, wall_yaw)]
    if case == "pair":
        other = draw()
        return [
            place(0, size, slide, width / 2.0 + touch, wall_yaw),
            place(1, other, slide + float(rng.uniform(-0.01, 0.01)), width + touch + 0.0006 + other[1] / 2.0, wall_yaw),
        ]
    if case == "diagonal":
        tilt = math.radians(float(rng.uniform(20.0, 40.0)))
        out = length / 2.0 * math.sin(tilt) + width / 2.0 * math.cos(tilt) + touch
        return [place(0, size, slide * 0.5, out, wall_yaw + tilt)]
    raise ValueError(f"알 수 없는 벽 배치: {case}")


def wall_job(job: tuple) -> dict:
    case, wall, seed, mode, plate, overrides = job
    cfg = make_cfg(plate, overrides)
    boxes = wall_boxes(cfg, case, wall, seed)
    result, _ = _run(cfg, boxes, None, seed, mode)
    reasons = sorted({f"{item.outcome}:{item.reason}" for item in result.items if item.outcome != SCANNED})
    return {
        "pusher": plate,
        "case": case,
        "wall": wall,
        "seed": seed,
        "mode": mode,
        "boxes": len(result.items),
        "placed": result.count(SCANNED),
        "cleared": result.count(SCANNED) == len(result.items),
        "initial_graspable": sum(item.initial_graspable for item in result.items),
        "pushes": result.pushes,
        "pick_attempts": sum(item.pick_attempts for item in result.items),
        "stop_reason": result.stop_reason,
        "reasons": ";".join(reasons),
    }
