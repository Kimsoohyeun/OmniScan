"""작업 논리. `interfaces.py`만 쓰고 장비와 시뮬레이터를 모른다."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .config import Config
from .interfaces import BarcodeFace, BoxObservation, Observation, PlaceTarget, PushAction, SkillResult, Workcell
from .push_policy import PushPolicy


@dataclass
class PushRecord:
    index: int
    target_id: int | None
    start: tuple[float, float]
    direction: tuple[float, float]
    distance: float
    graspable_before: int
    graspable_after: int
    boxes_before: int
    boxes_after: int  # 줄었다면 작업면 밖으로 떨어진 것이다
    duration: float
    status: str = "pushed"
    moved: bool = True  # 박스가 하나라도 움직였는가
    moved_ids: tuple[int, ...] = ()  # 이 밀기로 움직인 박스(대상에 밀려 함께 움직인 것 포함)


@dataclass
class RevealResult:
    """밀어서 드러내기 한 번(파지 가능한 박스가 생길 때까지)의 기록."""

    observation: Observation  # 마지막 관측
    pushes: list[PushRecord] = field(default_factory=list)
    stop_reason: str = ""  # graspable, max_pushes, no_action
    graspable_before: int = 0
    boxes_before: int = 0

    @property
    def graspable_after(self) -> int:
        return len(self.observation.graspable)

    @property
    def fallen(self) -> int:
        """밀다가 작업면 밖으로 떨어진 박스 수(관측에서 사라진 박스)."""
        return self.boxes_before - len(self.observation.boxes)

    @property
    def push_count(self) -> int:
        return len(self.pushes)


def reveal_by_pushing(
    workcell: Workcell,
    policy: PushPolicy,
    max_pushes: int,
    observation: Observation | None = None,
    until: str = "first",
    ready: Callable[[Observation], bool] | None = None,
) -> RevealResult:
    """밀고 다시 관측하기를 되풀이한다.

    until="first": 파지 가능한 박스가 하나라도 생기면 멈춘다(작업 흐름에서 쓰는 방식).
    until="all": 보이는 박스가 모두 파지 가능해질 때까지 민다(계획서 7.1의 밀기 횟수 정의).
    `ready`를 주면 그 함수가 참일 때 멈춘다(예: 집는 팔이 닿는 박스가 생겼을 때).
    """
    obs = observation or workcell.perception.observe()
    result = RevealResult(observation=obs, graspable_before=len(obs.graspable), boxes_before=len(obs.boxes))
    useless: list[PushAction] = []
    while True:
        if ready is not None:
            done = ready(obs)
        else:
            done = len(obs.graspable) == len(obs.boxes) if until == "all" else bool(obs.graspable)
        if done or not obs.boxes:
            result.stop_reason = "graspable"
            break
        if result.push_count >= max_pushes:
            result.stop_reason = "max_pushes"
            break
        previous = result.pushes[-1] if result.pushes else None
        action: PushAction | None = next(
            (
                a
                for a in policy.propose(obs)
                if not _similar_to_any(a, useless) and not _reverses(a, previous) and workcell.pusher.can_push(a)
            ),
            None,
        )
        if action is None:
            result.stop_reason = "no_action"
            break
        outcome = workcell.pusher.push(action)
        after = workcell.perception.observe()
        moved_ids = _moved_ids(obs, after)
        moved = bool(moved_ids) or len(obs.boxes) != len(after.boxes)
        if not moved:
            useless.append(action)  # 아무것도 움직이지 못한 밀기는 되풀이하지 않는다
        else:
            useless.clear()
        result.pushes.append(
            PushRecord(
                index=result.push_count,
                target_id=action.target_id,
                start=action.start,
                direction=action.direction,
                distance=action.distance,
                graspable_before=len(obs.graspable),
                graspable_after=len(after.graspable),
                boxes_before=len(obs.boxes),
                boxes_after=len(after.boxes),
                duration=outcome.duration,
                status=outcome.status,
                moved=moved,
                moved_ids=moved_ids,
            )
        )
        obs = after
        result.observation = obs
    return result


def _moved_ids(before: Observation, after: Observation, tolerance: float = 0.003) -> tuple[int, ...]:
    """두 관측 사이에 움직인 박스. 관측에서 사라진 박스도 움직인 것으로 센다."""
    moved = []
    for box in before.boxes:
        other = after.by_id(box.id)
        if other is None or math.dist(box.position, other.position) > tolerance or abs(box.yaw - other.yaw) > 0.05:
            moved.append(box.id)
    return tuple(moved)


def _boxes_moved(before: Observation, after: Observation, tolerance: float = 0.003) -> bool:
    return len(before.boxes) != len(after.boxes) or bool(_moved_ids(before, after, tolerance))


def _similar_to_any(action: PushAction, others: list[PushAction]) -> bool:
    for other in others:
        same_direction = action.direction[0] * other.direction[0] + action.direction[1] * other.direction[1] > 0.9
        if action.target_id == other.target_id and same_direction and math.dist(action.start, other.start) < 0.015:
            return True
    return False


def _reverses(action: PushAction, previous: PushRecord | None) -> bool:
    """직전 밀기로 움직인 박스를 반대 방향으로 되미는가.

    같은 박스를 앞뒤로 오가는 것과, 붙은 두 박스를 번갈아 밀어 제자리로 되돌리는 것을 막는다.
    """
    if previous is None:
        return False
    if action.target_id != previous.target_id and action.target_id not in previous.moved_ids:
        return False
    return action.direction[0] * previous.direction[0] + action.direction[1] * previous.direction[1] < -0.7


# ---------------------------------------------------------------- 더미 하나를 끝까지 처리하기

# 박스 하나의 최종 결과
SCANNED = "scanned"  # 스캔 슬롯에 바르게 놓여 판독 위치로 나갔다
ISOLATED_TRAY = "isolated_tray"  # 로봇이 격리 트레이로 옮겼다
ISOLATED_MANUAL = "isolated_manual"  # 로봇이 처리하지 못해 사람이 벨트에서 치웠다
FELL = "fell"  # 작업면 밖으로 떨어졌다(사람이 주워야 한다)

MODE_DIRECT = "direct"  # (나) 밀지 않고 바로 집기. 집을 수 있다는 판정이 없으면 그대로 집어 본다
MODE_PUSH = "push"  # (다) 밀어서 드러낸 뒤 집기
MODE_STRICT = "strict"  # 밀지 않고, 집을 수 있다고 판정된 박스만 집는다. 없으면 멈춘다(v2 7.3의 ②)


@dataclass(frozen=True)
class TaskParams:
    max_pushes: int  # 집을 박스가 없을 때 한 번에 미는 횟수의 상한
    max_attempts: int  # 박스 하나에 집기를 시도하는 횟수
    max_steps_per_box: int
    slot_y: float
    slot_yaw: float
    yaw_period: float
    tol_normal: float
    tol_position: float
    tol_yaw: float

    @classmethod
    def from_config(cls, cfg: Config) -> "TaskParams":
        slot = cfg.scan_slot
        return cls(
            max_pushes=int(cfg.push.max_pushes),
            max_attempts=int(cfg.task.max_attempts),
            max_steps_per_box=int(cfg.task.max_steps_per_box),
            slot_y=float(slot.center[1]),
            slot_yaw=math.radians(float(slot.yaw)),
            yaw_period=math.radians(float(slot.yaw_period)),
            tol_normal=math.radians(float(slot.tolerance.normal)),
            tol_position=float(slot.tolerance.position),
            tol_yaw=math.radians(float(slot.tolerance.yaw)),
        )


def passive_check(box: BoxObservation, params: TaskParams) -> tuple[bool, str]:
    """(가) 개입 없음: 벨트가 이 박스를 그대로 실어 스캔 슬롯을 지나게 하면 읽을 수 있는 상태인가.

    벨트는 박스를 +x로만 옮긴다고 본다. 그래서 x 위치는 따지지 않고, 바코드 면이 위를 향해 보이는지,
    벨트 폭 방향(y)으로 슬롯 중심선에서 벗어난 정도, 회전 오차를 슬롯 기준과 같은 값으로 따진다.
    돌려주는 사유: 통과면 빈 문자열, 아니면 barcode_occluded / barcode_side / barcode_bottom / tilted / off_line / yaw.
    """
    if box.barcode_face != BarcodeFace.TOP:
        return False, f"barcode_{box.barcode_face.value}"
    if box.tilt > params.tol_normal:
        return False, "tilted"
    if abs(box.position[1] - params.slot_y) > params.tol_position:
        return False, "off_line"
    yaw_error = abs((box.yaw - params.slot_yaw + params.yaw_period / 2.0) % params.yaw_period - params.yaw_period / 2.0)
    if yaw_error > params.tol_yaw:
        return False, "yaw"
    return True, ""


@dataclass
class ItemRecord:
    """박스 하나(한 건)의 처리 기록."""

    box_id: int
    initial_graspable: bool = False
    initial_occlusion: float = 0.0
    initial_barcode: str = ""
    passive_ok: bool = False  # (가)의 판정: 손대지 않아도 읽을 수 있는 상태였는가
    passive_reason: str = ""
    outcome: str = ""  # scanned, isolated_tray, isolated_manual, fell
    reason: str = ""  # 격리·떨어짐의 사유
    order: int = -1  # 끝난 순서(0부터)
    pick_attempts: int = 0  # 이 박스를 집으려 한 횟수(트레이로 옮기려 한 것 포함)
    forced_attempts: int = 0  # 그 가운데 인지가 파지 불가로 본 상태에서 집은 횟수
    picked: int = 0  # 집어서 놓는 데까지 간 횟수
    grasp_failures: int = 0
    drops: int = 0
    double_picks: int = 0
    unreachable: int = 0
    placements: int = 0  # 스캔 슬롯에 놓은 횟수
    placement_failures: int = 0  # 놓았으나 판정에서 떨어진 횟수
    pushes_before: int = 0  # 앞 박스가 끝난 뒤부터 이 박스가 끝날 때까지 한 밀기 횟수
    time_spent: float = 0.0  # 앞 박스가 끝난 뒤부터 이 박스가 끝날 때까지의 시간
    finished_at: float = 0.0  # 더미 처리를 시작한 뒤의 시각
    position_error: float | None = None  # 마지막 판정의 오차
    yaw_error: float | None = None
    normal_error: float | None = None


@dataclass
class PileResult:
    """더미 하나의 처리 기록."""

    mode: str
    items: list[ItemRecord]
    events: list[dict] = field(default_factory=list)  # 일어난 순서대로의 밀기·집기·격리 기록
    pushes: int = 0
    push_rounds: int = 0  # 집을 박스가 없어 밀기를 시작한 횟수
    duration: float = 0.0
    stop_reason: str = ""  # done, push_failed, nothing_pickable, step_limit

    def count(self, outcome: str) -> int:
        return sum(item.outcome == outcome for item in self.items)


def _priority(box: BoxObservation) -> tuple:
    """처리 순서: 위에 있는 것, 덜 가려진 것, 스캔 슬롯에 가까운 것부터."""
    return (-round(box.top_height, 2), round(box.occlusion_ratio, 2), -box.position[0], box.id)


def initial_records(observation: Observation, params: TaskParams) -> list[ItemRecord]:
    records = []
    for box in sorted(observation.boxes, key=lambda b: b.id):
        ok, why = passive_check(box, params)
        records.append(
            ItemRecord(
                box_id=box.id,
                initial_graspable=box.graspable,
                initial_occlusion=round(box.occlusion_ratio, 4),
                initial_barcode=box.barcode_face.value,
                passive_ok=ok,
                passive_reason=why,
            )
        )
    return records


def process_pile(workcell: Workcell, policy: PushPolicy | None, params: TaskParams, mode: str) -> PileResult:
    """더미 하나를 끝까지 처리한다.

    인지 → (집을 박스가 없으면: MODE_PUSH는 밀기, MODE_DIRECT는 그대로 집기) → 집어 놓기 → 판정 → 내보내기 → 반복.
    박스 하나에 `max_attempts`번 실패하면 격리 트레이로 옮기고, 그것도 안 되면 사람에게 넘긴다.
    바코드가 옆이나 아래를 향한 박스는 뒤집는 동작이 없으므로 격리 트레이로 보낸다.
    """
    if mode not in (MODE_DIRECT, MODE_PUSH, MODE_STRICT):
        raise ValueError(f"알 수 없는 처리 방식: {mode}")
    picker, station, isolation = workcell.picker, workcell.scan_station, workcell.isolation
    clock = workcell.clock
    started = clock.now()
    obs = workcell.perception.observe()
    items = {record.box_id: record for record in initial_records(obs, params)}
    result = PileResult(mode=mode, items=list(items.values()))
    pending = set(items)
    last_action: dict[int, str] = {}
    last_failure: dict[int, str] = {}
    state = {"last_finish": started, "pushes_since": 0, "order": 0, "steps": 0}

    def log(kind: str, **fields) -> None:
        result.events.append({"t": round(clock.now() - started, 3), "kind": kind, **fields})

    def finish(box_id: int, outcome: str, reason: str = "") -> None:
        item = items[box_id]
        now = clock.now()
        item.outcome, item.reason = outcome, reason
        item.order = state["order"]
        item.pushes_before = state["pushes_since"]
        item.time_spent = round(now - state["last_finish"], 3)
        item.finished_at = round(now - started, 3)
        state.update(last_finish=now, pushes_since=0, order=state["order"] + 1)
        pending.discard(box_id)
        log("finish", box=box_id, outcome=outcome, reason=reason)

    def attempt(box: BoxObservation, target: PlaceTarget, forced: bool, purpose: str) -> SkillResult:
        item = items[box.id]
        item.pick_attempts += 1
        item.forced_attempts += int(forced)
        state["steps"] += 1
        outcome = picker.pick_and_place(box, target)
        last_action[box.id] = "pick"
        for other in outcome.extra_ids:
            last_action[other] = "pick"
        if outcome.status == "placed":
            item.picked += 1
        elif outcome.status == "grasp_failed":
            item.grasp_failures += 1
        elif outcome.status == "dropped":
            item.drops += 1
        elif outcome.status == "double_pick":
            item.double_picks += 1
        elif outcome.status == "unreachable":
            item.unreachable += 1
        if outcome.status != "placed":
            last_failure[box.id] = outcome.status
        log(
            "pick", box=box.id, purpose=purpose, forced=forced, status=outcome.status,
            detail=outcome.detail, extra=list(outcome.extra_ids), duration=round(outcome.duration, 3),
        )
        return outcome

    def isolate(box: BoxObservation, reason: str, try_robot: bool) -> None:
        """격리 트레이로 옮긴다. 로봇이 못 하면 사람이 가져간다."""
        if try_robot and workcell.tray_target is not None and picker.can_pick(box, workcell.tray_target):
            outcome = attempt(box, workcell.tray_target, not box.graspable, "tray")
            if outcome.status == "placed" and isolation.contains(box.id):
                isolation.hand_over(box.id)  # 트레이는 사람이 바로 비운다고 본다
                finish(box.id, ISOLATED_TRAY, reason)
                return
        isolation.hand_over(box.id)
        finish(box.id, ISOLATED_MANUAL, reason)

    def target_for(box: BoxObservation) -> PlaceTarget:
        if workcell.tray_target is None:  # 격리 트레이가 없는 구성: 바코드 면을 가리지 않고 모두 놓을 자리로 보낸다
            return workcell.scan_target
        upright = box.barcode_face in (BarcodeFace.TOP, BarcodeFace.OCCLUDED)
        return workcell.scan_target if upright else workcell.tray_target

    while pending:
        # 관측에서 사라진 박스는 작업면 밖으로 떨어진 것이다.
        seen = {box.id for box in obs.boxes}
        for box_id in sorted(pending - seen):
            isolation.hand_over(box_id)
            finish(box_id, FELL, f"during_{last_action.get(box_id, 'other')}")
        remaining = sorted((box for box in obs.boxes if box.id in pending), key=_priority)
        if not remaining:
            break
        if state["steps"] >= params.max_steps_per_box * len(items):
            for box in remaining:
                isolation.hand_over(box.id)
                finish(box.id, ISOLATED_MANUAL, "step_limit")
            result.stop_reason = "step_limit"
            break

        # 시도 횟수를 다 쓴 박스는 격리로 넘긴다.
        exhausted = next((box for box in remaining if items[box.id].pick_attempts >= params.max_attempts), None)
        if exhausted is not None:
            isolate(exhausted, last_failure.get(exhausted.id, "attempts"), try_robot=exhausted.graspable)
            obs = workcell.perception.observe()
            continue

        def ready(observation: Observation) -> list[BoxObservation]:
            boxes = sorted((b for b in observation.boxes if b.id in pending and b.graspable), key=_priority)
            return [b for b in boxes if picker.can_pick(b, target_for(b))]

        candidates = ready(obs)
        forced = False
        if not candidates and mode == MODE_PUSH:
            reveal = reveal_by_pushing(workcell, policy, params.max_pushes, observation=obs, ready=lambda o: bool(ready(o)))
            state["steps"] += 1
            result.push_rounds += 1
            result.pushes += reveal.push_count
            state["pushes_since"] += reveal.push_count
            if reveal.push_count:
                for box in obs.boxes:
                    last_action[box.id] = "push"
            log(
                "push_round", pushes=reveal.push_count, stop=reveal.stop_reason,
                boxes_before=len(remaining), boxes_after=sum(b.id in pending for b in reveal.observation.boxes),
                pickable_after=len(ready(reveal.observation)),
                detail=[
                    {
                        "target": p.target_id, "start": [round(v, 3) for v in p.start], "direction": [round(v, 2) for v in p.direction],
                        "distance": round(p.distance, 3), "status": p.status, "moved": p.moved, "graspable_after": p.graspable_after,
                    }
                    for p in reveal.pushes
                ],
            )
            obs = reveal.observation
            if reveal.stop_reason != "graspable":
                # 밀어도 집을 수 있는 박스가 생기지 않았다. 남은 박스를 사람에게 넘긴다.
                seen = {box.id for box in obs.boxes}
                for box_id in sorted(pending - seen):
                    isolation.hand_over(box_id)
                    finish(box_id, FELL, "during_push")
                for box in sorted((b for b in obs.boxes if b.id in pending), key=_priority):
                    isolation.hand_over(box.id)
                    finish(box.id, ISOLATED_MANUAL, f"not_graspable:{box.reason or 'unreachable'}")
                result.stop_reason = "push_failed"
                break
            continue
        if not candidates and mode == MODE_STRICT:
            for box in remaining:
                isolation.hand_over(box.id)
                finish(box.id, ISOLATED_MANUAL, f"not_graspable:{box.reason or 'unreachable'}")
            result.stop_reason = "nothing_graspable"
            break
        if not candidates:
            # (나) 밀지 않는다. 인지가 파지 불가로 본 박스를 그대로 집어 본다.
            candidates = [b for b in remaining if picker.can_pick(b, target_for(b))]
            forced = True
            if not candidates:
                for box in remaining:
                    isolation.hand_over(box.id)
                    finish(box.id, ISOLATED_MANUAL, f"not_graspable:{box.reason or 'unreachable'}")
                result.stop_reason = "nothing_pickable"
                break

        box = candidates[0]
        target = target_for(box)
        if target is workcell.tray_target:
            isolate(box, f"barcode_{box.barcode_face.value}", try_robot=True)
        else:
            outcome = attempt(box, target, forced, "scan")
            if outcome.status == "placed":
                item = items[box.id]
                item.placements += 1
                judgement = station.judge(box.id)
                item.position_error = round(judgement.position_error, 5)
                item.yaw_error = round(judgement.yaw_error, 5)
                item.normal_error = round(judgement.normal_error, 5)
                log("judge", box=box.id, success=judgement.success, detail=judgement.detail)
                if judgement.success:
                    station.discharge(box.id)
                    finish(box.id, SCANNED)
                else:
                    item.placement_failures += 1
                    last_failure[box.id] = f"misplaced:{judgement.detail}"
        obs = workcell.perception.observe()

    if not result.stop_reason:
        result.stop_reason = "done"
    result.duration = round(clock.now() - started, 3)
    return result
