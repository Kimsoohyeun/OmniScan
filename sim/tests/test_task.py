"""M5: 더미 하나를 끝까지 처리하는 작업 논리. 시뮬레이터 없이 가짜 장비로 확인한다."""

import dataclasses
import math

import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config
from omniscan_sim.interfaces import (
    BarcodeFace,
    Clock,
    IsolationStation,
    Perception,
    Picker,
    PlacementJudgement,
    PlaceTarget,
    PushAction,
    Pusher,
    ScanStation,
    SkillResult,
    Workcell,
)
from omniscan_sim.push_policy import PushPolicy
from omniscan_sim.task import (
    FELL,
    ISOLATED_MANUAL,
    ISOLATED_TRAY,
    MODE_DIRECT,
    MODE_PUSH,
    MODE_STRICT,
    SCANNED,
    TaskParams,
    passive_check,
    process_pile,
)

SCAN = PlaceTarget((0.17, 0.0), 0.0)
TRAY = PlaceTarget((-0.17, 0.15), 0.0)


@pytest.fixture(scope="module")
def params():
    return TaskParams.from_config(load_config())


class FakeCell(Clock, Perception, Picker, Pusher, ScanStation, IsolationStation):
    """박스 목록만 가진 가짜 워크셀. 집기와 밀기의 결과는 테스트가 정한다."""

    def __init__(self, boxes, pick_script=None, judge_ok=True, push_frees=True):
        self.boxes = {box.id: box for box in boxes}
        self.pick_script = pick_script or {}  # box id → 차례로 돌려줄 status 목록
        self.judge_ok = judge_ok
        self.push_frees = push_frees
        self.time = 0.0
        self.in_slot: set[int] = set()
        self.in_tray: set[int] = set()
        self.handed: list[int] = []
        self.discharged: list[int] = []
        self.pushes = 0
        self.picks: list[tuple[int, str]] = []

    # Clock, Perception
    def now(self):
        return self.time

    def observe(self):
        return fake_observation(list(self.boxes.values()))

    # Picker
    def can_pick(self, box, target=None):
        return True

    def pick_and_place(self, box, target):
        self.time += 5.0
        script = self.pick_script.get(box.id, [])
        status = script.pop(0) if script else "placed"
        self.picks.append((box.id, "tray" if target is TRAY else "scan"))
        if status == "placed":
            del self.boxes[box.id]
            (self.in_tray if target is TRAY else self.in_slot).add(box.id)
        elif status == "fall":  # 옮기다 작업면 밖으로 떨어뜨렸다
            del self.boxes[box.id]
            status = "dropped"
        extra = (99,) if status == "double_pick" else ()
        return SkillResult(status == "placed", status, 5.0, "", extra)

    # Pusher
    def can_push(self, action):
        return True

    def push(self, action):
        self.time += 4.0
        self.pushes += 1
        if self.push_frees:  # 밀면 대상 박스가 옆으로 옮겨져 파지 가능해진다
            box = self.boxes[action.target_id]
            moved = (box.position[0] + 0.03, box.position[1], box.position[2])
            self.boxes[box.id] = dataclasses.replace(
                box, position=moved, graspable=True, reason="", grasp_yaw=box.yaw + math.pi / 2, grasp_width=box.size[1]
            )
        return SkillResult(True, "pushed", 4.0)

    # ScanStation
    def judge(self, box_id):
        ok = self.judge_ok if isinstance(self.judge_ok, bool) else self.judge_ok(box_id)
        return PlacementJudgement(ok, 0.0, 0.001, 0.0, "" if ok else "yaw")

    def discharge(self, box_id):
        self.discharged.append(box_id)
        self.in_slot.discard(box_id)

    # IsolationStation
    def contains(self, box_id):
        return box_id in self.in_tray

    def hand_over(self, box_id):
        self.handed.append(box_id)
        self.boxes.pop(box_id, None)
        self.in_tray.discard(box_id)

    def workcell(self):
        zone = ((-0.12, 0.12), (-0.075, 0.075))
        return Workcell(self, self, self, zone, ((-0.2, 0.3), (-0.1, 0.1)), self, self, SCAN, TRAY, self)


class PushFirstBlocked(PushPolicy):
    """파지 불가인 첫 박스를 +x로 미는 가짜 정책."""

    def __init__(self):
        pass

    def propose(self, obs):
        return [
            PushAction((b.position[0] - 0.05, b.position[1]), (1.0, 0.0), 0.03, 0.012, b.id)
            for b in obs.boxes
            if not b.graspable
        ]


def outcomes(result):
    return {item.box_id: item.outcome for item in result.items}


# ---- (가) 개입 없음의 판정 ----


def test_passive_check(params):
    ok = fake_box(0, 0.0, 0.005, yaw=math.radians(5), graspable=True)
    assert passive_check(ok, params) == (True, "")
    assert passive_check(fake_box(1, -0.1, 0.0, yaw=math.pi), params)[0]  # x 위치와 180도 회전은 따지지 않는다
    assert passive_check(fake_box(2, 0.0, 0.03), params) == (False, "off_line")
    assert passive_check(fake_box(3, 0.0, 0.0, yaw=math.radians(40)), params) == (False, "yaw")
    assert passive_check(fake_box(4, 0.0, 0.0, tilt=math.radians(20)), params) == (False, "tilted")
    side = dataclasses.replace(fake_box(5, 0.0, 0.0), barcode_face=BarcodeFace.SIDE)
    assert passive_check(side, params) == (False, "barcode_side")
    hidden = dataclasses.replace(fake_box(6, 0.0, 0.0), barcode_face=BarcodeFace.OCCLUDED)
    assert passive_check(hidden, params) == (False, "barcode_occluded")


# ---- 더미 처리 ----


def test_all_graspable_boxes_are_scanned(params):
    cell = FakeCell([fake_box(i, -0.08 + 0.08 * i, 0.03, graspable=True) for i in range(3)])
    result = process_pile(cell.workcell(), None, params, MODE_DIRECT)
    assert outcomes(result) == {0: SCANNED, 1: SCANNED, 2: SCANNED}
    assert sorted(cell.discharged) == [0, 1, 2]
    assert result.stop_reason == "done" and result.pushes == 0
    assert result.duration == pytest.approx(15.0)
    assert [item.time_spent for item in sorted(result.items, key=lambda i: i.order)] == [5.0, 5.0, 5.0]
    assert [cell.picks[0][0], cell.picks[-1][0]] == [2, 0]  # 높이와 가려짐이 같으면 스캔 슬롯에 가까운 것부터


def test_push_mode_pushes_only_when_nothing_is_graspable(params):
    cell = FakeCell([fake_box(0, -0.05, 0.0, graspable=True), fake_box(1, 0.02, 0.0), fake_box(2, 0.02, 0.045)])
    result = process_pile(cell.workcell(), PushFirstBlocked(), params, MODE_PUSH)
    assert outcomes(result) == {0: SCANNED, 1: SCANNED, 2: SCANNED}
    assert cell.pushes == 2 and result.pushes == 2 and result.push_rounds == 2
    by_id = {item.box_id: item for item in result.items}
    assert by_id[0].pushes_before == 0  # 처음부터 집을 수 있던 박스 앞에서는 밀지 않았다
    assert by_id[1].pushes_before == 1 and by_id[2].pushes_before == 1
    assert sum(item.pushes_before for item in result.items) == result.pushes
    assert [e["kind"] for e in result.events[:3]] == ["pick", "judge", "finish"]


def test_push_failure_hands_remaining_boxes_to_person(params):
    cell = FakeCell([fake_box(0, 0.0, 0.0), fake_box(1, 0.0, 0.045)], push_frees=False)
    result = process_pile(cell.workcell(), PushFirstBlocked(), params, MODE_PUSH)
    assert outcomes(result) == {0: ISOLATED_MANUAL, 1: ISOLATED_MANUAL}
    assert all(item.reason == "not_graspable:blocked" for item in result.items)
    assert result.stop_reason == "push_failed" and sorted(cell.handed) == [0, 1]
    assert cell.picks == []  # 파지 불가인 박스를 억지로 집지 않는다


def test_direct_mode_picks_ungraspable_boxes_without_pushing(params):
    cell = FakeCell([fake_box(0, 0.0, 0.0), fake_box(1, 0.0, 0.045)], pick_script={1: ["grasp_failed"] * 5})
    result = process_pile(cell.workcell(), None, params, MODE_DIRECT)
    assert cell.pushes == 0
    assert outcomes(result) == {0: SCANNED, 1: ISOLATED_MANUAL}
    by_id = {item.box_id: item for item in result.items}
    assert by_id[0].forced_attempts == 1 and by_id[1].forced_attempts == params.max_attempts
    assert by_id[1].grasp_failures == params.max_attempts and by_id[1].reason == "grasp_failed"


def test_double_pick_is_counted_and_retried(params):
    cell = FakeCell([fake_box(0, 0.0, 0.0, graspable=True)], pick_script={0: ["double_pick"]})
    result = process_pile(cell.workcell(), None, params, MODE_DIRECT)
    item = result.items[0]
    assert item.outcome == SCANNED and item.double_picks == 1 and item.pick_attempts == 2 and item.picked == 1


def test_misplaced_box_is_retried_then_isolated_to_tray(params):
    cell = FakeCell([fake_box(0, 0.0, 0.0, graspable=True)], judge_ok=False)
    # 놓았지만 판정에서 떨어지면 박스는 슬롯 근처에 남는다. 가짜 셀에서는 다시 보이게 되돌려 준다.
    original = cell.pick_and_place

    def place_and_leave(box, target):
        outcome = original(box, target)
        if target is SCAN and outcome.status == "placed":
            cell.boxes[box.id] = dataclasses.replace(box, position=(0.19, 0.0, box.position[2]))
        return outcome

    cell.pick_and_place = place_and_leave
    result = process_pile(cell.workcell(), None, params, MODE_DIRECT)
    item = result.items[0]
    assert item.outcome == ISOLATED_TRAY and item.reason == "misplaced:yaw"
    assert item.placements == params.max_attempts and item.placement_failures == params.max_attempts
    assert cell.picks[-1] == (0, "tray") and cell.handed == [0] and cell.discharged == []


def test_box_with_barcode_on_side_goes_to_tray(params):
    side = dataclasses.replace(fake_box(0, 0.0, 0.0, graspable=True), barcode_face=BarcodeFace.SIDE)
    cell = FakeCell([side, fake_box(1, 0.06, 0.0, graspable=True)])
    result = process_pile(cell.workcell(), None, params, MODE_DIRECT)
    assert outcomes(result) == {0: ISOLATED_TRAY, 1: SCANNED}
    assert result.items[0].reason == "barcode_side" and (0, "tray") in cell.picks


def test_box_that_disappears_is_recorded_as_fallen(params):
    cell = FakeCell([fake_box(0, 0.0, 0.0, graspable=True), fake_box(1, 0.06, 0.0, graspable=True)], pick_script={0: ["fall"]})
    result = process_pile(cell.workcell(), None, params, MODE_DIRECT)
    assert outcomes(result) == {0: FELL, 1: SCANNED}
    assert result.items[0].reason == "during_pick" and result.items[0].drops == 1 and 0 in cell.handed


def test_step_limit_stops_endless_retries(params):
    limited = dataclasses.replace(params, max_attempts=100, max_steps_per_box=2)
    cell = FakeCell([fake_box(0, 0.0, 0.0, graspable=True)], pick_script={0: ["grasp_failed"] * 50})
    result = process_pile(cell.workcell(), None, limited, MODE_DIRECT)
    assert result.stop_reason == "step_limit" and result.items[0].outcome == ISOLATED_MANUAL
    assert result.items[0].pick_attempts == 2


def test_strict_mode_stops_when_nothing_is_graspable(params):
    """판정대로만 집기: 집을 수 있다고 본 박스만 집고, 남은 것은 밀지도 억지로 집지도 않는다."""
    cell = FakeCell([fake_box(0, -0.05, 0.0, graspable=True), fake_box(1, 0.02, 0.0), fake_box(2, 0.02, 0.045)])
    result = process_pile(cell.workcell(), None, params, MODE_STRICT)
    assert outcomes(result) == {0: SCANNED, 1: ISOLATED_MANUAL, 2: ISOLATED_MANUAL}
    assert result.stop_reason == "nothing_graspable" and cell.pushes == 0
    assert [box_id for box_id, _ in cell.picks] == [0] and sorted(cell.handed) == [1, 2]


def test_without_isolation_tray_every_box_goes_to_the_drop_spot(params):
    """격리 트레이가 없는 구성(고정 트레이 + 한 팔): 바코드가 옆이어도, 놓기가 틀려도 격리 트레이로 보내지 않는다."""
    side = dataclasses.replace(fake_box(0, 0.0, 0.0, graspable=True), barcode_face=BarcodeFace.SIDE)
    cell = FakeCell([side, fake_box(1, 0.06, 0.0, graspable=True)], judge_ok=lambda box_id: box_id == 0)
    workcell = dataclasses.replace(cell.workcell(), tray_target=None)
    result = process_pile(workcell, None, params, MODE_DIRECT)
    assert all(where == "scan" for _, where in cell.picks)
    assert outcomes(result)[0] == SCANNED and outcomes(result)[1] != ISOLATED_TRAY


def test_push_round_records_pickable_boxes_after_pushing(params):
    cell = FakeCell([fake_box(0, 0.0, 0.0), fake_box(1, 0.0, 0.045)])
    result = process_pile(cell.workcell(), PushFirstBlocked(), params, MODE_PUSH)
    rounds = [e for e in result.events if e["kind"] == "push_round"]
    assert rounds and rounds[0]["boxes_before"] == 2 and rounds[0]["boxes_after"] == 2
    assert 1 <= rounds[0]["pickable_after"] <= 2


def test_unknown_mode_is_rejected(params):
    with pytest.raises(ValueError):
        process_pile(FakeCell([]).workcell(), None, params, "none")
