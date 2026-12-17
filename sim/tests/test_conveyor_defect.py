"""움직이는 컨베이어 라인의 불량품 분류: 겉면 파손은 불량 받침으로, 읽히지 않는 바코드는 예외 받침으로."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from omniscan_sim.config import load_config
from omniscan_sim.conveyor_task import PLACED, UNREAD, LineParams, LineRecord, LineResult, has_time, run_line, summarize
from omniscan_sim.interfaces import BarcodeFace, PlaceTarget
from omniscan_sim.line_interfaces import DEFECT, EXCEPTION, PalletSlot
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import BoxSpec, conveyor_spawn_x
from omniscan_sim.sim_backend import HIDDEN_GROUP, SimWorld
from omniscan_sim.sim_conveyor import DamageSpotter, FeedItem, defect_enabled, generate_stream, make_line, resting_pose
from helpers import fake_box, fake_observation
from test_conveyor import PARAMS
from test_conveyor_scan import FakeScanLine


# ------------------------------------------------------------ 작업 논리 (시뮬레이터 없이)


class FakeDefectLine(FakeScanLine):
    """불량품이 섞여 들어오는 라인.

    `belt_defects`는 벨트 위에서 파손이 보이는 박스(처음 볼 때부터 불량으로 안다),
    `hand_defects`는 판독 자리에 들어 보였을 때 파손이 보이는 박스다.
    """

    def __init__(self, boxes, destinations, faces, belt_defects=(), hand_defects=(), **kwargs):
        super().__init__(boxes, destinations, faces, **kwargs)
        self.defect_seen = set(belt_defects)
        self.hand_defects = set(hand_defects)
        self.filled[DEFECT] = []

    def destination(self, box_id):
        return DEFECT if box_id in self.defect_seen else super().destination(box_id)

    def read(self, box_id: int) -> bool:
        if box_id in self.hand_defects:
            self.defect_seen.add(box_id)
        return super().read(box_id)

    def next_slot(self, destination):
        if destination == DEFECT:
            return PalletSlot(DEFECT, 0, PlaceTarget((0.08, -0.13), math.pi / 2.0))
        return super().next_slot(destination)


def test_box_with_damage_seen_on_the_belt_goes_to_the_defect_tray_without_being_read():
    faces = {0: BarcodeFace.BOTTOM, 1: BarcodeFace.TOP}
    line = FakeDefectLine({0: 0.05, 1: -0.2}, {0: "A", 1: "B"}, faces, belt_defects={0, 1}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.picked == [0, 1] and line.shown == []  # 읽으려고 들어 보이지 않는다
    assert line.filled[DEFECT] == [0, 1] and line.filled["A"] == [] and line.filled["B"] == []
    assert [result.records[i].destination for i in (0, 1)] == [DEFECT, DEFECT]
    assert [result.records[i].defect_seen for i in (0, 1)] == ["belt", "belt"]
    assert result.records[0].read_by == "" and result.records[0].outcome == PLACED
    summary = summarize(result, {0: 0.0, 1: 0.0}, {})
    assert (summary["to_defect"], summary["placed"], summary["unread"]) == (2, 2, 0)


def test_damage_seen_while_showing_sends_the_box_to_the_defect_tray():
    line = FakeDefectLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, hand_defects={0}, hand_readable={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.shown == [0] and line.filled[DEFECT] == [0] and line.filled["A"] == []
    record = result.records[0]
    assert (record.destination, record.defect_seen, record.outcome, record.shown) == (DEFECT, "hand", PLACED, True)


def test_box_whose_barcode_shows_but_never_reads_goes_straight_to_the_exception_pad():
    """바코드가 위로 다 보이는데 읽히지 않으면 훼손된 것이다. 들어 보이지 않고 예외 받침에 놓는다."""
    line = FakeDefectLine({0: -0.08}, {0: "A"}, {0: BarcodeFace.TOP}, belt_read_x=10.0, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.picked == [0] and line.shown == [] and line.filled[EXCEPTION] == [0]
    record = result.records[0]
    assert (record.outcome, record.destination, record.show_detail) == (UNREAD, None, "unreadable")
    assert record.started_at >= PARAMS.unreadable_wait  # 잠깐 안 읽힌 것으로는 훼손이라 보지 않는다


def test_inspecting_all_faces_shows_boxes_that_were_already_read_on_the_belt():
    params = replace(PARAMS, inspect_all=True)
    faces = {0: BarcodeFace.TOP, 1: BarcodeFace.TOP}
    line = FakeDefectLine({0: 0.05, 1: -0.2}, {0: "A", 1: "B"}, faces, hand_defects={1}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), params)
    assert line.shown == [0, 1] and line.picked == [] and line.show_all is True
    assert line.filled["A"] == [0] and line.filled[DEFECT] == [1] and line.filled[EXCEPTION] == []
    good, bad = result.records[0], result.records[1]
    assert (good.destination, good.read_by, good.defect_seen, good.shown) == ("A", "belt", "", True)
    assert (bad.destination, bad.read_by, bad.defect_seen) == (DEFECT, "belt", "hand")  # 벨트 위에서 읽혔고, 들어 보이는 동안 파손이 보였다
    plain = FakeDefectLine({0: 0.05}, {0: "A"}, {0: BarcodeFace.TOP}, reach=(-0.1, 0.22))
    run_line(plain.cell(), PARAMS)
    assert plain.shown == [] and plain.picked == [0]  # 모든 면 검사를 켜지 않으면 바로 놓는다


def test_inspecting_all_faces_places_directly_when_there_is_no_time_to_show():
    line = FakeDefectLine({0: 0.05}, {0: "A"}, {0: BarcodeFace.TOP}, reach=(-0.1, 0.22))
    line.show_delay = lambda box, stamp, velocity, station: None
    result = run_line(line.cell(), replace(PARAMS, inspect_all=True))
    assert line.shown == [] and line.picked == [0] and result.records[0].outcome == PLACED


def test_has_time_only_when_every_box_behind_can_still_be_picked():
    def obs(*xs):
        return fake_observation([fake_box(i, x, 0.0) for i, x in enumerate(xs)])

    ask = lambda o, done=frozenset(), cycle=10.0: has_time(o, 0, set(done), (0.03, 0.0), 0.24, cycle)
    assert ask(obs(0.1))  # 뒤에 박스가 없다
    assert ask(obs(0.1, -0.09)) and not ask(obs(0.1, 0.0))  # 나갈 때까지 11초, 8초
    assert not ask(obs(0.1, -0.09, -0.15))  # 둘째 박스는 13초 뒤에 나가는데 20초가 필요하다
    assert ask(obs(0.1, -0.09, -0.15), done={2}) and ask(obs(0.1, 0.0), cycle=0.0)


def test_inspecting_all_faces_is_skipped_for_a_read_box_when_boxes_are_piling_up():
    faces = {i: BarcodeFace.TOP for i in range(3)}
    line = FakeDefectLine({0: 0.05, 1: -0.05, 2: -0.3}, {0: "A", 1: "B", 2: "A"}, faces, reach=(-0.1, 0.22))
    result = run_line(line.cell(), replace(PARAMS, inspect_all=True, inspect_cycle=13.0))
    assert line.picked == [0, 1] and line.shown == [2]  # 뒤에 박스가 있는 0번과 1번은 바로 놓고, 마지막 2번은 모든 면을 본다
    assert all(result.records[i].outcome == PLACED for i in range(3))


def test_summarize_counts_boxes_sent_to_the_defect_tray():
    result = LineResult(duration=36.0, stop_reason="done")
    result.records[0] = LineRecord(0, DEFECT, PLACED, attempts=1, defect_seen="belt")
    result.records[1] = LineRecord(1, "A", PLACED, attempts=1, read_by="belt")
    result.records[2] = LineRecord(2, DEFECT, attempts=2)  # 불량으로 봤지만 놓지 못했다
    summary = summarize(result, {0: 0.0, 1: 0.0, 2: 0.0}, {2: 30.0})
    assert (summary["to_defect"], summary["placed"], summary["lost"]) == (1, 2, 1)


# ------------------------------------------------------------ 시뮬레이션


VISIBLE = {"check": "visible"}  # 이 파일은 줄의 동작을 본다. 파손은 카메라를 향한 면에 있으면 보인다고 친다(영상 검사는 test_surface_check.py)


def conf(**defect):
    return load_config("conveyor", {"conveyor": {"defect": {**VISIBLE, **defect}}})


@pytest.fixture(scope="module")
def cfg():
    return conf()


def damaged_box(cfg, barcode: str, damage: str | None, size=(0.05, 0.04, 0.04)) -> BoxSpec:
    """벨트 입구에 바로 놓인 박스. `barcode`와 `damage`는 바코드와 파손 자국이 있는 면(박스 좌표계의 이름)이다."""
    pos, quat = resting_pose(size, conveyor_spawn_x(cfg), 0.0, 0.0, False)
    return BoxSpec(id=0, size=size, mass=0.06, pos=pos, quat=quat, barcode_face=barcode, damage_face=damage)


def run_one(cfg, spec: BoxSpec, defect: str, destination="A"):
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, destination, defect=defect)])
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0))
        return result, conveyor, pallets, world.box_pos(0).copy()


def test_defects_are_on_and_the_stream_draws_them_by_the_configured_rates(cfg):
    assert defect_enabled(cfg)
    kinds = Counter()
    for seed in range(8):
        specs, feed = generate_stream(cfg, seed, count=100)
        kinds.update(item.defect for item in feed)
        assert all(spec.damage_face is not None for spec in specs)
    total = sum(kinds.values())
    assert kinds["item"] / total == pytest.approx(float(cfg.conveyor.defect.item_rate), abs=0.035)
    assert kinds["barcode"] / total == pytest.approx(float(cfg.conveyor.defect.barcode_rate), abs=0.025)


def test_stream_is_the_same_with_defects_off_except_for_the_defects(cfg):
    off = load_config("conveyor", {"conveyor": {"defect": {"enabled": False}}})
    specs_on, feed_on = generate_stream(cfg, 3)
    specs_off, feed_off = generate_stream(off, 3)
    assert [replace(spec, damage_face=None, damage_corner=(1, 1)) for spec in specs_on] == specs_off
    assert [replace(item, defect="") for item in feed_on] == feed_off
    assert all(item.defect == "" for item in feed_off)
    with SimWorld(off, specs_off) as world:  # 불량 받침도 파손 자국도 장면에 없다
        cell, conveyor, pallets = make_line(world, feed_off)
        assert not world.damage_geom and DEFECT not in pallets.slots and pallets.next_slot(DEFECT) is None


def test_only_damaged_boxes_show_the_damage_mark(cfg):
    specs = [replace(damaged_box(cfg, "top", "top"), id=i) for i in range(2)]
    with SimWorld(cfg, specs) as world:
        make_line(world, [FeedItem(0, 0.1, "A", defect="item"), FeedItem(1, 5.0, "A")])
        groups = world.model.geom_group
        assert groups[world.damage_geom[0]] != HIDDEN_GROUP and groups[world.damage_geom[1]] == HIDDEN_GROUP


def test_damage_on_the_top_face_is_seen_on_the_belt_and_the_box_goes_to_the_defect_tray(cfg):
    result, conveyor, pallets, pos = run_one(cfg, damaged_box(cfg, "bottom", "top"), "item")
    record = result.records[0]
    assert conveyor.defect_found[0][1] == "belt" and 0 not in conveyor.read_at  # 바코드는 읽지 않았다
    assert (record.outcome, record.destination, record.defect_seen, record.shown) == (PLACED, DEFECT, "belt", False)
    tray = cfg.conveyor.defect.tray.center
    assert np.linalg.norm(pos[:2] - np.array([float(tray[0]), float(tray[1])])) < float(cfg.conveyor.tolerance.position)
    assert conveyor.expected(0) == DEFECT and pallets.filled[DEFECT] == {0: 0}


def test_damage_on_an_unseen_face_escapes_unless_all_faces_are_inspected(cfg):
    """벨트 위에서 읽힌 박스는 윗면만 보인다. 아랫면의 파손은 모든 면을 보게 해야 찾는다."""
    spec = damaged_box(cfg, "top", "bottom")
    seen = conf(inspect="seen")
    result, conveyor, _, _ = run_one(seen, spec, "item")
    assert result.records[0].destination == "A" and result.records[0].outcome == PLACED  # 정상 팔레트로 나갔다
    assert conveyor.expected(0) == DEFECT and not conveyor.defect_found
    every = conf(inspect="all")
    result, conveyor, _, _ = run_one(every, spec, "item")
    record = result.records[0]
    assert conveyor.defect_found[0][1] == "hand:bottom"
    assert (record.outcome, record.destination, record.read_by, record.defect_seen, record.shown) == (PLACED, DEFECT, "belt", "hand", True)


def test_inspecting_all_faces_still_places_a_good_box_on_its_pallet(cfg):
    every = conf(inspect="all")
    result, conveyor, _, _ = run_one(every, damaged_box(every, "top", "end"), "", destination="B")
    record = result.records[0]
    assert (record.outcome, record.destination, record.read_by, record.shown) == (PLACED, "B", "belt", True)
    assert not conveyor.defect_found


@pytest.mark.parametrize("barcode,detail,shown", [("top", "unreadable", False), ("bottom", "unread", True)])
def test_box_with_a_damaged_barcode_goes_to_the_exception_pad(cfg, barcode, detail, shown):
    result, conveyor, pallets, pos = run_one(cfg, damaged_box(cfg, barcode, "end"), "barcode")
    record = result.records[0]
    assert (record.outcome, record.destination, record.show_detail, record.shown) == (UNREAD, None, detail, shown)
    assert 0 not in conveyor.read_at and conveyor.expected(0) == EXCEPTION
    pad = cfg.conveyor.scan.exception.center
    assert np.linalg.norm(pos[:2] - np.array([float(pad[0]), float(pad[1])])) < 0.02


def test_damage_spotter_sees_the_mark_only_on_a_face_turned_to_the_camera(cfg):
    specs = [replace(damaged_box(cfg, "bottom", face), id=i) for i, face in enumerate(("top", "bottom", "side"))]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, _ = make_line(world, [FeedItem(i, 100.0 + i, "A", defect="item") for i in range(3)])  # 들어오기 전이다
        for i, x in enumerate((-0.1, 0.0, 0.1)):  # 카메라 아래에 나란히 놓는다
            world.put_box(i, (x, 0.0, 0.021), (1.0, 0.0, 0.0, 0.0))
        world.step(50)
        spotter = DamageSpotter(world, conveyor, cfg.conveyor.defect)
        seen = [spotter.look(i, world.camera.name, world.camera.position, "belt") for i in range(3)]
        assert seen == [True, False, False]
        assert conveyor.destination(0) == DEFECT and conveyor.destination(1) is None
