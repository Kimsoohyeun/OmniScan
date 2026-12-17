"""움직이는 컨베이어 라인의 바코드 읽기: 벨트 위에서 읽기, 집어서 판독 자리에 들어 보이기, 예외 받침."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config
from omniscan_sim.geometry import quat_to_mat
from omniscan_sim.conveyor_task import NO_DESTINATION, PLACED, UNREAD, BoxMemory, LineParams, LineRecord, LineResult, run_line, summarize
from omniscan_sim.interfaces import BarcodeFace, PlaceTarget, SkillResult
from omniscan_sim.line_interfaces import EXCEPTION, HandScanner, LineCell, PalletSlot, ShowStation
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import box_at, conveyor_spawn_x
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_conveyor import BARCODE_FACES, FeedItem, barcode_toward, generate_stream, make_line, resting_pose, scan_enabled
from test_conveyor import PARAMS, SPEED, FakeLine

STATION = ShowStation(center=(0.0, 0.1), yaws=(0.0, math.pi), dwell=0.3)


# ------------------------------------------------------------ 작업 논리 (시뮬레이터 없이)


class FakeScanLine(FakeLine, HandScanner):
    """바코드를 읽어야 목적지를 아는 라인.

    `faces`는 박스의 바코드 면, `belt_read_x`는 상단 카메라가 읽는 자리(이 x를 지난 뒤에 위를 향한 바코드가 읽힌다),
    `hand_readable`은 들어 보였을 때 읽히는 박스다.
    """

    def __init__(self, boxes, destinations, faces, hand_readable=(), belt_read_x=-1.0, flicker=(), **kwargs):
        super().__init__(boxes, destinations, **kwargs)
        self.faces = faces
        self.hand_readable = set(hand_readable)
        self.belt_read_x = belt_read_x
        self.flicker = set(flicker)  # 한 장면에만 나타나는 박스(잘못 찾은 것)
        self.read_ids: set[int] = set()
        self.filled[EXCEPTION] = []
        self.shown: list[int] = []
        self.looks = 0

    def observe(self):
        self.looks += 1
        boxes = []
        for i in self.start_x:
            if i in self.gone or self.x(i) > 0.225 or (i in self.flicker and self.looks != 3):
                continue
            boxes.append(replace(fake_box(i, self.x(i), 0.0, graspable=True), barcode_face=self.faces.get(i, BarcodeFace.TOP)))
            if boxes[-1].barcode_face == BarcodeFace.TOP and self.x(i) >= self.belt_read_x:
                self.read_ids.add(i)
        obs = fake_observation(boxes)
        return type(obs)(obs.boxes, obs.heightmap, self.clock.t, 0.0)

    def more_coming(self) -> bool:
        return any(i not in self.gone and i not in self.flicker and self.x(i) <= 0.225 for i in self.start_x)

    def destination(self, box_id):
        return self.destinations.get(box_id) if box_id in self.read_ids else None

    def read(self, box_id: int) -> bool:
        if box_id in self.hand_readable:
            self.read_ids.add(box_id)
        return box_id in self.read_ids

    def show_delay(self, box, stamp, velocity, station):
        return 0.0 if self.reach[0] <= box.position[0] <= self.reach[1] else None

    def pick_show_place(self, box, stamp, velocity, station, read, fallback, regrasp=False, show_all=False, glance=None):
        self.shown.append(box.id)
        self.show_all = show_all
        status = self.statuses.pop(0) if self.statuses else "placed"
        self.clock.t += 8.0  # 집어서 판독 자리까지
        if status != "placed":
            return SkillResult(False, status, 8.0)
        self.gone.add(box.id)
        self.target = read()
        if show_all:  # 남은 자세도 보인다. 마지막에 받은 자리에 놓는다
            self.target = read() or self.target
        self.target = self.target or fallback
        self.clock.t += 3.0  # 놓고 돌아오기
        return SkillResult(True, "placed", 11.0, "unread" if self.target is fallback else "read:0")

    def next_slot(self, destination):
        if destination == EXCEPTION:
            return PalletSlot(EXCEPTION, 0, PlaceTarget((0.06, 0.105), 0.0))
        return super().next_slot(destination)

    def cell(self) -> LineCell:
        return LineCell(clock=self.clock, perception=self, belt=self, sorter=self, pallets=self, picker=self, scanner=self, station=STATION)


def test_box_with_the_barcode_up_is_picked_only_after_the_belt_camera_reads_it():
    line = FakeScanLine({0: -0.05}, {0: "A"}, {0: BarcodeFace.TOP}, belt_read_x=-0.02, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.picked == [0] and line.shown == []
    assert result.records[0].started_at == pytest.approx(0.03 / SPEED, abs=0.25)  # 닿는 범위 안이었지만 읽힐 때까지 기다렸다
    assert result.records[0].outcome == PLACED and result.records[0].read_by == "belt"


def test_box_with_a_hidden_barcode_is_shown_to_the_station_and_placed_where_it_reads():
    faces = {0: BarcodeFace.BOTTOM, 1: BarcodeFace.SIDE}
    line = FakeScanLine({0: 0.05, 1: -0.2}, {0: "B", 1: "A"}, faces, hand_readable={0, 1}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.shown == [0, 1] and line.picked == []
    assert line.filled == {"A": [1], "B": [0], EXCEPTION: []}
    assert [result.records[i].outcome for i in (0, 1)] == [PLACED, PLACED]
    assert [result.records[i].destination for i in (0, 1)] == ["B", "A"]
    assert result.records[0].read_by == "hand" and result.records[0].show_detail == "read:0"
    summary = summarize(result, {0: 0.0, 1: 0.0}, {})
    assert (summary["read_in_hand"], summary["read_on_belt"], summary["unread"]) == (2, 0, 0)


def test_box_that_never_reads_goes_to_the_exception_pad_and_is_not_touched_again():
    line = FakeScanLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.shown == [0] and line.filled == {"A": [], "B": [], EXCEPTION: [0]}
    record = result.records[0]
    assert record.outcome == UNREAD and record.destination is None and record.read_by == "" and record.show_detail == "unread"
    summary = summarize(result, {0: 0.0}, {})
    assert (summary["unread"], summary["placed"], summary["lost"], summary["missed"], summary["unaccounted"]) == (1, 0, 0, 0, 0)


def test_read_box_whose_destination_has_no_pallet_goes_to_the_exception_pad():
    line = FakeScanLine({0: 0.0}, {0: "Z"}, {0: BarcodeFace.BOTTOM}, hand_readable={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.filled[EXCEPTION] == [0] and result.records[0].outcome == UNREAD


def test_failed_show_is_retried_and_counted_as_lost_when_it_keeps_failing():
    line = FakeScanLine({0: -0.5}, {0: "A"}, {0: BarcodeFace.SIDE}, hand_readable={0}, reach=(-0.6, 0.22), statuses=["grasp_failed", "grasp_failed"])
    result = run_line(line.cell(), PARAMS)
    assert line.shown == [0, 0] and result.records[0].attempts == 2
    summary = summarize(result, {0: 0.0}, {0: 20.0})
    assert (summary["lost"], summary["unread"], summary["placed"]) == (1, 0, 0)


def test_unread_box_seen_in_a_single_frame_is_not_picked():
    """한 장면에만 나타난 것(잘못 찾은 것)을 들어 보이려고 팔을 보내지 않는다."""
    line = FakeScanLine({0: 0.0, 1: -0.3}, {1: "A"}, {0: BarcodeFace.SIDE, 1: BarcodeFace.TOP}, flicker={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.shown == [] and line.picked == [1] and 0 not in result.records


def test_line_without_a_station_leaves_unread_boxes_alone():
    line = FakeScanLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, hand_readable={0}, reach=(-0.1, 0.22))
    cell = replace(line.cell(), scanner=None, station=None)
    result = run_line(cell, PARAMS)
    assert line.shown == [] and line.picked == [] and result.records[0].outcome == NO_DESTINATION


def test_belt_is_slowed_when_the_first_look_does_not_read_and_restored_afterwards():
    """한 번에 읽히지 않으면 팔이 오래 비운다. 그동안 뒤따르는 박스가 지나가지 않게 벨트를 늦춘다."""
    params = replace(PARAMS, slow_ratio=0.2)
    line = FakeScanLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, reach=(-0.1, 0.22))  # 들어 보여도 읽히지 않는다
    result = run_line(line.cell(), params)
    assert line.ratios == [0.2, 1.0]
    assert [e.get("why") for e in result.events if e["kind"] == "belt"] == ["show", None]
    assert result.slow_time == pytest.approx(3.0)  # 읽기에 실패한 뒤부터 센다(동작 전체인 11초가 아니다)
    quick = FakeScanLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, hand_readable={0}, reach=(-0.1, 0.22))  # 한 번에 읽힌다
    run_line(quick.cell(), params)
    assert quick.ratios == []


def test_memory_can_be_advanced_before_the_belt_speed_changes():
    memory = BoxMemory(hold=12.0, x_max=0.3)
    seen = fake_observation([fake_box(0, -0.1, 0.0, graspable=True)])
    memory.update(type(seen)(seen.boxes, seen.heightmap, 0.0, 0.0), (0.03, 0.0), lambda i: True)
    memory.advance(5.0, (0.03, 0.0))  # 5초 동안은 원래 속도로 갔다
    empty = fake_observation([])
    later = memory.update(type(empty)(empty.boxes, empty.heightmap, 10.0, 0.0), (0.006, 0.0), lambda i: True)  # 그 뒤 5초는 느리게 갔다
    assert later.by_id(0).position[0] == pytest.approx(-0.1 + 0.15 + 0.03)


def test_summarize_counts_where_placed_boxes_were_read():
    result = LineResult(duration=36.0, stop_reason="done")
    result.records[0] = LineRecord(0, "A", PLACED, attempts=1, read_by="belt")
    result.records[1] = LineRecord(1, "B", PLACED, attempts=1, read_by="hand")
    result.records[2] = LineRecord(2, None, UNREAD, attempts=1)
    result.records[3] = LineRecord(3, "A", attempts=2, read_by="hand")  # 읽었지만 놓지 못했다
    summary = summarize(result, {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, {3: 30.0})
    assert (summary["read_on_belt"], summary["read_in_hand"], summary["unread"], summary["lost"], summary["unaccounted"]) == (1, 1, 1, 1, 0)
    assert summary["pick_failures"] == 2 and summary["placed_ratio"] == 0.5


# ------------------------------------------------------------ 시뮬레이션


@pytest.fixture(scope="module")
def cfg():
    return load_config("conveyor")


def box_with_barcode(cfg, face: str, size=(0.05, 0.04, 0.04), on_side=False, yaw=0.0, y=0.0, box_id=0):
    """벨트 입구에 놓인 박스. `face`는 바코드가 붙은 면(박스 좌표계의 이름)이다."""
    pos, quat = resting_pose(size, conveyor_spawn_x(cfg), y, math.radians(yaw), on_side)
    spec = box_at(box_id, size, 0.0, 0.0)
    return type(spec)(id=box_id, size=size, mass=0.06, pos=pos, quat=quat, barcode_face=face)


def lies_on_side(spec) -> bool:
    return abs(quat_to_mat(np.array(spec.quat))[2, 1]) > 0.5


def run_one(cfg, spec, destination="A"):
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, destination)])
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0))
        return result, conveyor, pallets, world.box_pos(0).copy(), list(cell.scanner.checks)


def test_scan_is_on_and_the_stream_draws_the_barcode_side_by_the_configured_shares(cfg):
    assert scan_enabled(cfg)
    toward = Counter()
    for seed in range(20):
        specs, feed = generate_stream(cfg, seed)
        toward.update(barcode_toward(spec.barcode_face, lies_on_side(spec)) for spec in specs)
    total = sum(toward.values())
    shares = cfg.conveyor.scan.faces
    for name in BARCODE_FACES:
        assert toward[name] / total == pytest.approx(float(shares[name]), abs=0.06), toward


def test_stream_without_scanning_is_the_same_stream_with_every_barcode_up(cfg):
    plain = load_config("conveyor", {"conveyor": {"scan": {"enabled": False}}})
    assert not scan_enabled(plain)
    with_scan, feed_a = generate_stream(cfg, 3)
    without, feed_b = generate_stream(plain, 3)
    assert [replace(item, product=None) for item in feed_a] == feed_b  # 상품은 바코드를 읽을 때만 뜻이 있다
    assert [(a.size, a.pos, a.quat, a.rgba) for a in with_scan] == [(b.size, b.pos, b.quat, b.rgba) for b in without]
    assert {barcode_toward(b.barcode_face, lies_on_side(b)) for b in without} == {"up"}


def test_destination_is_unknown_until_the_belt_camera_sees_the_barcode(cfg):
    with SimWorld(cfg, [box_with_barcode(cfg, "top")]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "B")])
        world.step(int(0.6 / 0.002))
        assert cell.perception.observe().by_id(0).reason == "occluded"  # 아직 터널 안이다
        assert cell.sorter.destination(0) is None
        world.step(int(4.0 / 0.002))
        assert cell.perception.observe().by_id(0).barcode_face == BarcodeFace.TOP
        assert cell.sorter.destination(0) == "B" and conveyor.read_at[0][1] == "belt"


def test_line_without_scanning_knows_the_destination_from_the_start(cfg):
    plain = load_config("conveyor", {"conveyor": {"scan": {"enabled": False}}})
    with SimWorld(plain, [box_with_barcode(plain, "bottom")]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "B")])
        assert cell.scanner is None and cell.station is None
        world.step(int(0.6 / 0.002))
        assert cell.sorter.destination(0) == "B"


def test_box_under_another_is_read_only_after_the_box_on_top_is_taken_away(cfg):
    """겹쳐 들어온 박스: 위의 것이 아래 것의 바코드를 가린다. 위의 것을 집어 내면 아래 것이 읽힌다."""
    cfg = load_config("conveyor", {"conveyor": {"defect": {"inspect": "seen"}}})  # 벨트 위에서 읽힌 박스를 들어 보이지 않게 한다
    x = conveyor_spawn_x(cfg)
    specs = [box_at(0, (0.08, 0.04, 0.03), x, 0.0, mass=0.06), box_at(1, (0.06, 0.035, 0.025), x, 0.0, yaw=0.5, mass=0.05)]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 0.4, "B", on_top=True, offset=(0.005, 0.0))])
        world.step(int(6.0 / 0.002))
        seen = cell.perception.observe()
        assert seen.by_id(1).barcode_face == BarcodeFace.TOP and seen.by_id(0).barcode_face == BarcodeFace.OCCLUDED
        assert cell.sorter.destination(1) == "B" and cell.sorter.destination(0) is None
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0))
        picks = [e for e in result.events if e["kind"] == "pick"]
        assert [e["box"] for e in picks] == [1, 0] and not any(e["shown"] for e in picks)
        assert conveyor.read_at[0][0] >= picks[0]["t"] - 0.5  # 위의 박스를 놓은 뒤에 읽혔다
        assert [result.records[i].outcome for i in (0, 1)] == [PLACED, PLACED]
        assert pallets.filled["A"] == {0: 0} and pallets.filled["B"] == {0: 1}


@pytest.mark.parametrize(
    "face,on_side,camera",
    [("bottom", False, "bottom"), ("end", False, "side_y"), ("end_neg", False, "side_y"), ("side_neg", True, "bottom"), ("end", True, "side_y")],
)
def test_box_with_a_hidden_barcode_is_picked_shown_to_the_station_and_placed(cfg, face, on_side, camera):
    result, conveyor, pallets, pos, checks = run_one(cfg, box_with_barcode(cfg, face, on_side=on_side, yaw=20.0), "B")
    record = result.records[0]
    assert record.outcome == PLACED and record.destination == "B" and record.read_by == "hand", result.events
    assert conveyor.read_at[0][1] in (f"hand:{camera}", "hand:side_x")  # 돌리는 도중에 옆 카메라(side_x)가 먼저 읽기도 한다
    assert pallets.filled["B"] == {0: 0} and not conveyor.fell_at
    slot = pallets.slots["B"][0]
    assert np.linalg.norm(pos[:2] - np.array(slot.target.center)) < float(cfg.conveyor.tolerance.position)
    assert checks[-1]["visible"] >= float(cfg.conveyor.scan.station.min_visible)


def test_long_box_is_gripped_near_its_end_so_the_fingers_do_not_cover_the_barcode(cfg):
    """길이 80mm 박스는 돌려 잡을 수 없다. 가운데를 잡으면 손가락이 긴 옆면의 바코드를 가리므로 끝 쪽을 잡는다."""
    result, conveyor, pallets, pos, checks = run_one(cfg, box_with_barcode(cfg, "side", size=(0.08, 0.04, 0.04), yaw=20.0), "A")
    record = result.records[0]
    assert record.outcome == PLACED and record.attempts == 1 and "regrasp" not in record.show_detail, result.events
    assert conveyor.read_at[0][1] == "hand:side_x"  # 손가락이 잡은 면을 보는 카메라가 읽었다
    slot = pallets.slots["A"][0]
    assert np.linalg.norm(pos[:2] - np.array(slot.target.center)) < float(cfg.conveyor.tolerance.position)  # 끝을 잡았어도 박스 중심이 자리에 온다


def test_box_whose_barcode_is_under_a_finger_is_put_down_and_regrasped_the_other_way(cfg):
    """손가락이 잡은 면에 바코드가 있으면 들어 보여도 읽히지 않는다. 예외 받침에 내려놓고 90° 돌려 잡아 다시 보인다."""
    result, conveyor, pallets, pos, checks = run_one(cfg, box_with_barcode(cfg, "end", size=(0.04, 0.04, 0.04), yaw=20.0), "B")
    record = result.records[0]
    assert record.outcome == PLACED and record.read_by == "hand" and record.show_detail.startswith("read:regrasp"), result.events
    assert [c for c in checks if c["camera"] == "side_x" and 0.0 < c["visible"] < float(cfg.conveyor.scan.station.min_visible)]  # 손가락에 가려 덜 보였다
    assert any(e["kind"] == "belt" and e["slow"] and e.get("why") == "show" for e in result.events)  # 동작이 길어져 벨트를 늦췄다
    assert pallets.filled["B"] == {0: 0} and not conveyor.fell_at


def test_box_that_cannot_be_read_is_left_on_the_exception_pad(cfg):
    blind = load_config("conveyor", {"conveyor": {"scan": {"station": {"min_visible": 1.5}}}})  # 판독 자리에서는 아무것도 읽히지 않는다
    specs = [box_with_barcode(blind, "bottom", box_id=0), box_with_barcode(blind, "bottom", box_id=1)]
    with SimWorld(blind, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 30.0, "B")])
        result = run_line(cell, LineParams.from_config(blind), policy=make_policy("rule", blind, 0))
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        assert [result.records[i].outcome for i in (0, 1)] == [UNREAD, UNREAD], result.events
        assert (summary["unread"], summary["placed"], summary["lost"], summary["missed"], summary["unaccounted"]) == (2, 0, 0, 0, 0)
        pad = blind.conveyor.scan.exception
        assert np.linalg.norm(world.box_pos(1)[:2] - np.array([float(v) for v in pad.center])) < 0.02  # 받침 위에 있다
        assert 0 in world.removed and pallets.exceptions_cleared == 1  # 먼저 놓인 박스는 다음 박스를 놓기 전에 치웠다
        assert pallets.exchanges == 0 and pallets.shipped == {"A": 0, "B": 0} and not conveyor.fell_at


def test_station_camera_reads_only_a_plate_that_faces_it_and_is_whole_in_the_image(cfg):
    with SimWorld(cfg, [box_at(0, (0.05, 0.04, 0.04), 0.0, 0.0, mass=0.06, barcode_face="side")]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        world.step(int(0.5 / 0.002))
        scanner, (sx, sy) = cell.scanner, cell.station.center

        def held(x, y, yaw):  # 판독 자리 높이에 떠 있는 박스(팔은 대기 자세라 가리지 않는다)
            world.put_box(0, (x, y, 0.08), (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
            world.step(1)
            return scanner.visible(0, "side_y")

        ratio, facing = held(sx, sy, 0.0)  # 바코드 면(+y)이 벨트 건너편 카메라를 마주 본다
        assert ratio == pytest.approx(1.0) and facing > 0.99
        assert held(sx, sy, math.pi)[0] == 0.0  # 등을 돌렸다
        assert held(sx, sy, math.radians(60.0))[0] == 0.0  # 너무 비스듬하다
        assert held(sx + 0.075, sy, 0.0)[0] == 0.0  # 영상 가장자리에 걸려 판이 잘렸다
        assert cell.sorter.destination(0) is None and not scanner.read(0) and cell.sorter.destination(0) is None
        held(sx, sy, 0.0)
        assert scanner.read(0) and cell.sorter.destination(0) == "A" and conveyor.read_at[0][1] == "hand:side_y"
