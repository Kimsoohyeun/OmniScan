"""움직이는 컨베이어 라인의 뒤집기 받침: 위에서 읽히지 않는 박스를 받침에 놓고 굴려서 읽는다."""

from __future__ import annotations

import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from helpers import fake_box
from omniscan_sim.config import load_config
from omniscan_sim.conveyor_task import PICK_FAILED, PLACED, UNREAD, LineParams, LineRecord, LineResult, run_line, summarize
from omniscan_sim.geometry import yaw_to_quat
from omniscan_sim.interfaces import BarcodeFace, PlaceTarget, SkillResult
from omniscan_sim.line_interfaces import DEFECT, EXCEPTION, FlipStation, Flipper, LineCell
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import BoxSpec, conveyor_spawn_x, flip_plate, scan_camera_name
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_conveyor import FeedItem, make_line, resting_pose
from omniscan_sim.sim_workcell import make_driver
from test_conveyor import PARAMS
from test_conveyor_scan import FakeScanLine

FLIP = {"conveyor": {"scan": {"hidden": "flip"}, "defect": {"enabled": False}}}
LANDING = PlaceTarget((-0.05, 0.1), 0.0, 0.005)


# ------------------------------------------------------------ 작업 논리 (시뮬레이터 없이)


class FakeFlipLine(FakeScanLine, FlipStation, Flipper):
    """뒤집기 받침이 있는 라인. 받침에는 박스가 하나만 있다.

    `reads_after`는 박스별로 "이만큼 굴리면 바코드가 카메라에 보여 읽힌다"는 횟수다(없으면 끝내 읽히지 않는다).
    `in_hand`의 박스는 받침으로 가져가는 동안, `in_tilt`의 박스는 굴리려고 기울이는 동안 읽힌다.
    `no_turn`의 박스는 90° 돌려 굴릴 수 없고, `no_flip`의 박스는 받침에서 굴릴 방법이 없다.
    `seen_after`는 이만큼 굴리면 여섯 면을 다 본 것이 되는 횟수다.
    """

    def __init__(self, boxes, destinations, faces, reads_after=None, in_hand=(), in_tilt=(), no_turn=(), no_flip=(), seen_after=99, take_statuses=(), roll_statuses=(), slips=(), **kwargs):
        super().__init__(boxes, destinations, faces, **kwargs)
        self.reads_after = dict(reads_after or {})
        self.no_turn, self.no_flip, self.slips = set(no_turn), set(no_flip), set(slips)
        self.in_hand, self.in_tilt, self.seen_after, self.holding = set(in_hand), set(in_tilt), seen_after, ""
        self.rests = 0
        self.take_statuses, self.roll_statuses = list(take_statuses), list(roll_statuses)
        self.on_plate: int | None = None
        self.rolled: dict[int, list[bool]] = {}
        self.landed: list[int] = []
        self.taken: list[tuple[int, PlaceTarget]] = []

    # FlipStation
    def look(self):
        if self.on_plate is None:
            return ()
        box_id = self.on_plate
        if len(self.rolled.get(box_id, [])) >= self.reads_after.get(box_id, 10**6):
            self.read_ids.add(box_id)
        return (replace(fake_box(box_id, -0.05, 0.1, graspable=True), barcode_face=BarcodeFace.SIDE),)

    def read(self, box_id):
        if box_id in (self.in_hand if self.holding == "carry" else self.in_tilt):
            self.read_ids.add(box_id)
        return box_id in self.read_ids

    def seen_all(self, box_id):
        return len(self.rolled.get(box_id, [])) >= self.seen_after

    def rest(self):
        self.rests += 1

    # Flipper
    def bring(self, box, stamp, velocity, read):
        outcome = super().pick_moving(box, stamp, velocity, LANDING)
        if outcome.status != "placed":
            return outcome
        self.holding = "carry"
        target = read()
        if target is not None:
            self.taken.append((box.id, target))
            return outcome
        self.landed.append(box.id)
        self.on_plate = box.id
        return SkillResult(True, "landed", outcome.duration)

    def can_flip(self, box):
        return box.id not in self.no_flip

    def landing(self, box):
        return LANDING

    def can_roll(self, box, switch=False):
        return not switch or box.id not in self.no_turn

    def roll(self, box, switch=False, read=None):
        status = self.roll_statuses.pop(0) if self.roll_statuses else "rolled"
        self.clock.t += 6.0
        self.holding = "tilt"
        target = read()
        if target is not None:
            self.on_plate = None
            self.taken.append((box.id, target))
            return SkillResult(True, "placed", 6.0)
        if status == "rolled":
            self.rolled.setdefault(box.id, []).append(switch)
        if box.id in self.slips:  # 굴리다가 받침 밖으로 떨어뜨렸다
            self.on_plate = None
        return SkillResult(status == "rolled", status, 9.0)

    def take(self, box, target):
        status = self.take_statuses.pop(0) if self.take_statuses else "placed"
        self.clock.t += 9.0
        if status == "placed":
            self.on_plate = None
            self.taken.append((box.id, target))
        return SkillResult(status == "placed", status, 9.0)

    def cell(self) -> LineCell:
        return LineCell(clock=self.clock, perception=self, belt=self, sorter=self, pallets=self, picker=self, flip=self, flipper=self)


def test_box_with_a_hidden_barcode_is_turned_and_rolled_once():
    faces = {0: BarcodeFace.BOTTOM, 1: BarcodeFace.TOP}
    line = FakeFlipLine({0: 0.05, 1: -1.2}, {0: "B", 1: "A"}, faces, reads_after={0: 1}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.landed == [0] and line.rolled[0] == [True] and line.shown == []  # 90° 돌려 굴린다. 남은 두 면이 함께 드러난다
    assert [(i, t.center) for i, t in line.taken] == [(0, (0.2, -0.13))] and line.filled["B"] == [0]
    record = result.records[0]
    assert (record.outcome, record.destination, record.read_by, record.rolls, record.show_detail) == (PLACED, "B", "plate", 1, "flip:1")
    assert result.records[1].read_by == "belt" and line.filled["A"] == [1]  # 위로 보이는 박스는 받침을 거치지 않는다
    summary = summarize(result, {0: 0.0, 1: 0.0}, {})
    assert (summary["read_on_plate"], summary["read_on_belt"], summary["rolls"], summary["placed"]) == (1, 1, 1, 2)


def test_box_read_on_the_way_to_the_plate_is_never_put_down_there():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, in_hand={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.landed == [] and line.rolled == {} and line.filled["A"] == [0]
    record = result.records[0]
    assert (record.outcome, record.read_by, record.rolls, record.show_detail) == (PLACED, "plate", 0, "flip:hand")


def test_box_visible_on_the_plate_is_taken_without_rolling():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, reads_after={0: 0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.landed == [0] and line.rolled == {} and (result.records[0].outcome, result.records[0].show_detail) == (PLACED, "flip:0")


def test_box_read_while_tilted_goes_straight_to_its_pallet():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, in_tilt={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    record = result.records[0]
    assert line.rolled == {} and line.filled["A"] == [0] and [i for i, _ in line.taken] == [0]
    assert (record.outcome, record.destination, record.show_detail, record.rolls) == (PLACED, "A", "flip:0:tilt", 0)


def test_arm_does_not_rest_between_the_steps_on_the_plate():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, reads_after={0: 2}, no_turn={0}, reach=(-0.1, 0.22))
    rests_at_take: list[int] = []
    take = line.take
    line.take = lambda box, target: (rests_at_take.append(line.rests), take(box, target))[1]
    before: list[int] = []
    bring = line.bring
    line.bring = lambda *args: (before.append(line.rests), bring(*args))[1]
    run_line(line.cell(), PARAMS)
    assert line.rolled[0] == [False, False] and rests_at_take == before  # 가져와서 두 번 굴리고 집을 때까지 대기 자세로 가지 않았다


def test_box_that_cannot_be_turned_is_rolled_twice_about_the_same_axis():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, reads_after={0: 2}, no_turn={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.rolled[0] == [False, False] and result.records[0].outcome == PLACED


def test_box_that_never_reads_goes_to_the_exception_pad():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, reach=(-0.1, 0.22))
    record = run_line(line.cell(), PARAMS).records[0]
    assert len(line.rolled[0]) == 2 and line.filled[EXCEPTION] == [0] and line.filled["A"] == []  # 굴리는 횟수의 상한
    assert (record.outcome, record.destination, record.show_detail, record.rolls) == (UNREAD, None, "unread", 2)
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.SIDE}, seen_after=1, reach=(-0.1, 0.22))
    record = run_line(line.cell(), PARAMS).records[0]
    assert (record.outcome, record.show_detail, record.rolls) == (UNREAD, "unreadable", 1)  # 여섯 면을 다 봤으면 더 굴리지 않는다


def test_box_that_cannot_be_flipped_goes_straight_to_the_exception_pad():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, no_flip={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.landed == [] and line.rolled == {} and line.filled[EXCEPTION] == [0]
    assert (result.records[0].outcome, result.records[0].show_detail) == (UNREAD, "cannot_flip")


def test_belt_is_slowed_while_the_arm_rolls_a_box():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, reads_after={0: 2}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), replace(PARAMS, slow_ratio=0.2))
    assert line.ratios[0] == 0.2 and line.ratios[-1] == 1.0
    assert [e for e in result.events if e["kind"] == "belt"][0]["why"] == "flip"


def test_belt_is_slowed_further_while_rolling_and_returns_to_the_congestion_speed():
    """굴리는 동안에는 혼잡할 때보다 더 늦추고, 끝나면 혼잡할 때의 비율로 되돌린다(혼잡이 남아 있을 때)."""
    # 가짜 벨트는 비율과 상관없이 흐른다. 굴리고 난 뒤에 1, 2번이 일하는 구간에 들어와 있게 둔다
    faces = {0: BarcodeFace.BOTTOM, 1: BarcodeFace.TOP, 2: BarcodeFace.TOP}
    line = FakeFlipLine({0: 0.0, 1: -0.85, 2: -0.9}, {0: "A", 1: "A", 2: "B"}, faces, reads_after={0: 1}, reach=(-0.1, 0.22))
    run_line(line.cell(), replace(PARAMS, slow_ratio=0.2, flip_belt_ratio=0.05))
    at = line.ratios.index(0.05)
    assert line.ratios[at + 1] == 0.2 and line.ratios[-1] == 1.0
    off = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, reads_after={0: 1}, reach=(-0.1, 0.22))
    run_line(off.cell(), replace(PARAMS, slow_ratio=None, flip_belt_ratio=0.05))
    assert set(off.ratios) <= {1.0}  # 벨트를 늦추지 않기로 했으면 굴리는 동안에도 늦추지 않는다


def test_box_left_on_the_plate_is_tried_again_and_then_the_plate_is_given_up():
    faces = {0: BarcodeFace.BOTTOM, 1: BarcodeFace.BOTTOM}
    line = FakeFlipLine({0: 0.0, 1: -0.9}, {0: "A", 1: "B"}, faces, reads_after={0: 1, 1: 1}, take_statuses=["grasp_failed"], reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert result.records[0].outcome == PLACED and result.records[0].attempts == 2  # 받침에서 한 번 못 집었고, 다시 해서 놓았다
    assert result.records[1].outcome == PLACED and line.landed == [0, 1]  # 받침이 비었으므로 다음 박스도 받침을 쓴다
    stuck = FakeFlipLine({0: 0.0, 1: -0.9}, {0: "A", 1: "B"}, faces, reads_after={0: 1, 1: 1}, take_statuses=["grasp_failed", "unreachable"], reach=(-0.1, 0.22))
    result = run_line(stuck.cell(), PARAMS)
    assert result.records[0].outcome == PICK_FAILED and stuck.on_plate == 0
    assert any(e["kind"] == "plate_blocked" for e in result.events)
    assert stuck.landed == [0] and stuck.filled[EXCEPTION] == [1]  # 받침을 못 쓰게 됐으므로 다음 박스는 바로 예외 받침에 놓는다
    assert result.records[1].show_detail == "cannot_flip"


def test_box_that_falls_off_the_plate_is_counted_as_dropped():
    line = FakeFlipLine({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, slips={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    record = result.records[0]
    assert (record.outcome, record.last_status) == (PICK_FAILED, "dropped") and line.taken == []


def test_damage_seen_on_the_plate_sends_the_box_to_the_defect_tray():
    class Damaged(FakeFlipLine):
        def destination(self, box_id):
            return DEFECT if self.rolled.get(box_id) else None  # 한 번 굴리자 위로 올라온 면에 파손이 보였다

        def next_slot(self, destination):
            self.filled.setdefault(DEFECT, [])
            return super().next_slot(destination)

    line = Damaged({0: 0.0}, {0: "A"}, {0: BarcodeFace.BOTTOM}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    record = result.records[0]
    assert (record.outcome, record.destination, record.defect_seen, record.read_by, record.rolls) == (PLACED, DEFECT, "plate", "", 1)


# ------------------------------------------------------------ 시뮬레이션


@pytest.fixture(scope="module")
def cfg():
    return load_config("conveyor", FLIP)


def test_plate_is_built_only_when_hidden_barcodes_are_read_by_flipping(cfg):
    plain = load_config("conveyor")
    assert str(plain.conveyor.scan.hidden) == "show" and flip_plate(plain) is None
    (x_lo, x_hi), (y_lo, y_hi), slope = flip_plate(cfg)
    assert y_lo > float(cfg.surface.y_range[1]) and math.degrees(slope) == pytest.approx(12.0)  # 벨트 밖, 건너편
    pad = cfg.conveyor.scan.exception
    assert x_hi < float(pad.center[0]) - float(pad.size[0]) / 2.0  # 예외 받침과 겹치지 않는다
    with SimWorld(cfg, []) as world:
        assert mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "flip_plate") >= 0
        assert mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, scan_camera_name("bottom")) < 0  # 판독 자리의 카메라는 두지 않는다
        assert mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, scan_camera_name("far")) >= 0  # 받침 카메라를 둔다
        cell, _, _ = make_line(world, [])
        assert cell.flip is not None and cell.flipper is cell.picker and cell.scanner is None and cell.station is None
    with SimWorld(plain, []) as world:
        assert mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "flip_plate") < 0
        cell, _, _ = make_line(world, [])
        assert cell.flip is None and cell.flipper is None and cell.scanner is not None


def test_arm_reaches_the_tilted_pose_and_the_tool_axis_tilts_outward(cfg):
    with SimWorld(cfg, []) as world:
        driver = make_driver(world, "arm1")
        kin = driver.kin
        tilt = math.radians(72.0)
        for roll in (0.0, math.pi / 2.0, -math.pi / 2.0):
            q = driver.solve_tilted([-0.05, 0.11, 0.05], tilt, roll=roll)
            assert q is not None
            kin._set_q(q)
            tool = kin.data.site_xmat[kin.site_id].reshape(3, 3)[:, 0]  # 도구 축(팔 좌표계. 높이 방향은 작업면과 같다)
            assert math.degrees(math.acos(float(np.clip(-tool[2], -1.0, 1.0)))) == pytest.approx(72.0, abs=1.5)  # 수직에서 72° 기울었다
        assert driver.solve_tilted([-0.05, 0.45, 0.05], tilt) is None  # 닿지 않는 자리


def on_plate(world, picker, size, on_side=False, barcode="bottom") -> None:
    """박스를 받침에 누운 채로(긴 쪽이 벨트와 나란하게) 놓는다."""
    f = picker.flip
    lying = (size[0], size[2], size[1]) if on_side else size
    center = np.array([f.x, f.y_range[0] + f.edge + lying[1] / 2.0])
    radial = picker._radial(center)
    yaw = math.atan2(radial[1], radial[0]) - math.pi / 2.0
    normal = np.array([0.0, -math.sin(f.slope), math.cos(f.slope)])
    pos = np.array([center[0], center[1], f.height(center[1])]) + normal * (lying[2] / 2.0 + 0.001)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, np.array([math.cos(f.slope / 2.0), math.sin(f.slope / 2.0), 0.0, 0.0]), np.array(yaw_to_quat(yaw)))
    if on_side:
        mujoco.mju_mulQuat(quat, quat.copy(), np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0]))
    world.put_box(0, pos, quat)
    world.step(300)


def up_axis(world) -> tuple[int, float]:
    rot = world.box_rot(0)
    axis = int(np.argmax(np.abs(rot[2, :])))
    return axis, float(rot[2, axis])


@pytest.mark.parametrize("size", [(0.05, 0.04, 0.04), (0.06, 0.04, 0.025), (0.04, 0.03, 0.025)])
def test_rolling_twice_about_the_long_axis_brings_the_bottom_face_up(cfg, size):
    spec = BoxSpec(id=0, size=size, mass=0.06, pos=(0.0, 0.0, 0.05), quat=(1.0, 0.0, 0.0, 0.0), barcode_face="bottom")
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 1e6, "A")])
        conveyor.fed_at[0] = 0.0
        on_plate(world, cell.flipper, size)
        assert up_axis(world)[0] == 2 and up_axis(world)[1] > 0.9
        seen = cell.flip.look()
        assert len(seen) == 1 and seen[0].barcode_face == BarcodeFace.BOTTOM and 0 not in conveyor.read_at
        assert cell.flipper.roll(seen[0]).status == "rolled"
        world.step(150)
        assert up_axis(world)[0] == 1  # 옆면이 위로 왔다
        seen = cell.flip.look()
        assert seen[0].barcode_face == BarcodeFace.SIDE and cell.flipper.roll(seen[0]).status == "rolled"
        world.step(150)
        axis, sign = up_axis(world)
        assert axis == 2 and sign < -0.9 and conveyor.on_plate(world.box_pos(0))  # 아랫면이 위로 왔고, 받침 위에 있다
        seen = cell.flip.look()
        assert conveyor.read_at[0][1] == "plate:far"  # 한 번 굴려 먼 쪽으로 왔을 때 받침 카메라가 이미 읽었다
        slot = pallets.next_slot("A")
        assert cell.flipper.take(seen[0], slot.target).status == "placed" and pallets.judge(0, slot).success


def test_turning_the_box_brings_an_end_face_up(cfg):
    size = (0.05, 0.04, 0.04)
    spec = BoxSpec(id=0, size=size, mass=0.06, pos=(0.0, 0.0, 0.05), quat=(1.0, 0.0, 0.0, 0.0), barcode_face="end")
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, _ = make_line(world, [FeedItem(0, 1e6, "A")])
        on_plate(world, cell.flipper, size)
        assert cell.flipper.roll(cell.flip.look()[0], switch=True).status == "rolled"
        world.step(150)
        assert up_axis(world)[0] == 0 and conveyor.on_plate(world.box_pos(0))  # 길이 축이 위를 향한다(끝면이 위로 왔다)


def test_flipper_refuses_rolls_the_gripper_or_the_plate_cannot_do(cfg):
    with SimWorld(cfg, []) as world:
        cell, _, _ = make_line(world, [])
        flipper = cell.flipper
        standard = replace(fake_box(0, -0.05, 0.104), size=(0.08, 0.04, 0.04), yaw=0.0)  # 긴 쪽(80mm)이 그리퍼보다 넓다
        assert not flipper._allowed(0.08, 0.04, 0.04, False) and flipper._allowed(0.04, 0.08, 0.04, True)
        assert flipper.can_flip(standard)  # 돌려서 굴리는 것은 된다(끝면과 아랫면까지)
        long_box = replace(standard, size=(0.15, 0.04, 0.04))
        assert not flipper.can_flip(long_box)  # 굴릴 방법이 없다
        flat = replace(standard, size=(0.06, 0.04, 0.025))
        assert flipper._allowed(0.06, 0.04, 0.025, False) and not flipper._allowed(0.04, 0.06, 0.025, True)
        landing = flipper.landing(flat)
        (x_lo, x_hi), (y_lo, y_hi), _ = flip_plate(cfg)
        assert x_lo < landing.center[0] < x_hi and y_lo < landing.center[1] - 0.02 and landing.center[1] + 0.02 < y_hi


def run_one(cfg, size, barcode: str, on_side=False):
    pos, quat = resting_pose(size, conveyor_spawn_x(cfg), 0.0, 0.3, on_side)
    spec = BoxSpec(id=0, size=size, mass=0.06, pos=pos, quat=quat, barcode_face=barcode)
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0))
        return result, conveyor, world.box_pos(0).copy()


@pytest.mark.parametrize("barcode, rolls", [("side", 0), ("end", 0), ("end_neg", 0), ("bottom", 1), ("side_neg", 1)])
@pytest.mark.parametrize("size", [(0.05, 0.04, 0.04), (0.08, 0.04, 0.04)])
def test_hidden_barcode_is_read_with_at_most_one_roll(cfg, size, barcode, rolls):
    """80mm 박스는 긴 쪽을 집을 수 없지만, 90° 돌려 한 번 굴리면 남은 두 면이 다 드러난다."""
    result, conveyor, pos = run_one(cfg, size, barcode)
    record = result.records[0]
    assert (record.outcome, record.destination, record.read_by) == (PLACED, "A", "plate") and record.rolls == rolls
    assert record.finished_at - record.started_at < 26.0  # 전에는 30~78초였다. 놓친 동작 없이 이어서 하는지 본다
    slot = conveyor.world.cfg.conveyor.pallets.A.slots[0]
    assert np.linalg.norm(pos[:2] - np.array([float(slot[0]), float(slot[1])])) < float(cfg.conveyor.tolerance.position)


def test_damaged_barcode_is_given_up_once_every_face_was_seen():
    faulty = load_config("conveyor", {"conveyor": {"scan": {"hidden": "flip"}}})
    size = (0.05, 0.04, 0.04)
    pos, quat = resting_pose(size, conveyor_spawn_x(faulty), 0.0, 0.3, False)
    with SimWorld(faulty, [BoxSpec(id=0, size=size, mass=0.06, pos=pos, quat=quat, barcode_face="bottom")]) as world:
        cell, conveyor, _ = make_line(world, [FeedItem(0, 0.1, "A", defect="barcode")])
        record = run_line(cell, LineParams.from_config(faulty), policy=make_policy("rule", faulty, 0)).records[0]
        assert (record.outcome, record.show_detail, record.rolls) == (UNREAD, "unreadable", 1) and cell.flip.seen_all(0)


def test_arm_goes_straight_to_the_next_box(cfg):
    """놓은 자리에서 바로 다음 박스로 간다. 대기 자세를 거칠 때보다 빨리 끝난다."""
    size = (0.05, 0.04, 0.04)

    def run(continuous: bool):
        config = load_config("conveyor", {"conveyor": {"defect": {"enabled": False}, "pick": {"continuous": continuous}}})
        specs = []
        for i in range(3):
            pos, quat = resting_pose(size, conveyor_spawn_x(config), 0.0, 0.3, False)
            specs.append(BoxSpec(id=i, size=size, mass=0.06, pos=pos, quat=quat, barcode_face="top"))
        with SimWorld(config, specs) as world:
            cell, _, _ = make_line(world, [FeedItem(i, 0.1 + 4.0 * i, "A") for i in range(3)])
            homes, driver = [], cell.picker.driver
            go_home = driver.go_home
            driver.go_home = lambda: (homes.append(world.clock.now()), go_home())[1]
            result = run_line(cell, LineParams.from_config(config), policy=make_policy("rule", config, 0))
            return result, len(homes)

    (direct, homes), (returning, returns) = run(True), run(False)
    assert all(r.outcome == PLACED for r in [*direct.records.values(), *returning.records.values()])
    assert returns >= 3 and homes == 1  # 마지막에 할 일이 없을 때만 대기 자세로 간다
    assert direct.records[2].finished_at < returning.records[2].finished_at - 2.0
