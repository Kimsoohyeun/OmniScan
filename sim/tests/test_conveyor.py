"""움직이는 컨베이어 라인: 벨트, 박스 공급, 따라가며 집기, 목적지별 팔레트, 작업 논리와 지표."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config
from omniscan_sim.conveyor_task import MISPLACED, NO_DESTINATION, PICK_FAILED, PLACED, LineParams, LineResult, LineRecord, congested, downstream_first, run_line, summarize
from omniscan_sim.interfaces import PlacementJudgement, PlaceTarget, PushAction, SkillResult
from omniscan_sim.line_interfaces import Belt, LineCell, MovingPicker, MovingPusher, PalletSlot, PalletStation, Sorter
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import BELT_JOINT, box_at, conveyor_spawn_x, conveyor_tunnel_x
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.geometry import quat_to_mat, rect_corners
from omniscan_sim.sim_conveyor import BARCODE_FACES, STRAY_TIME, UNREAD_COLOR, FeedItem, barcode_toward, draw_arrival, footprint, generate_stream, make_line, resting_pose

SPEED = 0.03


# ------------------------------------------------------------ 작업 논리 (시뮬레이터 없이)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t


class FakeLine(Belt, Sorter, PalletStation, MovingPicker):
    """벨트 위의 박스를 x 좌표 하나로 흉내 낸다. 집을 수 있는 범위는 x가 `reach` 안일 때다."""

    def __init__(self, boxes: dict[int, float], destinations: dict[int, str | None], reach=(-0.1, 0.15), statuses=None, judge_ok=True):
        self.clock = FakeClock()
        self.start_x = dict(boxes)
        self.gone: set[int] = set()
        self.destinations = destinations
        self.reach = reach
        self.statuses = list(statuses or [])
        self.judge_ok = judge_ok
        self.filled: dict[str, list[int]] = {"A": [], "B": []}
        self.ratios: list[float] = []
        self.picked: list[int] = []

    def x(self, box_id: int) -> float:
        return self.start_x[box_id] + SPEED * self.clock.t

    def observe(self):
        boxes = [fake_box(i, self.x(i), 0.0, graspable=True) for i in self.start_x if i not in self.gone and self.x(i) <= 0.225]
        obs = fake_observation(boxes)
        return type(obs)(obs.boxes, obs.heightmap, self.clock.t, 0.0)

    def velocity(self):
        return (SPEED, 0.0)

    def more_coming(self) -> bool:
        return any(i not in self.gone and self.x(i) <= 0.225 for i in self.start_x)

    def set_speed_ratio(self, ratio: float) -> None:
        self.ratios.append(ratio)

    def destination(self, box_id):
        return self.destinations.get(box_id)

    def next_slot(self, destination):
        if destination not in self.filled:
            return None
        return PalletSlot(destination, len(self.filled[destination]) % 2, PlaceTarget((0.2, -0.13), 0.0))

    def judge(self, box_id, slot):
        return PlacementJudgement(self.judge_ok, 0.0, 0.001, 0.0, "" if self.judge_ok else "position")

    def commit(self, slot, box_id):
        self.filled[slot.destination].append(box_id)

    def can_pick_moving(self, box, stamp, velocity, target):
        return self.reach[0] <= box.position[0] <= self.reach[1]

    def pick_moving(self, box, stamp, velocity, target):
        self.picked.append(box.id)
        status = self.statuses.pop(0) if self.statuses else "placed"
        self.clock.t += 8.0
        if status == "placed":
            self.gone.add(box.id)
        return SkillResult(status == "placed", status, 8.0)

    def wait(self, duration):
        self.clock.t += duration

    def cell(self) -> LineCell:
        return LineCell(clock=self.clock, perception=self, belt=self, sorter=self, pallets=self, picker=self)


PARAMS = LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0)


def test_downstream_first_orders_by_belt_direction():
    boxes = [fake_box(0, -0.1, 0.0), fake_box(1, 0.1, 0.0), fake_box(2, 0.0, 0.0)]
    assert [b.id for b in downstream_first(boxes, (0.03, 0.0))] == [1, 2, 0]
    assert [b.id for b in downstream_first(boxes, (-0.03, 0.0))] == [0, 2, 1]


def test_line_picks_downstream_box_first_and_sorts_by_destination():
    line = FakeLine({0: 0.05, 1: -0.05}, {0: "A", 1: "B"}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.picked == [0, 1]
    assert line.filled == {"A": [0], "B": [1]}
    assert result.count(PLACED) == 2 and result.stop_reason == "done"
    assert result.records[0].slot == 0 and result.records[0].position_error == 0.001


def test_line_waits_until_box_enters_reach():
    line = FakeLine({0: -0.20}, {0: "A"})
    result = run_line(line.cell(), PARAMS)
    assert result.count(PLACED) == 1
    assert result.records[0].started_at == pytest.approx(0.10 / SPEED, abs=0.21)
    assert result.skipped[0] > 0


def test_line_lets_box_go_when_there_is_no_time_to_pick():
    line = FakeLine({0: 0.16}, {0: "A"})  # 이미 닿는 범위를 지났다
    result = run_line(line.cell(), PARAMS)
    assert line.picked == [] and result.records == {} and result.stop_reason == "done"
    summary = summarize(result, {0: 0.0}, {0: 3.0})
    assert summary["missed"] == 1 and summary["placed"] == 0 and summary["throughput_per_hour"] == 0.0


def test_line_does_not_touch_box_without_destination():
    line = FakeLine({0: 0.0, 1: -0.05}, {0: None, 1: "Z"})  # 읽지 못했거나, 없는 목적지
    result = run_line(line.cell(), PARAMS)
    assert line.picked == []
    assert result.records[0].outcome == NO_DESTINATION and result.records[1].outcome == NO_DESTINATION


def test_line_retries_failed_pick_up_to_limit():
    line = FakeLine({0: -0.10}, {0: "A"}, reach=(-0.1, 0.6), statuses=["grasp_failed", "grasp_failed", "placed"])
    result = run_line(line.cell(), PARAMS)
    assert line.picked == [0, 0]
    record = result.records[0]
    assert record.outcome == PICK_FAILED and record.attempts == 2 and record.last_status == "grasp_failed"
    summary = summarize(result, {0: 0.0}, {0: 20.0})
    assert summary["lost"] == 1 and summary["missed"] == 0 and summary["pick_failures"] == 2


def test_line_reports_misplaced_box():
    line = FakeLine({0: 0.0}, {0: "A"}, judge_ok=False)
    result = run_line(line.cell(), PARAMS)
    assert result.records[0].outcome == MISPLACED and result.count(PLACED) == 0


def test_line_stops_at_time_limit():
    line = FakeLine({0: -100.0}, {0: "A"})  # 끝내 오지 않는 박스
    result = run_line(line.cell(), LineParams(idle_wait=0.5, max_attempts=2, time_limit=5.0))
    assert result.stop_reason == "time_limit" and 5.0 < result.duration < 6.0


def test_line_calls_listener_for_each_event():
    seen = []
    line = FakeLine({0: 0.0}, {0: "A"})
    result = run_line(line.cell(), PARAMS, seen.append)
    assert seen == result.events and [e["kind"] for e in seen] == ["pick", "judge"]


class FakePushLine(FakeLine, MovingPusher):
    """`stuck`의 박스는 밀어 주기 전에는 집을 수 없다(옆 박스에 막혔다)."""

    def __init__(self, boxes, destinations, stuck, delay=0.0, frees=True, **kwargs):
        super().__init__(boxes, destinations, **kwargs)
        self.stuck = set(stuck)
        self.delay = delay  # 집을 수 있는 박스를 집기 시작할 때까지 남은 시간
        self.frees = frees
        self.acts: list[tuple[str, int]] = []

    def observe(self):
        boxes = [fake_box(i, self.x(i), 0.0, graspable=i not in self.stuck, reason="blocked") for i in self.start_x if i not in self.gone and self.x(i) <= 0.225]
        obs = fake_observation(boxes)
        return type(obs)(obs.boxes, obs.heightmap, self.clock.t, 0.0)

    def pick_delay(self, box, stamp, velocity, target):
        return self.delay if self.can_pick_moving(box, stamp, velocity, target) else None

    def pick_moving(self, box, stamp, velocity, target):
        self.acts.append(("pick", box.id))
        return super().pick_moving(box, stamp, velocity, target)

    def can_push_moving(self, action, stamp, velocity):
        return True

    def push_moving(self, action, stamp, velocity):
        self.acts.append(("push", action.target_id))
        self.clock.t += 6.0
        if self.frees:
            self.stuck.discard(action.target_id)
        return SkillResult(True, "pushed", 6.0)

    def cell(self) -> LineCell:
        return LineCell(clock=self.clock, perception=self, belt=self, sorter=self, pallets=self, picker=self, pusher=self)


class FakePolicy:
    """집을 수 없는 박스마다 밀기를 하나 낸다."""

    def propose(self, obs):
        return [PushAction((b.position[0], 0.05), (0.0, -1.0), 0.03, 0.012, b.id) for b in obs.boxes if not b.graspable]


PUSH_PARAMS = LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0, push=True, max_pushes=2, push_slack=6.0, work_window=(-0.30, 0.24))


def test_line_pushes_stuck_box_and_then_picks_it():
    line = FakePushLine({0: -0.05}, {0: "A"}, stuck={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PUSH_PARAMS, policy=FakePolicy())
    assert line.acts == [("push", 0), ("pick", 0)]
    assert result.pushes == 1 and result.pushes_on == {0: 1} and result.count(PLACED) == 1
    assert result.reasons[0] == {"blocked"} and 0 in result.seen_graspable
    push = next(e for e in result.events if e["kind"] == "push")
    assert (push["box"], push["stuck"], push["reason"], push["status"]) == (0, 0, "blocked", "pushed")
    assert summarize(result, {0: 0.0}, {})["pushes"] == 1


def test_line_does_not_push_without_policy_or_when_push_is_off():
    for params, policy in ((PUSH_PARAMS, None), (PARAMS, FakePolicy())):
        line = FakePushLine({0: -0.05}, {0: "A"}, stuck={0}, reach=(-0.1, 0.22))
        result = run_line(line.cell(), params, policy=policy)
        assert line.acts == [] and result.pushes == 0 and result.stop_reason == "done"


def test_line_pushes_only_inside_the_work_window():
    """터널 근처의 박스는 덮개 때문에 막힌 것처럼 보일 수 있다. 팔 앞에 올 때까지 밀지 않는다."""
    line = FakePushLine({0: -0.45}, {0: "A"}, stuck={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PUSH_PARAMS, policy=FakePolicy())
    assert line.acts[0] == ("push", 0)
    push = next(e for e in result.events if e["kind"] == "push")
    assert push["t"] - push["duration"] == pytest.approx(0.15 / SPEED, abs=0.25)  # x가 -0.30을 넘어선 뒤에 밀기 시작한다


def test_line_picks_ready_box_before_pushing_stuck_one():
    """밀기는 확실하지 않으므로, 곧 집을 수 있는 박스가 있으면 그것부터 집는다."""
    line = FakePushLine({0: 0.05, 1: -0.25}, {0: "A", 1: "B"}, stuck={1}, reach=(-0.1, 0.22))
    run_line(line.cell(), PUSH_PARAMS, policy=FakePolicy())
    assert line.acts == [("pick", 0), ("push", 1), ("pick", 1)]


def test_line_pushes_first_while_the_next_pick_is_still_far_off():
    line = FakePushLine({0: 0.0, 1: -0.1}, {0: "A", 1: "B"}, stuck={1}, delay=7.0, reach=(-0.1, 0.22))
    run_line(line.cell(), PUSH_PARAMS, policy=FakePolicy())
    assert line.acts[:2] == [("push", 1), ("pick", 0)]


def test_line_gives_up_pushing_after_the_limit():
    line = FakePushLine({0: -0.05}, {0: "A"}, stuck={0}, frees=False, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PUSH_PARAMS, policy=FakePolicy())
    assert line.acts == [("push", 0), ("push", 0)] and result.pushes_on == {0: 2}
    assert result.records == {} and result.stop_reason == "done"  # 집지 못하고 보냈다


def test_congested_when_two_boxes_or_a_stuck_box_are_in_front_of_the_arm():
    zone = (-0.30, 0.24)
    free = lambda i, x: fake_box(i, x, 0.0, graspable=True)  # noqa: E731
    assert not congested(fake_observation([free(0, 0.0)]), set(), zone)
    assert congested(fake_observation([free(0, 0.0), free(1, 0.1)]), set(), zone)
    assert not congested(fake_observation([free(0, 0.0), free(1, 0.1)]), {1}, zone)  # 끝난 박스는 세지 않는다
    assert not congested(fake_observation([free(0, 0.0), free(1, -0.4)]), set(), zone)  # 아직 멀다
    assert congested(fake_observation([fake_box(0, 0.0, 0.0, reason="blocked")]), set(), zone)
    assert not congested(fake_observation([fake_box(0, 0.0, 0.0, reason="too_wide")]), set(), zone)  # 어차피 못 집는다
    far = fake_observation([free(0, 0.0), free(1, -0.4)])
    assert congested(far, set(), zone, count_zone=(-0.5, 0.24))  # 빠른 벨트에서는 더 상류의 박스까지 센다
    stuck_far = fake_observation([fake_box(0, -0.4, 0.0, reason="blocked")])
    assert not congested(stuck_far, set(), zone, count_zone=(-0.5, 0.24))  # 막힌 박스는 팔 앞에 왔을 때만 따진다


def test_line_counts_boxes_further_upstream_on_a_faster_belt():
    """두 개를 처리할 시간 안에 빠져나갈 박스가 둘이면 늦춘다. 같은 배치라도 벨트가 느리면 늦추지 않는다."""
    line = FakeLine({0: 0.0, 1: -0.45}, {0: "A", 1: "B"}, reach=(-0.1, 0.22))
    run_line(line.cell(), LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0, slow_ratio=0.5, slow_horizon=30.0))
    assert line.ratios[0] == 0.5  # 0.24 - 0.03 × 30 = -0.66까지 센다
    line = FakeLine({0: 0.0, 1: -0.45}, {0: "A", 1: "B"}, reach=(-0.1, 0.22))
    run_line(line.cell(), LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0, slow_ratio=0.5, slow_horizon=18.0))
    assert line.ratios == []  # -0.30까지만 센다. 첫 박스를 치우는 동안 둘째가 들어오지만 그때는 하나뿐이다


def test_line_slows_the_belt_while_congested_and_restores_it():
    params = LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0, slow_ratio=0.5)
    line = FakeLine({0: 0.05, 1: -0.05}, {0: "A", 1: "B"}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), params)
    assert line.ratios == [0.5, 1.0]  # 둘이 함께 있을 때 늦추고, 하나를 치우면 되돌린다
    assert [e["slow"] for e in result.events if e["kind"] == "belt"] == [True, False]
    assert result.slow_time == pytest.approx(8.0, abs=0.5) and result.count(PLACED) == 2
    assert summarize(result, {0: 0.0, 1: 0.0}, {})["slow_ratio_of_time"] == pytest.approx(result.slow_time / result.duration, abs=0.001)

    alone = FakeLine({0: 0.0}, {0: "A"})
    run_line(alone.cell(), params)
    assert alone.ratios == []  # 한 개뿐이면 늦추지 않는다


def test_summarize_counts_and_rates():
    result = LineResult(duration=36.0, stop_reason="done")
    result.records[0] = LineRecord(0, "A", PLACED, attempts=1, position_error=0.002, started_at=5.0, finished_at=13.0)
    result.records[1] = LineRecord(1, "B", PLACED, attempts=2, position_error=0.004, started_at=15.0, finished_at=25.0)
    result.records[2] = LineRecord(2, "A", PICK_FAILED, attempts=2)
    summary = summarize(result, {0: 1.0, 1: 9.0, 2: 12.0, 3: 20.0}, {2: 30.0, 3: 33.0})
    assert (summary["fed"], summary["placed"], summary["missed"], summary["lost"], summary["unaccounted"]) == (4, 2, 1, 1, 0)
    assert summarize(result, {0: 1.0, 1: 9.0, 2: 12.0, 3: 20.0, 4: 30.0}, {2: 30.0, 3: 33.0})["unaccounted"] == 1
    assert summary["pick_attempts"] == 5 and summary["pick_failures"] == 3
    assert summary["placed_ratio"] == 0.5
    assert summary["fed_per_hour"] == 400.0 and summary["throughput_per_hour"] == 200.0
    assert summary["cycle_time"] == 9.0 and summary["dwell_time"] == 5.0
    assert summary["max_position_error"] == 0.004


# ------------------------------------------------------------ 시뮬레이션


@pytest.fixture(scope="module")
def cfg():
    return load_config("conveyor")


def one_box(cfg, y=0.0, yaw=0.0, x=None, size=(0.07, 0.04, 0.035)):
    return box_at(0, size, conveyor_spawn_x(cfg) if x is None else x, y, yaw=math.radians(yaw), mass=0.06)


def test_config_marks_layout_and_keeps_measured_belt_width(cfg):
    assert cfg.layout == "conveyor" and cfg.arms.arm2 is None
    assert cfg.surface.y_range[1] - cfg.surface.y_range[0] == pytest.approx(0.150)  # 폭은 실측값
    assert cfg.surface.x_range[1] - cfg.surface.x_range[0] > 0.450  # 길이는 실제 벨트보다 길게 가정했다
    assert conveyor_tunnel_x(cfg)[0] < conveyor_spawn_x(cfg) < conveyor_tunnel_x(cfg)[1]


def test_line_fixtures_follow_the_belt_ends():
    longer = load_config("conveyor", {"surface": {"x_range": [-0.8, 0.4]}})
    assert conveyor_spawn_x(longer) == pytest.approx(-0.75) and conveyor_tunnel_x(longer) == pytest.approx((-0.8, -0.7))
    with SimWorld(longer, [box_at(0, (0.07, 0.04, 0.035), 0.0, 0.0)]) as world:
        model = world.model
        assert model.geom("tunnel_roof").pos[0] == pytest.approx(-0.75)
        assert model.geom("reject_floor").pos[0] == pytest.approx(0.4 + 0.015 + 0.06)
        assert model.geom("surface").size[0] == pytest.approx(0.6)


def test_belt_carries_box_at_belt_speed_without_moving_itself(cfg):
    speed = float(cfg.conveyor.speed)
    with SimWorld(cfg, [one_box(cfg, x=-0.05)]) as world:
        world.step(250)  # 내려앉고 벨트 속도에 맞춰질 때까지
        start, t0 = world.box_pos(0).copy(), world.data.time
        world.step(1000)
        moved = world.box_pos(0) - start
        elapsed = world.data.time - t0
        assert moved[0] == pytest.approx(speed * elapsed, rel=0.03)
        assert abs(moved[1]) < 0.001 and abs(moved[2]) < 0.0005
        assert world.data.qpos[world.model.joint(BELT_JOINT).qposadr[0]] == 0.0  # 벨트 자체는 제자리
        assert world.model.geom("surface").bodyid[0] == world.model.body("belt").id


def test_static_layouts_have_no_moving_belt():
    for name in ("default", "tray"):
        other = load_config(name)
        with SimWorld.from_density(other, list(other.density.keys())[0], 0) as world:
            assert world._belt is None and world.belt_speed == 0.0
            assert all(world.model.joint(i).name != BELT_JOINT for i in range(world.model.njnt))


def test_stream_is_reproducible(cfg):
    specs, feed = generate_stream(cfg, 3)
    again_specs, again_feed = generate_stream(cfg, 3)
    other_specs, _ = generate_stream(cfg, 4)
    assert specs == again_specs and feed == again_feed and specs != other_specs
    assert len(feed) == int(cfg.conveyor.count) and feed[0].time == float(cfg.conveyor.first_delay)


def test_stream_is_irregular_in_timing_pose_size_and_color(cfg):
    """박스가 제멋대로 들어온다: 몰려 오기도 하고 길게 비기도 하며, 위치·방향·크기·자세·색이 제각각이다."""
    line = cfg.conveyor
    specs, feed = generate_stream(cfg, 0, count=1500)
    gaps = np.diff([item.time for item in feed])
    bursts = gaps <= line.burst_gap[1]
    assert gaps.mean() == pytest.approx(float(line.mean_interval), rel=0.1)  # 평균은 설정한 값 근처
    assert 0.3 < bursts.mean() < 0.45  # 겹치거나 붙어 들어오는 것(지수분포의 짧은 간격도 조금 든다)
    on_top = np.mean([item.on_top for item in feed])  # 앞 박스 위에 겹쳐 떨어지는 것. 옆으로 누운 박스는 겹치지 않는다
    assert on_top == pytest.approx(float(line.stack_ratio) * (1.0 - float(line.on_side_ratio)), abs=0.06)
    assert not feed[0].on_top and all(abs(v) <= float(line.stack_offset) for item in feed for v in item.offset)
    assert gaps.min() >= 0.0 and gaps.max() > 3.0 * float(line.mean_interval)  # 길게 비는 때도 있다
    assert np.std(gaps) > 0.8 * gaps.mean()  # 고른 간격이 아니다

    half_width = (cfg.surface.y_range[1] - cfg.surface.y_range[0]) / 2.0
    ys, yaws, on_side = [], [], []
    for spec, item in zip(specs, feed):
        rot = quat_to_mat(np.array(spec.quat))
        center, half, yaw = footprint(spec.size, spec.pos, rot)
        corners = rect_corners(center, half, yaw)
        assert np.abs(corners[:, 1]).max() <= half_width - float(line.edge_margin) + 1e-9  # 벨트 밖으로 나가지 않는다
        side = abs(rot[2, 1]) > 0.5
        assert spec.pos[2] == pytest.approx((spec.size[1] if side else spec.size[2]) / 2.0 + 0.001)  # 벨트에 닿아 있다
        assert barcode_toward(spec.barcode_face, side) in BARCODE_FACES  # 바코드 면은 여섯 면 가운데 하나다(읽기를 끄면 위를 향한다: test_conveyor_scan)
        assert item.destination in line.pallets and list(spec.rgba[:3]) in [list(map(float, c)) for c in line.colors]
        ys.append(spec.pos[1]), yaws.append(yaw), on_side.append(side)
    assert min(ys) < -0.04 and max(ys) > 0.04  # 벨트 폭을 넓게 쓴다
    assert np.ptp(yaws) > math.radians(300)
    assert np.mean(on_side) == pytest.approx(float(line.on_side_ratio), abs=0.07)
    types = {name: tuple(float(v) for v in kind.size) for name, kind in line.box_types.items()}
    assert all(types[item.kind] == spec.size for spec, item in zip(specs, feed))  # 정해 둔 종류 가운데 하나다
    counts = {name: sum(item.kind == name for item in feed) for name in types}
    assert all(0.5 * len(feed) / len(types) < n < 1.5 * len(feed) / len(types) for n in counts.values()), counts  # 고르게 섞인다
    assert len({spec.rgba for spec in specs}) == len(line.colors)
    assert {item.destination for item in feed} == set(line.pallets)


def test_stream_uses_the_same_box_types_as_the_isaac_line_cell(cfg):
    """박스 종류는 Isaac Sim 일렬 배치와 같다(긴 박스는 뺐다). 기준 박스는 80×40×40mm다."""
    types = {name: [round(1000 * float(v)) for v in kind.size] for name, kind in cfg.conveyor.box_types.items()}
    assert types == {"small": [50, 40, 40], "standard": [80, 40, 40], "cube": [40, 40, 40], "flat": [60, 40, 25], "mini": [45, 30, 30], "tiny": [40, 30, 25]}
    assert all(max(size) <= 1000 * float(cfg.grasp.max_width) + 15 and min(size[:2]) <= 1000 * float(cfg.grasp.max_width) for size in types.values())


def test_stream_falls_back_to_size_range_without_box_types():
    plain = load_config("conveyor", {"conveyor": {"box_types": None}})
    specs, feed = generate_stream(plain, 0, count=60)
    sizes = np.array([spec.size for spec in specs])
    for column, key in enumerate(("length", "width", "height")):
        lo, hi = plain.boxes.size_range[key]
        assert lo <= sizes[:, column].min() and sizes[:, column].max() <= hi and np.ptp(sizes[:, column]) > 0.5 * (hi - lo)
    assert all(item.kind == "" for item in feed)


def test_resting_pose_lays_box_flat_or_on_its_side():
    size = (0.08, 0.04, 0.03)
    for on_side, up_axis, height in ((False, 2, 0.03), (True, 1, 0.04)):
        pos, quat = resting_pose(size, 0.1, -0.02, math.radians(40), on_side)
        rot = quat_to_mat(np.array(quat))
        assert abs(rot[2, up_axis]) == pytest.approx(1.0) and pos[2] == pytest.approx(height / 2.0 + 0.001)
        assert math.atan2(rot[1, 0], rot[0, 0]) == pytest.approx(math.radians(40))  # 길이 방향은 yaw를 따른다
        center, half, yaw = footprint(size, pos, rot)
        assert sorted(half) == pytest.approx(sorted([0.04, (0.03 if on_side else 0.04) / 2.0]))


def test_box_lying_on_its_side_stays_put_and_is_picked(cfg):
    size = (0.07, 0.036, 0.03)
    pos, quat = resting_pose(size, conveyor_spawn_x(cfg), 0.02, math.radians(200), True)
    spec = box_at(0, size, 0.0, 0.0)
    spec = type(spec)(id=0, size=size, mass=0.06, pos=pos, quat=quat, barcode_face="side")
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "B")])
        world.step(int(6.0 / 0.002))
        seen = cell.perception.observe().by_id(0)
        assert seen.size[2] == pytest.approx(0.036) and seen.graspable and seen.grasp_width == pytest.approx(0.03)
        result = run_line(cell, LineParams.from_config(cfg))
        assert result.records[0].outcome == PLACED, result.events
        assert abs(world.box_rot(0)[2, 1]) > 0.99  # 누운 채로 놓였다


def test_box_too_wide_to_grasp_goes_to_reject_bin(cfg):
    """좁은 쪽도 그리퍼보다 넓은 박스는 집지 않고 보낸다. 밀지도, 벨트를 늦추지도 않는다."""
    fast = load_config("conveyor", {"conveyor": {"speed": 0.1}})
    wide = box_at(0, (0.09, 0.07, 0.035), conveyor_spawn_x(fast), 0.0, yaw=0.3)
    with SimWorld(fast, [wide]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        result = run_line(cell, LineParams.from_config(fast), policy=make_policy("rule", fast, 0))
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        assert summary["missed"] == 1 and summary["pick_attempts"] == 0
        assert result.reasons[0] == {"too_wide"} and 0 not in result.seen_graspable
        assert summary["pushes"] == 0 and summary["slow_ratio_of_time"] == 0.0


def test_box_dropped_on_another_is_picked_first_then_the_one_below(cfg):
    """겹쳐 들어온 박스: 위의 것부터 집고, 드러난 아래 것을 집는다."""
    x = conveyor_spawn_x(cfg)
    specs = [box_at(0, (0.08, 0.04, 0.03), x, 0.0, mass=0.06), box_at(1, (0.06, 0.035, 0.025), x, 0.0, yaw=0.5, mass=0.05)]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 0.4, "B", on_top=True, offset=(0.005, 0.0))])
        world.step(int(1.5 / 0.002))
        assert conveyor.stacked_on == {1: 0}
        lower, upper = world.box_pos(0), world.box_pos(1)
        assert upper[2] == pytest.approx(0.03 + 0.0125, abs=0.003)  # 아래 박스 위에 얹혀 있다
        assert abs(upper[0] - lower[0] - 0.005) < 0.004 and abs(upper[1] - lower[1]) < 0.004
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0))
        assert [e["box"] for e in result.events if e["kind"] == "pick"] == [1, 0]
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        assert summary["placed"] == 2 and summary["pick_failures"] == 0 and summary["unaccounted"] == 0


def test_box_is_not_stacked_when_the_pile_would_be_too_high(cfg):
    """겹친 높이가 한도를 넘으면 겹치지 않고, 앞 박스가 비켜난 뒤에 벨트에 놓는다."""
    x = conveyor_spawn_x(cfg)
    specs = [box_at(0, (0.07, 0.04, 0.045), x, 0.0, mass=0.06), box_at(1, (0.07, 0.04, 0.045), x, 0.0, mass=0.06)]
    assert 0.045 + 0.045 > float(cfg.conveyor.stack_max_height)
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 0.4, "B", on_top=True)])
        world.step(int(5.0 / 0.002))
        assert conveyor.stacked_on == {} and conveyor.fed_at[1] > 0.07 / float(cfg.conveyor.speed)
        assert all(abs(world.box_pos(i)[2] - 0.0225) < 0.002 for i in (0, 1))


def test_stacked_box_is_kept_inside_the_belt(cfg):
    """겹쳐 떨어질 자리가 벨트 가장자리를 넘으면 안쪽으로 당겨 놓는다."""
    x = conveyor_spawn_x(cfg)
    half_width = (cfg.surface.y_range[1] - cfg.surface.y_range[0]) / 2.0
    specs = [box_at(0, (0.08, 0.04, 0.03), x, 0.05, mass=0.06), box_at(1, (0.07, 0.035, 0.025), x, 0.0, yaw=math.pi / 2.0, mass=0.05)]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 0.4, "B", on_top=True, offset=(0.0, 0.03))])
        world.step(int(0.45 / 0.002))
        assert conveyor.stacked_on == {1: 0}
        assert world.box_pos(1)[1] + 0.035 <= half_width - float(cfg.conveyor.edge_margin) + 0.002
        world.step(int(3.0 / 0.002))
        assert abs(world.box_pos(1)[1]) < half_width and world.box_pos(1)[2] > 0.0  # 벨트 밖으로 떨어지지 않았다


def test_push_frees_boxes_that_are_too_close_to_grasp(cfg):
    """손가락이 들어갈 틈 없이 나란히 온 두 박스: 밀어서 벌리면 둘 다 집고, 밀지 않으면 둘 다 놓친다."""
    x = conveyor_spawn_x(cfg)
    specs = [box_at(i, (0.08, 0.04, 0.035), x, y, mass=0.06) for i, y in enumerate((0.023, -0.023))]
    feed = [FeedItem(0, 0.1, "A"), FeedItem(1, 0.1, "B")]

    def run(policy, **changes):
        with SimWorld(cfg, specs) as world:
            cell, conveyor, pallets = make_line(world, feed)
            result = run_line(cell, replace(LineParams.from_config(cfg), **changes), policy=policy)
            return result, summarize(result, conveyor.fed_at, conveyor.fell_at)

    result, summary = run(make_policy("rule", cfg, 0))
    assert result.reasons == {0: {"blocked"}, 1: {"blocked"}}
    assert summary["pushes"] >= 1 and summary["placed"] == 2 and summary["missed"] == 0
    kinds = [e["kind"] for e in result.events if e["kind"] in ("push", "pick")]
    assert kinds[0] == "push" and kinds.count("pick") == 2
    assert [e["slow"] for e in result.events if e["kind"] == "belt"] == [True, False]  # 막힌 박스가 있는 동안 벨트를 늦췄다
    assert 0.0 < summary["slow_ratio_of_time"] < 1.0

    _, without = run(None, idle_wait=1.5)  # 늦춘 벨트에서 나갈 때까지 오래 기다리므로 덜 자주 본다(그리는 횟수가 시간의 대부분이다)
    assert without["placed"] == 0 and without["missed"] == 2 and without["pushes"] == 0


def test_belt_speed_ratio_changes_how_fast_boxes_move(cfg):
    with SimWorld(cfg, [one_box(cfg)]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        world.step(int(1.0 / 0.002))
        speed = float(cfg.conveyor.speed)
        assert cell.belt.velocity()[0] == pytest.approx(speed)
        cell.belt.set_speed_ratio(0.2)
        assert cell.belt.velocity()[0] == pytest.approx(0.2 * speed)
        world.step(int(0.3 / 0.002))  # 박스가 새 속도를 따라가기를 기다린다
        before = world.box_pos(0)[0]
        world.step(int(2.0 / 0.002))
        assert world.box_pos(0)[0] - before == pytest.approx(0.2 * speed * 2.0, abs=0.0015)
        cell.belt.set_speed_ratio(1.0)
        world.step(int(0.3 / 0.002))
        before = world.box_pos(0)[0]
        world.step(int(2.0 / 0.002))
        assert world.box_pos(0)[0] - before == pytest.approx(speed * 2.0, abs=0.0015)


def test_box_knocked_off_the_belt_onto_a_pallet_is_counted_as_lost_from_the_belt(cfg):
    """벨트 옆으로 밀려 나가 팔레트에 얹힌 박스(팔이 놓은 것이 아니다)는 잃은 것으로 센다."""
    with SimWorld(cfg, [one_box(cfg)]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        world.step(int(0.5 / 0.002))
        slot = pallets.next_slot("A")
        world.put_box(0, (slot.target.center[0], slot.target.center[1], 0.03), (1.0, 0.0, 0.0, 0.0))
        world.step(int((STRAY_TIME - 2.0) / 0.002))
        assert 0 not in conveyor.fell_at and conveyor.more_coming()  # 팔이 방금 놓은 박스일 수 있으니 기다린다
        world.step(int(3.0 / 0.002))
        assert 0 in conveyor.fell_at and not conveyor.more_coming()


def test_boxes_arriving_together_are_released_without_overlap(cfg):
    """붙어 들어오는 박스: 시각이 같아도 겹치지 않을 때까지 늦춰 놓는다. 옆자리가 비면 나란히 놓인다."""
    x = conveyor_spawn_x(cfg)
    specs = [
        box_at(0, (0.07, 0.04, 0.035), x, 0.03, mass=0.06),
        box_at(1, (0.07, 0.04, 0.035), x, -0.03, mass=0.06),  # 옆자리: 곧바로 들어온다
        box_at(2, (0.07, 0.04, 0.035), x, 0.03, yaw=0.2, mass=0.06),  # 같은 자리: 앞 박스가 비켜야 들어온다
    ]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 0.1, "B"), FeedItem(2, 0.1, "A")])
        world.step(int(0.5 / 0.002))
        assert set(conveyor.fed_at) == {0, 1} and conveyor.fed_at[1] - conveyor.fed_at[0] < 0.05
        world.step(int(4.0 / 0.002))
        assert conveyor.fed_at[2] > 0.07 / float(cfg.conveyor.speed)
        gap = world.box_pos(0)[0] - world.box_pos(2)[0]
        assert 0.07 < gap < 0.095  # 겹치지 않을 만큼만 떨어져 바로 뒤따른다
        assert all(abs(world.box_pos(i)[2] - 0.0175) < 0.002 for i in range(3))  # 겹쳐 튀지 않았다


def test_draw_arrival_keeps_long_box_inside_the_belt(cfg):
    rng = np.random.default_rng(0)
    for _ in range(200):
        arrival = draw_arrival(rng, cfg, (0.095, 0.04, 0.045), False)
        corners = rect_corners(np.array([0.0, arrival.y]), np.array([0.0475, 0.02]), arrival.yaw)
        assert np.abs(corners[:, 1]).max() <= 0.075 - float(cfg.conveyor.edge_margin) + 1e-9


def test_feeder_releases_boxes_on_schedule_and_counts_boxes_leaving_the_end(cfg):
    fast = load_config("conveyor", {"conveyor": {"speed": 0.2, "linger": 0.5}})
    specs = [one_box(fast)]
    with SimWorld(fast, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.5, "A")])
        assert 0 in world.removed and conveyor.more_coming()
        world.step(200)  # 0.4초: 아직 들어오지 않았다
        assert 0 in world.removed and not conveyor.fed_at
        world.step(100)
        assert 0 not in world.removed and conveyor.fed_at[0] == pytest.approx(0.5, abs=0.03)
        assert conveyor.on_belt() == [0] and conveyor.more_coming()
        world.step(int(5.5 / 0.002))  # 벨트 끝을 지나 수거함으로 떨어진다
        travel = float(fast.surface.x_range[1]) - conveyor_spawn_x(fast)
        assert conveyor.fell_at[0] == pytest.approx(0.5 + travel / 0.2, abs=0.4)
        assert not conveyor.more_coming()
        assert 0 in world.removed  # 잠시 뒤 치운다


def test_feeder_holds_box_while_spawn_spot_is_occupied(cfg):
    specs = [one_box(cfg), box_at(1, (0.07, 0.04, 0.035), conveyor_spawn_x(cfg), 0.0, mass=0.06)]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A"), FeedItem(1, 0.2, "B")])
        world.step(int(1.0 / 0.002))
        assert 0 in conveyor.fed_at and 1 not in conveyor.fed_at  # 앞 박스가 아직 자리를 비우지 않았다
        world.step(int(4.0 / 0.002))
        assert conveyor.fed_at[1] > 0.07 / float(cfg.conveyor.speed)
        assert world.box_pos(0)[0] - world.box_pos(1)[0] > 0.07


def test_scan_tunnel_hides_box_until_it_comes_out(cfg):
    with SimWorld(cfg, [one_box(cfg)]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        world.step(int(0.6 / 0.002))
        inside = cell.perception.observe().by_id(0)
        assert not inside.graspable and inside.reason == "occluded"
        world.step(int(4.0 / 0.002))
        outside = cell.perception.observe().by_id(0)
        assert outside.graspable and outside.position[0] > conveyor_tunnel_x(cfg)[1]


@pytest.mark.parametrize("y,yaw,destination", [(0.0, 0.0, "A"), (0.025, 60.0, "B"), (-0.025, 135.0, "A")])
def test_tracking_pick_places_moving_box_on_its_pallet(cfg, y, yaw, destination):
    with SimWorld(cfg, [one_box(cfg, y, yaw)]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, destination)])
        result = run_line(cell, LineParams.from_config(cfg))
        record = result.records[0]
        assert record.outcome == PLACED and record.attempts == 1, result.events
        slot = pallets.slots[destination][0]
        pos = world.box_pos(0)
        assert np.linalg.norm(pos[:2] - np.array(slot.target.center)) < float(cfg.conveyor.tolerance.position)
        assert pos[2] == pytest.approx(0.035 / 2.0, abs=0.003)  # 팔레트 위에 눕혀 놓였다
        assert pallets.filled[destination] == {0: 0} and not conveyor.fell_at
        assert result.stop_reason == "done"


def test_gripper_moves_with_the_belt_while_closing(cfg):
    """닫는 동안 그리퍼 끝이 벨트와 같은 속도로 간다."""
    with SimWorld(cfg, [one_box(cfg)]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        picker = cell.picker
        world.step(int(9.0 / 0.002))
        obs = cell.perception.observe()
        box = obs.by_id(0)
        target = pallets.next_slot("A").target
        plan = picker._plan_moving(box, obs.stamp, conveyor.velocity(), target)
        assert plan is not None and plan["start"] > obs.stamp
        tips = []
        world.step_hooks.append(lambda w: tips.append((float(w.data.time), *picker.driver.tip())))
        assert picker.pick_moving(box, obs.stamp, conveyor.velocity(), target).status == "placed"
        close_from = plan["start"] + picker.track.descend_time + picker.track.slide_time
        closing = np.array([row for row in tips if close_from + 0.1 <= row[0] <= close_from + float(picker.pick.close_time)])
        slope = np.polyfit(closing[:, 0], closing[:, 1], 1)[0]
        assert slope == pytest.approx(float(cfg.conveyor.speed), rel=0.15)
        assert np.ptp(closing[:, 3]) < 0.002  # 닫는 동안 높이는 그대로


def test_picker_waits_for_far_box_instead_of_giving_up(cfg):
    """아직 멀리 있어 못 집는 박스는 "못 집는 박스"로 굳히지 않는다. 다가오면 집는다."""
    slow = load_config("conveyor", {"conveyor": {"speed": 0.01}})
    with SimWorld(slow, [one_box(slow)]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        target = pallets.next_slot("A").target
        world.step(int(8.0 / 0.002))  # 터널을 막 나왔다. 12초 뒤에도 닿는 구간에 못 온다
        obs = cell.perception.observe()
        assert obs.by_id(0).graspable
        assert not cell.picker.can_pick_moving(obs.by_id(0), obs.stamp, conveyor.velocity(), target)
        assert not cell.picker._no_window
        world.step(int(18.0 / 0.002))
        obs = cell.perception.observe()
        assert cell.picker.can_pick_moving(obs.by_id(0), obs.stamp, conveyor.velocity(), target)


def test_picker_refuses_box_that_is_about_to_leave(cfg):
    with SimWorld(cfg, [one_box(cfg, x=0.19)]) as world:
        cell, conveyor, pallets = make_line(world, [])
        world.put_box(0, world.specs[0].pos, world.specs[0].quat, (world.belt_speed, 0.0, 0.0))
        world.step(100)
        obs = cell.perception.observe()
        target = pallets.next_slot("A").target
        assert not cell.picker.can_pick_moving(obs.by_id(0), obs.stamp, conveyor.velocity(), target)
        result = cell.picker.pick_moving(obs.by_id(0), obs.stamp, conveyor.velocity(), target)
        assert result.status == "no_window" and not result.success
        assert cell.picker._no_window  # 다시 따지지 않는다


def test_belt_reports_speed_with_configured_error(cfg):
    off = load_config("conveyor", {"conveyor": {"speed_error": 0.1}})
    with SimWorld(off, [one_box(off)]) as world:
        cell, conveyor, pallets = make_line(world, [])
        assert world.belt_speed == pytest.approx(0.03) and conveyor.velocity() == pytest.approx((0.033, 0.0))
    with SimWorld(cfg, [one_box(cfg)]) as world:
        assert make_line(world, [])[1].velocity() == pytest.approx((0.03, 0.0))


def test_too_fast_belt_sends_boxes_to_reject_bin(cfg):
    """벨트를 늦추지 않으면, 닿는 구간을 지나는 시간이 집는 시간보다 짧은 속도에서는 모두 놓친다."""
    fast = load_config("conveyor", {"conveyor": {"speed": 0.2, "count": 2, "mean_interval": 3.0, "task": {"slow_ratio": None}}})
    specs, feed = generate_stream(fast, 0)
    with SimWorld(fast, specs) as world:
        cell, conveyor, pallets = make_line(world, feed)
        result = run_line(cell, LineParams.from_config(fast))
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        assert summary["fed"] == 2 and summary["missed"] == 2 and summary["placed"] == 0 and summary["unaccounted"] == 0
        assert result.stop_reason == "done" and pallets.on_pallets() == 0


def test_pallet_is_exchanged_when_full(cfg):
    specs = [box_at(i, (0.07, 0.04, 0.035), 0.0, 0.0, mass=0.06) for i in range(3)]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [])
        slots = []
        for box_id in range(2):
            slot = pallets.next_slot("A")
            slots.append(slot.index)
            x, y = slot.target.center
            placed = box_at(box_id, specs[box_id].size, x, y, yaw=slot.target.yaw)
            world.put_box(box_id, placed.pos, placed.quat)
            world.step(200)
            assert pallets.judge(box_id, slot).success
            pallets.commit(slot, box_id)
        assert slots == [0, 1] and pallets.on_pallets() == 2 and pallets.exchanges == 0
        assert pallets.next_slot("B").index == 0 and pallets.exchanges == 0  # 다른 목적지는 그대로
        fresh = pallets.next_slot("A")
        assert fresh.index == 0 and pallets.exchanges == 1 and pallets.shipped == {"A": 2, "B": 0}
        assert {0, 1} <= world.removed and pallets.on_pallets() == 0
        assert pallets.next_slot("없는 목적지") is None


def test_pallet_judge_rejects_wrong_spot_and_wrong_direction(cfg):
    with SimWorld(cfg, [one_box(cfg)]) as world:
        cell, conveyor, pallets = make_line(world, [])
        slot = pallets.next_slot("A")
        x, y = slot.target.center
        for dx, yaw_off, problem in ((0.03, 0.0, "position"), (0.0, math.radians(40), "yaw")):
            placed = box_at(0, world.specs[0].size, x + dx, y, yaw=slot.target.yaw + yaw_off)
            world.put_box(0, placed.pos, placed.quat)
            world.step(200)
            judgement = pallets.judge(0, slot)
            assert not judgement.success and problem in judgement.detail


def test_pallet_judge_measures_direction_by_the_face_the_box_rests_on(cfg):
    """세워져 놓인 박스는 길이 축이 위를 향한다. 방향은 바닥에 닿은 면의 변으로 잰다. 정사각형이면 90° 돌아가도 같다."""
    import mujoco

    def standing(yaw):  # 길이 축(x)을 위로 세우고, 그때 수평인 폭 축(y)을 yaw 방향으로 돌린다
        tip = np.array([math.cos(math.pi / 4), 0.0, -math.sin(math.pi / 4), 0.0])
        turn = np.array([math.cos((yaw - math.pi / 2) / 2), 0.0, 0.0, math.sin((yaw - math.pi / 2) / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, turn, tip)
        return tuple(quat)

    tiny, cube = (0.040, 0.030, 0.025), (0.040, 0.040, 0.040)
    specs = [box_at(0, tiny, conveyor_spawn_x(cfg), 0.0, mass=0.03), box_at(1, cube, conveyor_spawn_x(cfg), 0.04, mass=0.05)]
    with SimWorld(cfg, specs) as world:
        cell, conveyor, pallets = make_line(world, [])
        slot = pallets.next_slot("A")
        x, y = slot.target.center
        z = slot.target.surface_height + 0.020 + 0.001
        for yaw_off, ok in ((0.0, True), (math.pi / 2, False)):
            world.put_box(0, (x, y, z), standing(slot.target.yaw + yaw_off))
            world.step(300)
            assert abs(world.box_rot(0)[2, 0]) > 0.99  # 길이 축이 위를 향한 채로 서 있다
            judgement = pallets.judge(0, slot)
            assert judgement.success == ok and ("yaw" in judgement.detail) == (not ok)
        world.put_box(0, (5.0, 1.0, 0.1), (1.0, 0.0, 0.0, 0.0))
        turned = box_at(1, cube, x, y, yaw=slot.target.yaw + math.pi / 2)
        world.put_box(1, (x, y, slot.target.surface_height + 0.021), turned.quat)
        world.step(300)
        assert pallets.judge(1, slot).success


def test_endless_stream_keeps_feeding_by_reusing_box_bodies(cfg):
    """끝없는 흐름: 박스 몸체 6개로 그보다 많은 박스를 처리한다. 박스 번호는 겹치지 않는다."""
    busy = load_config("conveyor", {"conveyor": {"count": 6, "speed": 0.08, "mean_interval": 4.5, "task": {"time_limit": 90.0}}})
    specs, _ = generate_stream(busy, 0)
    with SimWorld(busy, specs) as world:
        cell, conveyor, pallets = make_line(world, [], endless_seed=5)
        assert conveyor.endless and conveyor.more_coming() and not conveyor.fed_at
        result = run_line(cell, LineParams.from_config(busy))
        assert result.stop_reason == "time_limit"  # 스스로 끝나지 않는다
        fed = sorted(conveyor.fed_at)
        assert fed == list(range(len(fed))) and len(fed) > len(specs)  # 몸체 수보다 많이 들어왔다
        assert set(conveyor.body_of[i] for i in fed) == set(range(6))
        placed = [r for r in result.records.values() if r.outcome == PLACED]
        assert len(placed) >= 5 and len({r.box_id for r in placed}) == len(placed)
        assert all(r.destination == conveyor.destination(r.box_id) for r in placed)
        assert pallets.exchanges >= 1  # 찬 팔레트가 나가야 몸체가 돌아온다
        for body in world.active_boxes():  # 바코드 판의 색은 지금 맡은 박스의 목적지 색이다
            serial = conveyor.serial_of[body]  # 읽히기 전에는 흰색이다
            color = busy.conveyor.pallets[conveyor.destinations[serial]].color if serial in conveyor.read_at else UNREAD_COLOR
            assert world.model.geom_rgba[world.barcode_geom[body], :3] == pytest.approx([float(v) for v in color], abs=1e-6)
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        assert summary["placed"] == len(placed) and summary["misplaced"] == 0


def test_endless_stream_is_reproducible(cfg):
    busy = load_config("conveyor", {"conveyor": {"count": 4, "task": {"time_limit": 40.0}}})

    def run(seed):
        specs, _ = generate_stream(busy, 0)
        with SimWorld(busy, specs) as world:
            cell, conveyor, pallets = make_line(world, [], endless_seed=seed)
            result = run_line(cell, LineParams.from_config(busy))
            return dict(conveyor.fed_at), dict(conveyor.destinations), [(e["t"], e["kind"], e.get("box")) for e in result.events]

    assert run(1) == run(1) and run(1)[1] != run(2)[1]


def test_full_run_accounts_for_every_box_and_is_reproducible(cfg):
    small = load_config("conveyor", {"conveyor": {"count": 5}})

    def run():
        specs, feed = generate_stream(small, 1)
        with SimWorld(small, specs) as world:
            cell, conveyor, pallets = make_line(world, feed)
            result = run_line(cell, LineParams.from_config(small))
            return summarize(result, conveyor.fed_at, conveyor.fell_at), {i: (r.outcome, r.destination, r.slot, r.position_error) for i, r in result.records.items()}, feed, set(conveyor.defect_found)

    summary, records, feed, damaged = run()
    assert summary["fed"] == 5 and summary["placed"] >= 2 and summary["unaccounted"] == 0
    assert summary["placed"] + summary["misplaced"] + summary["missed"] + summary["lost"] == 5  # 몰려 온 박스는 놓칠 수 있다
    # 파손을 찾은 박스는 불량 트레이로, 나머지는 바코드에 적힌 목적지로 간다
    assert all(records[item.box_id][1] == ("defect" if item.box_id in damaged else item.destination) for item in feed if item.box_id in records)
    assert summary["max_position_error"] < float(small.conveyor.tolerance.position)
    assert run()[:2] == (summary, records)
