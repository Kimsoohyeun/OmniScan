"""인지 오차의 흉내(`perception_noise.py`)와, 인지가 틀릴 때를 위한 보완(잠깐 놓친 박스 기억, 잡힌 폭만큼 벌려 놓기)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config
from omniscan_sim.conveyor_task import PLACED, BoxMemory, LineParams, run_line, summarize
from omniscan_sim.interfaces import Observation, Perception
from omniscan_sim.perception_noise import ErrorParams, NoisyPerception, confused_size
from omniscan_sim.push_policy import make_policy
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.scene import box_at, conveyor_spawn_x
from omniscan_sim.sim_conveyor import FeedItem, generate_stream, make_line
from test_conveyor import FakeLine

TYPES = {  # conveyor.yaml의 박스 종류와 같다
    "small": (0.050, 0.040, 0.040), "standard": (0.080, 0.040, 0.040), "cube": (0.040, 0.040, 0.040),
    "flat": (0.060, 0.040, 0.025), "mini": (0.045, 0.030, 0.030), "tiny": (0.040, 0.030, 0.025),
}


class StillScene:
    """늘 같은 박스들을 보여 주는 인지. 시각만 흐른다."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.t = 0.0

    def observe(self) -> Observation:
        obs = fake_observation(self.boxes)
        return Observation(obs.boxes, obs.heightmap, self.t, 0.0)


def noisy(boxes, seed=0, **params) -> tuple[NoisyPerception, StillScene]:
    scene = StillScene(boxes)
    return NoisyPerception(scene, ErrorParams(**params), seed, TYPES.values()), scene


# ------------------------------------------------------------ 설정


def test_perception_error_is_off_by_default():
    cfg = load_config("conveyor")
    assert float(cfg.conveyor.perception_error.scale) == 0.0
    assert ErrorParams.from_config(cfg) is None
    assert ErrorParams.from_config(load_config("default")) is None  # 설정에 그 항목이 없는 구조


def test_scale_multiplies_the_measured_errors():
    block = load_config("conveyor").conveyor.perception_error
    one = ErrorParams.from_config(load_config("conveyor", {"conveyor": {"perception_error": {"scale": 1.0}}}))
    four = ErrorParams.from_config(load_config("conveyor", {"conveyor": {"perception_error": {"scale": 4.0}}}))
    assert one.miss_rate == pytest.approx(float(block.miss_rate)) and four.miss_rate == pytest.approx(4 * one.miss_rate)
    assert one.yaw_sigma == pytest.approx(math.radians(float(block.yaw_sigma)))  # 설정은 도, 안에서는 rad
    assert four.position_sigma == pytest.approx(4 * one.position_sigma) and four.size_error_rate == pytest.approx(4 * one.size_error_rate)
    assert four.miss_hold == one.miss_hold and four.size_confusion == one.size_confusion  # 시간과 범위는 곱하지 않는다
    huge = ErrorParams.from_config(load_config("conveyor", {"conveyor": {"perception_error": {"scale": 100.0}}}))
    assert huge.miss_rate == 0.95  # 확률은 1을 넘지 않는다


# ------------------------------------------------------------ 오차 씌우기


def test_no_error_leaves_the_observation_as_it_is():
    boxes = [fake_box(0, 0.0, 0.0, graspable=True), fake_box(1, 0.1, 0.02)]
    perception, _ = noisy(boxes)
    assert perception.observe().boxes == tuple(boxes)


def test_missed_box_disappears_from_the_list_but_stays_in_the_depth():
    boxes = [fake_box(i, -0.15 + 0.03 * i, 0.0, size=(0.02, 0.02, 0.03), graspable=True) for i in range(10)]
    perception, scene = noisy(boxes, miss_rate=0.5, miss_hold=1.0)
    obs = perception.observe()
    found = {b.id for b in obs.boxes}
    assert 0 < len(found) < 10
    truth = scene.observe().heightmap
    assert np.array_equal(obs.heightmap.points, truth.points)  # 뎁스에는 그대로 있다
    for box_id in range(10):
        owned = int((obs.heightmap.owner == box_id).sum())
        assert owned == (int((truth.owner == box_id).sum()) if box_id in found else 0)  # 못 찾은 박스의 점은 "박스가 아닌 것"이 된다


def test_miss_lasts_for_the_hold_time_and_then_changes():
    boxes = [fake_box(i, -0.15 + 0.03 * i, 0.0, size=(0.02, 0.02, 0.03), graspable=True) for i in range(10)]
    perception, scene = noisy(boxes, miss_rate=0.5, miss_hold=1.0)
    seen = []
    for t in (0.1, 0.5, 0.9, 1.1, 2.1, 3.1, 4.1):
        scene.t = t
        seen.append(frozenset(b.id for b in perception.observe().boxes))
    assert seen[0] == seen[1] == seen[2]  # 같은 1초 안에서는 같은 박스를 놓친다
    assert len(set(seen)) > 2  # 시간이 지나면 달라진다
    again, scene2 = noisy(boxes, miss_rate=0.5, miss_hold=1.0)
    scene2.t = 0.1
    assert frozenset(b.id for b in again.observe().boxes) == seen[0]  # 같은 시드는 같은 오차
    other, scene3 = noisy(boxes, seed=1, miss_rate=0.5, miss_hold=1.0)
    scene3.t = 0.1
    assert frozenset(b.id for b in other.observe().boxes) != seen[0]


def test_false_detection_is_an_extra_box_with_a_negative_id_beside_the_real_one():
    box = fake_box(3, 0.0, 0.0, yaw=0.0, size=(0.06, 0.04, 0.03), graspable=True)
    perception, _ = noisy([box], false_rate=0.95)
    real, ghost = perception.observe().boxes
    assert real == box
    assert ghost.id < 0 and ghost.size == box.size
    assert abs(ghost.position[0] - box.position[0]) == pytest.approx(0.03) and ghost.position[1] == pytest.approx(0.0)  # 길이 방향으로 반쯤 옮겨진 자리


def test_position_and_direction_errors_have_the_configured_spread():
    box = fake_box(0, 0.05, -0.01, yaw=0.3, graspable=True)
    perception, _ = noisy([box], position_sigma=0.002, yaw_sigma=math.radians(2.0))
    seen = [perception.observe().boxes[0] for _ in range(600)]
    dx = np.array([b.position[0] - box.position[0] for b in seen])
    dz = np.array([b.top_height - box.top_height for b in seen])
    turn = np.array([b.yaw - box.yaw for b in seen])
    assert abs(dx.mean()) < 0.0003 and dx.std() == pytest.approx(0.002, rel=0.15)
    assert dz.std() == pytest.approx(0.002, rel=0.15)
    assert turn.std() == pytest.approx(math.radians(2.0), rel=0.15)
    assert all(b.grasp_yaw - b.yaw == pytest.approx(math.pi / 2.0) for b in seen)  # 집는 방향은 박스 방향을 따라 돈다
    assert all(b.size == box.size for b in seen)


def test_confused_size_picks_a_type_of_similar_size_and_keeps_the_lying_pose():
    types = list(TYPES.values())
    assert confused_size(TYPES["standard"], types, 0.010, 0.0) is None  # 비슷한 종류가 없다
    assert confused_size(TYPES["flat"], types, 0.010, 0.0) is None
    assert confused_size((0.071, 0.033, 0.031), types, 0.010, 0.0) is None  # 표에 없는 크기
    assert confused_size(TYPES["tiny"], types, 0.010, 0.0) == TYPES["mini"]
    assert {confused_size(TYPES["cube"], types, 0.010, pick) for pick in (0.0, 0.6)} == {TYPES["small"], TYPES["mini"]}
    # 옆으로 누운 mini (길이, 높이였던 변, 폭이었던 변) → 옆으로 누운 tiny
    on_side = confused_size((0.045, 0.030, 0.030), types, 0.010, 0.99)
    assert on_side in ((0.040, 0.025, 0.030), (0.040, 0.030, 0.025))


def test_size_error_changes_size_and_grasp_width_but_not_the_top_height():
    cube = fake_box(0, 0.0, 0.0, size=TYPES["cube"], graspable=True)
    seeds = [seed for seed in range(40) if noisy([cube], seed=seed, size_error_rate=0.5)[0].observe().boxes[0].size != cube.size]
    assert 5 < len(seeds) < 35  # 절반쯤이 잘못 안다
    for seed in seeds:
        perception, _ = noisy([cube], seed=seed, size_error_rate=0.5)
        first, second = perception.observe().boxes[0], perception.observe().boxes[0]
        assert first.size == second.size  # 박스마다 한 번 정해진다
        assert first.size in (TYPES["small"], TYPES["mini"])
        assert first.top_height == pytest.approx(cube.top_height)  # 윗면은 뎁스로 잰다
        assert first.grasp_width == first.size[1]  # 폭 쪽으로 집는 박스다


def test_layer_error_takes_a_stacked_box_for_a_tall_box_on_the_belt():
    top = fake_box(0, 0.0, 0.0, size=TYPES["tiny"], graspable=True, z_bottom=0.040)
    alone = fake_box(1, 0.1, 0.0, size=TYPES["tiny"], graspable=True)
    perception, _ = noisy([top, alone], layer_error_rate=0.95)
    seen_top, seen_alone = perception.observe().boxes
    assert seen_top.size[2] == pytest.approx(0.065) and seen_top.top_height == pytest.approx(0.065)
    assert seen_top.position[2] == pytest.approx(0.0325)
    assert seen_alone == alone  # 벨트에 놓인 박스는 그대로다


# ------------------------------------------------------------ 기억


def observation(boxes, stamp):
    obs = fake_observation(boxes)
    return Observation(obs.boxes, obs.heightmap, stamp, 0.0)


def test_memory_keeps_a_box_that_is_missed_for_a_moment_and_moves_it_with_the_belt():
    memory = BoxMemory(hold=3.0, x_max=0.26)
    box = fake_box(0, -0.10, 0.02, graspable=True)
    keep = lambda box_id: True  # noqa: E731
    assert memory.update(observation([box], 0.0), (0.03, 0.0), keep).boxes == (box,)
    kept = memory.update(observation([], 1.0), (0.03, 0.0), keep).boxes
    assert len(kept) == 1 and kept[0].id == 0 and kept[0].graspable
    assert kept[0].position == pytest.approx((-0.07, 0.02, box.position[2]))
    # 벨트가 느려진 뒤로는 느린 속도로 옮긴다.
    kept = memory.update(observation([], 2.0), (0.006, 0.0), keep).boxes
    assert kept[0].position[0] == pytest.approx(-0.064)
    assert memory.update(observation([], 3.5), (0.006, 0.0), keep).boxes == ()  # 3초 넘게 안 보이면 잊는다


def test_memory_uses_what_it_sees_when_the_box_is_visible():
    memory = BoxMemory(hold=3.0, x_max=0.26)
    keep = lambda box_id: True  # noqa: E731
    memory.update(observation([fake_box(0, -0.10, 0.0, graspable=True)], 0.0), (0.03, 0.0), keep)
    moved = fake_box(0, -0.05, 0.03, graspable=True)  # 밀려서 자리가 바뀌었다
    assert memory.update(observation([moved], 1.0), (0.03, 0.0), keep).boxes == (moved,)
    assert memory.update(observation([], 2.0), (0.03, 0.0), keep).boxes[0].position[:2] == pytest.approx((-0.02, 0.03))


def test_memory_drops_boxes_that_are_done_touched_or_past_the_work_window():
    keep_all = lambda box_id: True  # noqa: E731
    memory = BoxMemory(hold=30.0, x_max=0.26)
    memory.update(observation([fake_box(0, 0.0, 0.0), fake_box(1, 0.1, 0.0), fake_box(2, 0.2, 0.0), fake_box(3, -0.1, 0.0)], 0.0), (0.03, 0.0), keep_all)
    memory.forget([1])  # 팔이 건드린 박스
    kept = memory.update(observation([], 1.0), (0.03, 0.0), lambda box_id: box_id != 3)  # 3은 끝난 박스
    assert {b.id for b in kept.boxes} == {0, 2}
    kept = memory.update(observation([], 3.0), (0.03, 0.0), keep_all)  # 2는 일하는 구간을 지났다(0.29)
    assert {b.id for b in kept.boxes} == {0}
    # 목적지를 모르는 것(잘못 찾은 것)은 기억하지 않는다.
    memory = BoxMemory(hold=30.0, x_max=0.26)
    memory.update(observation([fake_box(-4, 0.0, 0.0)], 0.0), (0.03, 0.0), lambda box_id: box_id >= 0)
    assert memory.update(observation([], 1.0), (0.03, 0.0), keep_all).boxes == ()


class FlickerLine(FakeLine):
    """`hidden`의 박스는 그 시간 동안 인지 결과에 나오지 않는다(분할 모델이 놓쳤다)."""

    def __init__(self, *args, hidden: dict[int, tuple[float, float]], **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden = hidden

    def observe(self):
        obs = super().observe()
        now = self.clock.t
        shown = tuple(b for b in obs.boxes if not (b.id in self.hidden and self.hidden[b.id][0] <= now <= self.hidden[b.id][1]))
        return Observation(shown, obs.heightmap, obs.stamp, 0.0)


def test_line_does_not_pass_over_a_box_that_is_missed_for_a_moment():
    """먼저 나갈 박스를 한순간 놓쳤다고 뒤의 박스부터 집으면 앞의 박스는 그사이에 지나가 버린다."""

    def run(track_memory: float):
        # 박스 2를 집고 돌아온 순간(8초)에 가장 하류의 박스 0이 보이지 않는다.
        line = FlickerLine({2: 0.10, 0: -0.07, 1: -0.30}, {0: "A", 1: "B", 2: "A"}, reach=(-0.2, 0.22), hidden={0: (7.5, 9.0)})
        result = run_line(line.cell(), LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0, track_memory=track_memory))
        return line.picked, result

    picked, result = run(0.0)
    assert picked == [2, 1] and result.count(PLACED) == 2  # 기억하지 않으면 박스 0을 놓친다
    picked, result = run(12.0)
    assert picked == [2, 0, 1] and result.count(PLACED) == 3


def test_line_does_not_pick_a_remembered_box_again_after_placing_it():
    line = FakeLine({0: 0.05, 1: -0.05}, {0: "A", 1: "B"}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), LineParams(idle_wait=0.2, max_attempts=2, time_limit=200.0, track_memory=12.0))
    assert line.picked == [0, 1] and result.count(PLACED) == 2 and result.stop_reason == "done"


# ------------------------------------------------------------ 시뮬레이션에 붙이기


def test_line_with_perception_error_still_accounts_for_every_box():
    overrides = {"conveyor": {"count": 4, "perception_error": {"scale": 4.0}}}
    cfg = load_config("conveyor", overrides)
    specs, feed = generate_stream(cfg, 3)
    with SimWorld(cfg, specs) as world:
        cell, conveyor, _ = make_line(world, feed, seed=3)
        assert isinstance(cell.perception.inner, NoisyPerception)  # 그 위에 바코드를 읽는 층이 씌워져 있다
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 3))
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        assert cell.perception.counts["seen"] > 0
    assert summary["fed"] == 4 and summary["unaccounted"] == 0 and result.stop_reason == "done"
    ghosts = [box_id for box_id, record in result.records.items() if box_id < 0 and record.attempts > 0]
    assert len(ghosts) <= 1  # 잘못 찾은 것은 거의 집지 않는다(오차 4배에서 20개짜리 10번에 3번쯤 집으려 했다)


class NarrowerThanReal(Perception):
    """박스를 실제보다 작은 종류로 잘못 아는 인지(윗면의 높이는 맞다)."""

    def __init__(self, inner: Perception, size):
        self.inner, self.size = inner, size

    def observe(self) -> Observation:
        obs = self.inner.observe()
        boxes = tuple(
            replace(b, size=self.size, position=(b.position[0], b.position[1], b.top_height - self.size[2] / 2.0), grasp_width=None if b.grasp_width is None else self.size[1])
            for b in obs.boxes
        )
        return replace(obs, boxes=boxes)


def test_box_wider_than_seen_is_still_released_on_the_pallet():
    """40mm 폭의 박스를 30mm 폭으로 알고 집어도, 놓을 때는 잡힌 폭만큼 벌려서 박스를 팔레트에 두고 나온다."""
    cfg = load_config("conveyor")
    box = box_at(0, TYPES["small"], conveyor_spawn_x(cfg), 0.0, yaw=0.0, mass=0.06)
    with SimWorld(cfg, [box]) as world:
        cell, conveyor, pallets = make_line(world, [FeedItem(0, 0.1, "A")])
        cell.perception = NarrowerThanReal(cell.perception, TYPES["mini"])
        result = run_line(cell, LineParams.from_config(cfg))
        record = result.records[0]
        assert record.outcome == PLACED, result.events  # 좁게 벌리고 내려가므로 첫 시도는 박스에 걸려 실패할 수 있다
        slot = pallets.slots["A"][0]
        assert np.linalg.norm(world.box_pos(0)[:2] - np.array(slot.target.center)) < float(cfg.conveyor.tolerance.position)
        assert not conveyor.fell_at


def test_line_without_perception_error_uses_the_plain_perception():
    cfg = load_config("conveyor", {"conveyor": {"count": 1}})
    specs, feed = generate_stream(cfg, 0)
    with SimWorld(cfg, specs) as world:
        cell, _, _ = make_line(world, feed)
        assert not isinstance(cell.perception, NoisyPerception)
