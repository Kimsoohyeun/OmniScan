"""밀기 정책: 시뮬레이터 없이 인지 결과만으로 확인한다."""

import math
from pathlib import Path

import numpy as np
import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config
from omniscan_sim.interfaces import PushAction
from omniscan_sim.push_policy import PushParams, RandomPushPolicy, RuleBasedPushPolicy, make_policy
from omniscan_sim.task import PushRecord, _reverses, _similar_to_any


LONG = (0.075, 0.04, 0.03)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture()
def pair():
    """긴 옆면이 붙은 두 박스. 길이는 그리퍼보다 넓어 폭 방향으로만 집을 수 있고, 둘 다 파지 불가(blocked)."""
    return fake_observation([fake_box(0, 0.0, -0.0203, size=LONG), fake_box(1, 0.0, 0.0203, size=LONG)])


def test_rule_policy_shears_touching_boxes_apart(cfg, pair):
    policy = make_policy("rule", cfg)
    actions = policy.propose(pair)
    assert actions, "밀기 후보가 있어야 한다"
    best = actions[0]
    # 붙은 면과 나란히(길이 방향, x축) 밀어 서로 어긋나게 한다. 사이로 파고들 수는 없다.
    assert abs(best.direction[0]) > 0.99
    travel = best.distance - cfg.push.approach_gap
    assert travel >= 0.04, "손가락이 들어갈 만큼 어긋나야 한다"
    assert best.height == pytest.approx(cfg.push.height)


def test_start_point_is_behind_the_target(cfg, pair):
    policy = make_policy("rule", cfg)
    action = policy.propose(pair)[0]
    target = pair.by_id(action.target_id)
    to_target = np.array(target.position[:2]) - np.array(action.start)
    assert to_target @ np.array(action.direction) > target.size[0] / 2.0  # 시작점은 박스 뒤쪽
    half = (cfg.push.tool_half_depth, cfg.push.tool_half_width)
    yaw = math.atan2(action.direction[1], action.direction[0])
    assert pair.heightmap.max_height_in_rect(action.start, half, yaw) == 0.0  # 내려올 자리가 비어 있다


def test_no_candidates_start_inside_other_boxes(cfg):
    """사방이 막힌 가운데 박스는 뒤쪽이 비어 있지 않아 대상으로 삼지 못한다."""
    boxes = [fake_box(0, 0.0, 0.0)]
    for index, (dx, dy) in enumerate(((0.0605, 0), (-0.0605, 0), (0, 0.0405), (0, -0.0405)), start=1):
        boxes.append(fake_box(index, dx, dy))
    obs = fake_observation(boxes)
    for policy in (make_policy("rule", cfg), make_policy("random", cfg, seed=1)):
        assert all(action.target_id != 0 for action in policy.propose(obs))


def test_rule_policy_keeps_boxes_inside_work_zone(cfg):
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    obs = fake_observation([fake_box(0, zone_x[1] - 0.035, -0.0203), fake_box(1, zone_x[1] - 0.035, 0.0203)])
    for action in make_policy("rule", cfg).propose(obs):
        target = obs.by_id(action.target_id)
        travel = action.distance - cfg.push.approach_gap
        end = np.array(target.position[:2]) + np.array(action.direction) * travel
        extent = target.size[0] / 2.0 if abs(action.direction[0]) > 0.5 else target.size[1] / 2.0
        assert zone_x[0] - 1e-6 <= end[0] - extent * abs(action.direction[0])
        assert end[0] + extent * abs(action.direction[0]) <= zone_x[1] + 1e-6
        assert zone_y[0] - 1e-6 <= end[1] - extent * abs(action.direction[1])
        assert end[1] + extent * abs(action.direction[1]) <= zone_y[1] + 1e-6


def test_covered_and_occluded_boxes_are_not_pushed(cfg):
    lower = fake_box(0, 0.0, 0.0, reason="occluded", has_box_on_top=True)
    obs = fake_observation([lower])
    assert make_policy("rule", cfg).propose(obs) == []
    assert make_policy("random", cfg).propose(obs) == []


def test_random_policy_is_reproducible(cfg, pair):
    a = RandomPushPolicy(PushParams.from_config(cfg), seed=5).propose(pair)
    b = RandomPushPolicy(PushParams.from_config(cfg), seed=5).propose(pair)
    c = RandomPushPolicy(PushParams.from_config(cfg), seed=6).propose(pair)
    assert a == b and a != c


def test_two_policies_exist():
    assert RuleBasedPushPolicy.name != RandomPushPolicy.name


def test_useless_and_reversing_pushes_are_filtered():
    push = PushAction(start=(0.0, 0.0), direction=(1.0, 0.0), distance=0.05, height=0.01, target_id=3)
    same = PushAction(start=(0.004, 0.0), direction=(0.99, 0.14), distance=0.03, height=0.01, target_id=3)
    other = PushAction(start=(0.0, 0.0), direction=(0.0, 1.0), distance=0.05, height=0.01, target_id=3)
    assert _similar_to_any(same, [push]) and not _similar_to_any(other, [push])
    record = PushRecord(0, 3, (0.0, 0.0), (1.0, 0.0), 0.05, 0, 0, 2, 2, 1.0)
    back = PushAction(start=(0.1, 0.0), direction=(-1.0, 0.0), distance=0.05, height=0.01, target_id=3)
    assert _reverses(back, record) and not _reverses(other, record) and not _reverses(back, None)
    # 직전 밀기에 함께 밀려간 박스를 반대로 되미는 것도 막는다(붙은 두 박스를 번갈아 미는 경우).
    chained = PushRecord(0, 3, (0.0, 0.0), (1.0, 0.0), 0.05, 0, 0, 2, 2, 1.0, moved_ids=(3, 4))
    back_other = PushAction(start=(0.2, 0.0), direction=(-1.0, 0.0), distance=0.05, height=0.01, target_id=4)
    unrelated = PushAction(start=(0.2, 0.0), direction=(-1.0, 0.0), distance=0.05, height=0.01, target_id=5)
    assert _reverses(back_other, chained) and not _reverses(unrelated, chained) and not _reverses(back_other, record)


@pytest.mark.parametrize("module", ["task.py", "push_policy.py", "metrics.py", "interfaces.py", "geometry.py", "grasp_model.py", "conveyor_task.py", "line_interfaces.py", "perception_noise.py"])
def test_task_logic_does_not_import_mujoco(module):
    """작업 논리는 장비를 모른다: mujoco와 시뮬레이션 구현을 import하지 않는다."""
    source = (Path(__file__).resolve().parent.parent / "omniscan_sim" / module).read_text(encoding="utf-8")
    imports = [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
    for line in imports:
        for forbidden in ("mujoco", "sim_backend", "perception_gt", ".scene", "sim_workcell", ".ik", "primitives"):
            assert forbidden not in line, f"{module}이 {forbidden}를 import한다: {line}"
