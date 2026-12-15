"""고정 트레이 + 한 팔(Arm 1) 구조: 설정, 장면, 더미, 도달 범위, 손가락 자리, 벽을 아는 밀기 정책, 끝까지 처리."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config
from omniscan_sim.grasp_model import FingerSlots
from omniscan_sim.ik import ArmKinematics, ArmMount
from omniscan_sim.perception_gt import GroundTruthPerception
from omniscan_sim.push_policy import PushParams, make_policy
from omniscan_sim.scene import LAYOUT_BELT, LAYOUT_TRAY, arm_names, box_at, generate_pile, layout_of
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell
from omniscan_sim.task import MODE_DIRECT, MODE_PUSH, MODE_STRICT, SCANNED, TaskParams, process_pile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import tray_experiments as te  # noqa: E402

LEVELS = ("l1_stuck", "l1_covered", "l2_stack")


@pytest.fixture(scope="module")
def cfg():
    return load_config("tray")


# ---- 설정 ----


def test_tray_config_inherits_default_and_overrides(cfg):
    base = load_config()
    assert layout_of(base) == LAYOUT_BELT and list(arm_names(base)) == ["arm1", "arm2"]  # 기존 구조는 그대로
    assert layout_of(cfg) == LAYOUT_TRAY and list(arm_names(cfg)) == ["arm1"]
    assert cfg.arms.arm2 is None and cfg.isolation_tray is None  # null로 덮으면 "쓰지 않음"
    assert cfg.push.height == base.push.height  # 적지 않은 값은 기본 설정에서 온다
    assert cfg.push.keep_y != base.push.keep_y  # 적은 값은 덮인다
    assert "size_range" not in base.boxes and "body_friction" not in base.gripper


def test_overrides_apply_on_top_of_tray_config():
    changed = load_config("tray", {"pusher": {"plate_width": 0.06}})
    assert changed.pusher.plate_width == 0.06 and changed.tray.wall_height == load_config("tray").tray.wall_height


# ---- 장면 ----


def test_tray_scene_has_walls_and_one_arm(cfg):
    with SimWorld(cfg, [box_at(0, (0.06, 0.035, 0.03), 0.0, 0.0)]) as world:
        names = {world.model.geom(i).name for i in range(world.model.ngeom)}
        assert {"pile_tray_floor", *(f"pile_tray_wall{i}" for i in range(4))} <= names
        assert list(world.arms) == ["arm1"]
        assert "arm1_pusher_plate" not in names  # 폭 0은 닫은 그리퍼 그대로
        assert world.settle() >= 0
        assert world.on_surface(0)
    with SimWorld(te.make_cfg(0.060), []) as world:
        plate = world.model.geom("arm1_pusher_plate")
        assert max(plate.size) == pytest.approx(0.030)  # 반치수


def test_default_scene_is_unchanged_by_tray_options():
    with SimWorld(load_config(), []) as world:
        names = {world.model.geom(i).name for i in range(world.model.ngeom)}
        assert not any(name.startswith("pile_tray") or name.endswith("_skin") or name.endswith("pusher_plate") for name in names)
        assert list(world.arms) == ["arm1", "arm2"]


# ---- 더미 ----


@pytest.mark.parametrize("level", LEVELS)
def test_pile_levels_are_reproducible_and_inside_the_tray(cfg, level):
    lo, hi = cfg.density[level].count
    ranges = cfg.boxes.size_range
    half_x, half_y = cfg.tray.size[0] / 2.0, cfg.tray.size[1] / 2.0
    counts = set()
    for seed in range(12):
        boxes = generate_pile(cfg, level, seed)
        assert boxes == generate_pile(cfg, level, seed)
        counts.add(len(boxes))
        assert lo <= len(boxes) <= hi
        for box in boxes:
            assert ranges.width[0] <= box.size[1] <= ranges.width[1] <= 0.040  # 잡는 폭 40mm 이하
            assert ranges.length[0] <= box.size[0] <= ranges.length[1]
            assert abs(box.pos[0]) < half_x and abs(box.pos[1]) < half_y
    assert len(counts) > 1, "박스 개수가 시드에 따라 달라져야 한다"
    assert generate_pile(cfg, level, 0) != generate_pile(cfg, level, 1)


@pytest.mark.parametrize("level", LEVELS)
def test_pile_settles_inside_the_tray(cfg, level):
    with SimWorld.from_density(cfg, level, 4) as world:
        assert world.settle() >= 0
        assert world.boxes_off_surface() == []
        tops = [world.box_pos(i)[2] + world.specs[i].size[2] / 2.0 for i in world.box_ids]
        if level == "l1_stuck":
            assert max(tops) < 0.045  # 한 층
        else:
            assert max(tops) > 0.045  # 위에 얹힌 박스가 있다


def test_stuck_pile_has_nothing_graspable_at_first(cfg):
    with SimWorld.from_density(cfg, "l1_stuck", 4) as world:
        world.settle()
        obs = GroundTruthPerception(world).observe()
        assert obs.boxes and not any(box.graspable for box in obs.boxes)


# ---- 도달 범위 ----


def test_arm_reaches_whole_tray_and_drop_spot(cfg):
    arm = cfg.arms.arm1
    kin = ArmKinematics()
    mount = ArmMount(tuple(float(v) for v in arm.base_pos), math.radians(float(arm.base_yaw)))
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    points = [(x, y) for x in zone_x for y in zone_y] + [(0.0, 0.0), tuple(cfg.scan_slot.center)]
    for height in (float(cfg.grasp.floor_clearance), float(cfg.motion.transit_height)):
        for x, y in points:
            assert kin.solve(mount.to_base([x, y, height]), max_iter=150).success, f"({x}, {y}, {height})에 닿지 않는다"


# ---- 손가락 자리 ----


def test_finger_slots_follow_the_pusher_width(cfg):
    assert FingerSlots.from_config(load_config()).symmetric  # 기존 구조는 두 손가락의 자리가 같다
    plain, wide = FingerSlots.from_config(cfg), FingerSlots.from_config(te.make_cfg(0.060))
    assert not plain.symmetric and plain.jaw_reach > plain.fixed_reach
    assert wide.fixed_width == pytest.approx(0.060 + cfg.pusher.slot_margin)
    assert wide.fixed_reach == pytest.approx(plain.fixed_reach + cfg.pusher.plate_thickness)
    assert (wide.jaw_reach, wide.jaw_width) == (plain.jaw_reach, plain.jaw_width)
    fixed, jaw = plain.rects(np.zeros(2), np.array([0.0, 1.0]), 0.04, 1.0)
    assert fixed[0][1] == pytest.approx(-(0.02 + plain.fixed_reach / 2.0)) and jaw[0][1] == pytest.approx(0.02 + plain.jaw_reach / 2.0)


def test_box_against_a_wall_is_not_graspable_but_end_on_is(cfg):
    for case, expected in (("long_side", False), ("end_on", True)):
        with SimWorld(cfg, te.wall_boxes(cfg, case, "far", 0)) as world:
            world.settle()
            box = GroundTruthPerception(world).observe().by_id(0)
            assert box.graspable is expected, case
            if not expected:
                assert box.reason == "blocked"


def test_neighbor_on_one_side_fixes_which_finger_goes_where(cfg):
    """이웃이 가까운 쪽에는 자리를 덜 차지하는 고정 손가락만 들어간다. 그러면 뒤집어 잡을 수 없다."""
    size = (0.065, 0.035, 0.032)
    slots = FingerSlots.from_config(cfg)
    gap = (slots.fixed_reach + slots.jaw_reach) / 2.0
    with SimWorld(cfg, [box_at(0, size, 0.0, -0.02), box_at(1, size, 0.0, -0.02 + size[1] + gap)]) as world:
        world.settle()
        box = GroundTruthPerception(world).observe().by_id(0)
        assert box.graspable and not box.grasp_reversible
        assert math.sin(box.grasp_yaw) < -0.9  # 집는 방향(고정 손가락 → 움직이는 손가락)이 이웃의 반대쪽


# ---- 벽을 아는 밀기 정책 (시뮬레이터 없이) ----


def test_push_params_follow_layout_and_pusher(cfg):
    assert not PushParams.from_config(load_config()).walled
    plain, wide = PushParams.from_config(cfg), PushParams.from_config(te.make_cfg(0.060))
    assert plain.walled and wide.walled
    assert wide.tool_half_width == pytest.approx(0.030) and wide.tool_half_width > plain.tool_half_width


@pytest.mark.parametrize("plate", te.PUSHERS)
def test_walled_policy_keeps_tool_and_boxes_inside(plate):
    cfg = te.make_cfg(plate)
    policy = make_policy("rule", cfg)
    size = (0.07, 0.036, 0.03)
    half_y = cfg.tray.size[1] / 2.0
    obs = fake_observation([fake_box(0, 0.0, half_y - size[1] / 2.0 - 0.0005, size=size)])
    actions = policy.propose(obs)
    assert actions, "벽에 붙은 박스에도 밀기 후보가 있어야 한다"
    for action in actions:
        assert policy.tool_fits(np.array(action.start), np.array(action.direction))
        end = np.array(action.start) + np.array(action.direction) * action.distance
        assert abs(end[0]) <= cfg.tray.size[0] / 2.0 and abs(end[1]) <= half_y
    best = actions[0]
    assert abs(best.direction[0]) > 0.9 and best.direction[1] < -0.2  # 끝면을 안쪽으로 비스듬히 민다
    assert math.degrees(math.atan2(-best.direction[1], abs(best.direction[0]))) == pytest.approx(cfg.push.wall_angle, abs=0.5)


def test_walled_policy_has_no_push_for_a_box_in_a_corner(cfg):
    """모서리에 박힌 박스: 긴 옆면과 끝면이 모두 벽이라 푸셔가 댈 면이 없다(결과 문서의 실패 배치)."""
    size = (0.07, 0.036, 0.03)
    half_x, half_y = cfg.tray.size[0] / 2.0, cfg.tray.size[1] / 2.0
    obs = fake_observation([fake_box(0, half_x - size[0] / 2.0 - 0.0005, half_y - size[1] / 2.0 - 0.0005, size=size)])
    for action in make_policy("rule", cfg).propose(obs):
        assert action.direction[0] < 0.0 or action.direction[1] < -0.9  # 벽 쪽으로 미는 후보는 없다


# ---- 한 팔로 끝까지 ----


def run_pile(cfg, boxes, mode):
    with SimWorld(cfg, boxes) as world:
        world.settle()
        policy = make_policy("rule", cfg, 0) if mode == MODE_PUSH else None
        result = process_pile(make_workcell(world), policy, TaskParams.from_config(cfg), mode)
        return result, {i: world.box_pos(i).copy() for i in world.box_ids}


def test_one_arm_picks_from_tray_and_places_on_belt(cfg):
    result, _ = run_pile(cfg, [box_at(0, (0.065, 0.035, 0.03), -0.03, 0.02, yaw=0.4)], MODE_STRICT)
    assert [item.outcome for item in result.items] == [SCANNED]
    assert result.items[0].position_error <= cfg.scan_slot.tolerance.position
    assert result.items[0].pick_attempts == 1 and result.pushes == 0


def test_one_arm_pushes_stuck_boxes_apart_then_picks(cfg):
    size = (0.07, 0.036, 0.03)
    boxes = [box_at(0, size, 0.0, -0.0185), box_at(1, size, 0.0, 0.0185)]
    strict, _ = run_pile(cfg, boxes, MODE_STRICT)
    assert strict.count(SCANNED) == 0 and strict.stop_reason == "nothing_graspable"
    pushed, _ = run_pile(te.make_cfg(0.030), boxes, MODE_PUSH)
    assert pushed.count(SCANNED) == 2 and pushed.pushes >= 1
    rounds = [e for e in pushed.events if e["kind"] == "push_round"]
    assert rounds[0]["pickable_after"] >= 1


@pytest.mark.parametrize("plate", te.PUSHERS)
def test_each_pusher_pushes_a_box_straight(plate):
    row = te.rotation_job((plate, 0, 0.0, 0.040, None))
    assert row["status"] == "pushed"
    assert row["moved"] == pytest.approx(0.040, abs=0.006) and row["rotation_deg"] < 3.0


def test_same_seed_gives_same_result():
    job = ("l1_covered", 3, MODE_PUSH, 0.030, None)
    first, second = te.pile_job(job), te.pile_job(job)
    assert first["pile"] == second["pile"] and first["items"] == second["items"]


def test_direct_mode_differs_only_in_handling_not_in_pile():
    """같은 시드의 더미는 처리 방식과 푸셔 폭이 달라도 같은 배치에서 시작한다."""
    piles = [generate_pile(te.make_cfg(plate), "l2_stack", 5) for plate in te.PUSHERS]
    assert piles[0] == piles[1] == piles[2]
    assert te.pile_job(("l2_stack", 5, MODE_DIRECT, 0.0, None))["pile"]["pushes"] == 0
