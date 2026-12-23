import contextlib
import itertools
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from belt_split import split_options
from cell_logic import PUSH_GAP, Box, Grasp, Push, Tray, _overlap_depth, moved, push_allowances, pushes
from config import load_config
from hand_clear import overlap
from push_learn import PlanSim, boxes_of, todo_of
from replay_rgbd import Replay
from so101 import (FIXED_FINGER_X, JAW_CLOSED, JAW_ORIGIN_RPY, JAW_ORIGIN_XYZ, So101, finger_spec, hand_parts,
                   load_joints, model_dir, rpy_matrix)
from stage1_plan import FORK_HEIGHT, Stage1Planning, stall_action
from test_reference_photos import load_flow_line
from trials import make_pile


class PlanBudgetTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config("workcell_stage2_fast.yaml")
        real = load_config("workcell_real_setup.yaml")
        cfg["stage1"] = dict(real["stage1"])
        cfg["arm1"] = dict(real["arm1"], park_pan=90)
        cfg["belt"] = dict(real["belt"], length=450, width=150, downhill_deg=2.7)
        self.plan = PlanSim(cfg, lookahead=1)

    def boxes(self, seed, density):
        return boxes_of(self.plan.cfg, make_pile(seed, self.plan.cfg, density))

    def decide(self, boxes):
        return next(self.plan.basic_choices(boxes, todo_of(self.plan, boxes)))[0]

    def test_original_choices_and_cache_scope(self):
        """기준 코드에서 기록한 집기·밀기·막힘을 같은 계획기로 교차 재생한다."""
        pick = {"action": "pick", "track": "pile1", "slot": 105.0, "point": [58.1, -5.4, 82.3],
                "finger_yaw": -0.942478, "shift": 0.0}
        push = {"action": "push", "track": "pile0", "distance": 10.0, "start": [-64.25, 24.1],
                "direction": [0.9993908270190958, -0.03489949670250097], "fork_gap": 24.0, "turned": False}
        middle = self.boxes(8, "mid")
        crowded = self.boxes(4, "high")
        for b in crowded:
            b.center[0] += 105
        self.assertEqual(self.decide(self.boxes(0, "low")), pick)
        self.assertEqual(self.decide(middle), push)
        self.assertEqual(self.decide(crowded), {"action": "stuck"})
        for b in middle:
            b.center[0] += 125
        self.assertEqual(self.decide(middle)["action"], "pick")
        for b in middle:
            b.center[0] -= 125
        self.assertEqual(self.decide(middle), push)

    def test_expiration_without_a_candidate_is_reported(self):
        boxes = self.boxes(0, "low")
        self.plan.cfg["stage1"]["plan_time_limit_s"] = 0
        with patch.object(self.plan, "plan_log") as log, patch.object(self.plan, "arm1_grasps") as grasps:
            self.assertEqual(self.decide(boxes), {"action": "stuck", "plan_timed_out": True})
        log.assert_called_once()
        self.assertTrue(log.call_args.kwargs["plan_timed_out"])
        grasps.assert_not_called()
        self.plan.cfg["stage1"]["plan_time_limit_s"] = None
        self.assertEqual(self.decide(boxes)["action"], "pick")

    def test_expiration_returns_only_a_verified_push(self):
        boxes = self.boxes(0, "low")
        safe = Push(boxes[0].id, np.array([-70., 0.]), np.array([1., 0.]), 20.0, 0.5, 76.0, 24.0)
        unchecked = replace(safe, distance=10.0)
        now = 0.0

        def geometry(*_, on_candidate, **kwargs):
            nonlocal now
            on_candidate(safe)
            now = 2.0
            on_candidate(unchecked)
            return [unchecked, safe]

        self.plan.cfg["stage1"]["plan_time_limit_s"] = 1
        with patch("stage1_plan.time.monotonic", side_effect=lambda: now), \
                patch("stage1_plan.pushes", side_effect=geometry), \
                patch.object(self.plan, "arm1_grasps", return_value=[]), \
                patch.object(self.plan, "fork_push", return_value=safe) as verify:
            decision, payload = next(self.plan.basic_choices(boxes, boxes))
        verify.assert_called_once_with(safe, boxes)
        self.assertIs(payload, safe)
        self.assertEqual(decision, {"action": "push", "track": safe.box_id, "distance": 20.0,
                                    "start": [-70., 0.], "direction": [1., 0.], "fork_gap": 24.0,
                                    "turned": False, "plan_timed_out": True})


class BeltGuardTest(unittest.TestCase):
    def test_belt_move_requires_margin_before_last_slot(self):
        planner = Stage1Planning()
        planner.slot_xs = [-180.0, 105.0]
        box = Box("box", 0, np.array([94.98, 0.0, 20.0]), np.eye(3), (50, 40, 40))

        with patch.object(planner, "arm1_grasps", return_value=[object()]):
            self.assertTrue(planner._todo_safe_after_belt([box], 5.0))
            self.assertFalse(planner._todo_safe_after_belt([box], 10.0))


class StallActionTest(unittest.TestCase):
    def test_off_keeps_previous_choice(self):
        for ready in (0, 1, 4):
            self.assertEqual(stall_action(ready, True, False), "human")
            self.assertEqual(stall_action(ready, False, False), "give_up")

    def test_ready_boxes_go_first_until_none_is_left(self):
        for human, last in ((True, "human"), (False, "give_up")):
            self.assertEqual([stall_action(n, human, True) for n in (3, 2, 1, 0)], ["ready_first"] * 3 + [last])

    def test_finished_boxes_go_before_human_only_when_retry_is_on(self):
        self.assertEqual(stall_action(1, True, True, done_left=True), "ready_first")
        self.assertEqual(stall_action(0, True, True, done_left=True), "exit_done")
        self.assertEqual(stall_action(0, True, False, done_left=True), "human")

    def test_only_real_setup_turns_it_on(self):
        root = Path(__file__).resolve().parents[1]
        line, real = (load_config(root / f"workcell_{n}.yaml") for n in ("line", "real_setup"))
        self.assertFalse(line.get("stage1", {}).get("retry_after_ready", False))
        self.assertTrue(real["stage1"]["retry_after_ready"])


class StallExitTest(unittest.TestCase):
    """판정이 끝난 상자가 벨트 끝에 걸려 Arm 1이 막혔을 때의 run_line 흐름."""

    def stalled_line(self, done_x=184.7, *, human=True, safe=True, exits=True, dx=2.0):
        self.module = module = load_flow_line()
        line = module.LineFlow.__new__(module.LineFlow)
        line.cfg = {"stage1": {"retry_after_ready": True}}
        line.basic = line.stage1_only = line.sensor_plan = line.no_push = False
        line.human_remove = human
        line.perception = "gt"
        line.cell = SimpleNamespace(ticks=0, look=Mock())
        line.done, line.finished = {"done"}, set()
        line.table_job, line.buffered = None, []
        line.box_pick_fails, line._stage1_ticks = {}, 0
        todo = Box("todo", 0, np.array([-43., 0., 20.]), np.eye(3), (50, 40, 40))
        done = replace(todo, id="done", center=np.array([done_x, 0., 20.]))
        line.film = Mock(return_value=contextlib.nullcontext())
        line.check_lost = Mock()
        line.reinduct_buffered = Mock(return_value=False)
        line.belt_boxes = lambda: [b for b in (todo, done) if b.id not in line.finished]
        line.lined_up = lambda boxes: dict.fromkeys((b.id for b in boxes), False)
        line.stage1_step = Mock(return_value="stuck")
        line._todo_safe_after_belt = Mock(return_value=safe)
        line.loose_front = line.arm2_direct = Mock(return_value=None)
        line.hand_off = line.set_aside = line.clear_scan = Mock(return_value=False)
        line.human_remove_one = Mock(side_effect=lambda *_: line.finished.add("todo"))

        def run_belt(stop, reason, ref=None, limit_s=10.0, *, distance_mm=None):
            if exits or distance_mm is None:
                line.finished.add("done")
            return dx

        line.run_belt = Mock(side_effect=run_belt)
        return line

    def run_line(self, line):
        with patch.object(self.module.args, "boxes", 1, create=True):
            line.run_line()

    def test_replans_after_finished_box_leaves(self):
        for dx in (2.0, 0.0):  # 기준 상자가 걸려 이동량이 0으로 재져도, 나갔으면 다시 계획한다
            with self.subTest(dx=dx):
                line = self.stalled_line(dx=dx)
                self.run_line(line)
                self.assertAlmostEqual(line.run_belt.call_args.kwargs["distance_mm"], 7.3)
                # 정지 오차 여유는 실제로 돌리는 거리 위에 더 본다
                self.assertAlmostEqual(line._todo_safe_after_belt.call_args.args[1], 7.3)
                self.assertEqual([[b.id for b in c.args[0]] for c in line.stage1_step.call_args_list], [["todo", "done"], ["todo"]])
                line.human_remove_one.assert_called_once()

    def test_box_already_past_exit_line_still_moves_forward(self):
        line = self.stalled_line(done_x=188.0)
        self.run_line(line)
        self.assertAlmostEqual(line.run_belt.call_args_list[0].kwargs["distance_mm"], 6.0)

    def test_unsafe_move_calls_human_without_running_belt(self):
        line = self.stalled_line(safe=False)
        self.run_line(line)
        self.assertEqual(line.stage1_step.call_count, 1)
        line.human_remove_one.assert_called_once()

    def test_without_human_other_recovery_and_final_discharge_remain(self):
        """돌리지 못했으면 clear_scan을 시도하고, 돌렸는데 안 나갔으면 되풀이하지 않는다. 끝낼 때는 언제나 내보낸다."""
        for safe, tries_clear in ((False, True), (True, False)):
            with self.subTest(safe=safe):
                line = self.stalled_line(human=False, safe=safe, exits=False)
                line.clear_scan = Mock(return_value=False)
                self.run_line(line)
                self.assertEqual(line.clear_scan.called, tries_clear)
                self.assertEqual(line.finished, {"done"})

    def test_no_room_keeps_its_own_recovery(self):
        line = self.stalled_line()
        line.stage1_step = Mock(return_value="no_room")
        line.make_room, line.push_options = Mock(return_value=False), Mock(return_value=[])
        line.exit_done_after_stall = Mock(side_effect=AssertionError("make_room이 이미 확인한 이동"))
        self.run_line(line)


class TouchingPushTest(unittest.TestCase):
    target = Box("target", 0, np.array([0., 0., 20.]), np.eye(3), (50, 40, 40))

    def allowed(self, side, distances=(20,), goal=19, **kw):
        return bool(pushes([self.target, side], Tray(200., 0., 0.), 22., 14.3, (16, 24), 16.,
                           graspable=lambda b, _: b.id == "target" and b.center[0] >= goal,
                           distances=distances, fork_thickness=8, **kw))

    def side(self, x, y, **kw):
        return replace(self.target, id="side", center=np.array([x, y, 20.]), **kw)

    def test_push_along_neighbor_respects_initial_overlap(self):
        self.assertTrue(self.allowed(self.side(0, 38.8)))  # 시작부터 1.2mm 겹친 옆면을 따라 민다
        self.assertTrue(self.allowed(self.side(52, 39.2)))  # 처음에는 떨어져 있고 민 뒤에도 기본 허용 한도 이내
        self.assertFalse(self.allowed(self.side(52, 38.0)))  # 떨어진 이웃에 새로 2mm 파고든다
        self.assertFalse(self.allowed(self.side(49.25, 38.5)))  # 처음엔 0.75mm, 민 뒤엔 1.5mm
        self.assertFalse(self.allowed(self.side(0, 36.9)))  # 3mm 넘는 겹침은 인지 오차로 보지 않는다

    def test_leaning_or_raised_neighbor_gets_no_extra_allowance(self):
        flat = self.side(0, 38.0)  # 2mm 겹쳐 보임
        self.assertAlmostEqual(push_allowances([self.target, flat], 0.)[frozenset(("target", "side"))], 2.5)
        leaning = replace(flat, rot=rpy_matrix(np.radians(35), 0., 0.))
        raised = replace(flat, center=np.array([0., 38.0, 50.]))
        for other in (leaning, raised):
            self.assertEqual(push_allowances([self.target, other], 0.), {})

    def test_allowance_does_not_grow_with_each_lookahead_step(self):
        """떨어져 있던 비스듬한 이웃 쪽으로 두 번 나눠 밀어도 기본 허용값보다 깊이 들어가지 않는다."""
        # 이웃의 옆면이 1도 기울어 있다. 처음에는 떨어져 있고 20mm 밀면 0.80mm, 40mm 밀면 1.15mm 겹친다
        tilt = np.radians(1)
        face = np.array([100.04, 19.985 - np.tan(tilt) * 100.04])
        side = replace(self.target, id="side", size=(150, 40, 40), rot=rpy_matrix(0., 0., -tilt),
                       center=np.array([*(face + 20 * np.array([np.sin(tilt), np.cos(tilt)])), 20.]))
        depths = {x: _overlap_depth(moved(self.target, np.array([x, 0.])).footprint(), side.footprint()) for x in (0., 20., 40.)}
        self.assertLess(depths[0.], 0)
        self.assertAlmostEqual(depths[20.], 0.80, places=1)
        self.assertAlmostEqual(depths[40.], 1.15, places=1)
        self.assertTrue(self.allowed(side, goal=19))
        self.assertFalse(self.allowed(side, goal=39, lookahead=1))

    def test_finished_box_blocks_push_in_recorded_stall(self):
        cfg = load_config("workcell_stage2_fast.yaml")
        real = load_config("workcell_real_setup.yaml")
        cfg["stage1"] = dict(real["stage1"])
        cfg["arm1"] = dict(real["arm1"], park_pan=90, pusher=None)
        cfg["belt"] = dict(real["belt"], length=450, width=150, downhill_deg=2.7)
        plan = PlanSim(cfg, lookahead=1)
        plan.cfg = cfg
        todo = [
            Box("pile1", 1, np.array([-43.4, -9.6, 83.]),
                np.array([[.9992, .0393, 0.], [-.0393, .9992, 0.], [0., 0., 1.]]), (150, 40, 40)),
            Box("pile2", 3, np.array([-26.3, 30.2, 83.]), np.eye(3), (80, 40, 40)),
        ]
        done = Box("pile4", 2, np.array([184.7, .5, 83.]), rpy_matrix(0., 0., np.radians(1.64)), (50, 40, 40))
        self.assertFalse(plan.push_options([*todo, done], todo))
        self.assertEqual({p.box_id for p in plan.push_options(todo, todo)}, {"pile1"})


class NarrowBeltTest(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace

        self.plan = Stage1Planning()
        self.plan.cfg = {"belt": {"width": 85, "length": 455}, "stage1": {"end_grasp_max_mm": 50}}
        self.plan.perception = "gt"
        self.plan.z0 = 0.0
        self.plan.depth = 22.0
        self.plan.belt_start = -227.5
        self.plan.slot_xs = [-120, -60, 0, 60, 110]
        self.plan.kinematics = {"arm1": SimpleNamespace(
            axis=np.array([-125, 150, 0]), facing=-np.pi / 2, solve_down=lambda *args: np.zeros(5))}
        self.plan.grip_offset = lambda width: np.array([width / 2, 0, 0])
        self.plan.tray = Tray(1e4, 0.0, 0.0)

    @staticmethod
    def box(name, x, y, *, length=50, width=35, z=20):
        return Box(name, 0, np.array([x, y, z], float), np.eye(3), (length, width, 40))

    def test_shifted_grasp_uses_the_next_reachable_slot(self):
        b = self.box("a", -100, 0)
        g = Grasp(b.id, b.center + [20, 0, 0], np.pi / 2, 20)
        kin = self.plan.kinematics["arm1"]
        kin.solve_down = lambda p, fy, tcp: np.zeros(5) if p[0] <= 110 and fy > 0 else None

        self.assertEqual(self.plan.free_slot([b], b.id), 110)
        self.assertEqual(self.plan.choose_slot([b], [(b, [g])])[2], 60)

    def test_side_by_side_boxes_can_be_grasped_by_ends(self):
        left, right = self.box("a", -30, -17.5), self.box("b", -30, 17.5)
        boxes = [left, right]
        options = self.plan.grasp_geometry(left, boxes, 22)
        self.assertTrue(options)
        self.assertTrue(all(g.end_width == 50 for g in options))
        self.assertTrue(all(abs(np.sin(g.finger_yaw)) < 1e-9 for g in options))
        choice = self.plan.choose_slot(boxes, [(left, options)])
        self.assertEqual(choice[2], 110)
        # 앞뒤 15mm는 일반 놓기에서 허용하지만 끝면 손가락에는 모자라다.
        ahead = self.box("c", 175, 0)
        self.assertFalse(self.plan.placement_grasps(left, options, [left, ahead], 110))

    def test_guide_blocks_only_low_fingertips_over_it(self):
        def low_box(y):  # 높이 25mm: 기본 깊이의 손끝은 벨트 위 5mm, 얕은 깊이(14mm)는 11mm
            return Box("low", 0, np.array([-30, y, 12.5], float), np.eye(3), (60, 40, 25))

        edge, center = low_box(-21), low_box(0)
        self.assertTrue(self.plan.grasp_geometry(edge, [edge], 22))
        self.plan.cfg["belt"]["guide_mm"] = [7.5, 8]
        self.assertFalse(self.plan.grasp_geometry(edge, [edge], 22))
        self.assertTrue(self.plan.grasp_geometry(edge, [edge], 14))
        self.assertTrue(self.plan.grasp_geometry(center, [center], 22))
        tall = self.box("tall", -30, -21, length=60, width=40)
        self.assertTrue(self.plan.grasp_geometry(tall, [tall], 22))

    def test_split_propagates_to_touching_box_behind_gate(self):
        front, rear = self.box("front", 0, -17.5), self.box("rear", -50, -17.5)
        side = self.box("side", 0, 17.5)
        options = self.splits([front, rear, side])
        forward = next(p for p in options if p.box_id == front.id and p.distance > 0)
        self.assertEqual(forward.offsets, {"front": 1.0, "rear": 1.0, "side": forward.distance})

    def splits(self, boxes, **more):
        return split_options(
            boxes, bounds=(-227.5, 227.5, 42.5), floor=0.0, gate_size=(24.0, 16.0),
            eligible={b.id for b in boxes}, layer0=self.plan.is_layer0,
            reaches_gate=lambda *args: True, reaches_box=lambda b: True,
            pickable=lambda layout: {b.id for b in layout if b.id == "side" and abs(b.center[0] - next(o.center[0] for o in layout if o.id == "front")) >= 19},
            **more,
        )

    def test_split_avoids_stacked_or_overhanging_boxes(self):
        front, side = self.box("front", 0, -17.5), self.box("side", 0, 17.5)
        self.assertTrue(self.splits([front, side]))
        self.assertFalse(self.splits([front, side, self.box("upper", 0, -17.5, z=60)]))
        self.assertFalse(self.splits([front, self.box("side", 0, 30)]))

    def test_split_allows_small_overhang_on_side_ledge(self):
        front = self.box("front", 0, -17.5)
        for y, allowed in ((32, True), (33, False)):  # 바깥면 49.5, 50.5mm (벨트 42.5 + 턱 7)
            boxes = [front, self.box("side", 0, y)]
            self.assertFalse(self.splits(boxes))
            options = self.splits(boxes, side_ledge=7.0)
            self.assertEqual(bool(options), allowed)
            self.assertTrue(all(abs(p.contact[1]) + 8 <= 42.5 for p in options))

    def test_split_avoids_moving_past_upstream_end(self):
        front, side = self.box("front", -197, -17.5), self.box("side", -197, 17.5)
        self.assertTrue(self.splits([front, side]))
        self.assertTrue(all(p.distance > 0 for p in self.splits([front, side])))

    def test_narrow_belt_reduces_center_limit(self):
        box = self.box("box", 0, 26)
        self.assertEqual(self.plan.center_limit(box), 25.0)
        self.assertFalse(self.plan.lined_up([box])[box.id])

    def test_fork_needs_full_sweep_and_stays_inside_belt(self):
        target, side = self.box("a", 0, -17.5), self.box("b", 0, 17.5)
        bounds = (-227.5, 227.5, -42.5, 42.5)

        def plans(boxes):
            return pushes(boxes, self.plan.tray, 22, 14.3, (56, 24), 13, bounds,
                          lambda b, layout: b.id == "a" and b.center[0] >= 19,
                          distances=(20,), fork_thickness=8)

        forward = next(p for p in plans([target, side]) if p.box_id == "a")
        self.assertEqual(forward.fork_gap, 19.0)
        # 뒤에 닿는 상자가 예상 통과 영역에 있으면 손가락을 내릴 수 없다.
        rear = self.box("rear", -56, -17.5)
        self.assertFalse(plans([target, side, rear]))


class ForkPoseTest(unittest.TestCase):
    """계획한 손가락 자리와 순기구학으로 구한 실제 손가락 자리를 비교한다. 시험용 URDF에는 턱이 없어 턱은 so101의 상수로 본다."""

    AT = np.array([-200.0, 20.0])  # 네 방향 모두 팔이 닿는 자리

    def setUp(self):
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "workcell_real_setup.yaml")
        self.cfg["equipment_profile"] = "basic"
        arm = self.cfg["arm1"]
        trim, _ = finger_spec(self.cfg)
        self.kin = So101(arm["axis_xy"], arm["facing"], self.cfg["plane_height"] + self.cfg["arm_riser"],
                         urdf=Path(__file__).parent / "fixtures/so101_new_calib.urdf", finger_trim=trim)
        self.plan = Replay(self.cfg, self.kin)

    def extents(self, direction, gap, turned):
        """손을 이루는 상자마다 기준점에서 본 (미는 방향 최소, 최대, 옆 방향 최소, 최대)."""
        point = np.array([*self.AT, self.plan.z0 + FORK_HEIGHT])
        yaw, tcp = self.plan.fork_pose(direction, gap, turned)
        q = self.kin.solve_down(point, yaw, tcp)
        self.assertIsNotNone(q)
        hand = self.kin.links(q)["gripper_link"]
        side = np.array([-direction[1], direction[0]])
        out = {}
        for name, center, rot, half in self.plan.fork_hand(gap):
            mid = (hand[:3, :3] @ center + hand[:3, 3] - point)[:2]
            axes = (hand[:3, :3] @ rot)[:2]
            out[name] = [mid @ axis + sign * np.abs(axis @ axes) @ half for axis in (direction, side) for sign in (-1, 1)]
        return out

    def test_fingers_stay_behind_the_contact_face(self):
        depth, thickness = self.cfg["arm1"]["fork"]
        rod = np.subtract(*self.plan.rod_span()[::-1])
        cases = [(d, gap) for d in ((1, 0), (-1, 0), (0, 1), (0, -1)) for gap in (14.0, 24.0, 40.0)]
        cases += [((1, 0), 0.0), ((-1, 0), 0.0)]  # 벨트 분리: 손가락을 닫고 ±x로 받친다
        for (direction, gap), turned in itertools.product(cases, (False, True)):
            with self.subTest(direction=direction, gap=gap, turned=turned):
                parts = self.extents(np.array(direction, float), gap, turned)
                self.assertAlmostEqual(max(v[1] for k, v in parts.items() if k not in ("palm", "jaw_root")), 0.0, delta=0.1)
                for name in ("pad", "finger", "jaw_pad", "jaw"):
                    back, front, _, _ = parts[name]
                    self.assertGreater(front, -2.5, name)  # 손끝 패드는 턱보다 2mm 들어가 있다
                    self.assertLess(front, 0.1, name)
                    self.assertGreater(back, -depth, name)
                # 돌리지 않으면 고정 손가락이 미는 방향의 오른쪽, 움직이는 턱이 왼쪽에 있다.
                sign = 1 if turned else -1
                fixed, jaw = (sorted(sign * s * v for v in parts[name][2:]) for name, s in (("pad", 1), ("jaw_pad", -1)))
                if gap:
                    self.assertAlmostEqual(fixed[0], gap / 2, delta=0.1)
                    self.assertAlmostEqual(jaw[0], gap / 2, delta=0.4)
                    self.assertLess(fixed[1], gap / 2 + thickness)
                else:  # 닫은 두 손끝은 접촉점에서 좌우로 같은 폭이다
                    self.assertAlmostEqual(fixed[1], rod / 2, delta=0.1)
                    self.assertAlmostEqual(jaw[1], rod / 2, delta=0.1)

    def test_push_opens_the_jaw_to_the_planned_gap(self):
        def push(gap):
            return Push("a", self.AT, np.array([1.0, 0.0]), 20.0, 1, self.plan.z0 + FORK_HEIGHT, gap)

        for gap in (14.0, 19.0, 24.0, 34.0, 56.0):
            parts = hand_parts(self.plan.push_jaw(push(gap)), *finger_spec(self.cfg))
            _, center, rot, half = next(p for p in parts if p[0] == "jaw_pad")
            opened = center[0] - np.abs(rot[0]) @ half - FIXED_FINGER_X
            self.assertAlmostEqual(opened, gap, delta=0.3)
            # 두 손가락의 가운데가 계획의 기준점(TCP)이다.
            self.assertAlmostEqual(self.plan.push_pose(push(gap))[1][0], FIXED_FINGER_X + gap / 2)
        self.assertEqual(self.plan.fork_jaw(0.0), JAW_CLOSED)
        self.assertEqual(self.plan.push_jaw(push(None)), JAW_CLOSED)  # 푸셔 판으로 밀 때는 끝까지 닫는다

    def test_jaw_constant_matches_model(self):
        try:
            joint = load_joints(model_dir() / "so101_new_calib.urdf").get("moving_jaw_so101_v1_link")
        except FileNotFoundError:
            joint = None
        if joint is None:
            self.skipTest("턱이 있는 SO-101 모델이 없다")
        np.testing.assert_allclose(joint.origin[:3, 3], JAW_ORIGIN_XYZ, atol=1e-6)
        np.testing.assert_allclose(joint.origin[:3, :3], rpy_matrix(*JAW_ORIGIN_RPY), atol=1e-9)


class HandClearTest(unittest.TestCase):
    """닫거나 벌린 집게는 움직이는 턱 쪽으로 더 나온다. 그 턱이 옆 상자를 치지 않는 손목 방향만 남는지 본다.
    상자는 두 손목 방향이 모두 닿는 x에 둔다 (Arm 1 바로 앞 x -160~-80은 한쪽만 닿는다)."""

    def setUp(self):
        ForkPoseTest.setUp(self)
        self.cfg["belt"]["width"] = 150
        self.guide = self.cfg["belt"].pop("guide_mm")
        self.plan.perception = "gt"

    def box(self, name, x, y, size=(50, 40, 40)):
        return Box(name, 0, np.array([x, y, self.plan.z0 + size[2] / 2], float), np.eye(3), size)

    def push(self, box, gap=24.0):
        x = box.center[0] - box.size[0] / 2 - PUSH_GAP
        return Push(box.id, np.array([x, box.center[1]]), np.array([1.0, 0.0]), 20.0, 1, self.plan.z0 + FORK_HEIGHT, gap)

    def test_sweep_matches_small_steps(self):
        rng = np.random.default_rng(3)
        hits = 0
        for i in range(300):
            part = ("part", rng.uniform(-20, 20, 3), rpy_matrix(*rng.uniform(-3, 3, 3)), rng.uniform(3, 20, 3))
            box = Box("b", 0, rng.uniform(-40, 40, 3), rpy_matrix(*rng.uniform(-3, 3, 3)), tuple(rng.uniform(20, 80, 3)))
            motion = rng.uniform(-70, 70, 3) if i % 2 else np.array([0, 0, -70.0])
            steps = max(overlap(part, Box("b", 0, box.center + motion * t, box.rot, box.size)) for t in np.linspace(0, 1, 71))
            sweep = overlap(part, box, motion)
            if steps > 0:
                hits += 1
                self.assertGreaterEqual(sweep, steps - 1e-9)
            elif sweep > 0:
                self.assertGreater(steps, -1.0)
        self.assertGreater(hits, 100)

    def test_push_turns_the_jaw_to_the_free_side(self):
        target = self.box("a", 20, 0)
        alone = self.plan.fork_push(self.push(target), [target])
        self.assertIs(alone.turned, False)
        for y, turned in ((-41, False), (41, True)):  # 돌리지 않으면 턱이 +y쪽에 있다
            side = self.box("side", 5, y, (80, 40, 40))
            self.assertIs(self.plan.fork_push(self.push(target), [target, side]).turned, turned)
        sides = [self.box("s1", 5, -41, (80, 40, 40)), self.box("s2", 5, 41, (80, 40, 40))]
        self.assertIsNone(self.plan.fork_push(self.push(target), [target, *sides]))

    def test_split_turns_the_jaw_to_the_free_side(self):
        front = self.box("front", 20, 0)

        def turns(*others):
            pickable = {"side"} if others else set()
            with patch.object(self.plan, "arm1_grasps", side_effect=lambda b, layout, **_: b.id in pickable and b.id != "front"
                              and abs(b.center[0] - next(o.center[0] for o in layout if o.id == "front")) >= 30), \
                    patch.object(self.plan, "choose_slot", return_value=object()), \
                    patch.object(self.plan, "_arm1_reaches_alone", return_value=True):
                boxes = [front, *others]
                return {p.turned for p in self.plan.belt_split_options(boxes, boxes) if p.box_id == "front" and p.distance > 0}

        # +x로 도는 벨트에서 막대는 앞에 서고 손가락 앞면은 -x를 본다. 돌리지 않으면 턱이 -y쪽에 있다.
        self.assertEqual(turns(self.box("side", 20, 41)), {False})
        self.assertEqual(turns(self.box("side", 20, -41)), {True})

    def test_hand_does_not_press_on_the_target(self):
        for height, allowed in ((40, True), (45, False)):  # 턱 뿌리는 벨트 위 43.8mm
            target = self.box("a", 20, 0, (50, 40, height))
            self.assertEqual(self.plan.fork_push(self.push(target), [target]) is not None, allowed)

    def test_open_jaw_of_end_grasp_misses_the_neighbors(self):
        target = self.box("a", 20, 0)

        def yaws(gap):  # 끝면에서 앞(+x)으로 gap만큼 떨어진 이웃이 있을 때의 끝면 집기 방향
            ahead = self.box("ahead", 20 + 50 + gap, 0)
            return {round(float(np.cos(g.finger_yaw))) for g in self.plan.arm1_grasps(target, [target, ahead]) if g.end_width}

        self.assertEqual(yaws(32), {1, -1})
        self.assertEqual(yaws(22), {-1})  # 벌린 턱은 끝면에서 30mm까지 나와 고정 손가락만 이웃 쪽에 둘 수 있다

    def test_place_of_end_grasp_leaves_room_for_the_open_jaw(self):
        target = self.box("a", -120, 0)
        grasps = [g for g in self.plan.arm1_grasps(target, [target]) if g.end_width]
        self.assertTrue(grasps)
        for gap, allowed in ((22, False), (32, True)):
            around = [self.box("ahead", 20 + 50 + gap, 0), self.box("behind", 20 - 50 - gap, 0)]
            self.assertEqual(bool(self.plan.placement_grasps(target, grasps, [target, *around], 20)), allowed)

    def test_low_fingers_stay_inside_the_belt_guide(self):
        self.cfg["belt"].update(width=85, guide_mm=self.guide)
        target = self.box("a", -120, 20)
        push = Push("a", np.array([-120.0, 48.0]), np.array([0.0, -1.0]), 20.0, 1, self.plan.z0 + FORK_HEIGHT, 24.0)
        low = replace(push, height=self.plan.z0 + 12)
        self.assertIsNotNone(self.plan.fork_push(push, [target]))
        self.assertIsNone(self.plan.fork_push(low, [target]))  # 손끝이 가이드 윗면(8mm)보다 1.5mm 넘게 위가 아니다
