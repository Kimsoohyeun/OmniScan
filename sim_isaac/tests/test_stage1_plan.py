import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from belt_split import split_options
from cell_logic import Box, Grasp, Push, Tray, pushes
from config import load_config
from replay_rgbd import Replay
from so101 import (FIXED_FINGER_X, JAW_CLOSED, JAW_ORIGIN_RPY, JAW_ORIGIN_XYZ, So101, finger_spec, hand_parts,
                   load_joints, model_dir, rpy_matrix)
from stage1_plan import Stage1Planning, stall_action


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

    def test_only_real_setup_turns_it_on(self):
        root = Path(__file__).resolve().parents[1]
        line, real = (load_config(root / f"workcell_{n}.yaml") for n in ("line", "real_setup"))
        self.assertFalse(line.get("stage1", {}).get("retry_after_ready", False))
        self.assertTrue(real["stage1"]["retry_after_ready"])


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

    def extents(self, direction, gap):
        """손을 이루는 상자마다 기준점에서 본 (미는 방향 최소, 최대, 옆 방향 최소, 최대)."""
        point = np.array([*self.AT, self.plan.z0 + 13])
        yaw, tcp = self.plan.fork_pose(direction, gap)
        q = self.kin.solve_down(point, yaw, tcp)
        self.assertIsNotNone(q)
        hand = self.kin.links(q)["gripper_link"]
        out = {}
        for name, center, rot, half in hand_parts(self.plan.fork_jaw(gap), *finger_spec(self.cfg)):
            mid = (hand[:3, :3] @ center + hand[:3, 3] - point)[:2]
            axes = (hand[:3, :3] @ rot)[:2]
            side = np.array([-direction[1], direction[0]])
            out[name] = [mid @ axis + sign * np.abs(axis @ axes) @ half for axis in (direction, side) for sign in (-1, 1)]
        return out

    def test_fingers_stay_behind_the_contact_face(self):
        depth, thickness = self.cfg["arm1"]["fork"]
        cases = [(d, gap) for d in ((1, 0), (-1, 0), (0, 1), (0, -1)) for gap in (14.0, 24.0, 40.0)]
        cases += [((1, 0), 0.0), ((-1, 0), 0.0)]  # 벨트 분리: 손가락을 닫고 ±x로 받친다
        for direction, gap in cases:
            with self.subTest(direction=direction, gap=gap):
                parts = self.extents(np.array(direction, float), gap)
                self.assertAlmostEqual(max(v[1] for k, v in parts.items() if k not in ("palm", "jaw_root")), 0.0, delta=0.1)
                for name in ("pad", "finger", "jaw_pad", "jaw"):
                    back, front, _, _ = parts[name]
                    self.assertGreater(front, -2.5, name)  # 손끝 패드는 턱보다 2mm 들어가 있다
                    self.assertLess(front, 0.1, name)
                    self.assertGreater(back, -depth, name)
                # 고정 손가락은 계획한 손가락 한 판의 자리 안에 있다.
                _, _, right, left = parts["pad"]
                near, far = sorted((abs(right), abs(left)))
                self.assertGreater(near, gap / 2 - 0.1)
                self.assertLess(far, gap / 2 + thickness)

    def test_push_opens_the_jaw_to_the_planned_gap(self):
        def push(gap):
            return Push("a", self.AT, np.array([1.0, 0.0]), 20.0, 1, self.plan.z0 + 13, gap)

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
