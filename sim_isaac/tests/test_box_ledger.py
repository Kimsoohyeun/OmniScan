"""상부 관측만 사용하는 장부의 공정 경계 시험."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import box_ledger
from box_ledger import BoxLedger, Check, DepthSurface, Detection, Observation, Region
from cell_logic import Box


def detection(x, y=0, z=20, *, kind="standard", size=(80, 40, 40), rot=None,
              label=None, zone="belt"):
    pose = Box("", -1, np.array([x, y, z], float), np.eye(3) if rot is None else rot, size, "")
    return Detection(kind, pose, zone, label)


def small(x, y=0, **options):
    return detection(x, y, 15, kind="small", size=(30, 30, 30), **options)


def rectangle(x0, y0, x1, y1, z=0):
    return Region(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), z)


def frame(tick, *detections):
    return World(enumerate(detections)).observe(tick)


def lean(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def hand(z):
    pose = np.eye(4)
    pose[2, 3] = z
    return pose


class LedgerTest(unittest.TestCase):
    def test_check_disallows_implicit_success(self):
        for value in Check:
            with self.assertRaises(TypeError):
                bool(value)

    def test_one_empty_frame_keeps_last_pose_and_name(self):
        ledger = BoxLedger()
        name, = ledger.observe(frame(0, detection(0)))
        ledger.observe(frame(1))
        self.assertTrue(ledger.box(name).occluded)
        self.assertEqual(ledger.pile()[0].id, name)
        self.assertIs(ledger.confirm_empty(rectangle(-60, -30, 60, 30)).check, Check.UNKNOWN)
        self.assertEqual(ledger.observe(frame(2, detection(1))), (name,))
        self.assertFalse(ledger.box(name).occluded)

    def test_assignment_uses_all_boxes_to_resolve_a_greedy_conflict(self):
        ledger = BoxLedger()
        left, right = ledger.observe(frame(0, small(0), small(40)))
        self.assertEqual(ledger.observe(frame(1, small(20), small(-20))), (right, left))

    def test_touch_and_collapse_invalidates_both_name_epochs(self):
        ledger = BoxLedger()
        a, b = ledger.observe(frame(0, small(0), small(40)))
        ledger.arm_touch(1, (a, b))
        ledger.observe(frame(2, small(20, 20), small(20, -20)))
        for name in (a, b):
            self.assertFalse(ledger.box(name).certain)
            self.assertEqual(ledger.box(name).epoch, 1)
            self.assertIs(ledger.confirm_arrival(name, ledger.box(name).pose.center).check, Check.UNKNOWN)

    def test_reidentify_requires_fresh_observation_and_keeps_epoch(self):
        ledger = BoxLedger()
        a, b = ledger.observe(frame(0, small(0), small(40)))
        ledger.arm_touch(1, (a, b))
        ledger.observe(frame(2, small(20, 20), small(20, -20)))
        with self.assertRaises(ValueError):
            ledger.reidentify(1, a)
        ledger.reidentify(2, a)
        self.assertEqual(ledger.box(a).epoch, 1)
        self.assertFalse(ledger.box(b).certain)
        self.assertIs(ledger.confirm_arrival(a, ledger.box(a).pose.center).check, Check.YES)
        ledger.arm_touch(3, (a, b))
        with self.assertRaises(ValueError):
            ledger.reidentify(2, a)

    def test_two_plausible_belt_shifts_invalidate_names(self):
        ledger = BoxLedger()
        a, b = ledger.observe(frame(0, detection(0), detection(110)))
        ledger.belt_move(1, 55, 55)
        ledger.observe(frame(2, detection(110)))
        self.assertFalse(ledger.box(a).certain)
        self.assertFalse(ledger.box(b).certain)
        self.assertIs(ledger.confirm_arrival(b, [110, 0, 20]).check, Check.UNKNOWN)

    def test_different_kind_never_reuses_name(self):
        ledger = BoxLedger()
        old, = ledger.observe(frame(0, detection(0)))
        new, = ledger.observe(frame(1, detection(0, kind="other")))
        self.assertNotEqual(old, new)

    def test_belt_shortfall_uses_new_measurement(self):
        ledger = BoxLedger()
        name, = ledger.observe(frame(0, detection(0)))
        ledger.belt_move(1, 100, 35)
        ledger.observe(frame(1, detection(100)))
        self.assertIs(ledger.confirm_arrival(name, [100, 0, 20]).check, Check.UNKNOWN)
        ledger.observe(frame(2, detection(67.2)))
        self.assertIs(ledger.confirm_arrival(name, [100, 0, 20]).check, Check.NO)

    def test_belt_origin_stops_matching_after_new_pose_is_seen(self):
        ledger = BoxLedger()
        name, = ledger.observe(frame(0, detection(0)))
        ledger.belt_move(1, 100, 5)
        self.assertEqual(ledger.observe(frame(2, detection(100))), (name,))
        arrived, = ledger.observe(frame(3, detection(0)))
        self.assertNotEqual(arrived, name)
        self.assertTrue(ledger.box(name).occluded)

    def test_wrong_box_was_picked(self):
        world, ledger, names = self.pick_scene()
        self.assertIn(names[0], [pose.id for pose in ledger.pile()])
        world.pop("neighbor")
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_lift(names[0]).check, Check.NO)

    def test_two_boxes_were_picked(self):
        world, ledger, names = self.pick_scene()
        world.clear()
        ledger.observe(world.observe(2))
        result = ledger.confirm_lift(names[0])
        self.assertIs(result.check, Check.NO)
        self.assertEqual(result.neighbors, names[1:])

    def test_gripper_empty_and_drop_during_carry(self):
        world, ledger, (target, _) = self.pick_scene()
        dropped = world.pop("target")
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_lift(target).check, Check.YES)
        self.assertNotIn(target, [pose.id for pose in ledger.pile()])
        ledger.move_hand(3, hand(100))
        ledger.grip_contact(3, empty_jaw=True)
        self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)
        ledger.grip_contact(4, empty_jaw=True)
        self.assertIs(ledger.confirm_lift(target).check, Check.NO)
        goal = detection(0, y=90).pose
        ledger.place(4, target, goal)
        world["target"] = replace(dropped, pose=replace(dropped.pose, center=np.array([20, 50, 20])))
        ledger.observe(world.observe(5))
        self.assertIs(ledger.confirm_place(target).check, Check.NO)

    def test_dropped_box_at_same_kind_occupied_destination(self):
        ledger = BoxLedger()
        world = World(target=detection(0), occupied=detection(0, y=90))
        target, _ = ledger.observe(world.observe(0))
        ledger.grip(1, target, hand(20), np.eye(4))
        world.pop("target")
        ledger.observe(world.observe(2))
        ledger.place(3, target, world["occupied"].pose)
        ledger.observe(world.observe(4))
        self.assertIs(ledger.confirm_place(target).check, Check.UNKNOWN)

    def test_occlusion_and_missing_depth_do_not_confirm_lift(self):
        world, ledger, (target, _) = self.pick_scene()
        world.pop("target")
        ledger.observe(world.observe(2, arm=(-40, -20, 40, 20)))
        self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)
        ledger.observe(world.observe(3, hole=(-20, -20, 20, 20)))
        self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)

    def test_exit_failure_and_confirmed_removal(self):
        ledger = BoxLedger()
        world = World(target=detection(0))
        target, = ledger.observe(world.observe(0))
        exit_region = rectangle(80, -25, 110, 25)
        ledger.belt_move(1, 165, 5)
        ledger.observe(world.observe(2))
        self.assertIs(ledger.remove(2, target, exit_region).check, Check.NO)
        self.assertEqual(ledger.pile()[0].id, target)
        ledger.belt_move(3, 165, 5)
        world.clear()
        ledger.observe(world.observe(4, arm=(-40, -20, 40, 20)))
        self.assertIs(ledger.confirm_exit(target, exit_region).check, Check.UNKNOWN)
        ledger.observe(world.observe(5))
        self.assertIs(ledger.remove(5, target, exit_region).check, Check.YES)
        self.assertEqual(ledger.pile(), [])

    def test_two_distinct_new_empty_observations_are_required(self):
        belt = rectangle(-100, -30, 100, 30)
        ledger = BoxLedger()
        world = World()
        ledger.observe(world.observe(0))
        ledger.observe(world.observe(0))
        self.assertIs(ledger.confirm_empty(belt).check, Check.UNKNOWN)
        ledger.belt_move(1, 30, 5)
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_empty(belt).check, Check.UNKNOWN)
        ledger.observe(world.observe(3, hole=(-20, -20, 20, 20)))
        ledger.observe(world.observe(4))
        self.assertIs(ledger.confirm_empty(belt).check, Check.UNKNOWN)
        ledger.observe(world.observe(5))
        self.assertIs(ledger.confirm_empty(belt).check, Check.YES)

    def test_same_size_roll_requires_distinguishable_image(self):
        ledger = BoxLedger()
        world = World(target=detection(0, label="윗면", zone="table"))
        target, = ledger.observe(world.observe(0))
        ledger.turntable_rotate(1, [0, 0, 0], 0.5)
        roll = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        world["target"] = detection(0, rot=roll, zone="table")
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_top_changed(target).check, Check.UNKNOWN)
        world["target"] = replace(world["target"], top_label="윗면")
        ledger.observe(world.observe(3))
        self.assertIs(ledger.confirm_top_changed(target).check, Check.NO)
        world["target"] = replace(world["target"], top_label="옆면")
        ledger.observe(world.observe(4))
        self.assertIs(ledger.confirm_top_changed(target).check, Check.YES)

    def test_depth_surface_projects_and_detects_missing_or_high_depth(self):
        camera = {"eye": [0, 0, 100], "R": np.diag([1, -1, -1]),
                  "fx": 100, "fy": 100, "cx": 16, "cy": 16}
        depth = np.full((32, 32), 90.0)
        region = rectangle(3, 3, 10, 10, z=10)
        self.assertTrue(DepthSurface(depth, camera).clear(region))
        depth[8, 22] = 60
        self.assertTrue(DepthSurface(depth, camera).clear(region))
        depth[7:9, 21:23] = 60
        self.assertFalse(DepthSurface(depth, camera).clear(region))
        depth[7:9, 21:23] = 90
        depth[8, 22] = np.nan
        self.assertTrue(DepthSurface(depth, camera).clear(region))
        depth[4:15, 18:29] = np.nan
        self.assertFalse(DepthSurface(depth, camera).clear(region))
        self.assertFalse(DepthSurface(depth, camera).clear(rectangle(-90, -90, 0, 0)))

    def test_lift_beside_stack_and_lean(self):
        for neighbors in (
            {"low": detection(0, kind="wide", size=(110, 60, 40)), "up": detection(0, z=60)},
            {"lean": detection(0, z=40, rot=lean(30))},
        ):
            with self.subTest(neighbors=tuple(neighbors)):
                world = World(target=detection(220), **neighbors)
                ledger = BoxLedger()
                target, *_ = ledger.observe(world.observe(0))
                ledger.grip(1, target, hand(100), np.eye(4))
                world.pop("target")
                ledger.observe(world.observe(2))
                self.assertIs(ledger.confirm_lift(target).check, Check.YES)

    def test_unrecognized_small_box_also_disappears(self):
        world = World(target=detection(0), tall=detection(130, size=(80, 40, 80), z=40),
                      tiny=detection(70, size=(40, 30, 25), z=12.5))
        ledger = BoxLedger()
        before = world.observe(0)
        target, _ = ledger.observe(replace(before, detections=before.detections[:2]))
        ledger.grip(1, target, hand(100), np.eye(4))
        world.pop("target")
        world.pop("tiny")
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_lift(target).check, Check.NO)

    def test_one_pitch_keeps_same_kind_names(self):
        world = World(front=detection(300), middle=detection(190), rear=detection(80))
        ledger = BoxLedger()
        front, middle, rear = ledger.observe(world.observe(0))
        ledger.belt_move(1, 110, 5)
        world.pop("front")
        world.shift(110)
        self.assertEqual(ledger.observe(world.observe(2)), (middle, rear))
        self.assertTrue(all(ledger.box(name).certain for name in (front, middle, rear)))
        self.assertIs(ledger.confirm_exit(front, rectangle(320, -25, 360, 25)).check, Check.YES)
        self.assertIs(ledger.confirm_arrival(middle, [300, 0, 20]).check, Check.YES)

    def test_scattered_missing_depth_does_not_hide_box(self):
        camera = {"eye": [0, 0, 600], "R": np.diag([1, -1, -1]),
                  "fx": 554, "fy": 554, "cx": 320, "cy": 240}
        ledger = BoxLedger()
        rng = np.random.default_rng(33)
        for tick in (0, 1):
            depth = 600 + rng.normal(0, 2.2, (480, 640))
            depth[rng.random(depth.shape) < .018] = 0
            belt = rectangle(-200, -65, 200, 65)
            ledger.observe(Observation(tick, (), DepthSurface(depth, camera), belt))
        self.assertIs(ledger.confirm_empty(belt).check, Check.YES)

    def test_standard_order_needs_no_observation_while_holding(self):
        world = World(target=detection(0), neighbor=detection(110))
        ledger, (target, _) = self.carry(world, detection(0, y=90))
        self.assertIs(ledger.confirm_lift(target).check, Check.YES)
        self.assertIs(ledger.confirm_place(target).check, Check.YES)
        ledger.arm_touch(3, (target,))
        ledger.observe(world.observe(4))
        self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)
        self.assertIs(ledger.confirm_place(target).check, Check.UNKNOWN)

    def test_missed_and_wrong_pick_in_standard_order(self):
        for case in ("missed", "wrong", "double", "slid"):
            with self.subTest(case=case):
                world = World(target=detection(0), neighbor=detection(110))
                changes = {"missed": {"target": detection(0)}, "wrong": {"neighbor": None, "target": detection(12)},
                           "double": {"neighbor": None}, "slid": {"target": detection(30)}}[case]
                goal = detection(0, y=90) if case in ("wrong", "double") else None
                ledger, (target, neighbor) = self.carry(world, detection(0, y=90), changes, arrives=goal)
                self.assertIsNot(ledger.confirm_lift(target).check, Check.YES)
                if case != "double":  # 함께 들려도 목표는 놓을 자리에 있을 수 있다.
                    self.assertIsNot(ledger.confirm_place(target).check, Check.YES)
                else:
                    self.assertEqual(ledger.confirm_lift(target).neighbors, (neighbor,))

    def test_neighbor_nudged_by_pick_is_reported(self):
        for distance in (5, 12, 25):
            with self.subTest(distance=distance):
                world = World(target=detection(0), neighbor=detection(90), far=detection(300))
                ledger, (target, neighbor, _) = self.carry(
                    world, detection(0, y=90), {"neighbor": detection(90 + distance)})
                result = ledger.confirm_lift(target)
                self.assertIs(result.check, Check.YES)
                self.assertEqual(result.neighbors, (neighbor,))
                self.assertTrue(ledger.box(neighbor).certain)

    def test_neighbor_carried_back_near_its_place(self):
        """목표와 함께 들려 돌면 이웃이 제자리에서 몇 mm 떨어진 곳에 내려앉을 수 있다."""
        turned = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)  # -90도
        for spot, check in (((76, -10), Check.NO), ((84, -18), Check.YES)):  # 함께 돈 자리, 반대쪽으로 살짝 밀린 자리
            with self.subTest(spot=spot):
                world = World(target=detection(0), neighbor=small(80, -14), far=detection(300))
                ledger, (target, neighbor, _) = self.carry(
                    world, detection(90, y=70, rot=turned), {"neighbor": small(*spot)})
                result = ledger.confirm_lift(target)
                self.assertIs(result.check, check)
                self.assertEqual(result.neighbors, (neighbor,))

    def test_neighbor_carried_with_a_short_move(self):
        """목표를 조금만 옮겨도 함께 들린 이웃은 알아보고, 다른 쪽으로 밀린 이웃과는 구분한다."""
        for spot, check in (((90, 12), Check.NO), ((97, -7), Check.YES)):
            with self.subTest(spot=spot):
                world = World(target=detection(0), neighbor=detection(90), far=detection(300))
                ledger, (target, neighbor, _) = self.carry(
                    world, detection(0, y=12), {"neighbor": detection(*spot)})
                result = ledger.confirm_lift(target)
                self.assertIs(result.check, check, result.reason)
                self.assertEqual(result.neighbors, (neighbor,))

    def test_partly_seen_neighbor_carried_with_a_short_move(self):
        """종류가 불확실한 이웃은 깊이가 대부분 그대로여도 목표와 같이 움직였으면 제자리라고 하지 않는다."""
        world = World(target=detection(0), neighbor=replace(detection(90), sure=False), far=detection(300))
        ledger, (target, *_) = self.carry(
            world, detection(0, y=8), {"neighbor": replace(detection(90, 8), sure=False)})
        self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)

    def test_leaning_neighbor_falls_after_pick(self):
        world = World(target=detection(0), lean=detection(66, z=42, kind="long", size=(100, 40, 30), rot=lean(35)))
        ledger, (target, neighbor) = self.carry(
            world, detection(0, y=90), {"lean": detection(45, z=15, kind="long", size=(100, 40, 30))})
        result = ledger.confirm_lift(target)
        self.assertIs(result.check, Check.YES)
        self.assertEqual(result.neighbors, (neighbor,))
        self.assertIs(ledger.confirm_place(target).check, Check.YES)

    def test_same_kind_neighbor_halfway_is_ambiguous(self):
        # 이웃이 밀렸는지, 이웃을 집고 목표가 밀렸는지 영상만으로 구분할 수 없다.
        world = World(target=small(0), neighbor=small(50))
        ledger, (target, _) = self.carry(world, small(0, y=90), {"neighbor": small(25)})
        self.assertIsNot(ledger.confirm_lift(target).check, Check.YES)
        self.assertIsNot(ledger.confirm_place(target).check, Check.YES)

    def test_same_kind_was_already_at_the_goal(self):
        for detected in (True, False):
            with self.subTest(detected=detected):
                world = World(target=detection(0), occupied=detection(0, y=90))
                ledger = BoxLedger()
                before = world.observe(0)
                target = ledger.observe(before if detected else replace(before, detections=before.detections[:1]))[0]
                ledger.grip(1, target, hand(100), np.eye(4))
                ledger.place(1, target, detection(0, y=90).pose)
                world.pop("target")
                ledger.observe(world.observe(2))
                self.assertIsNot(ledger.confirm_lift(target).check, Check.YES)
                self.assertIsNot(ledger.confirm_place(target).check, Check.YES)

    def test_goal_unseen_before_pick_does_not_prove_place(self):
        # 집기 전 깊이가 비어 있던 자리의 같은 종류 상자는 원래 있던 것일 수 있다.
        world = World(target=detection(0), occupied=detection(0, y=90))
        ledger = BoxLedger()
        target, = ledger.observe(world.observe(0, hole=(-45, 65, 45, 115)))
        ledger.grip(1, target, hand(100), np.eye(4))
        ledger.place(1, target, detection(0, y=90).pose)
        world.pop("target")
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_place(target).check, Check.UNKNOWN)
        self.assertIsNot(ledger.confirm_lift(target).check, Check.YES)
        self.assertFalse(ledger.box(target).certain)

    def test_box_missed_before_pick_does_not_replace_a_lost_neighbor(self):
        world = World(target=small(0), neighbor=small(110), missed=small(160))
        ledger = BoxLedger()
        before = world.observe(0)
        target, neighbor = ledger.observe(replace(before, detections=before.detections[:2]))
        ledger.grip(1, target, hand(100), np.eye(4))
        ledger.place(1, target, small(0, y=90).pose)
        del world["target"], world["neighbor"]
        world["arrived"] = small(0, y=90)
        ledger.observe(world.observe(2))
        result = ledger.confirm_lift(target)
        self.assertIs(result.check, Check.NO)
        self.assertEqual(result.neighbors, (neighbor,))

    def test_arm_at_target_height_hides_the_origin(self):
        # 높은 목표 자리에서는 팔이 목표 윗면보다 거의 높지 않아 깊이가 올라가지 않는다.
        world = World(target=detection(0, z=60, size=(80, 40, 120)))
        ledger, (target,) = self.carry(world, detection(2000, zone="table"), arm=(-40, -20, 0, 20))
        self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)

    def test_pick_to_a_place_outside_the_belt(self):
        for changes, expected in (({}, Check.YES), ({"neighbor": None}, Check.NO),
                                  ({"target": detection(0)}, Check.NO)):
            with self.subTest(changes=changes):
                world = World(target=detection(0), neighbor=detection(110))
                ledger, (target, _) = self.carry(world, detection(2000, zone="table"), changes)
                self.assertIs(ledger.confirm_lift(target).check, expected)
                self.assertIsNot(ledger.confirm_place(target).check, Check.YES)

    def test_box_revealed_below_target(self):
        for kind in ("standard", "other"):
            for zone in ("belt", "table"):
                goal = detection(150) if zone == "belt" else detection(2000, zone=zone)
                with self.subTest(kind=kind, zone=zone):
                    world = World(target=detection(0, z=60), below=detection(0, kind=kind))
                    ledger, (target,) = self.carry(world, goal)
                    self.assertIs(ledger.confirm_lift(target).check, Check.YES)
                    # 드러난 상자를 가린 팔은 그 상자의 높이로 설명되지 않는다.
                    world = World(target=detection(0, z=60), below=detection(0, kind=kind))
                    ledger, (target,) = self.carry(world, goal, arm=(-10, -20, 40, 20))
                    self.assertIs(ledger.confirm_lift(target).check, Check.UNKNOWN)

    def test_hidden_box_below_target_also_disappears(self):
        world = World(target=detection(0, z=60), below=detection(0))
        ledger, (target,) = self.carry(world, detection(150), {"below": None})
        self.assertIsNot(ledger.confirm_lift(target).check, Check.YES)

        # 옆 상자의 가장자리만 목표 밑에 걸쳐 있으면 받침이 남은 것이 아니다.
        world = World(target=detection(0, z=60), side=detection(76), below=detection(0))
        ledger, (target, _) = self.carry(world, detection(0, y=90), {"below": None})
        self.assertIsNot(ledger.confirm_lift(target).check, Check.YES)

    def test_neighbor_with_changed_kind_stays_by_depth(self):
        world = World(target=small(0), neighbor=small(110))
        ledger, (target, _) = self.carry(world, small(0, y=90), {"neighbor": replace(small(110), kind="other")})
        self.assertIs(ledger.confirm_lift(target).check, Check.YES)
        self.assertIs(ledger.confirm_place(target).check, Check.YES)

    def test_push_keeps_names_of_boxes_with_unchanged_depth(self):
        world = World(pushed=small(0), still=small(50), other=small(50, y=40))
        ledger = BoxLedger()
        names = ledger.observe(world.observe(0))
        ledger.arm_touch(1, names)
        world["pushed"] = small(0, y=30)
        self.assertEqual(ledger.observe(world.observe(2)), names)
        self.assertTrue(all(ledger.box(name).certain for name in names))
        self.assertIs(ledger.confirm_arrival(names[0], [0, 30, 15]).check, Check.YES)

    def test_push_by_one_pitch_does_not_bind_names_by_depth(self):
        # 두 상자가 한 칸씩 밀리면 뒤 상자의 자리는 깊이가 그대로여도 다른 상자다.
        for count in (2, 3):
            with self.subTest(count=count):
                world = World({i: small(30 * i) for i in range(count)})
                ledger = BoxLedger()
                names = ledger.observe(world.observe(0))
                ledger.arm_touch(1, names)
                world.shift(30)
                after = ledger.observe(world.observe(2))
                wrong = [n for n, true in zip(after, names) if n != true and ledger.box(n).certain and n in names]
                self.assertEqual(wrong, [])

    def test_revealed_support_box_is_not_duplicated_on_reobserve(self):
        world = World(target=detection(0, z=60), below=detection(0))
        ledger, (target,) = self.carry(world, detection(150))
        self.assertIs(ledger.confirm_placed(target).check, Check.YES)
        before_count = len(ledger.pile())
        ledger.observe(world.observe(3))
        self.assertEqual(len(ledger.pile()), before_count)

    def test_uncertain_static_box_kind_flicker_keeps_single_track(self):
        world = World(box=replace(detection(0), sure=False))
        ledger = BoxLedger()
        (name,) = ledger.observe(world.observe(0))
        world["box"] = replace(detection(0, kind="other"), sure=False)
        after = ledger.observe(world.observe(1))
        self.assertEqual(after, (name,))
        self.assertEqual(len(ledger.pile()), 1)
        self.assertIn(name, ledger.take_identity_changes())

    def test_partial_ghost_absorbed_by_revealed_sure_box(self):
        mini = lambda x, y, z: detection(x, y, z, kind="mini", size=(45, 30, 30))
        world = World(top=mini(0, 0, 45), below=mini(0, 12, 15))
        ledger = BoxLedger()
        obs0 = world.observe(0)
        # 아래 상자의 삐져나온 조각이 다른 종류(sure=False)로 처음 관측된 상황을 만든다.
        dets = [d if d.pose.top > 40 else replace(d, kind="tiny", sure=False) for d in obs0.detections]
        names = ledger.observe(replace(obs0, detections=tuple(dets)))
        top_name = next(n for n in names if ledger.box(n).pose.top > 40)
        ghost_name = next(n for n in names if n != top_name)
        ledger.grip(1, top_name, hand(100), np.eye(4))
        goal = mini(180, 0, 15)
        ledger.place(1, top_name, goal.pose, "belt")
        world.pop("top")
        world["arrived"] = goal
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_placed(top_name).check, Check.YES)
        ledger.end_grip()
        ledger.observe(world.observe(3))
        self.assertEqual(len(ledger.pile()), 2)
        self.assertNotIn(ghost_name, {b.id for b in ledger.pile()})
        self.assertIn(ghost_name, ledger.take_identity_changes())

    def test_revealed_partial_support_neighbor_is_not_flagged_as_carried(self):
        tiny = lambda x, y, z: detection(x, y, z, kind="tiny", size=(30, 25, 25))
        world = World(top=tiny(0, 0, 37.5), below=tiny(0, 10, 12.5))
        ledger = BoxLedger()
        obs0 = world.observe(0)
        # 아래 상자가 일부만 보여 중심이 한쪽으로 치우친 sure=False로 관측된 상황을 만든다.
        dets = [d if d.pose.top > 30 else replace(
            d, pose=replace(d.pose, center=d.pose.center + [0, 16, 0]), sure=False) for d in obs0.detections]
        names = ledger.observe(replace(obs0, detections=tuple(dets)))
        top_name = next(n for n in names if ledger.box(n).pose.top > 30)
        ledger.grip(1, top_name, hand(100), np.eye(4))
        goal = tiny(150, 0, 12.5)
        ledger.place(1, top_name, goal.pose, "belt")
        world.pop("top")
        world["arrived"] = goal
        ledger.observe(world.observe(2))
        self.assertIs(ledger.confirm_placed(top_name).check, Check.YES)

    def test_confirm_placed_yes_clears_transient_unknown_identity_rejection(self):
        world = World(target=detection(0), neighbor=detection(150, kind="other"))
        ledger = BoxLedger()
        target, neighbor = ledger.observe(world.observe(0))
        ledger.grip(1, target, hand(100), np.eye(4))
        goal = detection(0, y=90)
        ledger.place(1, target, goal.pose, "belt")
        world.pop("target")
        world["arrived"] = goal
        # 1차 관측: 이웃이 팔에 가려 UNKNOWN → 임시로 reject_grip_identity 호출
        ledger.observe(world.observe(2, arm=(120, -30, 180, 30)))
        v1 = ledger.confirm_placed(target)
        self.assertIs(v1.check, Check.UNKNOWN)
        ledger.reject_grip_identity(target, v1)
        # 2차 관측: 팔이 비켜 모든 상자가 확인되면 YES가 나오고 1차 임시 거부는 취소된다.
        ledger.observe(world.observe(3))
        v2 = ledger.confirm_placed(target)
        self.assertIs(v2.check, Check.YES)
        ledger.reject_grip_identity(target, v2)
        self.assertNotIn(target, ledger.take_identity_changes())

    def test_push_missing_same_kind_clears_belt_only_not_turntable(self):
        world = World(pushed=detection(0), mover=detection(120), done=detection(200),
                      table=detection(400, zone="table"))
        ledger = BoxLedger()
        pushed, mover, done, table = ledger.observe(world.observe(0))
        ledger.arm_touch(1, (pushed,))
        # 밀기 중 mover가 MATCH_MM 넘게 밀려 done 자리 근처에 sure=True로 들어가고, done은 멀리 밀려 새 검출이 된다.
        world["pushed"] = detection(35)
        world["mover"] = detection(190)
        world["done"] = detection(280)
        ledger.observe(world.observe(2))
        changed = ledger.take_identity_changes()
        self.assertTrue({pushed, mover, done}.issubset(changed))
        self.assertNotIn(table, changed)

    def test_belt_grip_failure_keeps_untouched_turntable_box_identity(self):
        world = World(target=detection(0), neighbor=detection(120), table=detection(400, zone="table"))
        ledger = BoxLedger()
        target, neighbor, table = ledger.observe(world.observe(0))
        ledger.grip(1, target, hand(100), np.eye(4))
        ledger.place(1, target, detection(220).pose, "belt")
        # 벨트 위 집기가 실패해 목표가 제자리에 남은 상황
        ledger.observe(world.observe(2))
        verdict = ledger.confirm_placed(target)
        self.assertIs(verdict.check, Check.NO)
        ledger.reject_grip_identity(target, verdict)
        changed = ledger.take_identity_changes()
        self.assertIn(target, changed)
        self.assertIn(neighbor, changed)
        self.assertNotIn(table, changed)

        # 반면 턴테이블 위 상자도 실제로 사라졌다면 이름 변경 대상에 포함된다.
        world2 = World(target=detection(0), table=detection(400, zone="table"))
        ledger2 = BoxLedger()
        target2, table2 = ledger2.observe(world2.observe(0))
        ledger2.grip(1, target2, hand(100), np.eye(4))
        ledger2.place(1, target2, detection(220).pose, "belt")
        world2.pop("table")
        ledger2.observe(world2.observe(2))
        v2 = ledger2.confirm_placed(target2)
        self.assertIs(v2.check, Check.NO)
        ledger2.reject_grip_identity(target2, v2)
        self.assertIn(table2, ledger2.take_identity_changes())

    def test_failed_transfer_between_belt_and_table_clears_both_zones(self):
        for origin, goal in (("belt", "table"), ("table", "belt")):
            with self.subTest(origin=origin, goal=goal):
                world = World(target=detection(0, zone=origin), peer=detection(400, zone=goal))
                ledger = BoxLedger()
                target, peer = ledger.observe(world.observe(0))
                ledger.grip(1, target, hand(100), np.eye(4))
                ledger.place(1, target, detection(220).pose, goal)
                ledger.observe(world.observe(2))
                verdict = ledger.confirm_placed(target)
                self.assertIs(verdict.check, Check.NO)
                ledger.reject_grip_identity(target, verdict)
                self.assertEqual(ledger.take_identity_changes(), {target, peer})

    def carry(self, world, goal, changes=None, *, arrives=None, arm=None):
        """도중 관측 없이 목표를 옮긴다. changes는 그동안 달라진 상자이고 None은 사라짐이다.

        목표가 changes에 있으면 목표는 옮겨지지 않았고, arrives가 있으면 대신 그 상자가 놓였다."""
        ledger, changes = BoxLedger(), dict(changes or {})
        names = ledger.observe(world.observe(0))
        ledger.grip(1, names[0], hand(100), np.eye(4))
        ledger.place(1, names[0], goal.pose, goal.zone)
        if "target" not in changes:
            changes["target"], arrives = None, goal
        for key, value in changes.items():
            world.pop(key)
            if value is not None:
                world[key] = value
        if arrives is not None and arrives.zone == "belt":
            world["arrived"] = arrives
        ledger.observe(world.observe(2, arm=arm))
        return ledger, names

    def pick_scene(self):
        world = World(target=detection(0), neighbor=detection(110))
        ledger = BoxLedger()
        names = ledger.observe(world.observe(0))
        ledger.grip(1, names[0], hand(60), np.eye(4))
        return world, ledger, names


class World(dict):
    """실제 위치를 따로 저장하는 작은 세계. 카메라 높이는 2.5 mm 격자의 가장 높은 물체다."""

    xs, ys = np.arange(-100, 900, 2.5) + 1.25, np.arange(-60, 120, 2.5) + 1.25
    area = rectangle(-95, -55, 895, 115)

    def shift(self, distance):
        for key, obj in self.items():
            self[key] = replace(obj, pose=replace(obj.pose, center=obj.pose.center + [distance, 0, 0]))

    def observe(self, tick, *, rng=None, arm=None, hole=None, blank=False):
        # 장부의 대응 결과를 사용하지 않고 이 시점의 물체로 높이 영상과 상자 화소를 계산한다.
        height = np.zeros((len(self.ys), len(self.xs)))
        owner = np.full(height.shape, -1)

        def window(x0, y0, x1, y1):
            x, y = np.searchsorted(self.xs, [x0, x1]), np.searchsorted(self.ys, [y0, y1])
            return np.s_[y[0]:y[1], x[0]:x[1]]

        for i, obj in enumerate(self.values()):
            x, y, z = obj.pose.center
            patch = window(*obj.pose.footprint().min(axis=0), *obj.pose.footprint().max(axis=0))
            dx, dy = np.meshgrid(self.xs[patch[1]] - x, self.ys[patch[0]] - y)
            # 기운 상자는 수직선이 들어가는 면과 나오는 면 중 높은 쪽을 본다.
            enter, leave = np.full(dx.shape, -np.inf), np.full(dx.shape, np.inf)
            for axis, size in zip(obj.pose.rot.T, obj.pose.size):
                offset = axis[0] * dx + axis[1] * dy
                if abs(axis[2]) < 1e-9:
                    leave[np.abs(offset) > size / 2] = -np.inf
                    continue
                low, high = sorted((-size / 2 / axis[2], size / 2 / axis[2]))
                enter, leave = np.maximum(enter, low - offset / axis[2]), np.minimum(leave, high - offset / axis[2])
            seen = (leave > enter) & (z + leave > height[patch])
            height[patch][seen] = (z + leave)[seen]
            owner[patch][seen] = i
        if arm is not None:
            height[window(*arm)] = 130
            owner[window(*arm)] = -1
        if rng is not None:
            height += 2.2 * rng.standard_normal(height.shape, dtype=np.float32)
            height[rng.random(height.shape, dtype=np.float32) < .018] = np.nan
        if hole is not None:
            height[window(*hole)] = np.nan
            owner[window(*hole)] = -1
        camera = {"eye": [0, 0, 50000], "R": np.diag([1, 1, -1]), "fx": 20000, "fy": 20000, "cx": 40, "cy": 24}
        detections = []
        for i, obj in enumerate(() if blank else self.values()):
            mask = owner == i
            if mask.sum() * 6.25 < 0.4 * np.prod(obj.pose.dims[:2]):
                continue  # 절반 넘게 가린 상자는 인지도 놓친다고 본다.
            if rng is not None:
                obj = replace(obj, pose=replace(obj.pose, center=obj.pose.center + rng.normal(0, 0.6, 3)))
            detections.append(replace(obj, mask=mask))
        return Observation(tick, tuple(detections), DepthSurface(camera["eye"][2] - height, camera), self.area)


KINDS = {"standard": (80, 40, 40), "cube": (40, 40, 40), "mini": (45, 30, 30), "tiny": (40, 30, 25),
         "flat": (60, 40, 25)}
FAULTS = ("wrong", "double", "drop", "missed", "slid", "misplaced", "arm", "hole", "blank", "occupied", "hidden",
          "short", "exit")


class RandomCells:
    """무작위 더미에서 집기, 놓기, 벨트, 배출을 이어 보고 장부의 답을 세계의 실제 위치와 비교한다."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.checks = self.wrong = 0
        self.false_yes, self.missed = [], []
        self.normal_yes = self.normal = 0

    def record(self, verdict, truth, scene):
        """truth가 None이면 채점하지 않는다. 정상 장면만 YES 비율에 넣는다."""
        if truth is None:
            return
        yes = verdict.check is Check.YES
        self.checks += 1
        self.wrong += not truth
        if yes and not truth:
            self.false_yes.append((scene, verdict))
        if truth and scene[0] == "normal":
            self.normal += 1
            self.normal_yes += yes
            if not yes:
                self.missed.append((scene, verdict))

    def box(self, x, y=0, base=0, kind=None):
        kind = kind or str(self.rng.choice(list(KINDS), p=(.4, .15, .15, .15, .15)))
        return detection(x, y, base + KINDS[kind][2] / 2, kind=kind, size=KINDS[kind])

    def pile(self):
        """한 줄로 붙거나 떨어진 상자. 목표는 줄의 끝, 줄 가운데, 2단 위 중 하나다."""
        rng, world, x = self.rng, World(), -90.0
        for i in range(int(rng.integers(2, 7))):
            box = self.box(0)
            half = box.pose.dims[0] / 2
            world[i] = replace(box, pose=replace(box.pose, center=box.pose.center + [x + half, 0, 0]))
            x += 2 * half + float(rng.choice((rng.uniform(1, 6), rng.uniform(6, 40))))
        target = int(rng.integers(len(world)))
        low = world[target].pose
        shape = str(rng.choice(("flat", "stack", "lean")))
        if shape == "stack" and low.dims[0] >= 60:
            world["low"] = world.pop(target)
            world[target] = self.box(low.center[0], base=low.dims[2])
        if shape == "lean":
            # 이웃 하나가 기대어 있다. 목표를 빼면 쓰러질 수 있다.
            world["lean"] = detection(x + 50, z=40, kind="leaning", size=(90, 40, 30), rot=lean(30))
        return world, target, shape

    def run(self, trials):
        for _ in range(trials):
            self.trial()
        return self

    def trial(self):
        rng = self.rng
        world, target, shape = self.pile()
        fault = "normal" if rng.random() < .4 else str(rng.choice(FAULTS))
        zone = "belt" if fault in ("drop", "misplaced", "occupied", "short", "exit") or rng.random() < .7 else "storage"
        picked = world[target]
        x = picked.pose.center[0]
        goal = replace(picked, pose=replace(picked.pose, center=np.array([
            x if zone == "belt" else 2000, 90, picked.pose.dims[2] / 2])), zone=zone)
        others = [k for k in world if k != target]
        near = min(others, key=lambda k: abs(world[k].pose.center[0] - x))
        hidden = "low" in world and picked.pose.dims[0] >= world["low"].pose.dims[0] * .7
        scene = [fault, shape, zone, picked.kind, ""]
        if fault == "occupied":
            center = goal.pose.center + rng.normal(0, 2, 3) * [1, 1, 0]
            world["old"] = replace(goal, pose=replace(goal.pose, center=center))

        ledger = BoxLedger()
        first = world.observe(0, rng=rng)
        names = dict(zip([k for k in world if any(d.pose.size == world[k].pose.size and np.linalg.norm(
            d.pose.center - world[k].pose.center) < 6 for d in first.detections)], ledger.observe(first)))
        if target not in names:
            return
        name = names[target]
        ledger.grip(1, name, hand(100), np.eye(4))
        if rng.random() < .3:
            ledger.move_hand(2, hand(130))
        closed = fault == "drop" and bool(rng.integers(2))  # 빈손 각을 읽지 못한 낙하도 있다.
        ledger.grip_contact(3, empty_jaw=closed)
        ledger.place(3, name, goal.pose, zone)

        # 실제로 일어난 일
        lifted, placed = True, zone == "belt" or None
        if fault == "wrong":
            carried = world.pop(near)
            if zone == "belt":
                world["other"] = replace(carried, pose=replace(carried.pose, rot=np.eye(3), center=np.array(
                    [x, 90, carried.pose.size[2] / 2])))
            if rng.random() < .5:  # 다른 상자를 집으면서 목표도 조금 밀린다.
                self.push(world, target, rng.uniform(0, 12))
            lifted = placed = False
        elif fault in ("missed", "slid", "occupied"):
            if fault == "slid":
                self.push(world, target, rng.uniform(4, 30))
            if fault == "occupied" and rng.random() < .7:
                world.pop(target)
            lifted = placed = False
        else:
            world.pop(target)
            if zone == "belt":
                offset = np.zeros(3)
                if fault == "misplaced":
                    angle = rng.uniform(0, 2 * np.pi)
                    offset[:2] = rng.uniform(13, 28) * np.array([np.cos(angle), np.sin(angle)])
                    placed = False
                if fault == "drop":
                    offset[:2] = rng.uniform(-20, 20), -rng.uniform(15, 45)
                    lifted, placed = (False if closed else None), False
                world[target] = replace(goal, pose=replace(goal.pose, center=goal.pose.center + offset))
            if fault == "double":
                world.pop(near)
                lifted = False
                placed = None  # 함께 들려도 목표는 놓을 자리에 있다.
            if fault == "hidden":
                if not hidden:
                    return
                world.pop("low")
                lifted, placed = False, None
        if fault == "normal":
            event = rng.random()
            movable = [k for k in others if k not in ("low", "lean")]
            if event < .25 and movable:
                scene[4] = "이웃 밀림"
                self.push(world, movable[int(rng.integers(len(movable)))], rng.uniform(1, 10))
            elif event < .5 and "lean" in world:
                scene[4] = "이웃 쓰러짐"
                center = world["lean"].pose.center * [1, 1, 0] + [rng.uniform(-30, 10), 0, 15]
                world["lean"] = detection(*center, kind="leaning", size=(90, 40, 30))
            elif event < .6 and movable:
                scene[4] = "종류 바뀜"
                key = movable[int(rng.integers(len(movable)))]
                world[key] = replace(world[key], kind="unknown")

        cover = None
        if fault in ("arm", "hole"):
            spots = {"목표": (x, 0), "이웃": world[near].pose.center[:2]}
            if zone == "belt":
                spots["놓을 자리"] = (x, 90)
            scene[4] = str(rng.choice(list(spots)))
            u, v = spots[scene[4]]
            cover = (u - 22, v - 22, u + 22, v + 22)
            lifted = False  # 관련된 자리를 가리면 YES라고 답하지 않아야 한다.
            placed = False if scene[4] == "놓을 자리" else None
        # blank는 검출만 비고 깊이는 온전하므로, 옮김을 깊이로 확인하면 맞는 답이다.
        ledger.observe(world.observe(4, rng=rng, arm=cover if fault == "arm" else None,
                                     hole=cover if fault == "hole" else None, blank=fault == "blank"))
        lift, place = ledger.confirm_lift(name), ledger.confirm_place(name)
        self.record(lift, lifted, tuple(scene))
        self.record(place, placed if zone == "belt" else False, tuple(scene))
        if fault not in ("normal", "short", "exit") or place.check is not Check.YES:
            return

        distance = float(rng.uniform(55, 120))
        moved = distance + (float(rng.uniform(-2, 2)) if fault != "short" else -30.0)
        ledger.belt_move(5, distance, 32.0 if fault == "short" else 3.0)
        world.shift(moved)
        ledger.observe(world.observe(6, rng=rng))
        self.record(ledger.confirm_arrival(name, goal.pose.center + [distance, 0, 0]), fault != "short", tuple(scene))

        edge = x + moved
        outlet = rectangle(edge + 50, 65, edge + 100, 115)
        ledger.belt_move(7, 155, 3)
        if fault != "exit":
            world.pop(target)
            world.shift(155)
        ledger.observe(world.observe(8, rng=rng))
        self.record(ledger.confirm_exit(name, outlet), fault != "exit", tuple(scene))

    def push(self, world, key, distance):
        """빈 옆쪽(y)으로 민다."""
        box = world[key]
        world[key] = replace(box, pose=replace(box.pose, center=box.pose.center - [0, distance, 0]))


class RandomizedLedgerTest(unittest.TestCase):
    def test_randomized_world(self):
        cells = RandomCells(241223).run(2200)
        rate = cells.normal_yes / cells.normal
        print(f"무작위 2200회, 판정 {cells.checks}건, 잘못된 동작 {cells.wrong}건 중 YES {len(cells.false_yes)}건, "
              f"정상 동작 YES {cells.normal_yes}/{cells.normal} ({rate:.2%})")
        self.assertEqual(cells.false_yes, [])
        self.assertGreaterEqual(rate, .95)

    def test_thresholds_have_margin(self):
        for depth in (.7, 1.3):
            for keep in (.6, .8):
                with self.subTest(depth=depth, keep=keep), mock.patch.multiple(
                        box_ledger, DEPTH_MM=box_ledger.DEPTH_MM * depth, KEEP_FRACTION=keep):
                    cells = RandomCells(7).run(100)
                    self.assertEqual(cells.false_yes, [])
                    self.assertGreaterEqual(cells.normal_yes / cells.normal, .9)


if __name__ == "__main__":
    unittest.main()
