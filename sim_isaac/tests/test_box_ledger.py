"""상부 관측만 사용하는 장부의 공정 경계 시험."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from box_ledger import BoxLedger, Check, Detection, Observation, Region, depth_surface
from cell_logic import Box


def detection(x, y=0, z=20, *, kind="standard", size=(80, 40, 40), rot=None,
              label=None, zone="belt"):
    pose = Box("", -1, np.array([x, y, z], float), np.eye(3) if rot is None else rot, size, "")
    return Detection(kind, pose, zone, label)


def rectangle(x0, y0, x1, y1, z=0):
    return Region(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), z)


def frame(tick, *detections, surface=lambda region: (region.z, region.z), valid=True):
    return Observation(tick, detections, surface, valid)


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
        left, right = ledger.observe(frame(0, detection(0), detection(40)))
        self.assertEqual(ledger.observe(frame(1, detection(20), detection(-20))), (right, left))

    def test_touch_and_collapse_invalidates_both_name_epochs(self):
        ledger = BoxLedger()
        a, b = ledger.observe(frame(0, detection(0), detection(40, z=33)))
        ledger.arm_touch(1, (a, b))
        ledger.observe(frame(2, detection(30), detection(10)))
        for name in (a, b):
            self.assertFalse(ledger.box(name).certain)
            self.assertEqual(ledger.box(name).epoch, 1)
            self.assertIs(ledger.confirm_arrival(name, ledger.box(name).pose.center).check, Check.UNKNOWN)

    def test_reidentify_requires_fresh_observation_and_keeps_epoch(self):
        ledger = BoxLedger()
        a, b = ledger.observe(frame(0, detection(0), detection(40)))
        ledger.arm_touch(1, (a, b))
        ledger.observe(frame(2, detection(30), detection(10)))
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
        ledger.observe(world.observe(3, hole=(0, 0)))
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
        ledger.observe(world.observe(3, hole=(0, 0)))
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
        self.assertEqual(depth_surface(depth, camera)(region), (10, 10))
        depth[8, 22] = 60
        self.assertEqual(depth_surface(depth, camera)(region), (10, 40))
        ledger = BoxLedger()
        for tick in (0, 1):
            ledger.observe(frame(tick, surface=depth_surface(depth, camera)))
        self.assertIs(ledger.confirm_empty(region).check, Check.YES)
        depth[8, 22] = np.nan
        self.assertEqual(depth_surface(depth, camera)(region), (10, 10))
        depth[4:15, 18:29] = np.nan
        self.assertIsNone(depth_surface(depth, camera)(region))
        self.assertIsNone(depth_surface(depth, camera)(rectangle(-90, -90, 0, 0)))

    def test_lift_beside_stack_and_lean(self):
        angle = np.deg2rad(30)
        c, s = np.cos(angle), np.sin(angle)
        lean = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for neighbors in (
            {"low": detection(0, kind="wide", size=(110, 60, 40)), "up": detection(0, z=60)},
            {"lean": detection(0, z=40, rot=lean)},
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
            ledger.observe(frame(tick, surface=depth_surface(depth, camera)))
        self.assertIs(ledger.confirm_empty(rectangle(-200, -65, 200, 65)).check, Check.YES)

    def pick_scene(self):
        world = World(target=detection(0), neighbor=detection(110))
        ledger = BoxLedger()
        names = ledger.observe(world.observe(0))
        ledger.grip(1, names[0], hand(60), np.eye(4))
        return world, ledger, names


class World(dict):
    """실제 위치를 따로 저장하는 작은 세계. 카메라 높이는 5 mm 격자의 가장 높은 물체다."""

    def shift(self, distance):
        for key, obj in self.items():
            self[key] = replace(obj, pose=replace(obj.pose, center=obj.pose.center + [distance, 0, 0]))

    def observe(self, tick, *, rng=None, arm=None, hole=None, blank=False):
        # 장부의 대응 결과를 사용하지 않고 이 시점의 물체로 높이 영상을 계산한다.
        objects = tuple(self.values())
        height = np.zeros((56, 240))
        xs, ys = np.arange(-100, 1100, 5), np.arange(-100, 180, 5)

        def indices(x0, y0, x1, y1):
            x = np.searchsorted(xs, [x0, x1], side="left")
            y = np.searchsorted(ys, [y0, y1], side="left")
            return np.s_[y[0]:y[1], x[0]:x[1]]

        for obj in objects:
            x, y, z = obj.pose.center
            a, b, c = obj.pose.dims
            patch = indices(*obj.pose.footprint().min(axis=0), *obj.pose.footprint().max(axis=0))
            normal = obj.pose.rot[:, obj.pose.lying[2]]
            normal = np.copysign(1, normal[2]) * normal
            top = z + (c / 2 - normal[0] * (xs[patch[1]] - x)[None, :]
                       - normal[1] * (ys[patch[0]] - y)[:, None]) / normal[2]
            height[patch] = np.maximum(height[patch], top)
        if rng is not None:
            height += rng.normal(0, 1.2, size=height.shape)
            height[rng.random(height.shape) < .018] = np.nan
        if arm is not None:
            height[indices(*arm)] = 130
        if hole is not None:
            x, y = hole
            height[indices(x - 15, y - 15, x + 15, y + 15)] = np.nan
        camera = {"eye": [0, 0, 50000], "R": np.diag([1, 1, -1]),
                  "fx": 10000, "fy": 10000, "cx": 20.5, "cy": 20.5}
        surface = depth_surface(camera["eye"][2] - height, camera)

        visible = []
        for obj in objects if not blank else ():
            x, y, _ = obj.pose.center
            if arm is not None and arm[0] <= x <= arm[2] and arm[1] <= y <= arm[3]:
                continue
            if rng is not None:
                obj = replace(obj, pose=replace(obj.pose, center=obj.pose.center + rng.normal(0, 0.4, 3)))
            visible.append(obj)
        return frame(tick, *visible, surface=surface)


class RandomizedLedgerTest(unittest.TestCase):
    def test_randomized_world(self):
        rng = np.random.default_rng(241223)
        false_yes = wrong = normal_yes = normal_total = checks = 0

        def record(verdict, truth, normal):
            nonlocal false_yes, wrong, normal_yes, normal_total, checks
            yes = verdict.check is Check.YES
            false_yes += yes and not truth
            wrong += not truth
            normal_yes += normal and yes
            normal_total += normal
            checks += 1

        trials = 2200
        for _ in range(trials):
            fault = rng.choice(["normal", "wrong", "double", "drop", "short", "arm",
                                "hole", "blank", "exit"], p=[.3, .08, .08, .09, .09, .09, .09, .09, .09])
            count = int(rng.integers(2, 7))
            xs = np.arange(count, dtype=float) * 110 + rng.uniform(-6, 6, count)
            world = World({i: detection(x) for i, x in enumerate(xs)})
            target = count - 1
            x = xs[target]
            geometry = rng.choice(("flat", "stack", "lean"))
            if geometry == "lean":
                a = np.deg2rad(28)
                c, s = np.cos(a), np.sin(a)
                world[0] = detection(xs[0], z=38, kind="lean",
                                     rot=np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
            if geometry == "stack":
                world[0] = detection(x, kind="wide", size=(110, 60, 40))
                world[target] = detection(x, z=60)
            ledger = BoxLedger()
            names = ledger.observe(world.observe(0, rng=rng))
            name = names[target]
            ledger.grip(1, name, hand(100), np.eye(4))
            neighbor = int(rng.integers(target))
            picked = world.pop(neighbor if fault == "wrong" else target)
            if fault == "double":
                world.pop(neighbor)
            ledger.observe(world.observe(2, rng=rng,
                                         arm=(x - 30, -20, x + 30, 20) if fault == "arm" else None,
                                         hole=(x, 0) if fault == "hole" else None,
                                         blank=fault == "blank"))
            lift = ledger.confirm_lift(name)
            normal = fault == "normal"
            record(lift, fault not in ("wrong", "double"), normal)
            if lift.check is not Check.YES:
                continue

            goal = detection(x, y=90)
            ledger.move_hand(3, hand(130))
            ledger.grip_contact(4, empty_jaw=fault == "drop")
            ledger.place(5, name, goal.pose)
            world[target] = (replace(picked, pose=replace(picked.pose, center=np.array([x, 45, 20])))
                             if fault == "drop" else goal)
            ledger.observe(world.observe(6, rng=rng))
            place = ledger.confirm_place(name)
            record(place, fault != "drop", normal)
            if place.check is not Check.YES:
                continue

            distance = (110.0 if rng.integers(2) else float(rng.uniform(55, 75)))
            delta = float(rng.uniform(-2, 2)) if fault != "short" else -30.0
            ledger.belt_move(7, distance, 32.0 if fault == "short" else 3.0)
            world.shift(distance + delta)
            ledger.observe(world.observe(8, rng=rng))
            record(ledger.confirm_arrival(name, [x + distance, 90, 20]), fault != "short", normal)

            final_x = world[target].pose.center[0]
            outlet = rectangle(final_x + 50, 65, final_x + 100, 115)
            ledger.belt_move(9, 155, 3)
            if fault != "exit":
                world.pop(target)
                world.shift(155)
            ledger.observe(world.observe(10, rng=rng))
            record(ledger.confirm_exit(name, outlet), fault != "exit", normal)

        print(f"무작위 {trials}회, 판정 {checks}건, 잘못된 동작 {wrong}건 중 YES {false_yes}건, "
              f"정상 동작 YES {normal_yes}/{normal_total} ({normal_yes / normal_total:.2%})")
        self.assertEqual(false_yes, 0)
        self.assertGreaterEqual(normal_yes / normal_total, .95)
