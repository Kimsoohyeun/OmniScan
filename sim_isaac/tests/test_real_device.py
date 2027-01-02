"""진짜 장치 묶음(real/device.py)을 모의 셀이라는 '실제 세계'에 가짜 장치로 붙여 확인한다."""

import math
import os
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import fake_hardware as fake
import perception as perc
from cell_port import Ask, Check
from real.clock import TickClock
from real.device import CAMERA_ERROR_LIMIT, DeviceStopped, RealDevice, belt_distance_error
from real.link import RemoteCameras, RemoteMotion
from real.motion import BeltCalibration
from real.run_config import merge_cameras
from test_mock_cell import FIXTURES, easy_config
from tracked_cell import TrackedCell


class Rig:
    """세계 하나와 거기 붙은 장치 하나."""

    def __init__(self, cfg=None, *, threads=False, faults=(), latency=0.25, speed=None, belt=None, start=True):
        raw = cfg or easy_config()
        self.cfg = merge_cameras(raw, fake.camera_yaml(raw))
        self.clock = TickClock() if threads else fake.fake_clock()[1]
        self.world = fake.World(self.cfg, faults, self.clock, speed)
        self.pair, self.followers = fake.open_arms(self.world, self.clock, self.cfg)
        self.cameras, self.motion = fake.FakeCameras(self.world, latency), fake.FakeMotion(self.world)
        self.said = []
        self.device = RealDevice(self.cfg, cameras=self.cameras, pair=self.pair, motion=self.motion,
                                 belt=belt or fake.belt_table(self.cfg["belt"]["speed"]), threads=threads, notify=self.said.append)
        if start:
            self.device.start()
            self.device.park_slowly()
            self.device.home()

    def tracked(self, **kw):
        return TrackedCell(self.device, self.cfg, self.world.segment, depth_noise=False, **kw)


class DeviceTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)})
        env.start()
        self.addCleanup(env.stop)

    def rig(self, *args, **kw):
        rig = Rig(*args, **kw)
        self.addCleanup(rig.device.close)
        return rig

    def assert_safe(self, rig, grips):
        """벨트와 턴테이블이 섰고, 두 팔은 멈춘 자리에서 쥔 힘을 그대로 두고 있다."""
        for _ in range(60):
            rig.clock.sleep(1 / 60)
            rig.world.advance()
        travel, turn = rig.world.belt_travel, rig.world.turn
        poses = {n: f.arm.joints() for n, f in rig.followers.items()}
        rig.clock.sleep(1.0)
        rig.world.advance()
        self.assertEqual((rig.world.belt_goal, rig.world.belt_speed), (0, 0))
        self.assertEqual((rig.world.belt_travel, rig.world.turn), (travel, turn))
        for name, f in rig.followers.items():
            self.assertTrue(f.torque_enabled)
            self.assertEqual(f.disable_count, 0)
            np.testing.assert_array_equal(f.arm.joints(), poses[name])
            self.assertEqual(f.goals["gripper"], grips[name])


class TimeAndBeltTest(DeviceTest):
    def drive(self, rig, cell, distance):
        cell.belt_run(1)
        while cell._belt_delta() < distance:
            cell.tick()
        planned = cell._belt_delta()
        cell.belt_stop()
        rig.clock.sleep(0.5)
        rig.world.advance()
        return planned

    def test_belt_distance_holds_when_ticks_are_late(self):
        for delay in (0.0, 0.03):  # 두 팔의 시리얼이 한 주기에 60ms 걸려 틱이 밀리는 경우까지
            with self.subTest(delay=delay):
                rig = self.rig()
                cell = rig.tracked()
                cell.look()
                for f in rig.followers.values():
                    f.delay = delay
                before = {b.id: b.center[0] for b in rig.world.cell.pile()}
                self.drive(rig, cell, 60)
                limit = belt_distance_error(fake.belt_table(70.0), 1, 70.0)
                moved = np.array([rig.world.cell.box(n).center[0] - x for n, x in before.items()])
                believed = np.array([b.center[0] for b in sorted(cell.pile(), key=lambda b: b.center[0])])
                real = np.array(sorted(rig.world.cell.box(n).center[0] for n in before))
                np.testing.assert_allclose(moved, rig.world.belt_travel, atol=0.01)
                self.assertLess(np.abs(believed - real).max(), limit + 1.0)  # 1mm는 사진에서 잰 자리의 오차
                self.assertLess(limit, 8.0)

    def test_ticks_follow_elapsed_time_while_shooting(self):
        rig = self.rig(latency=2.0)
        start = rig.device.ticks
        rig.device.shoot("inspect")
        self.assertAlmostEqual(rig.device.ticks - start, 120, delta=2)

    def test_speed_mismatch_and_missing_direction_refuse_to_start(self):
        with self.assertRaisesRegex(ValueError, "belt.speed"):
            Rig(belt=fake.belt_table(60.0), start=False)
        point = {50: {"speed_mm_s": 70.0, "offset_mm": 0.0}}
        with self.assertRaisesRegex(ValueError, "뒤로"):
            Rig(belt=BeltCalibration(forward=point), start=False)

    def test_belt_that_stopped_by_itself_is_noticed(self):
        rig = self.rig()
        rig.device.belt_run(1)
        rig.world.cut_belt()
        with self.assertRaisesRegex(DeviceStopped, "스스로"):
            for _ in range(120):
                rig.device.tick()

    def test_slow_pace_changes_arm_time_but_not_belt(self):
        rig = self.rig()
        arm = rig.device.arms["arm1"]
        goal = arm.park_q + np.radians([0, 30, 0, 0, 0])
        times = []
        for pace in (1.0, 0.25):
            rig.device.set_pace(pace)
            t = rig.clock.now()
            arm.move(goal)
            arm.gripper(math.radians(30), 0.3)
            arm.hold(goal, math.radians(28))
            times.append(rig.clock.now() - t)
            arm.gripper(math.radians(-10), 0.3)
            arm.park()
        self.assertAlmostEqual(times[1] / times[0], 4.0, delta=0.15)
        cell = rig.tracked()
        start = rig.world.belt_travel
        self.assertAlmostEqual(self.drive(rig, cell, 60), rig.world.belt_travel - start, delta=6)


class CameraTest(DeviceTest):
    def test_shot_has_no_answers_and_does_not_reenter_jobs(self):
        rig = self.rig()
        calls = []

        class Job:
            def on_tick(self):
                calls.append(1)
                if len(calls) == 1:
                    rig.device.shoot("table")

        rig.device.jobs.append(Job())
        rig.device.tick()
        self.assertEqual(len(calls), 1)
        rig.device.jobs.clear()
        shot = rig.device.shoot("top", depth=True, segment=True)
        self.assertEqual(set(shot), {"rgb", "depth"})
        self.assertTrue(np.nanmax(shot["depth"]) < 2)  # 미터

    def test_camera_models_match_what_perception_uses(self):
        rig = self.rig()
        rig.device.arms["arm2"].move(rig.device.arms["arm2"].park_q + 0.2)
        rig.device.wait(0.1)
        model, seen = rig.device.camera_model("top"), perc.camera(rig.cfg, "top")
        np.testing.assert_allclose(model["eye"], seen["eye"])
        self.assertAlmostEqual(model["hfov"], rig.cfg["cameras"]["top"]["hfov"])
        for name in ("top", "table", "inspect", "wrist"):
            with self.subTest(camera=name):
                mine, world = rig.device.camera_model(name), rig.world.cell.camera_model(name)
                for key in ("eye", "look", "up"):
                    np.testing.assert_allclose(mine[key], world[key], atol=1.0 if (name, key) == ("wrist", "eye") else 5e-3)  # 엔코더 눈금 0.09도

    def test_camera_error_becomes_black_photo_then_stops(self):
        rig = self.rig()
        rig.cameras.fail["top"] = 1
        shot = rig.device.shoot("top", depth=True)
        self.assertFalse(shot["rgb"].any())
        self.assertTrue(np.isnan(shot["depth"]).all())
        self.assertTrue(rig.device.shoot("top")["rgb"].any())
        rig.cameras.fail["top"] = 99
        with self.assertRaises(DeviceStopped):
            for _ in range(CAMERA_ERROR_LIMIT):
                rig.device.shoot("top")

    def test_lost_link_stops_on_first_failed_photo(self):
        rig = self.rig()
        rig.cameras.fail["wrist"], rig.motion.dead = 1, True
        with self.assertRaises(DeviceStopped) as stopped:
            rig.device.shoot("wrist")
        self.assertEqual(stopped.exception.kind, "motion")
        self.assertIn("전원", rig.device.stop("motion", "")[0])

    def test_turntable_follows_only_the_last_angle_and_rests_for_photos(self):
        rig = self.rig()

        class Job:
            step, shot_at = 0, None

            def on_tick(self):
                self.step += 1
                if self.step <= 60:
                    rig.device.turn_to(30 * self.step / 60)
                elif self.step == 90:
                    rig.device.shoot("table")
                    self.shot_at = rig.world.turn

        job = Job()
        rig.device.jobs.append(job)
        for _ in range(95):
            rig.device.tick()
        self.assertEqual([c for c in rig.motion.log if c[0] == "turn"], [("turn", 30.0)])
        self.assertAlmostEqual(job.shot_at, 30.0)

    def test_simulation_only_requests_say_why(self):
        rig = self.rig()
        for name, args in (("teleport", ("a", (0, 0, 0))), ("add_fixed_camera", ("side",)), ("attach", (None, "a"))):
            with self.subTest(name), self.assertRaisesRegex(NotImplementedError, "실물에서는|시뮬레이션에만"):
                getattr(rig.device, name)(*args)
        self.assertFalse(rig.device.has_camera("overview"))
        with self.assertRaisesRegex(LookupError, "실물에는 없습니다"):
            rig.device.shoot("overview")


class StopTest(DeviceTest):
    """무엇이 잘못돼도 벨트와 턴테이블이 서고 두 팔은 쥔 채 자리를 지킨다."""

    def hold_a_box(self, rig):
        cell = rig.world.cell
        box = min(cell.pile(), key=lambda b: abs(b.center[0] - 0))
        arm = rig.device.arms["arm1"]
        arm.gripper(math.radians(20), 0.3)
        arm.gripper(math.radians(-10), 0.3)
        return box, {n: f.goals["gripper"] for n, f in rig.followers.items()}

    def test_every_fault_while_the_belt_runs(self):
        def overload(rig):
            rig.followers["arm2"].load["elbow_flex"] = 900

        def unplug(rig):
            rig.followers["arm1"].fail_from = 0

        def hot(rig):
            rig.followers["arm1"].temperature["wrist_flex"] = 60

        def signal(rig):
            rig.device.trip("signal", "Ctrl-C")

        for name, fault, kind in (("과부하", overload, "arms"), ("팔 통신", unplug, "arms"), ("온도", hot, "arms"), ("Ctrl-C", signal, "signal")):
            with self.subTest(name):
                rig = self.rig()
                _, grips = self.hold_a_box(rig)
                rig.device.belt_run(1)
                rig.device.wait(0.5)
                fault(rig)
                with self.assertRaises(DeviceStopped) as stopped:
                    rig.device.wait(3.0)
                self.assertEqual(stopped.exception.kind, kind)
                problems = rig.device.stop("again", "두 번째 까닭")
                self.assertEqual(bool(problems), name == "팔 통신")
                self.assert_safe(rig, grips)
                with self.assertRaises(DeviceStopped):  # 멈춘 뒤에는 어떤 동작도 받지 않는다
                    rig.device.arms["arm1"].park()

    def test_motion_failure_still_holds_arms(self):
        rig = self.rig()
        _, grips = self.hold_a_box(rig)
        rig.device.belt_run(1)
        rig.motion.dead = True
        with self.assertRaises(DeviceStopped) as stopped:
            rig.device.wait(2.0)
        self.assertEqual(stopped.exception.kind, "motion")
        self.assertIn("벨트 전원", rig.device.stop("motion", "")[0])  # 세웠는지 모른다는 말을 숨기지 않는다
        rig.world.cut_belt()  # 실물에서는 아두이노나 Jetson의 감시 시간이 끊는다
        self.assert_safe(rig, grips)

    def test_stop_during_turn(self):
        rig = self.rig()
        grips = {n: f.goals["gripper"] for n, f in rig.followers.items()}
        rig.world.advance()
        rig.world.turn_goal = 90.0
        rig.device.trip("signal", "터미널이 닫혔습니다")
        self.assert_safe(rig, grips)
        self.assertLess(rig.world.turn, 5)

    def test_flow_cannot_swallow_a_device_stop(self):
        self.assertFalse(issubclass(DeviceStopped, Exception))

    def test_normal_finish_keeps_torque(self):
        rig = self.rig()
        rig.device.belt_run(1)
        rig.device.finish()
        self.assertEqual(rig.world.belt_goal, 0)
        self.assertTrue(all(f.torque_enabled for f in rig.followers.values()))


class ThreadTest(DeviceTest):
    """진짜 시계와 팔 스레드로 본다."""

    def test_arms_are_watched_during_a_photo(self):
        rig = self.rig(threads=True, latency=0.0)
        release = threading.Event()
        self.addCleanup(release.set)
        rig.cameras.on_shoot = lambda name: release.wait(10)
        threading.Timer(0.4, release.set).start()
        ticks = rig.clock.ticks
        rig.device.shoot("inspect")
        self.assertGreater(rig.clock.ticks - ticks, 12)

        release.clear()
        threading.Timer(0.2, lambda: rig.followers["arm2"].load.update(elbow_flex=900)).start()
        began = time.monotonic()
        with self.assertRaisesRegex(DeviceStopped, "부하 초과"):
            rig.device.shoot("inspect")
        self.assertLess(time.monotonic() - began, 4)  # load_s 1초 뒤. 사진이 끝나기를 기다리지 않는다
        self.assertFalse(release.is_set())

    def test_belt_stops_when_the_program_hangs(self):
        rig = self.rig(threads=True, latency=0.0)
        rig.device.belt_run(1)
        time.sleep(1.4)  # 틱을 부르지 않는다
        self.assertEqual(rig.world.belt_goal, 0)
        with self.assertRaisesRegex(DeviceStopped, "답이 없어"):
            rig.device.tick()

    def test_whole_path_through_the_network(self):
        """CameraManager와 MotionController, 가짜 아두이노를 link로 이어 놓고 사진, 벨트, 턴테이블, 끊김을 본다."""
        raw = easy_config()
        cfg = merge_cameras(raw, fake.camera_yaml(raw))
        clock = TickClock()
        world = fake.World(cfg, clock=clock)
        pair, followers = fake.open_arms(world, clock, cfg)

        table = fake.belt_table(cfg["belt"]["speed"])
        server, controller = fake.open_network(world, cfg, table)
        host, port = server.address
        self.addCleanup(controller.close)
        self.addCleanup(server.close)
        remote = RemoteMotion(host, port)
        device = RealDevice(cfg, cameras=RemoteCameras(host, port), pair=pair, motion=remote, belt=table, notify=lambda t: None)
        self.addCleanup(device.close)
        device.start()
        device.home()
        cell = TrackedCell(device, cfg, world.segment, depth_noise=False)
        cell.look()
        self.assertEqual(len(cell.pile()), 3)
        cell.belt_run(1)
        while cell._belt_delta() < 40:
            cell.tick()
        cell.belt_stop()
        time.sleep(0.3)
        world.advance()
        believed = sorted(b.center[0] for b in cell.pile())
        real = sorted(b.center[0] for b in world.cell.pile())
        np.testing.assert_allclose(believed, real, atol=belt_distance_error(table, 1, 70.0) + 1.0)  # 1mm는 사진에서 잰 자리의 오차
        for name in list(cell._belt_goals):
            self.assertIs(cell.confirm(Ask.ARRIVED, name).check, Check.YES)
        device.turn_to(30.0)
        device.shoot("table")
        self.assertAlmostEqual(controller.status().tt_deg, 30.0, delta=0.1)

        cell.belt_run(1)
        cell.tick()
        server.close()  # 랜선이 빠진 것
        with self.assertRaises(DeviceStopped) as stopped:
            cell.wait(3.0)
        self.assertEqual(stopped.exception.kind, "motion")
        device.stop("motion", "")
        self.assertEqual(world.belt_goal, 0)
        self.assertTrue(all(f.torque_enabled for f in followers.values()))


if __name__ == "__main__":
    unittest.main()
