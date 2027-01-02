import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm_motion import JOINT_SPEED
from real.arms import (ArmsStopped, Limits, MOTORS, RealArms, ServoBus, build_pair, load_settings, main, open_drive,
                       record_map, run_motion)
from real.clock import TickClock
from so101 import So101
from so101_io import FIELDS, JointMap


class FakeTime:
    def __init__(self):
        self.time = 0.0

    def now(self):
        return self.time

    def sleep(self, delay):
        self.time += delay


class FakeFollower:
    """STS3215 모터 버스와 follower의 관절 단위를 흉내 낸다."""

    def __init__(self, name, now):
        self.id, self.now = name, now
        self.bus = self
        self.config = SimpleNamespace(use_degrees=True)
        self.is_connected = self.is_calibrated = True
        self.motors = {name: SimpleNamespace(id=i) for i, name in enumerate(MOTORS, 1)}
        self.calibration = self.motors.copy()
        self.raw = dict(zip(MOTORS, [2098, 2078, 2058, 2048, 2038, 2248]))
        self.goals = self.raw.copy()
        self.blocked = set()
        self.load = dict.fromkeys(MOTORS, 0)
        self.temperature = dict.fromkeys(MOTORS, 25)
        self.moving = self.read_errors = 0
        self.delay = 0
        self.fail_position = False
        self.read_times = []
        self.registers = []
        self.writes = []
        self.torque_enabled = False
        self.disable_count = 0

    def connect(self):
        self.is_connected = True

    def disconnect(self, disable_torque=True):
        if disable_torque:
            self.disable_torque()
        self.is_connected = False

    def enable_torque(self):
        self.torque_enabled = True

    def disable_torque(self):
        self.disable_count += 1
        self.torque_enabled = False

    def _normalize(self, values):
        return {i: (v - 2048) / 10 for i, v in values.items()}

    def sync_read(self, register, motors=MOTORS, *, normalize, num_retry=0):
        self.registers.append(register)
        if register == "Present_Position":
            self.read_times.append(self.now.now())
            self.now.sleep(self.delay)
            if self.fail_position:
                raise OSError("위치 응답 없음")
            return self.raw.copy()
        if register == "Present_Load" and self.read_errors:
            self.read_errors -= 1
            raise OSError("부하 응답 없음")
        values = {"Goal_Position": self.goals, "Present_Load": self.load,
                  "Present_Temperature": self.temperature, "Operating_Mode": dict.fromkeys(MOTORS, 0),
                  "Torque_Enable": dict.fromkeys(MOTORS, int(self.torque_enabled))}[register]
        return {name: values[name] for name in motors}

    def read(self, register, motor, *, normalize, num_retry=0):
        return {"Torque_Limit": getattr(self, "torque", None), "Moving": self.moving}[register]

    def write(self, register, motor, value, *, normalize):
        if (register, motor) != ("Torque_Limit", "gripper"):
            raise AssertionError((register, motor))
        self.torque = value

    def sync_write(self, register, values, *, normalize, num_retry=0):
        if register != "Goal_Position":
            raise AssertionError(register)
        self.goals = self.goals | values
        self.writes.append((self.now.now(), self.goals))
        self.raw.update({name: value for name, value in values.items() if name not in self.blocked})

    def send_action(self, action):
        self.sync_write("Goal_Position", {name: round(2048 + 10 * action[field])
                                         for name, field in zip(MOTORS, FIELDS)}, normalize=False)
        return action


def fake_setup():
    fake_time = FakeTime()
    pair = RealArms(TickClock(fake_time.now, fake_time.sleep))
    limits = Limits.from_config(dict(max_step=[8] * 6, tracking_deg=[0.5] * 5, tracking_s=0.1,
                                     load=[400] * 6, load_s=0.1, temperature_c=55, read_failures=3,
                                     gripper_torque_limit=250, park_rad_s=0.15))
    urdf = Path(__file__).parent / "fixtures" / "so101_new_calib.urdf"
    kin = So101((0, 0), 0, 0, urdf)
    robots = {}
    for name in ("arm1", "arm2"):
        robots[name] = follower = FakeFollower(name, fake_time)
        bounds = [[-120] * 5 + [0], [120] * 5 + [100]]
        pair.add(name, kin, 0, ServoBus(follower), JointMap(name, bounds, bounds), limits)
    return fake_time, pair, robots


class RealArmsTest(unittest.TestCase):
    def setUp(self):
        self.time, self.pair, self.robots = fake_setup()
        self.arm = self.pair.arms["arm1"]
        self.robot = self.robots["arm1"]

    def assert_torque_on(self):
        for robot in self.robots.values():
            self.assertEqual(robot.disable_count, 0)
            self.assertTrue(robot.torque_enabled)

    def test_first_goal_is_actual_position_and_park_moves_slowly(self):
        initial = {name: robot.raw.copy() for name, robot in self.robots.items()}
        with self.pair.motion():
            for name, robot in self.robots.items():
                self.assertEqual(robot.writes[0][1], initial[name])
                self.assertEqual(robot.torque, 250)
            self.arm.park_slowly()
            self.pair.settle()
            np.testing.assert_allclose(np.rad2deg(self.arm.joints()), [0, -100, 92, 70, 0, 20])
            peak = max(abs(b["shoulder_lift"] - a["shoulder_lift"]) / 10 / (t1 - t0)
                       for (t0, a), (t1, b) in zip(self.robot.writes, self.robot.writes[1:]))
            self.assertLess(peak, 13)  # 8.6°/s 명령 상한과 가짜 모터의 0.1° 양자화
        self.assert_torque_on()

    def test_park_during_the_process_uses_the_shared_speed(self):
        """흐름은 park()를 30곳 넘게 부른다. 점검용 느린 속도로 가면 한 번에 10초 넘게 걸린다."""
        with self.pair.motion():
            distance = np.abs(self.arm.park_q - self.arm.joints()[:-1]).max()
            before = self.pair.clock.ticks
            self.arm.park()
            self.assertEqual(self.pair.clock.ticks - before, round(1.5 * distance / JOINT_SPEED * 60))

    def test_encoder_jitter_is_not_a_changed_start_pose(self):
        shown = {name: robot.raw.copy() for name, robot in self.robots.items()}
        self.robot.raw["elbow_flex"] += 2
        with self.pair.motion(shown):
            self.assertEqual(self.robot.goals, self.robot.raw)

    def test_folded_arm_a_little_past_the_reference_pose_can_start(self):
        """대기 자세는 관절 끝(-100도)이라, 접어 둔 팔을 읽으면 기준 자세를 조금 벗어난다."""
        bounds = [[-120, -100, -120, -120, -120, 0], [120] * 5 + [100]]
        self.arm.control.joint_map = JointMap("arm1", bounds, bounds)
        self.robot.raw["shoulder_lift"] = 2048 - 1004
        with self.pair.motion():
            self.arm.park_slowly()
            self.robot.raw["shoulder_lift"] = 2048 - 1003
            self.pair.tick()
        self.assert_torque_on()

    def test_arm_far_past_the_reference_pose_does_not_start(self):
        bounds = [[-120, -100, -120, -120, -120, 0], [120] * 5 + [100]]
        self.arm.control.joint_map = JointMap("arm1", bounds, bounds)
        self.robot.raw["shoulder_lift"] = 2048 - 1020
        with self.assertRaisesRegex(RuntimeError, "손으로 안쪽으로"):
            with self.pair.motion():
                pass
        self.assertFalse(self.robot.torque_enabled)

    def test_pose_changed_after_confirmation_does_not_start(self):
        shown = {name: robot.raw.copy() for name, robot in self.robots.items()}
        self.robot.raw["elbow_flex"] += 40
        with self.assertRaisesRegex(RuntimeError, "자세가 확인 전에 바뀌었습니다"):
            with self.pair.motion(shown):
                pass
        for robot in self.robots.values():
            self.assertEqual(robot.writes, [])
            self.assertFalse(robot.torque_enabled)

    def test_blocked_joint_stops_both_after_tracking_time(self):
        self.robot.blocked.add("shoulder_pan")
        with self.assertRaisesRegex(ArmsStopped, "arm1 shoulder_pan 추종 오차"):
            with self.pair.motion():
                goal = self.arm.joints()
                goal[0] += np.deg2rad(5)
                self.arm.hold(goal[:-1])
                self.arm.wait(1)
        elapsed = self.robot.writes[-1][0] - self.robot.writes[1][0]
        self.assertGreaterEqual(elapsed, 0.1)
        self.assertLess(elapsed, 0.15)
        for robot in self.robots.values():
            self.assertEqual(robot.goals, robot.raw)
        before = [len(robot.writes) for robot in self.robots.values()]
        with self.assertRaises(ArmsStopped):
            self.arm.hold(self.arm.joints()[:-1])
        self.assertEqual(before, [len(robot.writes) for robot in self.robots.values()])
        self.assert_torque_on()

    def test_motion_primitives_share_tick_and_read_each_position_once(self):
        with self.pair.motion():
            q = self.arm.joints()[:-1]
            goal = q + np.deg2rad([3, 0, 0, 0, 0])
            baseline = [len(robot.read_times) for robot in self.robots.values()]
            self.arm.move(goal)
            calls = []
            self.arm.line(lambda point: goal + np.deg2rad([0, point[0], 0, 0, 0]),
                          [0, 0, 0], [5, 0, 0], on_tick=lambda i, n: calls.append((i, n)))
            self.arm.gripper(np.deg2rad(40))
            self.pair.settle()
            self.assertEqual(calls[-1][0], calls[-1][1])
            np.testing.assert_allclose(np.rad2deg(self.arm.joints()), [8, 8, 1, 0, -1, 40])
            for robot, offset in zip(self.robots.values(), baseline):
                reads = robot.read_times[offset:]
                self.assertEqual(len(reads), self.pair.clock.ticks)
                np.testing.assert_allclose(np.diff(reads), 1 / 60)
        self.assert_torque_on()

    def test_quick_opening_is_slowed_to_the_step_limit(self):
        with self.pair.motion():
            self.arm.gripper(np.deg2rad(5))
            self.arm.gripper(np.deg2rad(95), 0.15)
            self.arm.wait(0.1)
            self.assertAlmostEqual(np.rad2deg(self.arm.joints()[-1]), 95)
        steps = np.abs(np.diff([goals["gripper"] for _, goals in self.robot.writes])) / 10
        self.assertLessEqual(steps.max(), 8)

    def test_blocked_gripper_can_hold_a_box(self):
        with self.pair.motion():
            self.robot.blocked.add("gripper")
            self.robot.load["gripper"] = -200
            self.arm.gripper(np.deg2rad(50))
            self.arm.wait(0.3)
            reading = self.arm.gripper_reading()
            self.assertAlmostEqual(reading.radians, np.deg2rad(20))
            self.assertEqual(reading.load, -200)
            self.assertFalse(reading.moving)
            self.robot.moving = 1
            self.pair.tick()
            self.assertTrue(self.arm.gripper_reading().moving)
        self.assert_torque_on()

    def test_stop_keeps_squeezing_the_held_box(self):
        with self.assertRaisesRegex(ArmsStopped, "추종 오차"):
            with self.pair.motion():
                self.robot.blocked.add("gripper")
                self.arm.gripper(np.deg2rad(0))
                squeeze = self.robot.goals["gripper"]
                self.assertLess(squeeze, self.robot.raw["gripper"])
                self.robot.blocked.add("shoulder_pan")
                self.arm.move(self.arm.joints()[:-1] + np.deg2rad([5, 0, 0, 0, 0]))
                self.arm.wait(1)
        self.assertEqual(self.robot.goals["gripper"], squeeze)
        self.assertEqual(self.robot.goals["shoulder_pan"], self.robot.raw["shoulder_pan"])

    def test_short_load_spike_does_not_stop(self):
        with self.pair.motion():
            self.robot.load["shoulder_lift"] = 900
            self.arm.wait(0.05)
            self.robot.load["shoulder_lift"] = 0
            self.arm.wait(0.5)

    def test_temperature_is_read_once_a_second(self):
        with self.pair.motion():
            self.robot.registers.clear()
            self.arm.wait(2)
        self.assertEqual(self.robot.registers.count("Present_Load"), 120)
        self.assertEqual(self.robot.registers.count("Present_Temperature"), 2)

    def test_overheat_and_excess_load_stop_even_on_gripper(self):
        for field, value, message in (("temperature", 55, "온도"), ("load", -401, "부하")):
            with self.subTest(field=field):
                _, pair, robots = fake_setup()
                with self.assertRaisesRegex(ArmsStopped, f"arm2 gripper {message}"):
                    with pair.motion():
                        robots["arm2"].blocked.add("gripper")
                        pair.arms["arm2"].gripper(0)
                        getattr(robots["arm2"], field)["gripper"] = value
                        pair.arms["arm2"].wait(1.5)
                for robot in robots.values():
                    self.assertEqual(robot.goals, robot.raw)  # 원인이 그리퍼면 쥔 힘도 푼다
                    self.assertEqual(robot.disable_count, 0)

    def test_read_failure_inhibits_new_goals_and_then_stops_both(self):
        with self.assertRaisesRegex(ArmsStopped, "arm2 연속 읽기 실패 3회"):
            with self.pair.motion():
                arm2 = self.robots["arm2"]
                arm2.read_errors = 2
                self.pair.tick()
                self.assertEqual(self.pair.clock.ticks, 3)
                arm2.read_errors = 3
                self.arm.hold(self.arm.joints()[:-1] + np.deg2rad(1))
        for robot in self.robots.values():
            self.assertEqual(len(robot.writes), 2)  # 시작 위치와 정지 위치
        self.assert_torque_on()

    def test_disconnected_arm_reports_failed_hold_and_other_arm_holds(self):
        with self.assertRaisesRegex(ArmsStopped, "arm1 위치 유지 확인 실패"):
            with self.pair.motion():
                self.robot.fail_position = True
                self.arm.wait(1)
        self.assertEqual(len(self.robot.writes), 1)
        self.assertEqual(len(self.robots["arm2"].writes), 2)
        self.assert_torque_on()

    def test_ctrl_c_stops_both_without_disabling_torque(self):
        with self.assertRaisesRegex(ArmsStopped, "Ctrl-C"):
            with self.pair.motion():
                raise KeyboardInterrupt
        for robot in self.robots.values():
            self.assertEqual(len(robot.writes), 2)
        self.assert_torque_on()

    def test_delay_is_measured_without_sending_catch_up_ticks(self):
        with self.pair.motion():
            self.robot.delay = 0.05
            self.pair.tick()
            self.pair.tick()
            self.assertEqual(self.pair.clock.late_ticks, 1)
            self.assertAlmostEqual(self.pair.clock.max_delay_s, 0.05 - 1 / 60)
            self.robot.delay = 0
            self.pair.tick()
            t = self.robot.read_times[-1]
            self.pair.tick()
            self.assertAlmostEqual(self.robot.read_times[-1] - t, 1 / 60)

    def test_read_open_and_close_do_not_touch_torque(self):
        module = SimpleNamespace(SO101Follower=lambda _: self.robot,
                                 SO101FollowerConfig=lambda **kwargs: SimpleNamespace(**kwargs))
        self.robot.is_connected = False
        self.robot.torque_enabled = True
        with patch.dict(sys.modules, {"lerobot.robots.so_follower": module}):
            with open_drive({"port": "/dev/serial/by-id/fake", "robot_id": "arm1"}) as drive:
                drive.read_position()
                drive.read_load(), drive.read_temperature(), drive.read_moving()
        self.assertTrue(self.robot.torque_enabled)
        self.assertEqual(self.robot.disable_count, 0)
        self.assertEqual(self.robot.writes, [])

    def test_cli_jog_limit_is_checked_before_opening_ports(self):
        with patch("real.arms.load_settings") as load, self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["--config", "arms.yaml", "jog", "arm1", "shoulder_pan", "5.1"])
        load.assert_not_called()

    def test_jog_shows_amount_and_waits_for_confirmation(self):
        args = SimpleNamespace(arm="arm1", command="jog", joint="shoulder_pan", degrees=-2)
        preview = io.StringIO()
        with redirect_stdout(preview), patch("builtins.input", return_value="취소"):
            with self.assertRaisesRegex(RuntimeError, "취소"):
                run_motion(args, self.pair)
        self.assertIn("arm1 shoulder_pan -2°", preview.getvalue())
        for robot in self.robots.values():
            self.assertEqual(robot.writes, [])
            self.assertFalse(robot.torque_enabled)
        with redirect_stdout(io.StringIO()), patch("builtins.input", return_value="확인"):
            run_motion(args, self.pair)
        self.assertAlmostEqual(np.rad2deg(self.arm.joints()[0]), 3)
        self.assert_torque_on()

    def test_example_config_builds_arms_where_the_workcell_puts_them(self):
        example = Path(__file__).resolve().parents[1] / "real" / "arms.example.yaml"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ports = {}
            for name in ("arm1", "arm2"):
                (root / f"tty-{name}").touch()
                ports[name] = root / f"usb-{name}"
                ports[name].symlink_to(root / f"tty-{name}")
                (root / f"{name}.joint-map.json").write_text(json.dumps(
                    {"robot_id": name, "model_deg": [[-120] * 6, [120] * 6], "follower": [[-120] * 5 + [0], [120] * 5 + [100]]}))
            text = example.read_text(encoding="utf-8")
            for name in ("arm1", "arm2"):
                text = text.replace("port: null", f"port: {ports[name]}", 1)
            text = text.replace("urdf: null", f"urdf: {Path(__file__).parent / 'fixtures' / 'so101_new_calib.urdf'}")
            (root / "arms.yaml").write_text(text, encoding="utf-8")
            with patch("real.arms.BY_ID", root):
                settings, workcell = load_settings(root / "arms.yaml")
            pair = build_pair(settings, {name: ServoBus(robot) for name, robot in self.robots.items()}, root, workcell)
        for name, arm in pair.arms.items():
            np.testing.assert_allclose(arm.kin.axis[:2], workcell[name]["axis_xy"])
            self.assertAlmostEqual(np.rad2deg(arm.park_q[0]), workcell[name]["park_pan"])

    def test_map_records_joint_map_without_writing_to_motors(self):
        cfg = {"robot_id": "arm1", "mapping": "arm1.json",
               "model_reference_deg": [[-20] * 6, [20] * 6]}
        first = self.robot.raw.copy()
        second = {name: raw + 100 for name, raw in first.items()}

        def pose(_):
            self.robot.raw = next(samples)

        samples = iter((first, second))
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            with patch("builtins.input", side_effect=pose):
                record_map("arm1", cfg, ServoBus(self.robot), Path(directory))
            data = json.loads((Path(directory) / "arm1.json").read_text())
        mapping = JointMap(**data)
        np.testing.assert_allclose(mapping.follower[0], [5, 3, 1, 0, -1, 20])
        np.testing.assert_allclose(mapping.follower[1], [15, 13, 11, 10, 9, 30])
        self.assertEqual(self.robot.writes, [])
        self.assertEqual(self.robot.disable_count, 0)


if __name__ == "__main__":
    unittest.main()
