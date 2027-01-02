"""상자 굴리기 시연 녹화(real/record_roll.py)와 Astra LeRobot 어댑터(real/astra_camera.py) 시험.

실물 팔·카메라·벨트를 열지 않고 가짜 장치로 검증한다.
lerobot이 없는 환경(omniscan-vision)에서는 순서표·점검 순수 로직 시험만 돌고,
lerobot 0.7.1 환경에서는 어댑터·녹화·이어서 하기·성공 필터·데이터 점검까지 모두 돌린다.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import importlib.util
from io import StringIO
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from real import record_roll as rr
from real.cameras import CameraTimeoutError, RawFrame

_HAS_LEROBOT = importlib.util.find_spec("lerobot") is not None


class ScheduleAndPreflightLogicTest(unittest.TestCase):
    """lerobot 설치 여부와 무관하게 도는 순서표·사전 점검 판정 시험."""

    def test_train_schedule_matches_plan_counts_and_is_deterministic(self):
        s1 = rr.build_train_schedule()
        s2 = rr.build_train_schedule()
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 60)
        self.assertEqual([t.trial_id for t in s1], list(range(1, 61)))

        by_box = Counter(t.box_id for t in s1)
        self.assertEqual(by_box, {"standard": 20, "small": 16, "cube": 12, "flat": 12})

        for box_id, expected_half in (("standard", 10), ("small", 8), ("cube", 6), ("flat", 6)):
            w_counts = Counter(t.weight for t in s1 if t.box_id == box_id)
            self.assertEqual(w_counts, {"가운데": expected_half, "편심": expected_half})

        expected_pose_counts = {"standard": 5, "small": 4, "cube": 4, "flat": 4}
        train_coords = {p.coords() for p in rr.TRAIN_POSES}
        for box_id, expected_n in expected_pose_counts.items():
            poses = {(t.dx_mm, t.dy_mm, t.dyaw_deg) for t in s1 if t.box_id == box_id}
            self.assertEqual(len(poses), expected_n)
            self.assertTrue(poses.issubset(train_coords))

        # 연속 두 회차에 같은 (상자, 무게, 자리)가 반복되지 않도록 섞여야 한다
        for a, b in zip(s1, s1[1:]):
            self.assertNotEqual(
                (a.box_id, a.weight, a.pose_name),
                (b.box_id, b.weight, b.pose_name),
            )

    def test_eval_schedule_is_disjoint_from_train_poses(self):
        train = rr.build_train_schedule()
        ev1 = rr.build_eval_schedule()
        ev2 = rr.build_eval_schedule()
        self.assertEqual(ev1, ev2)
        self.assertEqual(len(ev1), 30)

        train_coords = {(t.dx_mm, t.dy_mm, t.dyaw_deg) for t in train}
        eval_coords = {(t.dx_mm, t.dy_mm, t.dyaw_deg) for t in ev1}
        self.assertEqual(len(eval_coords), 6)
        self.assertTrue(train_coords.isdisjoint(eval_coords))

        # 평가 자리 범위 확인 (문서 7절)
        for dx, dy, dyaw in eval_coords:
            self.assertIn(dx, (-20, -8, 8, 20))
            self.assertIn(dy, (-6, 6))
            self.assertIn(dyaw, (-12, -5, 5, 12))

        seen_count = sum(1 for t in ev1 if t.box_id in rr.TRAIN_BOXES)
        unseen_count = sum(1 for t in ev1 if t.box_id not in rr.TRAIN_BOXES)
        self.assertEqual(seen_count, 24)
        self.assertEqual(unseen_count, 6)

    def test_dry_run_and_table_csv_without_hardware(self):
        with tempfile.TemporaryDirectory() as tmp:
            train_csv = Path(tmp) / "train.csv"
            eval_csv = Path(tmp) / "eval.csv"
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = rr.main(["--dry-run", "--table", str(train_csv), "--eval-table", str(eval_csv)])
            self.assertEqual(rc, 0)
            self.assertIn(rr.ROLL_TASK, buf.getvalue())
            self.assertTrue(train_csv.is_file())
            self.assertTrue(eval_csv.is_file())
            with train_csv.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 60)
            with eval_csv.open("r", encoding="utf-8") as fh:
                erows = list(csv.DictReader(fh))
            self.assertEqual(len(erows), 30)

    def test_validate_serial_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            by_id = root / "by-id"
            by_id.mkdir()
            dev1 = root / "ttyACM0"
            dev2 = root / "ttyACM1"
            dev1.write_text("", encoding="utf-8")
            dev2.write_text("", encoding="utf-8")
            link1 = by_id / "usb-follower"
            link2 = by_id / "usb-leader"
            link_dup = by_id / "usb-same"
            link1.symlink_to(dev1)
            link2.symlink_to(dev2)
            link_dup.symlink_to(dev1)

            self.assertEqual(rr.validate_serial_ports(str(link1), str(link2), by_id_dir=by_id), [])
            self.assertTrue(rr.validate_serial_ports(str(dev1), str(link2), by_id_dir=by_id))
            self.assertTrue(rr.validate_serial_ports(str(link1), str(link_dup), by_id_dir=by_id))

    def test_evaluate_arm_readings_catches_all_safety_limits(self):
        base_angles = {name: 0.0 for name in rr.JOINTS}
        base_temps = {name: 30 for name in rr.JOINTS}
        base_gap = {name: 10 for name in rr.JOINTS}
        self.assertEqual(rr.evaluate_arm_readings(base_angles, base_angles, base_temps, base_gap), [])

        # 남은 목표 > 10°
        bad_gap = dict(base_gap, shoulder_pan=rr.MAX_STALE_GOAL_RAW + 5)
        self.assertTrue(rr.evaluate_arm_readings(base_angles, base_angles, base_temps, bad_gap))

        # 두 팔 각도 차이 > 15°
        far_leader = dict(base_angles, elbow_flex=16.0)
        self.assertTrue(rr.evaluate_arm_readings(far_leader, base_angles, base_temps, base_gap))

        # 그리퍼 차이 > 15%
        far_grip = dict(base_angles, gripper=20.0)
        self.assertTrue(rr.evaluate_arm_readings(far_grip, base_angles, base_temps, base_gap))

        # wrist_roll > 60°
        bad_roll = dict(base_angles, wrist_roll=-65.0)
        self.assertTrue(rr.evaluate_arm_readings(bad_roll, bad_roll, base_temps, base_gap))

        # 온도 > 45°C
        hot = dict(base_temps, wrist_flex=46)
        self.assertTrue(rr.evaluate_arm_readings(base_angles, base_angles, hot, base_gap))

        # 보정 불일치
        cal_probs = rr.evaluate_arm_readings(
            base_angles, base_angles, base_temps, base_gap, follower_calibrated=False
        )
        self.assertTrue(any("Enter" in p and "by-id" in p for p in cal_probs))

    def test_terminal_stop_watcher_uses_tty_stdin_only(self):
        import os

        master_fd, slave_fd = os.openpty()
        slave_file = os.fdopen(slave_fd, "rb", buffering=0)
        try:
            events = {"exit_early": False}
            with rr.TerminalStopWatcher(events, stream=slave_file):
                os.write(master_fd, b"\n")
                deadline = time.monotonic() + 1.0
                while not events["exit_early"] and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertTrue(events["exit_early"])
        finally:
            slave_file.close()
            os.close(master_fd)


class _FakeAstraBackend:
    """실제 OpenNI2 없이 프레임을 순서대로 내보내는 가짜 AstraBackend."""

    def __init__(self, width: int = 640, height: int = 480, *, interval_s: float = 0.005) -> None:
        self.width = width
        self.height = height
        self.interval_s = interval_s
        self.opened = False
        self.closed = False
        self.read_count = 0
        self.gate = threading.Event()
        self.gate.set()

    def open(self) -> dict:
        self.opened = True
        return {"resolution": (self.width, self.height), "controls": {}, "astra": {"mirror": False}}

    def read(self, depth: bool = False, timeout_s: float = 2.0) -> RawFrame:
        if not self.gate.wait(timeout=timeout_s):
            raise CameraTimeoutError("가짜 Astra 정지 상태")
        time.sleep(self.interval_s)
        self.read_count += 1
        # 프레임 번호에 따라 밝기와 패턴이 달라지도록 생성 (선명도·중복 판정에도 유의미)
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        base = 60 + (self.read_count * 7) % 120
        img[:, :, 0] = base
        img[:, :, 1] = (base + 30) % 255
        img[:, :, 2] = (base + 60) % 255
        # 에지 패턴 추가 (Laplacian 선명도를 프레임마다 안정적으로 확보)
        x0 = 40 + (self.read_count * 9) % 200
        img[80:300, x0 : x0 + 160, :] = 240
        img[120:260, x0 + 30 : x0 + 130, :] = 20
        return RawFrame(rgb=img, depth=None, timestamp=time.time(), color_order="RGB")

    def close(self) -> None:
        self.closed = True


@unittest.skipUnless(_HAS_LEROBOT, "lerobot 환경에서만 실행")
class AstraCameraAdapterTest(unittest.TestCase):
    """AstraCameraConfig / AstraCamera가 LeRobot 0.7.1 규약을 지키는지 시험."""

    def test_lazy_openni_import_and_camera_factory(self):
        from lerobot.cameras import CameraConfig, make_cameras_from_configs
        from real.astra_camera import AstraCamera, AstraCameraConfig

        self.assertNotIn("openni", sys.modules)
        self.assertIn("astra", CameraConfig.get_known_choices())

        cfg = AstraCameraConfig(width=640, height=480, fps=30)
        cam = make_cameras_from_configs({"top": cfg})["top"]
        self.assertIsInstance(cam, AstraCamera)
        self.assertEqual((cam.width, cam.height, cam.fps), (640, 480, 30))
        self.assertNotIn("openni", sys.modules)

        # find_cameras도 openni를 열지 않고 읽기 전용으로 동작해야 한다
        with patch("real.astra_camera.discover_cameras", return_value={"uvc": [], "orbbec": []}):
            self.assertEqual(AstraCamera.find_cameras(), [])
        self.assertNotIn("openni", sys.modules)

    def test_third_party_plugin_discovery_imports_astra(self):
        from lerobot.utils.import_utils import register_third_party_plugins

        plugin_parent = str(Path(__file__).resolve().parents[1] / "real" / "astra_plugin")

        class _FakeDist:
            metadata = {"Name": "lerobot_camera_astra"}

        sys.path.insert(0, plugin_parent)
        try:
            with patch("importlib.metadata.distributions", return_value=[_FakeDist()]):
                register_third_party_plugins()
            import lerobot_camera_astra  # type: ignore[import-not-found]

            self.assertTrue(hasattr(lerobot_camera_astra, "AstraCamera"))
            self.assertTrue(hasattr(lerobot_camera_astra, "AstraCameraConfig"))
        finally:
            if plugin_parent in sys.path:
                sys.path.remove(plugin_parent)

    def test_read_async_read_read_latest_and_stale_frame_rejection(self):
        from lerobot.utils.errors import DeviceNotConnectedError
        from real.astra_camera import AstraCamera, AstraCameraConfig

        backend = _FakeAstraBackend(640, 480, interval_s=0.005)
        cfg = AstraCameraConfig(width=640, height=480, fps=30, warmup_frames=2, read_timeout_s=0.2)
        cam = AstraCamera(cfg, backend_factory=lambda name, c: backend)

        self.assertFalse(cam.is_connected)
        cam.connect(warmup=True)
        try:
            self.assertTrue(cam.is_connected)
            self.assertGreaterEqual(backend.read_count, 3)

            f1 = cam.read()
            f2 = cam.read()
            self.assertEqual(f1.shape, (480, 640, 3))
            self.assertEqual(f1.dtype, np.uint8)
            self.assertFalse(np.array_equal(f1, f2))

            f3 = cam.async_read(timeout_ms=500)
            self.assertEqual(f3.shape, (480, 640, 3))

            f_latest = cam.read_latest(max_age_ms=500)
            self.assertEqual(f_latest.shape, (480, 640, 3))

            # 백엔드를 멈추면 오래된 프레임을 새 것처럼 주지 않아야 한다
            backend.gate.clear()
            # 이미 대기 중인 프레임이 있다면 1회 소비 후 다음 async_read는 반드시 TimeoutError
            try:
                cam.async_read(timeout_ms=50)
            except TimeoutError:
                pass
            with self.assertRaises(TimeoutError):
                cam.async_read(timeout_ms=60)

            time.sleep(0.08)
            with self.assertRaises(TimeoutError):
                cam.read_latest(max_age_ms=40)
        finally:
            backend.gate.set()
            cam.disconnect()

        self.assertFalse(cam.is_connected)
        self.assertTrue(backend.closed)
        with self.assertRaises(DeviceNotConnectedError):
            cam.read_latest()


if _HAS_LEROBOT:
    from lerobot.cameras.camera import Camera
    from lerobot.cameras.configs import CameraConfig
    from lerobot.robots import Robot, RobotConfig
    from lerobot.teleoperators import Teleoperator, TeleoperatorConfig

    @dataclass(kw_only=True)
    class _FakeWristConfig(CameraConfig):
        fps: int | None = 30
        width: int | None = 640
        height: int | None = 480

    class _FakeWristCamera(Camera):
        use_rgb = True

        def __init__(self, width: int = 640, height: int = 480, fps: int = 30, *, stale: bool = False):
            super().__init__(_FakeWristConfig(width=width, height=height, fps=fps))
            self._connected = False
            self._stale = stale
            self._seq = 0

        @property
        def is_connected(self) -> bool:
            return self._connected

        @staticmethod
        def find_cameras():
            return []

        def connect(self, warmup: bool = True) -> None:
            self._connected = True

        def _make_frame(self) -> np.ndarray:
            self._seq += 1
            img = np.full((int(self.height), int(self.width), 3), 100, dtype=np.uint8)
            y0 = 60 + (self.seq_mod() * 11) % 200
            img[y0 : y0 + 100, 120:320, :] = 210
            return img

        def seq_mod(self) -> int:
            return self._seq % 50

        def read(self) -> np.ndarray:
            return self._make_frame()

        def async_read(self, timeout_ms: float = 200) -> np.ndarray:
            if self._stale:
                raise TimeoutError("손목 카메라 응답 없음")
            return self._make_frame()

        def read_latest(self, max_age_ms: int = 500) -> np.ndarray:
            if self._stale:
                raise TimeoutError("손목 카메라 오래된 프레임")
            return self._make_frame()

        def disconnect(self) -> None:
            self._connected = False

    @dataclass
    class _FakeRobotConfig(RobotConfig):
        pass

    class _FakeBus:
        def __init__(self, calibrated: bool = True):
            self.is_connected = False
            self._calibrated = calibrated
            self.disconnect_disable_torque: list[bool] = []

        def connect(self) -> None:
            self.is_connected = True

        def disconnect(self, disable_torque: bool = True) -> None:
            self.disconnect_disable_torque.append(disable_torque)
            self.is_connected = False

    class _FakeSO101Follower(Robot):
        config_class = _FakeRobotConfig
        name = "so101_follower"

        def __init__(self, cameras: dict[str, Camera], *, calibrated: bool = True, has_calibration: bool = True):
            self.id = "follower_arm"
            self.robot_type = "so101_follower"
            self.calibration = {"shoulder_pan": object()} if has_calibration else {}
            self.cameras = cameras
            self.bus = _FakeBus(calibrated=calibrated)
            self.configured = False
            self.sent_actions: list[dict[str, float]] = []
            self._pos = {f"{m}.pos": 0.0 for m in rr.JOINTS}

        @property
        def observation_features(self) -> dict:
            feats: dict = {f"{m}.pos": float for m in rr.JOINTS}
            for k, cam in self.cameras.items():
                feats[k] = (cam.height, cam.width, 3)
            return feats

        @property
        def action_features(self) -> dict:
            return {f"{m}.pos": float for m in rr.JOINTS}

        @property
        def is_connected(self) -> bool:
            return self.bus.is_connected and all(c.is_connected for c in self.cameras.values())

        @property
        def is_calibrated(self) -> bool:
            return self.bus._calibrated

        def connect(self, calibrate: bool = True) -> None:
            self.bus.connect()
            for cam in self.cameras.values():
                cam.connect()
            self.configure()

        def calibrate(self) -> None:
            raise AssertionError("보정 불일치 시 calibrate()가 호출되면 안 됩니다")

        def configure(self) -> None:
            self.configured = True

        def get_observation(self) -> dict:
            obs = dict(self._pos)
            for k, cam in self.cameras.items():
                obs[k] = cam.read_latest()
            return obs

        def send_action(self, action: dict[str, float]) -> dict[str, float]:
            self.sent_actions.append(dict(action))
            self._pos.update(action)
            return dict(action)

        def disconnect(self) -> None:
            self.bus.disconnect(disable_torque=rr.DISABLE_TORQUE_ON_DISCONNECT)
            for cam in self.cameras.values():
                if cam.is_connected:
                    cam.disconnect()

    @dataclass
    class _FakeTeleopConfig(TeleoperatorConfig):
        pass

    class _FakeSO101Leader(Teleoperator):
        config_class = _FakeTeleopConfig
        name = "so101_leader"

        def __init__(self, *, calibrated: bool = True, has_calibration: bool = True):
            self.id = "leader_arm"
            self.calibration = {"shoulder_pan": object()} if has_calibration else {}
            self.bus = _FakeBus(calibrated=calibrated)
            self.configured = False
            self._step = 0

        @property
        def action_features(self) -> dict:
            return {f"{m}.pos": float for m in rr.JOINTS}

        @property
        def feedback_features(self) -> dict:
            return self.action_features

        @property
        def is_connected(self) -> bool:
            return self.bus.is_connected

        @property
        def is_calibrated(self) -> bool:
            return self.bus._calibrated

        def connect(self, calibrate: bool = True) -> None:
            self.bus.connect()
            self.configure()

        def calibrate(self) -> None:
            raise AssertionError("보정 불일치 시 calibrate()가 호출되면 안 됩니다")

        def configure(self) -> None:
            self.configured = True

        def get_action(self) -> dict[str, float]:
            self._step += 1
            return {f"{m}.pos": float(i + self._step * 0.5) for i, m in enumerate(rr.JOINTS)}

        def send_feedback(self, feedback: dict[str, float]) -> None:
            pass

        def disconnect(self) -> None:
            self.bus.disconnect(disable_torque=False)


class FollowLeaderTest(unittest.TestCase):
    """회차 사이에 벌어진 두 팔을 천천히 맞추는지 본다."""

    class _Bus:
        def __init__(self, goal):
            self.goal = goal

        def sync_read(self, name, **_):
            assert name == "Goal_Position"
            return dict(self.goal)

    class _Robot:
        def __init__(self, present, goal):
            self.present = present
            self.bus = FollowLeaderTest._Bus(goal)
            self.sent = []

        def get_observation(self):
            return {f"{k}.pos": v for k, v in self.present.items()} | {"top": None}

        def send_action(self, action):
            self.sent.append(action)
            return action

    class _Leader:
        def __init__(self, pose):
            self.pose = pose

        def get_action(self):
            return {f"{k}.pos": v for k, v in self.pose.items()}

    def test_large_gap_is_closed_at_limited_speed_before_ready(self):
        robot = self._Robot({"elbow_flex": -4.0, "gripper": 10.0}, {"elbow_flex": 0.0, "gripper": 10.0})
        leader = self._Leader({"elbow_flex": 40.0, "gripper": 10.0})
        notices = []
        rr.follow_leader(
            robot, leader, lambda: True, fps=30, max_deg_per_s=60.0, sleep_fn=lambda _s: None, on_waiting=notices.append
        )
        elbow = [0.0] + [a["elbow_flex.pos"] for a in robot.sent]
        steps = [b - a for a, b in zip(elbow, elbow[1:])]
        self.assertLessEqual(max(steps), 2.0 + 1e-9)
        self.assertLessEqual(40.0 - elbow[-1], rr.FOLLOW_READY_DEG)
        self.assertEqual(len(robot.sent), 18)
        self.assertEqual(len(notices), 1)

    def test_starts_from_present_when_servo_goal_is_far(self):
        robot = self._Robot({"elbow_flex": 0.0}, {"elbow_flex": 80.0})
        leader = self._Leader({"elbow_flex": 1.0})
        rr.follow_leader(robot, leader, lambda: True, sleep_fn=lambda _s: None)
        self.assertEqual(robot.sent, [{"elbow_flex.pos": 1.0}])

    def test_stop_leaves_without_waiting_for_alignment(self):
        robot = self._Robot({"elbow_flex": 0.0}, {"elbow_flex": 0.0})
        leader = self._Leader({"elbow_flex": 90.0})
        sent = rr.follow_leader(
            robot, leader, lambda: True, stop=lambda: len(robot.sent) >= 3, sleep_fn=lambda _s: None
        )
        self.assertEqual(sent, 3)


@unittest.skipUnless(_HAS_LEROBOT, "lerobot 환경에서만 실행")
class RecordRollEndToEndTest(unittest.TestCase):
    """가짜 팔·가짜 카메라로 실제 LeRobotDataset v3.0 녹화·재개·필터·점검을 검증한다."""

    def _make_pair(self) -> tuple[_FakeSO101Follower, _FakeSO101Leader, _FakeAstraBackend]:
        from real.astra_camera import AstraCamera, AstraCameraConfig

        astra_backend = _FakeAstraBackend(640, 480, interval_s=0.002)
        top_cam = AstraCamera(
            AstraCameraConfig(width=640, height=480, fps=30, warmup_frames=1, read_timeout_s=0.5),
            backend_factory=lambda name, c: astra_backend,
        )
        wrist_cam = _FakeWristCamera(640, 480, 30)
        robot = _FakeSO101Follower({"top": top_cam, "wrist": wrist_cam})
        teleop = _FakeSO101Leader()
        return robot, teleop, astra_backend

    def test_calibration_mismatch_aborts_without_prompt_or_configure(self):
        robot, teleop, _ = self._make_pair()
        robot.bus._calibrated = False

        with patch("builtins.input", side_effect=AssertionError("자동/대화형 Enter가 호출되면 안 됩니다")):
            with self.assertRaisesRegex(RuntimeError, "보정 파일.*Enter.*by-id"):
                rr.connect_device_safely(robot, "팔로워")

        self.assertFalse(robot.configured)
        self.assertFalse(robot.is_connected)
        self.assertEqual(robot.bus.disconnect_disable_torque, [False])

        # 리더도 동일하게 차단
        teleop.bus._calibrated = False
        with self.assertRaisesRegex(RuntimeError, "보정 파일"):
            rr.connect_device_safely(teleop, "리더")
        self.assertFalse(teleop.configured)

    def test_preflight_checks_cameras_fresh_frames(self):
        from real.astra_camera import AstraCamera, AstraCameraConfig

        ok_cams = {
            "top": AstraCamera(
                AstraCameraConfig(width=640, height=480, fps=30, warmup_frames=1),
                backend_factory=lambda name, c: _FakeAstraBackend(640, 480, interval_s=0.002),
            ),
            "wrist": _FakeWristCamera(640, 480, 30),
        }
        self.assertEqual(rr.check_cameras_fresh(ok_cams), [])

        bad_cams = {
            "top": AstraCamera(
                AstraCameraConfig(width=640, height=480, fps=30, warmup_frames=1),
                backend_factory=lambda name, c: _FakeAstraBackend(640, 480, interval_s=0.002),
            ),
            "wrist": _FakeWristCamera(640, 480, 30, stale=True),
        }
        probs = rr.check_cameras_fresh(bad_cams, timeout_ms=100)
        self.assertTrue(any("wrist" in p for p in probs))

    def test_record_resume_filter_and_check_roundtrip(self):
        from lerobot.datasets import LeRobotDataset

        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp) / "roll_raw"
            succ_root = Path(tmp) / "roll_success"
            trials = rr.build_train_schedule()[:4]

            # 세션 1:
            # trial 1 -> 버리기(3) -> 실패(2, 1=제자리 복귀) -> 성공(1)
            # trial 2 -> 성공(1)
            # trial 3 -> q(중단)
            robot1, teleop1, _ = self._make_pair()
            answers1 = iter(["", "3", "", "2", "1", "", "1", "", "1", "q"])
            s1 = rr.record_roll_session(
                root=raw_root,
                repo_id="local/test_roll_raw",
                robot=robot1,
                teleop=teleop1,
                trials=trials,
                episode_time_s=0.25,
                resume=False,
                streaming_encoding=False,
                input_fn=lambda _prompt: next(answers1),
            )
            self.assertEqual(s1["saved_success"], 2)
            self.assertEqual(s1["saved_failure"], 1)
            self.assertEqual(s1["discarded"], 1)
            self.assertEqual(s1["total_episodes"], 3)
            self.assertEqual(robot1.bus.disconnect_disable_torque, [False])

            # 세션 2 (--resume): trial 1, 2는 건너뛰고 trial 3부터 시작
            # trial 3 -> 실패(2, 4=시간 초과) -> 성공(1)
            # trial 4 -> q(중단)
            robot2, teleop2, _ = self._make_pair()
            answers2 = iter(["", "2", "4", "", "1", "q"])
            s2 = rr.record_roll_session(
                root=raw_root,
                repo_id="local/test_roll_raw",
                robot=robot2,
                teleop=teleop2,
                trials=trials,
                episode_time_s=0.25,
                resume=True,
                streaming_encoding=False,
                input_fn=lambda _prompt: next(answers2),
            )
            self.assertEqual(s2["saved_success"], 1)
            self.assertEqual(s2["saved_failure"], 1)
            self.assertEqual(s2["total_episodes"], 5)

            # 원본 데이터셋 다시 읽어 형식 검증
            ds = LeRobotDataset("local/test_roll_raw", root=raw_root)
            self.assertEqual(ds.meta.total_episodes, 5)
            self.assertEqual(ds.meta.fps, 30)
            self.assertGreater(len(ds), 10)
            sample = ds[0]
            self.assertEqual(tuple(sample["action"].shape), (6,))
            self.assertEqual(tuple(sample["observation.state"].shape), (6,))
            self.assertIn("observation.images.top", sample)
            self.assertIn("observation.images.wrist", sample)
            self.assertEqual(tuple(sample["observation.images.top"].shape), (3, 480, 640))
            self.assertEqual(tuple(sample["observation.images.wrist"].shape), (3, 480, 640))
            self.assertEqual(sample["task"], rr.ROLL_TASK)

            # labels.csv 검증
            labels = rr.read_labels(raw_root)
            self.assertEqual(len(labels), 5)
            self.assertEqual(
                [(int(r["episode_index"]), int(r["trial_id"]), r["outcome"], r["failure_type"]) for r in labels],
                [
                    (0, 1, "failure", "return_to_start"),
                    (1, 1, "success", ""),
                    (2, 2, "success", ""),
                    (3, 3, "failure", "timeout"),
                    (4, 3, "success", ""),
                ],
            )

            # 성공만 모은 학습용 묶음 생성 (원본 유지)
            filt = rr.filter_success_dataset(
                root=raw_root,
                repo_id="local/test_roll_raw",
                out_root=succ_root,
                out_repo_id="local/test_roll_success",
            )
            self.assertEqual(filt["source_episodes"], 5)
            self.assertEqual(filt["kept_success"], 3)
            self.assertEqual(filt["dropped_failure"], 2)

            # 원본은 그대로 5개 유지
            ds_raw_after = LeRobotDataset("local/test_roll_raw", root=raw_root)
            self.assertEqual(ds_raw_after.meta.total_episodes, 5)

            # 학습용 묶음은 성공 3개만
            ds_succ = LeRobotDataset("local/test_roll_success", root=succ_root)
            self.assertEqual(ds_succ.meta.total_episodes, 3)
            succ_labels = rr.read_labels(succ_root)
            self.assertEqual(len(succ_labels), 3)
            self.assertTrue(all(r["outcome"] == "success" for r in succ_labels))
            self.assertEqual([int(r["episode_index"]) for r in succ_labels], [0, 1, 2])
            self.assertEqual([int(r["trial_id"]) for r in succ_labels], [1, 2, 3])

            # 실패 0건인 데이터셋에서도 filter-success가 정상 동작해야 한다
            succ_copy_root = Path(tmp) / "roll_success_copy"
            filt2 = rr.filter_success_dataset(
                root=succ_root,
                repo_id="local/test_roll_success",
                out_root=succ_copy_root,
                out_repo_id="local/test_roll_success_copy",
            )
            self.assertEqual(filt2["kept_success"], 3)
            self.assertEqual(filt2["dropped_failure"], 0)
            self.assertEqual(LeRobotDataset("local/test_roll_success_copy", root=succ_copy_root).meta.total_episodes, 3)

            # 데이터 점검 명령 검증 (CLI 서브커맨드 + JSON 저장 포함)
            report_json = Path(tmp) / "check.json"
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc_check = rr.main(
                    [
                        "check",
                        "--root",
                        str(raw_root),
                        "--repo-id",
                        "local/test_roll_raw",
                        "--samples",
                        "3",
                        "--out",
                        str(report_json),
                    ]
                )
            self.assertEqual(rc_check, 0)
            self.assertTrue(report_json.is_file())
            self.assertIn("데이터셋 점검", buf.getvalue())

            report = rr.inspect_recorded_dataset(root=raw_root, repo_id="local/test_roll_raw", samples_per_episode=3)
            self.assertEqual(report["total_episodes"], 5)
            self.assertEqual(report["action_dim"], 6)
            self.assertEqual(report["state_dim"], 6)
            self.assertEqual(report["total_gaps"], 0)
            self.assertEqual(report["total_non_monotonic"], 0)
            self.assertEqual(report["labels"]["success"], 3)
            self.assertEqual(report["labels"]["failure"], 2)
            self.assertIn("observation.images.top", report["cameras"])
            self.assertIn("observation.images.wrist", report["cameras"])
            self.assertGreater(report["cameras"]["observation.images.top"]["sharpness_mean"], 20.0)

            # CLI filter-success 서브커맨드 검증
            cli_succ_root = Path(tmp) / "roll_success_cli"
            buf2 = StringIO()
            with patch("sys.stdout", buf2):
                rc_filt = rr.main(
                    [
                        "filter-success",
                        "--root",
                        str(raw_root),
                        "--repo-id",
                        "local/test_roll_raw",
                        "--out-root",
                        str(cli_succ_root),
                        "--out-repo-id",
                        "local/test_roll_success_cli",
                    ]
                )
            self.assertEqual(rc_filt, 0)
            self.assertEqual(
                LeRobotDataset("local/test_roll_success_cli", root=cli_succ_root).meta.total_episodes,
                3,
            )

    def test_streaming_encoding_records_valid_episode(self):
        from lerobot.datasets import LeRobotDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "roll_stream"
            robot, teleop, _ = self._make_pair()
            answers = iter(["", "1", "q"])
            res = rr.record_roll_session(
                root=root,
                repo_id="local/test_roll_stream",
                robot=robot,
                teleop=teleop,
                trials=rr.build_train_schedule()[:2],
                episode_time_s=0.25,
                resume=False,
                streaming_encoding=True,
                input_fn=lambda _p: next(answers),
            )
            self.assertEqual(res["saved_success"], 1)
            ds = LeRobotDataset("local/test_roll_stream", root=root)
            self.assertEqual(ds.meta.total_episodes, 1)
            self.assertEqual(ds[0]["task"], rr.ROLL_TASK)


if __name__ == "__main__":
    unittest.main()
