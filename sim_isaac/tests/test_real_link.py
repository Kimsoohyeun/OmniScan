"""Jetson-노트북 네트워크 연결(sim_isaac/real/link.py) 단위 테스트.

실물 장비(/dev/tty*, /dev/video*) 없이 기존 테스트의 가짜 카메라(FakeBackend)와
가짜 시리얼(FakeArduinoSerial)로 로컬·원격 일치성, 무손실 전송, 안전 정지,
재연결 정책, 인증·프로토콜 방어를 검증한다. 모든 서버는 임시 포트(port=0)를 쓴다.
"""
from __future__ import annotations

import ast
import io
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
import warnings

import numpy as np

SIM_ISAAC = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (SIM_ISAAC, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from real import cameras as rc
from real import link as rl
from real import motion as rm
from test_real_cameras import FakeBackend
from test_real_motion import FakeArduinoSerial, _fast_config


def _wait_until(pred, timeout_s: float = 2.0, step_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step_s)
    return bool(pred())


def _sample_cam_cfg() -> dict:
    return {
        "max_open": 2,
        "default_timeout_s": 0.2,
        "default_retry_open": 0,
        "cameras": {
            "top": {
                "kind": "astra",
                "resolution": [60, 40],
                "mono": False,
                "keep_open": True,
                "warmup_frames": 0,
                "flush_frames": 0,
                "pose": {"eye": [0, 60, 600], "target": [0, 60, 0], "up": [0, 1, 0]},
                "hfov": 58.0,
            },
            "wrist": {
                "kind": "uvc",
                "device": "/dev/v4l/by-path/pci-0-video-index0",
                "resolution": [80, 60],
                "mono": True,
                "keep_open": False,
                "warmup_frames": 0,
                "flush_frames": 0,
            },
            "stuck": {
                "kind": "uvc",
                "device": "/dev/v4l/by-path/pci-9-video-index0",
                "resolution": [64, 48],
                "keep_open": False,
                "warmup_frames": 0,
                "flush_frames": 0,
                "timeout_s": 0.08,
                "retry_open": 0,
            },
        },
    }


def _make_camera_manager() -> tuple[rc.CameraManager, dict[str, FakeBackend]]:
    def top_frame(idx: int, depth: bool) -> rc.RawFrame:
        rgb = np.zeros((40, 60, 3), dtype=np.uint8)
        rgb[:, :, 0] = 15
        rgb[:, :, 1] = 120
        rgb[:, :, 2] = 240
        rgb[0, 0, 0] = idx % 256
        d = None
        if depth:
            d = np.full((40, 60), 0.72, dtype=np.float32)
            d[0, 0] = np.nan
            d[0, 1] = 0.0
        return rc.RawFrame(rgb=rgb, depth=d, timestamp=1700000100.0 + idx, color_order="RGB", sync_diff_ms=4.5)

    bks = {
        "top": FakeBackend(res=(60, 40), with_depth=True, frame_fn=top_frame),
        "wrist": FakeBackend(res=(80, 60), color_order="GRAY", mono_2d=True),
        "stuck": FakeBackend(res=(64, 48), hang_opens={1}, hang_s=1.2),
    }
    return rc.CameraManager(_sample_cam_cfg(), backends=bks), bks


def _make_motion_controller(*, steps_per_poll: int = 300, home_sensor_pos: int | None = 300) -> tuple[rm.MotionController, FakeArduinoSerial]:
    belt = rm.BeltCalibration(
        default_command=50,
        forward={50: rm.BeltSpeedPoint(100.0, 0.0)},
        reverse={50: rm.BeltSpeedPoint(100.0, 0.0)},
    )
    cfg = _fast_config(belt=belt)
    fake = FakeArduinoSerial(steps_per_rev=4096, steps_per_poll=steps_per_poll, home_sensor_pos=home_sensor_pos)
    ctrl = rm.MotionController(cfg, serial_conn=fake, enable_heartbeat=False)
    ctrl.connect()
    return ctrl, fake


class _DropAfterForwardProxy:
    """클라이언트 요청을 서버로 전달한 뒤 서버 응답을 막고 연결을 끊는 테스트 프록시."""

    def __init__(self, target_host: str, target_port: int, *, drop_op: str | None = None, delay_op: str | None = None, delay_s: float = 0.0) -> None:
        self.target = (target_host, target_port)
        self.drop_op = drop_op
        self.delay_op = delay_op
        self.delay_s = delay_s
        self.dropped_once = False
        self.delayed_once = False
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(8)
        self._srv.settimeout(0.1)
        self.port = self._srv.getsockname()[1]
        self._conns: list[socket.socket] = []
        self._t = threading.Thread(target=self._accept, daemon=True)
        self._t.start()

    def close(self) -> None:
        self._stop.set()
        rl._close_quiet(self._srv)
        for c in list(self._conns):
            rl._close_quiet(c)
        self._t.join(timeout=1.5)

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                c, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self._conns.append(c)
            threading.Thread(target=self._bridge, args=(c,), daemon=True).start()

    def _bridge(self, cli: socket.socket) -> None:
        srv = socket.create_connection(self.target, timeout=2.0)
        self._conns.append(srv)
        drop_flag = threading.Event()
        delay_req = threading.Event()

        def s2c() -> None:
            try:
                while not self._stop.is_set():
                    hdr, blobs = rl.recv_frame(srv)
                    if drop_flag.is_set():
                        rl._close_quiet(cli)
                        rl._close_quiet(srv)
                        return
                    if delay_req.is_set():
                        delay_req.clear()
                        time.sleep(self.delay_s)
                    rl.send_frame(cli, hdr, list(blobs.items()) if blobs else None)
            except Exception:
                rl._close_quiet(cli)

        t = threading.Thread(target=s2c, daemon=True)
        t.start()
        try:
            while not self._stop.is_set():
                hdr, blobs = rl.recv_frame(cli)
                op = hdr.get("op")
                if self.drop_op and op == self.drop_op and not self.dropped_once:
                    self.dropped_once = True
                    drop_flag.set()
                    rl.send_frame(srv, hdr, list(blobs.items()) if blobs else None)
                    time.sleep(0.05)  # 서버가 명령을 실행할 시간 확보 후 응답 없이 끊음
                    rl._close_quiet(cli)
                    rl._close_quiet(srv)
                    return
                if self.delay_op and op == self.delay_op and not self.delayed_once:
                    self.delayed_once = True
                    delay_req.set()
                rl.send_frame(srv, hdr, list(blobs.items()) if blobs else None)
        except Exception:
            rl._close_quiet(srv)


class RealLinkTest(unittest.TestCase):
    def setUp(self) -> None:
        warnings.simplefilter("ignore", UserWarning)

    def test_no_pickle_used_in_link_module(self) -> None:
        src = (SIM_ISAAC / "real" / "link.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("pickle", imported)
        self.assertNotIn("shelve", imported)

    def _assert_camera_parity(self, cams, bks: dict[str, FakeBackend]) -> None:
        self.assertEqual(cams.camera_names, ["top", "wrist", "stuck"])

        shot = cams.shoot("top", depth=True)
        self.assertEqual(shot["rgb"].shape, (40, 60, 3))
        self.assertEqual(shot["rgb"].dtype, np.uint8)
        self.assertEqual(tuple(shot["rgb"][10, 10]), (15, 120, 240))
        self.assertEqual(shot["depth"].shape, (40, 60))
        self.assertEqual(shot["depth"].dtype, np.float32)
        self.assertAlmostEqual(float(shot["depth"][10, 10]), 0.72, places=5)
        self.assertTrue(np.isnan(shot["depth"][0, 0]))
        self.assertTrue(np.isnan(shot["depth"][0, 1]))
        self.assertEqual(shot["res"], (60, 40))
        self.assertIsInstance(shot["res"], tuple)
        self.assertAlmostEqual(shot["hfov"], 58.0)
        self.assertAlmostEqual(shot["sync_diff_ms"], 4.5)
        self.assertFalse(shot["rectified"])

        resized = cams.shoot("top", depth=True, res=(30, 20))
        self.assertEqual(resized["rgb"].shape, (20, 30, 3))
        self.assertEqual(resized["depth"].shape, (20, 30))
        self.assertEqual(resized["res"], (30, 20))

        wrist = cams.shoot("wrist")
        self.assertEqual(wrist["rgb"].shape, (60, 80, 3))
        self.assertNotIn("depth", wrist)

        model = cams.camera_model("top")
        self.assertIsInstance(model["eye"], np.ndarray)
        self.assertIsInstance(model["look"], np.ndarray)
        self.assertIsInstance(model["up"], np.ndarray)
        self.assertEqual(model["res"], [60, 40])
        self.assertAlmostEqual(model["hfov"], 58.0)

        # 예외 종류 일치
        with self.assertRaises(rc.CameraConfigError):
            cams.shoot("unknown_cam")
        with self.assertRaises(rc.CameraConfigError):
            cams.camera_model("unknown_cam")
        with self.assertRaises(rc.CameraError):
            cams.shoot("wrist", depth=True)
        with self.assertRaises(rc.CameraTimeoutError):
            cams.shoot("stuck")

        cams.close_all()
        self.assertFalse(bks["top"].is_open)

    def test_camera_local_and_remote_parity(self) -> None:
        local_mgr, local_bks = _make_camera_manager()
        try:
            self._assert_camera_parity(local_mgr, local_bks)
        finally:
            local_bks["stuck"].unhang.set()
            local_mgr.close_all()

        srv_mgr, srv_bks = _make_camera_manager()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=srv_mgr) as srv:
                host, port = srv.address
                with rl.RemoteCameras(host, port, timeout_s=2.0) as remote:
                    self._assert_camera_parity(remote, srv_bks)
        finally:
            srv_bks["stuck"].unhang.set()
            srv_mgr.close_all()

    def _assert_motion_parity(self, m, fake: FakeArduinoSerial) -> None:
        st0 = m.status()
        self.assertIsInstance(st0, rm.MotionStatus)
        self.assertEqual(st0.belt_cmd, 0)
        self.assertFalse(st0.homed)

        self.assertEqual(m.belt_run(1), 50)
        self.assertEqual(fake.belt_target, 50)
        m.belt_stop()
        self.assertEqual(fake.belt_target, 0)

        with self.assertRaises(ValueError):
            m.belt_run(0)
        with self.assertRaises(rm.CalibrationError):
            m.belt_move(10.0, speed_cmd=70)
        with self.assertRaises(ValueError):
            m.belt_move(float("nan"))

        est0 = m.belt_move(0.0)
        self.assertIsInstance(est0, rm.BeltMoveEstimate)
        self.assertEqual(est0.estimated_mm, 0.0)

        est = m.belt_move(5.0)
        self.assertIsInstance(est, rm.BeltMoveEstimate)
        self.assertEqual(est.direction, 1)
        self.assertEqual(est.command_pct, 50)
        self.assertEqual(fake.belt_target, 0)

        # 홈 전 절대 각도 이동은 NotHomedError
        with self.assertRaises(rm.NotHomedError):
            m.turn_to(30.0)
        with self.assertRaises(rm.NotHomedError):
            m.turn_start(30.0)

        st_home = m.home()
        self.assertIsInstance(st_home, rm.MotionStatus)
        self.assertTrue(st_home.homed)
        self.assertEqual(st_home.tt_pos, 0)

        delta = m.turn_start(90.0)
        self.assertEqual(delta, 1024)
        self.assertTrue(m.turning())
        with self.assertRaises(rm.DeviceCommandError) as busy_ctx:
            m.turn_start(180.0)
        self.assertEqual(busy_ctx.exception.code, "TT_BUSY")
        while m.turning():
            pass
        self.assertEqual(m.status().tt_pos, 1024)

        st_turn = m.turn_to(180.0)
        self.assertEqual(st_turn.tt_pos, 2048)
        self.assertAlmostEqual(st_turn.tt_deg, 180.0, places=3)

        # 턴테이블 도는 중 belt_stop은 턴테이블을 방해하지 않고, stop_all은 중단시킨다
        fake.steps_per_poll = 0
        err_box: list[Exception] = []

        def run_turn() -> None:
            try:
                m.turn_to(270.0)
            except Exception as exc:  # noqa: BLE001
                err_box.append(exc)

        t = threading.Thread(target=run_turn)
        t.start()
        self.assertTrue(_wait_until(lambda: fake.tt_state == "MOVING"))
        m.belt_run(1)
        m.belt_stop()
        self.assertEqual(fake.belt_target, 0)
        self.assertEqual(fake.tt_state, "MOVING")
        m.stop_all()
        t.join(timeout=2.0)
        self.assertEqual(len(err_box), 1)
        self.assertIsInstance(err_box[0], rm.MotionStoppedError)

    def test_motion_local_and_remote_parity(self) -> None:
        local_ctrl, local_fake = _make_motion_controller()
        try:
            self._assert_motion_parity(local_ctrl, local_fake)
        finally:
            local_ctrl.close()

        srv_ctrl, srv_fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=srv_ctrl, motion_lease_s=1.0) as srv:
                host, port = srv.address
                with rl.RemoteMotion(host, port, timeout_s=2.0, heartbeat_interval_s=0.1) as remote:
                    self._assert_motion_parity(remote, srv_fake)
        finally:
            srv_ctrl.close()

        # HomingError 일치 검증 (센서 없음)
        for is_remote in (False, True):
            ctrl, _ = _make_motion_controller(home_sensor_pos=None)
            try:
                if not is_remote:
                    with self.assertRaises(rm.HomingError):
                        ctrl.home()
                else:
                    with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=ctrl) as srv:
                        with rl.RemoteMotion(*srv.address, timeout_s=2.0) as remote:
                            with self.assertRaises(rm.HomingError):
                                remote.home()
            finally:
                ctrl.close()

    def test_5mp_rgb_and_nan_depth_bit_exact(self) -> None:
        rng = np.random.default_rng(2026)
        rgb_5mp = rng.integers(0, 256, size=(1944, 2592, 3), dtype=np.uint8)
        rgb_640 = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
        depth_640 = rng.uniform(0.3, 1.5, size=(480, 640)).astype(np.float32)
        # 다양한 위치에 NaN(특수 payload NaN 포함) 배치
        depth_640[0, 0] = np.nan
        depth_640[123, 456] = np.nan
        depth_640[479, 639] = np.nan
        depth_bits = depth_640.view(np.uint32).copy()

        cfg = {
            "cameras": {
                "inspect": {"kind": "uvc", "device": "/dev/v4l/by-path/p1", "resolution": [2592, 1944], "keep_open": True},
                "top": {"kind": "astra", "resolution": [640, 480], "keep_open": True},
            }
        }
        bks = {
            "inspect": FakeBackend(res=(2592, 1944), frame_fn=lambda i, d: rc.RawFrame(rgb=rgb_5mp.copy(), color_order="RGB")),
            "top": FakeBackend(res=(640, 480), with_depth=True, frame_fn=lambda i, d: rc.RawFrame(rgb=rgb_640.copy(), depth=depth_640.copy() if d else None, color_order="RGB")),
        }
        with rc.CameraManager(cfg, backends=bks) as mgr:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=mgr) as srv:
                with rl.RemoteCameras(*srv.address, timeout_s=5.0) as remote:
                    s5 = remote.shoot("inspect")
                    self.assertEqual(s5["rgb"].shape, (1944, 2592, 3))
                    self.assertTrue(np.array_equal(s5["rgb"], rgb_5mp))

                    st = remote.shoot("top", depth=True)
                    self.assertTrue(np.array_equal(st["rgb"], rgb_640))
                    self.assertEqual(st["depth"].dtype, np.float32)
                    self.assertTrue(np.array_equal(st["depth"].view(np.uint32), depth_bits))

    def test_belt_stop_arrives_within_200ms_during_3s_5mp_capture(self) -> None:
        rgb_5mp = np.full((1944, 2592, 3), 42, dtype=np.uint8)
        shot_started = threading.Event()

        def slow_5mp(idx: int, depth: bool) -> rc.RawFrame:
            shot_started.set()
            time.sleep(3.0)
            return rc.RawFrame(rgb=rgb_5mp.copy(), color_order="RGB")

        cam_cfg = {
            "default_timeout_s": 5.0,
            "cameras": {"inspect": {"kind": "uvc", "device": "/dev/v4l/by-path/p1", "resolution": [2592, 1944], "keep_open": True, "timeout_s": 5.0}},
        }
        cam_mgr = rc.CameraManager(cam_cfg, backends={"inspect": FakeBackend(res=(2592, 1944), frame_fn=slow_5mp)})
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=cam_mgr, motion=mot_ctrl) as srv:
                host, port = srv.address
                with rl.RemoteCameras(host, port, timeout_s=6.0) as remote_cams, rl.RemoteMotion(host, port, timeout_s=2.0) as remote_mot:
                    remote_mot.belt_run(1)
                    self.assertEqual(fake.belt_target, 50)

                    shot_box: list[object] = []

                    def do_shot() -> None:
                        try:
                            shot_box.append(remote_cams.shoot("inspect"))
                        except Exception as exc:  # noqa: BLE001
                            shot_box.append(exc)

                    t = threading.Thread(target=do_shot)
                    t.start()
                    self.assertTrue(shot_started.wait(timeout=2.0))

                    t0 = time.monotonic()
                    remote_mot.belt_stop()
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 0.2, f"5MP 촬영 중 belt_stop이 너무 늦었습니다: {elapsed:.3f}s")
                    self.assertEqual(fake.belt_target, 0)
                    self.assertTrue(t.is_alive())  # 5MP 촬영은 아직 진행 중

                    t.join(timeout=6.0)
                    self.assertEqual(len(shot_box), 1)
                    self.assertIsInstance(shot_box[0], dict)
                    self.assertEqual(shot_box[0]["res"], (2592, 1944))
        finally:
            cam_mgr.close_all()
            mot_ctrl.close()

    def test_killed_client_process_stops_belt_within_lease(self) -> None:
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl, motion_lease_s=0.5) as srv:
                host, port = srv.address
                code = (
                    f"import sys, time; sys.path.insert(0, {str(SIM_ISAAC)!r}); "
                    "from real.link import RemoteMotion; "
                    f"m = RemoteMotion({host!r}, {port}, heartbeat_interval_s=0.05); "
                    "m.connect(); m.belt_run(1); print('READY', flush=True); "
                    "time.sleep(30)"
                )
                proc = subprocess.Popen(
                    [sys.executable, "-c", code],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    assert proc.stdout is not None
                    line = proc.stdout.readline().strip()
                    self.assertEqual(line, "READY")
                    self.assertEqual(fake.belt_target, 50)
                    proc.kill()
                    proc.wait(timeout=3.0)
                    stopped = _wait_until(lambda: fake.belt_target == 0, timeout_s=1.5)
                    self.assertTrue(stopped, "클라이언트 강제 종료 후 벨트가 정지하지 않았습니다.")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=3.0)
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()
        finally:
            mot_ctrl.close()

    def test_heartbeat_loss_with_open_socket_stops_belt_and_releases_owner(self) -> None:
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl, motion_lease_s=0.6) as srv:
                host, port = srv.address
                c1 = rl.RemoteMotion(host, port, timeout_s=1.5, heartbeat_interval_s=0.05)
                try:
                    c1.connect()
                    c1.belt_run(1)
                    # 하트비트가 살아있는 동안(0.75s > lease 0.6s)에는 벨트가 계속 돈다
                    time.sleep(0.75)
                    self.assertEqual(fake.belt_target, 50)

                    # 두 번째 조종자는 점유 중이라 거절된다
                    with self.assertRaises(rl.MotionBusyError):
                        with rl.RemoteMotion(host, port, timeout_s=1.5):
                            pass

                    # 소켓은 닫지 않고 신호만 끊으면 감시 시간 안에 벨트가 서고 점유가 풀린다
                    c1.pause_heartbeat()
                    self.assertTrue(_wait_until(lambda: fake.belt_target == 0, timeout_s=1.8))

                    with rl.RemoteMotion(host, port, timeout_s=1.5) as c2:
                        self.assertEqual(c2.status().belt_cmd, 0)
                finally:
                    c1.close()
        finally:
            mot_ctrl.close()

    def test_late_response_after_timeout_is_discarded_for_camera_and_motion(self) -> None:
        # 1) 카메라: 1차 요청은 0.35s 걸려 값 10 반환 -> 타임아웃 0.1s로 버림 -> 2차 요청은 반드시 새 촬영 20 반환
        call_no = [0]

        def delayed_first(idx: int, depth: bool) -> rc.RawFrame:
            call_no[0] += 1
            n = call_no[0]
            if n == 1:
                time.sleep(0.35)
                val = 10
            else:
                val = 20
            return rc.RawFrame(rgb=np.full((24, 32, 3), val, dtype=np.uint8), timestamp=float(n), color_order="RGB")

        cam_cfg = {"default_timeout_s": 2.0, "cameras": {"top": {"kind": "uvc", "device": "/dev/v4l/by-path/p1", "resolution": [32, 24], "keep_open": True}}}
        cam_mgr = rc.CameraManager(cam_cfg, backends={"top": FakeBackend(res=(32, 24), frame_fn=delayed_first)})
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=cam_mgr) as srv:
                host, port = srv.address
                remote = rl.RemoteCameras(host, port, timeout_s=0.10)
                try:
                    with self.assertRaises(rc.CameraTimeoutError):
                        remote.shoot("top")
                    # 타임아웃된 연결은 버렸으므로, 새 타임아웃으로 요청하면 반드시 2차 촬영(값 20)이 온다
                    remote._timeout_s = 2.0
                    shot2 = remote.shoot("top")
                    self.assertEqual(int(shot2["rgb"][0, 0, 0]), 20)
                    self.assertAlmostEqual(shot2["timestamp"], 2.0)
                finally:
                    remote.close()
        finally:
            cam_mgr.close_all()

        # 2) 모션: 프록시로 1차 status 응답을 지연 -> 타임아웃 뒤 새 연결로 최신 status 수신
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl, motion_lease_s=1.0) as srv:
                proxy = _DropAfterForwardProxy(*srv.address, delay_op="status", delay_s=0.35)
                try:
                    remote = rl.RemoteMotion("127.0.0.1", proxy.port, timeout_s=0.10, enable_heartbeat=False)
                    try:
                        with self.assertRaises(rm.MotionTimeoutError):
                            remote.status()
                        fake.tt_pos = 777
                        remote._timeout_s = 2.0
                        st = remote.status()
                        self.assertEqual(st.tt_pos, 777)
                    finally:
                        remote.close()
                finally:
                    proxy.close()
        finally:
            mot_ctrl.close()

    def test_motion_commands_are_never_retried_after_disconnect(self) -> None:
        # 1) belt_run 응답 전 연결 끊김 -> 자동 재전송 금지 (BELT 명령 1회만), 이후 status 재연결 OK
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl, motion_lease_s=1.0) as srv:
                proxy = _DropAfterForwardProxy(*srv.address, drop_op="belt_run")
                try:
                    with rl.RemoteMotion("127.0.0.1", proxy.port, timeout_s=1.0, enable_heartbeat=False) as remote:
                        with self.assertRaises(rm.MotionError):
                            remote.belt_run(1)
                        # 끊긴 뒤 status로 재연결해도 이전 belt_run이 다시 나가지 않는다
                        st = remote.status()
                        self.assertEqual(st.belt_cmd, 0)  # 끊기면서 서버가 정지시킴
                        belt_cmds = [c for _, c in fake.received_commands if c.startswith("BELT ")]
                        self.assertEqual(len(belt_cmds), 1)
                finally:
                    proxy.close()
        finally:
            mot_ctrl.close()

        # 2) turn_start 응답 전 연결 끊김 -> TREL 1회만 전송
        mot_ctrl2, fake2 = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl2, motion_lease_s=1.0) as srv:
                proxy = _DropAfterForwardProxy(*srv.address, drop_op="turn_start")
                try:
                    with rl.RemoteMotion("127.0.0.1", proxy.port, timeout_s=1.0, enable_heartbeat=False) as remote:
                        remote.home()
                        with self.assertRaises(rm.MotionError):
                            remote.turn_start(90.0)
                        remote.status()
                        trel_cmds = [c for _, c in fake2.received_commands if c.startswith("TREL ")]
                        self.assertEqual(len(trel_cmds), 1)
                finally:
                    proxy.close()
        finally:
            mot_ctrl2.close()

    def test_shot_is_captured_after_request_arrives(self) -> None:
        capture_times: list[float] = []

        def live_frame(idx: int, depth: bool) -> rc.RawFrame:
            now = time.time()
            capture_times.append(now)
            return rc.RawFrame(rgb=np.full((24, 32, 3), idx % 256, dtype=np.uint8), timestamp=now, color_order="RGB")

        cfg = {"cameras": {"top": {"kind": "uvc", "device": "/dev/v4l/by-path/p1", "resolution": [32, 24], "keep_open": True}}}
        with rc.CameraManager(cfg, backends={"top": FakeBackend(res=(32, 24), frame_fn=live_frame)}) as mgr:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=mgr) as srv:
                time.sleep(0.05)
                self.assertEqual(capture_times, [])  # 요청 전에는 미리 찍지 않음
                with rl.RemoteCameras(*srv.address, timeout_s=2.0) as remote:
                    for expected_idx in range(3):
                        t_before = time.time()
                        shot = remote.shoot("top")
                        self.assertGreaterEqual(shot["timestamp"], t_before - 0.005)
                        self.assertEqual(int(shot["rgb"][0, 0, 0]), expected_idx)

    def test_read_and_stop_retry_after_disconnect(self) -> None:
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl, motion_lease_s=1.0) as srv:
                proxy_st = _DropAfterForwardProxy(*srv.address, drop_op="status")
                try:
                    with rl.RemoteMotion("127.0.0.1", proxy_st.port, timeout_s=1.0, enable_heartbeat=False) as remote:
                        st = remote.status()  # 첫 시도 끊김 -> 자동 재연결 후 성공
                        self.assertEqual(st.belt_cmd, 0)
                        self.assertTrue(proxy_st.dropped_once)
                finally:
                    proxy_st.close()

                proxy_stop = _DropAfterForwardProxy(*srv.address, drop_op="belt_stop")
                try:
                    with rl.RemoteMotion("127.0.0.1", proxy_stop.port, timeout_s=1.0, enable_heartbeat=False) as remote:
                        remote.belt_run(1)
                        # 첫 시도에서 끊겨도 다시 이어 세운다. 언제 섰는지 알 수 없으므로 조용히 성공하지 않는다
                        with self.assertRaises(rm.MotionStoppedError):
                            remote.belt_stop()
                        self.assertEqual(fake.belt_target, 0)
                        self.assertTrue(proxy_stop.dropped_once)
                finally:
                    proxy_stop.close()
        finally:
            mot_ctrl.close()

    def test_slow_link_and_mid_frame_stall_deliver_whole_image(self) -> None:
        """영상 한 장이 1초 넘게 걸리고 도중에 0.5초 멈춰도 앞부분을 잃지 않는다."""
        image = np.random.default_rng(1).integers(0, 255, (1944, 2592, 3), dtype=np.uint8)

        class BigCamera:
            camera_names, open_cameras = ["inspect"], []

            def shoot(self, name, **_):
                return dict(rgb=image, timestamp=0.0, hfov=60.0, rectified=True, warnings=[], res=(2592, 1944))

        def pump(src: socket.socket, dst: socket.socket, slow: bool) -> None:
            sent = 0
            try:
                while data := src.recv(65536):
                    dst.sendall(data)
                    if slow:
                        time.sleep(0.5 if sent < 5_000_000 <= sent + len(data) else len(data) / 20e6)
                    sent += len(data)
            except OSError:
                pass
            rl._close_quiet(src)
            rl._close_quiet(dst)

        with rl.JetsonLinkServer(port=0, cameras=BigCamera()) as srv, socket.create_server(("127.0.0.1", 0)) as relay:
            relay.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)

            def bridge() -> None:
                near, _ = relay.accept()
                far = socket.create_connection(srv.address)
                far.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
                threading.Thread(target=pump, args=(near, far, False), daemon=True).start()
                pump(far, near, True)

            threading.Thread(target=bridge, daemon=True).start()
            with rl.RemoteCameras("127.0.0.1", relay.getsockname()[1]) as remote:
                start = time.monotonic()
                shot = remote.shoot("inspect")
                self.assertGreater(time.monotonic() - start, 1.0)
            np.testing.assert_array_equal(shot["rgb"], image)

    def test_command_after_lease_expired_is_rejected(self) -> None:
        """감시 시간이 끝나 세우는 사이에 도착한 켜기 명령을 실행하지 않는다."""
        mot_ctrl, fake = _make_motion_controller()
        real_stop, stopping = mot_ctrl.stop_all, threading.Event()

        def slow_stop() -> None:
            real_stop()
            stopping.set()
            time.sleep(0.4)

        mot_ctrl.stop_all = slow_stop  # type: ignore[method-assign]
        try:
            with rl.JetsonLinkServer(port=0, motion=mot_ctrl, motion_lease_s=0.3) as srv:
                remote = rl.RemoteMotion(*srv.address, timeout_s=1.5, heartbeat_interval_s=0.05)
                remote.connect()
                remote.pause_heartbeat()
                self.assertTrue(stopping.wait(2.0))
                with self.assertRaises(rm.MotionError):
                    remote.belt_run(1)
                time.sleep(0.6)
                self.assertEqual(fake.belt_target, 0)
                remote.close()
        finally:
            mot_ctrl.stop_all = real_stop  # type: ignore[method-assign]
            mot_ctrl.close()

    def test_command_already_running_when_lease_expires_is_stopped_again(self) -> None:
        """조종권을 확인받은 명령이 정지보다 늦게 아두이노에 닿아도 다시 세운다."""
        mot_ctrl, fake = _make_motion_controller()
        real_run, entered = mot_ctrl.belt_run, threading.Event()

        def late_run(direction: int, speed_cmd: int | None = None) -> int:
            entered.set()
            time.sleep(0.8)
            return real_run(direction, speed_cmd=speed_cmd)

        mot_ctrl.belt_run = late_run  # type: ignore[method-assign]
        try:
            with rl.JetsonLinkServer(port=0, motion=mot_ctrl, motion_lease_s=0.3) as srv:
                remote = rl.RemoteMotion(*srv.address, timeout_s=3.0, heartbeat_interval_s=0.05)
                remote.connect()
                worker = threading.Thread(target=lambda: self.assertRaises(rm.MotionError, remote.belt_run, 1), daemon=True)
                worker.start()
                self.assertTrue(entered.wait(2.0))
                remote.pause_heartbeat()
                session = srv._motion_owner
                self.assertTrue(_wait_until(lambda: session.running == 0, timeout_s=3.0))
                self.assertTrue(_wait_until(lambda: srv._motion_stopping == 0, timeout_s=3.0))
                self.assertEqual(fake.belt_target, 0)
                worker.join(timeout=2.0)
                remote.close()
        finally:
            mot_ctrl.close()

    def test_belt_stopped_by_lost_link_is_reported(self) -> None:
        mot_ctrl, fake = _make_motion_controller()
        try:
            with rl.JetsonLinkServer(port=0, motion=mot_ctrl, motion_lease_s=0.3) as srv:
                with rl.RemoteMotion(*srv.address, timeout_s=1.5, heartbeat_interval_s=0.05) as remote:
                    remote.belt_run(1)
                    remote.pause_heartbeat()
                    self.assertTrue(_wait_until(lambda: fake.belt_target == 0))
                    remote.resume_heartbeat()
                    with self.assertRaises(rm.MotionStoppedError):
                        remote.belt_stop()
                    remote.belt_run(1)  # 한 번 알린 뒤에는 다시 쓸 수 있다
                    self.assertEqual(fake.belt_target, 50)
                    remote.belt_stop()
                    self.assertEqual(fake.belt_target, 0)
        finally:
            mot_ctrl.close()

    def test_open_remote_reads_example_settings(self) -> None:
        cams, motion = rl.open_remote(SIM_ISAAC / "real" / "link.example.yaml")
        self.assertEqual((cams._timeout_s, motion._timeout_s, motion._hb_s), (30.0, 2.0, 0.25))

    def test_auth_token_required_for_non_loopback_and_wrong_token_rejected(self) -> None:
        mot_ctrl, _ = _make_motion_controller()
        try:
            # 127.0.0.1 외 주소는 토큰 없이 시작 불가
            with self.assertRaises(rl.LinkAuthError):
                rl.JetsonLinkServer(host="0.0.0.0", port=0, motion=mot_ctrl, token=None)

            with tempfile.TemporaryDirectory() as tmp:
                tok_path = Path(tmp) / "secret.token"
                out_buf = io.StringIO()
                code = rl.run_cli(["make-token", "--out", str(tok_path)], stdout=out_buf)
                self.assertEqual(code, 0)
                mode = stat.S_IMODE(os.stat(tok_path).st_mode)
                self.assertEqual(mode, 0o600)
                secret_val = rl.load_token(tok_path)
                # 토큰 값은 CLI 화면에 절대 나오지 않아야 한다
                self.assertNotIn(secret_val, out_buf.getvalue())
                # --force 없으면 덮어쓰기 거절
                with self.assertRaises(FileExistsError):
                    rl.create_token_file(tok_path, force=False)

                with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl, token=secret_val) as srv:
                    host, port = srv.address
                    # 토큰 없음 거절
                    with self.assertRaises(rl.LinkAuthError):
                        with rl.RemoteMotion(host, port, timeout_s=1.0):
                            pass
                    # 틀린 토큰 거절
                    with self.assertRaises(rl.LinkAuthError):
                        with rl.RemoteMotion(host, port, token="wrong-token-0123456789", timeout_s=1.0):
                            pass
                    # 맞는 토큰(파일 경로) 통과
                    with rl.RemoteMotion(host, port, token_file=tok_path, timeout_s=1.0) as remote:
                        self.assertEqual(remote.status().belt_cmd, 0)
        finally:
            mot_ctrl.close()

    def test_corrupted_header_oversized_payload_and_bad_dtype_rejected(self) -> None:
        cam_mgr, _ = _make_camera_manager()
        try:
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=cam_mgr) as srv:
                host, port = srv.address
                # 1) 헤더 길이 0 / 한도 초과 / 깨진 JSON
                for raw in (
                    struct.pack("!I", 0),
                    struct.pack("!I", rl.MAX_HEADER_BYTES + 1),
                    struct.pack("!I", 8) + b"{broken!",
                ):
                    with socket.create_connection((host, port), timeout=1.0) as s:
                        s.settimeout(1.0)
                        rl.recv_frame(s)  # hello
                        s.sendall(raw)
                        try:
                            ans, _ = rl.recv_frame(s)
                            self.assertFalse(ans.get("ok", True))
                            self.assertEqual(ans.get("err"), "LinkProtocolError")
                        except (EOFError, ConnectionResetError, BrokenPipeError):
                            pass

                # 2) 인증 후 잘못된 blobs(크기 초과 / shape 불일치 / 금지 dtype) 거절
                bad_blobs = [
                    [{"key": "x", "dtype": "uint8", "shape": [2048], "nbytes": 2048}],  # 요청에는 배열을 받지 않는다
                    [{"key": "x", "dtype": "uint8", "shape": [10], "nbytes": 99}],      # shape != nbytes
                    [{"key": "x", "dtype": "object", "shape": [4], "nbytes": 32}],      # 금지 dtype
                ]
                for bmeta in bad_blobs:
                    with socket.create_connection((host, port), timeout=1.0) as s:
                        s.settimeout(1.0)
                        rl.recv_frame(s)
                        rl.send_frame(s, {"type": "auth", "role": "camera", "proof": ""})
                        rl.recv_frame(s)
                        rl.send_frame(s, {"id": 1, "op": "camera_names", "args": {}, "blobs": bmeta})
                        ans, _ = rl.recv_frame(s)
                        self.assertFalse(ans.get("ok"))
                        self.assertEqual(ans.get("err"), "LinkProtocolError")
        finally:
            cam_mgr.close_all()

        # 3) 클라이언트 쪽에서도 악성 서버의 과대 크기·금지 dtype 응답 거절
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        port = srv_sock.getsockname()[1]

        def malicious_server() -> None:
            conn, _ = srv_sock.accept()
            try:
                rl.send_frame(conn, {"type": "hello", "proto": rl.PROTO_VER, "nonce": "abc", "auth": False})
                rl.recv_frame(conn)
                rl.send_frame(conn, {"type": "auth_ok", "proto": rl.PROTO_VER, "lease_s": 1.0})
                req, _ = rl.recv_frame(conn)
                rl.send_frame(conn, {"id": req["id"], "ok": True, "result": {}, "blobs": [{"key": "rgb", "dtype": "uint8", "shape": [10000, 10000, 3], "nbytes": 300_000_000}]})
            except OSError:
                pass
            finally:
                rl._close_quiet(conn)
                rl._close_quiet(srv_sock)

        t = threading.Thread(target=malicious_server, daemon=True)
        t.start()
        with rl.RemoteCameras("127.0.0.1", port, timeout_s=1.0, max_payload_bytes=1024) as rc_cli:
            with self.assertRaises(rl.LinkProtocolError):
                rc_cli.shoot("top")
        t.join(timeout=1.5)

    def test_server_shutdown_and_exception_stop_belt(self) -> None:
        # 1) 정상 종료 시 벨트 정지
        mot_ctrl, fake = _make_motion_controller()
        try:
            srv = rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl)
            srv.start()
            with rl.RemoteMotion(*srv.address, timeout_s=1.0) as remote:
                remote.belt_run(1)
                self.assertEqual(fake.belt_target, 50)
                srv.close()
            self.assertEqual(fake.belt_target, 0)
        finally:
            mot_ctrl.close()

        # 2) 서버 컨텍스트 내 예외 시 벨트 정지
        mot_ctrl2, fake2 = _make_motion_controller()
        try:
            with self.assertRaisesRegex(RuntimeError, "서버 예외"):
                with rl.JetsonLinkServer(host="127.0.0.1", port=0, motion=mot_ctrl2) as srv2:
                    with rl.RemoteMotion(*srv2.address, timeout_s=1.0) as remote2:
                        remote2.belt_run(1)
                        self.assertEqual(fake2.belt_target, 50)
                        raise RuntimeError("서버 예외")
            self.assertEqual(fake2.belt_target, 0)
        finally:
            mot_ctrl2.close()

    def test_cli_serve_check_and_example_yaml(self) -> None:
        example_cfg = rl.load_link_config(SIM_ISAAC / "real" / "link.example.yaml")
        self.assertEqual(example_cfg["host"], "127.0.0.1")
        self.assertIsNone(example_cfg["token_file"])

        cam_mgr, _ = _make_camera_manager()
        mot_ctrl, fake = _make_motion_controller()
        srv_out = io.StringIO()
        ready = threading.Event()
        stop = threading.Event()

        # 빈 포트를 얻기 위해 먼저 서버를 직접 띄우지 않고 CLI serve에 port=0이 아니라
        # 테스트용 임시 포트 확인 대신, serve 출력과 check 동작을 각각 검증한다
        try:
            # 1) serve 시작 출력에 카메라와 벨트 상태가 나오고, stop_event로 정상 종료
            t = threading.Thread(
                target=rl.run_cli,
                kwargs={"argv": ["serve", "--host", "127.0.0.1", "--port", "0"], "stdout": srv_out, "cameras": cam_mgr, "motion": mot_ctrl, "ready_event": ready, "stop_event": stop},
                daemon=True,
            )
            t.start()
            self.assertTrue(ready.wait(timeout=2.0))
            txt = srv_out.getvalue()
            self.assertIn("카메라:", txt)
            self.assertIn("top", txt)
            self.assertIn("벨트·턴테이블:", txt)
            stop.set()
            t.join(timeout=2.0)

            # 2) check CLI: 카메라 10장 시간과 모션 상태 표 출력, 모터를 절대 움직이지 않음
            with rl.JetsonLinkServer(host="127.0.0.1", port=0, cameras=cam_mgr, motion=mot_ctrl) as srv:
                host, port = srv.address
                chk_out = io.StringIO()
                before_cmds = len(fake.received_commands)
                code = rl.run_cli(
                    ["check", "--host", host, "--port", str(port), "--count", "10", "--cameras", "top", "wrist", "--depth-cameras", "top"],
                    stdout=chk_out,
                )
                self.assertEqual(code, 0)
                report_txt = chk_out.getvalue()
                self.assertIn("10/10", report_txt)
                self.assertIn("60x40", report_txt)
                self.assertIn("80x60", report_txt)
                self.assertIn("OMNISCAN_MOTION", report_txt)
                # check 동안 BELT / TREL / HOME 명령이 전혀 나가지 않았어야 함
                new_cmds = [cmd for _, cmd in fake.received_commands[before_cmds:]]
                for forbidden in ("BELT", "TREL", "HOME"):
                    self.assertFalse(any(c.startswith(forbidden) for c in new_cmds), f"check 중 금지 명령 실행됨: {new_cmds}")
        finally:
            cam_mgr.close_all()
            mot_ctrl.close()


if __name__ == "__main__":
    unittest.main()
