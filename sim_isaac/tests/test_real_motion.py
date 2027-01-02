"""실물 장비 없이 벨트·턴테이블 시리얼 드라이버와 CLI를 검증하는 단위 테스트.

아두이노 펌웨어(omniscan_motion.ino)와 동일한 프레임·CRC-8·비차단 상태 기계 규칙으로
동작하는 가짜 아두이노(FakeArduinoSerial)를 주입해 pyserial 없이 모든 시나리오를 확인한다.
"""

from __future__ import annotations

import collections
import io
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

SIM_ISAAC_DIR = Path(__file__).resolve().parents[1]
if str(SIM_ISAAC_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_ISAAC_DIR))

from real.motion import (
    BeltCalibration,
    BeltMoveEstimate,
    BeltSpeedPoint,
    CalibrationError,
    DeviceCommandError,
    HomingError,
    MotionConfig,
    MotionController,
    MotionError,
    MotionStoppedError,
    MotionTimeoutError,
    NotHomedError,
    ProtocolError,
    TurntableConfig,
    WrongDeviceError,
    _open_serial_port,
    compute_checksum,
    decode_frame,
    encode_frame,
    build_parser,
    run_cli,
)


class FakeArduinoSerial:
    """omniscan_motion.ino와 같은 프로토콜·상태 규칙을 따르는 인메모리 가짜 아두이노."""

    def __init__(
        self,
        *,
        steps_per_rev: int = 4096,
        watchdog_ms: int = 1000,
        belt_max_run_ms: int = 12000,
        steps_per_poll: int = 200,
        home_sensor_pos: int | None = 300,
        home_flag_width: int = 30,
        home_stuck_active: bool = False,
        start_tt_pos: int = 0,
        emit_boot_event: bool = True,
        device_id: str = "OMNISCAN_MOTION",
        proto_ver: int = 2,
        wrong_raw_reply: bytes | None = None,
        silent: bool = False,
    ) -> None:
        self.steps_per_rev = steps_per_rev
        self.watchdog_ms = watchdog_ms
        self.belt_max_run_ms = belt_max_run_ms
        self.steps_per_poll = steps_per_poll
        self.home_sensor_pos = home_sensor_pos
        self.home_flag_width = home_flag_width
        self.home_stuck_active = home_stuck_active
        self.device_id = device_id
        self.proto_ver = proto_ver
        self.wrong_raw_reply = wrong_raw_reply
        self.silent = silent

        self._lock = threading.RLock()
        self._rx_buf = bytearray()
        self._tx_lines: collections.deque[bytes] = collections.deque()

        # 관측용 기록
        self.received_raw_lines: list[bytes] = []
        self.received_commands: list[tuple[int, str]] = []
        self.closed = False

        # 장애 주입 제어
        self.drop_next_responses = 0
        self.corrupt_next_response = False
        self.prepend_lines: list[bytes] = []
        self.corrupt_next_rx_for_cmd: dict[str, int] = {}
        self.drop_response_for_cmd: dict[str, int] = {}
        self.ignore_rx_for_cmd: dict[str, int] = {}

        # 펌웨어 내부 상태
        self.belt_target = 0
        self.belt_current = 0
        self.tt_pos = start_tt_pos
        self.tt_rem = 0
        self.tt_state = "IDLE"
        self.tt_res = "OK"
        self.homed = False
        self.wd_tripped = False
        self.belt_limit_tripped = False
        self._home_phase = "NONE"
        self._home_steps = 0
        self._home_max_steps = steps_per_rev + steps_per_rev // 8
        self._home_clear_max = steps_per_rev // 4
        self._last_cmd_mono = time.monotonic()
        self._belt_start_mono = 0.0

        if emit_boot_event and not silent and wrong_raw_reply is None:
            self._enqueue_frame(f"EVT BOOT {self.device_id} proto={self.proto_ver} fw=0.2.0")

    def _enqueue_frame(self, payload: str) -> None:
        chk = compute_checksum(payload)
        self._tx_lines.append(f"{payload}*{chk}\n".encode("ascii"))

    def _home_sensor_active(self) -> bool:
        if self.home_stuck_active:
            return True
        if self.home_sensor_pos is None:
            return False
        mod_pos = self.tt_pos % self.steps_per_rev
        rel = (mod_pos - self.home_sensor_pos) % self.steps_per_rev
        return 0 <= rel < self.home_flag_width

    def advance_time(self, now: float | None = None) -> None:
        """워치독과 벨트 최대 구동 시간 제한을 갱신한다."""
        with self._lock:
            t = time.monotonic() if now is None else now
            if (self.belt_target != 0 or self.belt_current != 0) and (
                (t - self._last_cmd_mono) * 1000.0 >= self.watchdog_ms
            ):
                self.belt_target = 0
                self.belt_current = 0
                self.wd_tripped = True
            if self.belt_target != 0 and (
                (t - self._belt_start_mono) * 1000.0 >= self.belt_max_run_ms
            ):
                self.belt_target = 0
                self.belt_current = 0
                self.belt_limit_tripped = True

    def step_turntable(self, max_steps: int) -> None:
        """비차단 loop()의 턴테이블 스텝 진행을 시뮬레이션한다."""
        with self._lock:
            for _ in range(max_steps):
                if self.tt_state == "IDLE":
                    return
                if self.tt_state == "MOVING":
                    if self.tt_rem == 0:
                        self.tt_state = "IDLE"
                        self.tt_res = "OK"
                        return
                    step_dir = 1 if self.tt_rem > 0 else -1
                    self.tt_pos += step_dir
                    self.tt_rem -= step_dir
                    if self.tt_rem == 0:
                        self.tt_state = "IDLE"
                        self.tt_res = "OK"
                        return
                elif self.tt_state == "HOMING":
                    active = self._home_sensor_active()
                    if self._home_phase == "CLEARING":
                        if not active:
                            self._home_phase = "SEEKING"
                            self._home_steps = 0
                            continue
                        if self._home_steps >= self._home_clear_max:
                            self.tt_state = "IDLE"
                            self._home_phase = "NONE"
                            self.tt_res = "HOME_STUCK"
                            return
                        self.tt_pos += 1
                        self._home_steps += 1
                    elif self._home_phase == "SEEKING":
                        if active:
                            self.tt_pos = 0
                            self.homed = True
                            self.tt_state = "IDLE"
                            self._home_phase = "NONE"
                            self.tt_res = "OK"
                            return
                        if self._home_steps >= self._home_max_steps:
                            self.homed = False
                            self.tt_state = "IDLE"
                            self._home_phase = "NONE"
                            self.tt_res = "HOME_TIMEOUT"
                            return
                        self.tt_pos += 1
                        self._home_steps += 1

    def write(self, data: bytes) -> int:
        with self._lock:
            self._rx_buf.extend(data)
            while b"\n" in self._rx_buf:
                idx = self._rx_buf.index(b"\n")
                raw_line = bytes(self._rx_buf[: idx + 1])
                del self._rx_buf[: idx + 1]
                self.received_raw_lines.append(raw_line)
                self._handle_raw_line(raw_line)
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        with self._lock:
            if self._tx_lines:
                return self._tx_lines.popleft()
            return b""

    def close(self) -> None:
        with self._lock:
            self.closed = True

    def _emit_response(self, payload: str, *, cmd: str | None = None) -> None:
        if self.prepend_lines:
            for extra in self.prepend_lines:
                self._tx_lines.append(extra)
            self.prepend_lines.clear()

        if cmd is not None and self.drop_response_for_cmd.get(cmd, 0) > 0:
            self.drop_response_for_cmd[cmd] -= 1
            return

        if self.drop_next_responses > 0:
            self.drop_next_responses -= 1
            return

        chk = compute_checksum(payload)
        if self.corrupt_next_response:
            self.corrupt_next_response = False
            bad = f"{(int(chk, 16) ^ 0xFF):02X}"
            self._tx_lines.append(f"{payload}*{bad}\n".encode("ascii"))
            return

        self._tx_lines.append(f"{payload}*{chk}\n".encode("ascii"))

    def _handle_raw_line(self, raw_line: bytes) -> None:
        self.advance_time()
        if self.silent:
            return
        if self.wrong_raw_reply is not None:
            self._tx_lines.append(self.wrong_raw_reply)
            return

        try:
            text = raw_line.decode("ascii").rstrip("\r\n")
        except UnicodeDecodeError:
            self._emit_response("ERR 0 BAD_FRAME")
            return
        if not text:
            return
        # 선로 장애 주입: 특정 명령이 전송 중 깨지거나 아예 소실되는 상황 재현
        probe_parts = text.split("*")[0].split()
        probe_cmd = probe_parts[1] if len(probe_parts) >= 2 else ""
        if probe_cmd and self.ignore_rx_for_cmd.get(probe_cmd, 0) > 0:
            self.ignore_rx_for_cmd[probe_cmd] -= 1
            return
        if probe_cmd and self.corrupt_next_rx_for_cmd.get(probe_cmd, 0) > 0:
            self.corrupt_next_rx_for_cmd[probe_cmd] -= 1
            text = text[:-2] + ("00" if text[-2:] != "00" else "FF")
        if len(text) < 4 or text[-3] != "*":
            self._emit_response("ERR 0 BAD_FRAME")
            return
        payload = text[:-3]
        given = text[-2:]
        try:
            given_val = int(given, 16)
        except ValueError:
            self._emit_response("ERR 0 BAD_CHECKSUM")
            return
        if given_val != int(compute_checksum(payload), 16):
            self._emit_response("ERR 0 BAD_CHECKSUM")
            return

        parts = payload.split(" ")
        parts = [p for p in parts if p != ""]
        if len(parts) < 2 or len(parts) > 3:
            self._emit_response("ERR 0 BAD_FRAME")
            return
        try:
            seq = int(parts[0])
            if seq <= 0 or parts[0].startswith(("+", "-")):
                raise ValueError
        except ValueError:
            self._emit_response("ERR 0 BAD_FRAME")
            return

        cmd = parts[1]
        arg = parts[2] if len(parts) == 3 else None
        self.received_commands.append((seq, f"{cmd} {arg}" if arg is not None else cmd))
        self._last_cmd_mono = time.monotonic()

        if cmd == "VER":
            if arg is not None:
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            self._emit_response(
                f"OK {seq} VER id={self.device_id} proto={self.proto_ver} "
                f"fw=0.2.0 steps_rev={self.steps_per_rev} wd_ms={self.watchdog_ms} "
                f"belt_max_ms={self.belt_max_run_ms}"
            )
            return

        if cmd == "PING":
            self._emit_response(f"OK {seq} PONG", cmd=cmd)
            return

        if cmd == "STAT":
            if self.steps_per_poll > 0 and self.tt_state != "IDLE":
                self.step_turntable(self.steps_per_poll)
            self._emit_response(
                f"OK {seq} STAT belt_cmd={self.belt_target} belt_cur={self.belt_current} "
                f"tt_pos={self.tt_pos} tt_rem={self.tt_rem} tt_state={self.tt_state} "
                f"tt_res={self.tt_res} homed={1 if self.homed else 0} "
                f"home_sw={1 if self._home_sensor_active() else 0} "
                f"wd={1 if self.wd_tripped else 0} belt_lim={1 if self.belt_limit_tripped else 0}"
            )
            return

        if cmd == "BELT":
            if arg is None:
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            try:
                pct = int(arg)
            except ValueError:
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            if not (-100 <= pct <= 100):
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            self.belt_target = pct
            self.belt_current = pct
            self.wd_tripped = False
            self.belt_limit_tripped = False
            if pct != 0:
                self._belt_start_mono = time.monotonic()
            self._emit_response(f"OK {seq} BELT {pct}", cmd=cmd)
            return

        if cmd == "BSTOP":
            self.belt_target = 0
            self.belt_current = 0
            self.wd_tripped = False
            self.belt_limit_tripped = False
            self._emit_response(f"OK {seq} BSTOP", cmd=cmd)
            return

        if cmd == "TREL":
            if arg is None:
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            try:
                steps = int(arg)
            except ValueError:
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            if abs(steps) > 200000:
                self._emit_response(f"ERR {seq} BAD_ARG")
                return
            if self.tt_state != "IDLE":
                self._emit_response(f"ERR {seq} TT_BUSY")
                return
            if steps == 0:
                self.tt_res = "OK"
                self._emit_response(f"OK {seq} TREL 0")
                return
            self.tt_rem = steps
            self.tt_state = "MOVING"
            self.tt_res = "BUSY"
            self._emit_response(f"OK {seq} TREL {steps}")
            return

        if cmd == "HOME":
            if self.tt_state != "IDLE":
                self._emit_response(f"ERR {seq} TT_BUSY")
                return
            self.homed = False
            self.tt_rem = 0
            self._home_steps = 0
            self.tt_state = "HOMING"
            self.tt_res = "BUSY"
            self._home_phase = "CLEARING" if self._home_sensor_active() else "SEEKING"
            self._emit_response(f"OK {seq} HOME STARTED")
            return

        if cmd == "STOP":
            self.belt_target = 0
            self.belt_current = 0
            self.wd_tripped = False
            self.belt_limit_tripped = False
            if self.tt_state != "IDLE":
                self.tt_state = "IDLE"
                self._home_phase = "NONE"
                self.tt_rem = 0
                self._home_steps = 0
                self.tt_res = "ABORTED"
            self._emit_response(f"OK {seq} STOP", cmd=cmd)
            return

        self._emit_response(f"ERR {seq} UNKNOWN_CMD")


def _fast_config(*, belt: BeltCalibration | None = None) -> MotionConfig:
    return MotionConfig(
        port="/dev/serial/by-id/fake-omniscan",
        connect_timeout_s=0.3,
        command_timeout_s=0.15,
        heartbeat_interval_s=0.1,
        belt=belt or BeltCalibration(),
        turntable=TurntableConfig(home_timeout_s=2.0, turn_timeout_s=2.0, poll_interval_s=0.005),
    )


class ProtocolAndChecksumTest(unittest.TestCase):
    def test_crc8_vectors_and_frame_roundtrip(self) -> None:
        # 펌웨어 C++ computeCrc8와 교차 검증하는 고정 기준 벡터
        vectors = {
            "1 VER": "00",
            "2 STAT": "3F",
            "3 PING": "A5",
            "4 BELT 40": "86",
            "5 BSTOP": "89",
            "6 TREL 341": "4E",
            "7 HOME": "9A",
            "8 STOP": "E8",
        }
        for payload, expected_hex in vectors.items():
            self.assertEqual(compute_checksum(payload), expected_hex)
            seq_s, cmd = payload.split(" ", 1)
            encoded = encode_frame(int(seq_s), cmd)
            self.assertEqual(encoded, f"{payload}*{expected_hex}\n".encode("ascii"))
            self.assertEqual(decode_frame(encoded), payload)

    def test_decode_rejects_corrupted_frames(self) -> None:
        for bad in (b"1 VER\n", b"1 VER*FF\n", b"1 VER*ZZ\n", b"\xff\xfe*00\n", b""):
            with self.assertRaises(ProtocolError):
                decode_frame(bad)

    def test_firmware_rejects_corrupted_host_command_without_moving(self) -> None:
        fake = FakeArduinoSerial(emit_boot_event=False)
        fake.write(b"1 BELT 80*00\n")  # 잘못된 검사합
        reply = decode_frame(fake.readline())
        self.assertEqual(reply, "ERR 0 BAD_CHECKSUM")
        self.assertEqual(fake.belt_target, 0)
        self.assertEqual(fake.belt_current, 0)


class MotionControllerTest(unittest.TestCase):
    def test_normal_connect_status_belt_home_turn_and_clean_exit(self) -> None:
        belt = BeltCalibration(
            default_command=50,
            forward={50: BeltSpeedPoint(80.0, 4.0)},
            reverse={50: BeltSpeedPoint(75.0, 4.0)},
        )
        fake = FakeArduinoSerial(steps_per_rev=4096, steps_per_poll=1000)
        with MotionController(_fast_config(belt=belt), serial_conn=fake, enable_heartbeat=False) as m:
            self.assertEqual(m.firmware.device_id, "OMNISCAN_MOTION")
            self.assertEqual(m.firmware.steps_per_rev, 4096)
            st0 = m.status()
            self.assertEqual(st0.belt_cmd, 0)
            self.assertFalse(st0.homed)

            sent = m.belt_run(1)
            self.assertEqual(sent, 50)
            self.assertEqual(fake.belt_target, 50)
            m.belt_stop()
            self.assertEqual(fake.belt_target, 0)

            st_home = m.home()
            self.assertTrue(st_home.homed)
            self.assertEqual(st_home.tt_pos, 0)

            st_turn = m.turn_to(90)
            self.assertEqual(st_turn.tt_pos, 1024)
            self.assertAlmostEqual(st_turn.tt_deg, 90.0, places=3)

        # 정상 종료 시에도 STOP을 보내고 포트를 닫는다
        self.assertTrue(fake.closed)
        self.assertEqual(fake.received_commands[-1][1], "STOP")

    def test_timeout_when_no_response(self) -> None:
        silent_fake = FakeArduinoSerial(silent=True)
        with self.assertRaises(MotionTimeoutError):
            with MotionController(_fast_config(), serial_conn=silent_fake, enable_heartbeat=False):
                pass
        # 버전 확인 실패 시 VER 외의 명령은 절대 보내지 않는다
        self.assertTrue(all(b" VER*" in line for line in silent_fake.received_raw_lines))
        self.assertTrue(silent_fake.closed)

        fake = FakeArduinoSerial()
        with MotionController(_fast_config(), serial_conn=fake, enable_heartbeat=False) as m:
            fake.drop_next_responses = 1
            with self.assertRaises(MotionTimeoutError):
                m.status()

    def test_corrupted_response_line_raises_protocol_error(self) -> None:
        fake = FakeArduinoSerial()
        with MotionController(_fast_config(), serial_conn=fake, enable_heartbeat=False) as m:
            fake.corrupt_next_response = True
            with self.assertRaises(ProtocolError):
                m.status()

    def test_stale_late_response_from_earlier_seq_is_ignored(self) -> None:
        fake = FakeArduinoSerial()
        with MotionController(_fast_config(), serial_conn=fake, enable_heartbeat=False) as m:
            # 1) 먼저 한 명령을 타임아웃시켜 seq를 증가시킨다
            fake.drop_next_responses = 1
            with self.assertRaises(MotionTimeoutError):
                m.status()

            # 2) 다음 STAT 호출 직전에 과거 seq=1의 뒤늦은 응답이 먼저 도착하도록 주입
            stale_payload = "OK 1 PONG"
            stale_line = f"{stale_payload}*{compute_checksum(stale_payload)}\n".encode("ascii")
            fake.prepend_lines.append(stale_line)

            st = m.status()
            self.assertEqual(st.tt_state, "IDLE")
            self.assertEqual(st.belt_cmd, 0)

    def test_wrong_device_receives_no_command_other_than_ver(self) -> None:
        # 케이스 1: SO-101 서보 어댑터처럼 바이너리/엉뚱한 바이트를 보내는 포트
        binary_device = FakeArduinoSerial(wrong_raw_reply=b"\xff\xff\x01\x02\x00\xfc\n")
        with self.assertRaises(WrongDeviceError):
            with MotionController(_fast_config(), serial_conn=binary_device, enable_heartbeat=False):
                pass
        self.assertGreaterEqual(len(binary_device.received_raw_lines), 1)
        for line in binary_device.received_raw_lines:
            self.assertIn(b" VER*", line)
            self.assertNotIn(b"STOP", line)
        self.assertTrue(binary_device.closed)

        # 케이스 2: 같은 프레임 형식이지만 다른 장비 ID를 반환하는 포트
        other_device = FakeArduinoSerial(device_id="OTHER_ROBOT_BOARD")
        with self.assertRaises(WrongDeviceError):
            with MotionController(_fast_config(), serial_conn=other_device, enable_heartbeat=False):
                pass
        cmds = [cmd for _, cmd in other_device.received_commands]
        self.assertEqual(cmds, ["VER"])
        self.assertTrue(other_device.closed)

    def test_belt_stop_while_turntable_is_turning_does_not_interrupt_turntable(self) -> None:
        belt = BeltCalibration(default_command=40)
        fake = FakeArduinoSerial(steps_per_rev=4096, steps_per_poll=100)
        with MotionController(_fast_config(belt=belt), serial_conn=fake, enable_heartbeat=False) as m:
            m.home()
            m.belt_run(1)
            self.assertEqual(fake.belt_target, 40)

            # 별도 스레드에서 턴테이블 180도(2048스텝) 회전을 시작하고, 도는 동안 벨트만 정지
            turn_done = threading.Event()
            turn_result: list[object] = []

            def run_turn() -> None:
                try:
                    turn_result.append(m.turn_to(180))
                except Exception as exc:
                    turn_result.append(exc)
                finally:
                    turn_done.set()

            t = threading.Thread(target=run_turn)
            t.start()

            # 턴테이블이 MOVING 상태가 될 때까지 잠깐 대기 후 BSTOP 호출
            deadline = time.monotonic() + 1.0
            while fake.tt_state != "MOVING" and time.monotonic() < deadline:
                time.sleep(0.002)
            m.belt_stop()
            self.assertEqual(fake.belt_target, 0)

            t.join(timeout=2.0)
            self.assertTrue(turn_done.is_set())
            self.assertEqual(len(turn_result), 1)
            self.assertFalse(isinstance(turn_result[0], Exception), msg=repr(turn_result[0]))
            self.assertEqual(fake.tt_pos, 2048)

    def test_stop_all_aborts_turntable_mid_rotation(self) -> None:
        # steps_per_poll=0으로 두어 STOP이 들어올 때까지 MOVING 상태 유지
        fake = FakeArduinoSerial(steps_per_rev=4096, steps_per_poll=0)
        with MotionController(_fast_config(), serial_conn=fake, enable_heartbeat=False) as m:
            caught: list[Exception] = []

            def run_turn() -> None:
                try:
                    m.turn_relative_steps(1000)
                except Exception as exc:
                    caught.append(exc)

            t = threading.Thread(target=run_turn)
            t.start()

            deadline = time.monotonic() + 1.0
            while fake.tt_state != "MOVING" and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(fake.tt_state, "MOVING")

            m.stop_all()
            t.join(timeout=2.0)
            self.assertEqual(len(caught), 1)
            self.assertIsInstance(caught[0], MotionStoppedError)
            self.assertEqual(fake.tt_state, "IDLE")
            self.assertEqual(fake.tt_res, "ABORTED")

    def test_exception_inside_with_sends_stop_all(self) -> None:
        belt = BeltCalibration(default_command=60)
        fake = FakeArduinoSerial()
        with self.assertRaisesRegex(RuntimeError, "강제 예외"):
            with MotionController(_fast_config(belt=belt), serial_conn=fake, enable_heartbeat=False) as m:
                m.belt_run(1)
                self.assertEqual(fake.belt_target, 60)
                raise RuntimeError("강제 예외")

        self.assertEqual(fake.belt_target, 0)
        self.assertEqual(fake.belt_current, 0)
        self.assertTrue(fake.closed)
        self.assertEqual(fake.received_commands[-1][1], "STOP")

    def test_twelve_30deg_turns_equal_exact_full_revolution_without_drift(self) -> None:
        # 4096/12 = 341.333..., 4076/12 = 339.666... — 둘 다 12번 더하면 정확히 한 바퀴여야 함
        for steps_per_rev in (4096, 4076):
            with self.subTest(steps_per_rev=steps_per_rev):
                fake = FakeArduinoSerial(steps_per_rev=steps_per_rev, steps_per_poll=5000)
                with MotionController(_fast_config(), serial_conn=fake, enable_heartbeat=False) as m:
                    m.home()
                    for k in range(1, 13):
                        m.turn_to(k * 30.0)
                    st = m.status()
                    self.assertEqual(st.tt_pos, steps_per_rev)
                    self.assertAlmostEqual(st.tt_deg, 360.0, places=6)

                trel_steps = [
                    int(cmd.split()[1])
                    for _, cmd in fake.received_commands
                    if cmd.startswith("TREL ")
                ]
                self.assertEqual(len(trel_steps), 12)
                self.assertEqual(sum(trel_steps), steps_per_rev)
                # 각 30도 구간 스텝은 floor와 ceil 사이(1스텝 이내)로 고르게 분배됨
                lo = steps_per_rev // 12
                hi = lo + (1 if steps_per_rev % 12 else 0)
                self.assertTrue(all(lo <= s <= hi for s in trel_steps), msg=f"trel_steps={trel_steps}")

    def test_turn_to_requires_homing_first(self) -> None:
        fake = FakeArduinoSerial()
        with MotionController(_fast_config(), serial_conn=fake, enable_heartbeat=False) as m:
            with self.assertRaises(NotHomedError):
                m.turn_to(30.0)

    def test_uncalibrated_belt_move_is_rejected_without_moving_belt(self) -> None:
        # 1) 예시 YAML 그대로 불러온 상태 (실측값 없음)
        example_yaml = SIM_ISAAC_DIR / "real" / "motion.example.yaml"
        cfg = MotionConfig.from_yaml(example_yaml)
        cfg.connect_timeout_s = 0.3
        cfg.command_timeout_s = 0.15
        self.assertIsNone(cfg.port)
        self.assertEqual(cfg.belt.forward, {})
        self.assertEqual(cfg.belt.reverse, {})

        fake = FakeArduinoSerial()
        with MotionController(cfg, serial_conn=fake, enable_heartbeat=False) as m:
            with self.assertRaises(CalibrationError):
                m.belt_move(80.0)
            # BELT 명령이 한 번도 전송되지 않았어야 함
            belt_cmds = [cmd for _, cmd in fake.received_commands if cmd.startswith("BELT")]
            self.assertEqual(belt_cmds, [])

        # 2) 정방향만 보정된 상태에서 역방향 belt_move 거절
        partial = BeltCalibration(
            default_command=50,
            forward={50: BeltSpeedPoint(70.0, 3.0)},
        )
        fake2 = FakeArduinoSerial()
        with MotionController(_fast_config(belt=partial), serial_conn=fake2, enable_heartbeat=False) as m:
            with self.assertRaises(CalibrationError):
                m.belt_move(-50.0)
            belt_cmds = [cmd for _, cmd in fake2.received_commands if cmd.startswith("BELT")]
            self.assertEqual(belt_cmds, [])

    def test_calibrated_belt_move_uses_measured_point_and_returns_estimate(self) -> None:
        belt = BeltCalibration(
            default_command=60,
            forward={40: BeltSpeedPoint(50.0, 2.0), 60: BeltSpeedPoint(80.0, 5.0)},
        )
        fake = FakeArduinoSerial()
        slept: list[float] = []
        now = [0.0]

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            slept.append(dt)
            now[0] += dt

        with MotionController(
            _fast_config(belt=belt),
            serial_conn=fake,
            clock=fake_clock,
            sleeper=fake_sleep,
            enable_heartbeat=False,
        ) as m:
            est = m.belt_move(85.0)  # (85 - 5) / 80 = 1.0초
            self.assertIsInstance(est, BeltMoveEstimate)
            self.assertTrue(est.is_estimated)
            self.assertEqual(est.direction, 1)
            self.assertEqual(est.command_pct, 60)
            self.assertAlmostEqual(est.speed_mm_s, 80.0, places=6)
            self.assertAlmostEqual(est.offset_mm, 5.0, places=6)
            self.assertAlmostEqual(est.run_seconds, 1.0, places=6)
            self.assertAlmostEqual(est.estimated_mm, 85.0, places=3)

            # 실측하지 않은 명령값(50%)은 보간하지 않고 거절한다
            with self.assertRaises(CalibrationError):
                m.belt_move(85.0, speed_cmd=50)

        cmds = [cmd for _, cmd in fake.received_commands]
        self.assertIn("BELT 60", cmds)
        self.assertIn("BSTOP", cmds)

    def test_homing_already_blocked_and_failure_cases(self) -> None:
        # 1) 시작 시 이미 센서 위에 가려져 있어도 빠져나온 뒤 에지에서 정지
        fake_on_flag = FakeArduinoSerial(
            steps_per_rev=400,
            steps_per_poll=50,
            home_sensor_pos=0,
            home_flag_width=20,
            start_tt_pos=5,
        )
        with MotionController(_fast_config(), serial_conn=fake_on_flag, enable_heartbeat=False) as m:
            st = m.home()
            self.assertTrue(st.homed)
            self.assertEqual(st.tt_pos, 0)

        # 2) 센서가 감지되지 않으면 한 바퀴 넘은 뒤 HOME_TIMEOUT 실패
        fake_missing = FakeArduinoSerial(
            steps_per_rev=400, steps_per_poll=100, home_sensor_pos=None
        )
        with MotionController(_fast_config(), serial_conn=fake_missing, enable_heartbeat=False) as m:
            with self.assertRaises(HomingError):
                m.home()
            st = m.status()
            self.assertFalse(st.homed)
            self.assertEqual(st.tt_res, "HOME_TIMEOUT")

        # 3) 센서가 계속 가려져 있으면 HOME_STUCK 실패
        fake_stuck = FakeArduinoSerial(
            steps_per_rev=400, steps_per_poll=100, home_stuck_active=True
        )
        with MotionController(_fast_config(), serial_conn=fake_stuck, enable_heartbeat=False) as m:
            with self.assertRaises(HomingError):
                m.home()
            st = m.status()
            self.assertFalse(st.homed)
            self.assertEqual(st.tt_res, "HOME_STUCK")

    def test_watchdog_stops_belt_and_heartbeat_keeps_alive(self) -> None:
        belt = BeltCalibration(default_command=50)
        # 1) 하트비트 끈 상태에서 워치독(50ms) 초과 -> 자동 정지
        fake_wd = FakeArduinoSerial(watchdog_ms=50)
        with MotionController(_fast_config(belt=belt), serial_conn=fake_wd, enable_heartbeat=False) as m:
            m.belt_run(1)
            time.sleep(0.08)
            fake_wd.advance_time()
            self.assertEqual(fake_wd.belt_target, 0)
            self.assertTrue(fake_wd.wd_tripped)

        # 2) 하트비트 켠 상태에서 워치독(200ms)보다 길게 대기해도 PING으로 유지
        fake_hb = FakeArduinoSerial(watchdog_ms=200)
        cfg = _fast_config(belt=belt)
        cfg.heartbeat_interval_s = 0.04
        with MotionController(cfg, serial_conn=fake_hb, enable_heartbeat=True) as m:
            m.belt_run(1)
            time.sleep(0.28)
            st = m.status()
            self.assertEqual(st.belt_cmd, 50)
            self.assertFalse(st.wd_tripped)
            pings = [cmd for _, cmd in fake_hb.received_commands if cmd == "PING"]
            self.assertGreaterEqual(len(pings), 2)

    def test_belt_max_run_ms_stops_belt_even_when_heartbeat_is_alive(self) -> None:
        belt = BeltCalibration(default_command=50)
        fake = FakeArduinoSerial(watchdog_ms=120, belt_max_run_ms=150)
        cfg = _fast_config(belt=belt)
        cfg.heartbeat_interval_s = 0.03
        with MotionController(cfg, serial_conn=fake, enable_heartbeat=True) as m:
            self.assertEqual(m.firmware.proto_ver, 2)
            self.assertEqual(m.firmware.belt_max_run_ms, 150)
            m.belt_run(1)
            time.sleep(0.22)
            st = m.status()
            self.assertEqual(st.belt_cmd, 0)
            self.assertEqual(st.belt_cur, 0)
            self.assertTrue(st.belt_limit_tripped)
            self.assertFalse(st.wd_tripped)
            pings = [cmd for _, cmd in fake.received_commands if cmd == "PING"]
            self.assertGreaterEqual(len(pings), 2)

            # PING이 계속 가도 스스로 다시 돌지 않고, 새 BELT 명령이 와야 다시 돈다
            time.sleep(0.06)
            st2 = m.status()
            self.assertEqual(st2.belt_cmd, 0)
            self.assertTrue(st2.belt_limit_tripped)

            m.belt_run(1)
            st3 = m.status()
            self.assertEqual(st3.belt_cmd, 50)
            self.assertFalse(st3.belt_limit_tripped)

        # 구 프로토콜(v1)은 호환 없이 거절한다
        old_fake = FakeArduinoSerial(proto_ver=1)
        with self.assertRaises(WrongDeviceError):
            with MotionController(_fast_config(), serial_conn=old_fake, enable_heartbeat=False):
                pass

    def test_lost_belt_start_response_stops_belt_before_raising(self) -> None:
        belt = BeltCalibration(default_command=50, forward={50: BeltSpeedPoint(100.0, 0.0)})
        for start in (lambda m: m.belt_run(1), lambda m: m.belt_move(5.0)):
            fake = FakeArduinoSerial()
            with MotionController(_fast_config(belt=belt), serial_conn=fake, enable_heartbeat=False) as m:
                fake.drop_response_for_cmd["BELT"] = 1
                with self.assertRaises(MotionTimeoutError):
                    start(m)
                self.assertEqual([cmd for _, cmd in fake.received_commands][-2:], ["BELT 50", "BSTOP"])
                self.assertEqual(fake.belt_target, 0)

    def test_belt_move_longer_than_firmware_limit_is_rejected_without_moving(self) -> None:
        belt = BeltCalibration(default_command=50, forward={50: BeltSpeedPoint(100.0, 0.0)})
        fake = FakeArduinoSerial(belt_max_run_ms=1000)
        with MotionController(_fast_config(belt=belt), serial_conn=fake, enable_heartbeat=False) as m:
            with self.assertRaisesRegex(ValueError, "나눠서"):
                m.belt_move(100.0)
            self.assertFalse([cmd for _, cmd in fake.received_commands if cmd.startswith("BELT")])

    def test_belt_stop_retries_on_corrupted_line_and_dropped_response(self) -> None:
        belt = BeltCalibration(
            default_command=50,
            forward={50: BeltSpeedPoint(100.0, 0.0)},
        )
        # 1) 첫 BSTOP 줄이 전송 중 깨짐 -> 아두이노가 거부(BAD_CHECKSUM)해도 재전송해 정지 확인
        fake1 = FakeArduinoSerial()
        fake1.corrupt_next_rx_for_cmd["BSTOP"] = 1
        with MotionController(_fast_config(belt=belt), serial_conn=fake1, enable_heartbeat=False) as m:
            m.belt_move(5.0)
            self.assertEqual(fake1.belt_target, 0)
            self.assertEqual(fake1.belt_current, 0)

        # 2) BSTOP 응답이 한 번 사라짐 -> 재전송해 정지 확인
        fake2 = FakeArduinoSerial()
        fake2.drop_response_for_cmd["BSTOP"] = 1
        with MotionController(_fast_config(belt=belt), serial_conn=fake2, enable_heartbeat=False) as m:
            m.belt_move(5.0)
            self.assertEqual(fake2.belt_target, 0)
            bstop_cmds = [cmd for _, cmd in fake2.received_commands if cmd == "BSTOP"]
            self.assertEqual(len(bstop_cmds), 2)

        # 3) belt_stop / stop_all 단독 호출도 한 번 응답이 사라지면 재전송해 성공
        fake3 = FakeArduinoSerial()
        with MotionController(_fast_config(belt=belt), serial_conn=fake3, enable_heartbeat=False) as m:
            m.belt_run(1)
            fake3.drop_response_for_cmd["BSTOP"] = 1
            m.belt_stop()
            self.assertEqual(fake3.belt_target, 0)
            m.belt_run(1)
            fake3.drop_response_for_cmd["STOP"] = 1
            m.stop_all()
            self.assertEqual(fake3.belt_target, 0)

    def test_persistent_bstop_failure_cuts_heartbeat_triggers_watchdog_and_locks_belt(self) -> None:
        belt = BeltCalibration(
            default_command=50,
            forward={50: BeltSpeedPoint(100.0, 0.0)},
        )
        fake = FakeArduinoSerial(watchdog_ms=120)
        cfg = _fast_config(belt=belt)
        cfg.command_timeout_s = 0.04
        cfg.heartbeat_interval_s = 0.03
        with MotionController(cfg, serial_conn=fake, enable_heartbeat=True) as m:
            fake.ignore_rx_for_cmd["BSTOP"] = 99
            with self.assertRaises(MotionError):
                m.belt_move(5.0)

            # 하트비트가 끊겨 PING이 더 이상 가지 않고, 워치독 시간 안에 벨트가 서야 한다
            pings_after_fail = sum(1 for _, cmd in fake.received_commands if cmd == "PING")
            time.sleep(0.16)
            fake.advance_time()
            self.assertEqual(fake.belt_target, 0)
            self.assertEqual(fake.belt_current, 0)
            self.assertTrue(fake.wd_tripped)
            self.assertEqual(
                sum(1 for _, cmd in fake.received_commands if cmd == "PING"),
                pings_after_fail,
            )

            # 다시 연결하기 전까지 새 벨트 명령은 전송하지 않고 거절한다
            belt_count_before = sum(1 for _, cmd in fake.received_commands if cmd.startswith("BELT "))
            with self.assertRaises(MotionError):
                m.belt_run(1)
            with self.assertRaises(MotionError):
                m.belt_move(5.0)
            self.assertEqual(
                sum(1 for _, cmd in fake.received_commands if cmd.startswith("BELT ")),
                belt_count_before,
            )

        # 다시 연결하면 벨트 명령을 다시 사용할 수 있다
        fake_reconnected = FakeArduinoSerial(watchdog_ms=120)
        with MotionController(cfg, serial_conn=fake_reconnected, enable_heartbeat=False) as m2:
            m2.belt_run(1)
            self.assertEqual(fake_reconnected.belt_target, 50)

    def test_heartbeat_error_surfaces_on_next_command_without_blocking_stop(self) -> None:
        belt = BeltCalibration(default_command=50)
        fake = FakeArduinoSerial(watchdog_ms=400)
        cfg = _fast_config(belt=belt)
        cfg.command_timeout_s = 0.04
        cfg.heartbeat_interval_s = 0.03
        with MotionController(cfg, serial_conn=fake, enable_heartbeat=True) as m:
            m.belt_run(1)
            fake.drop_response_for_cmd["PING"] = 1
            deadline = time.monotonic() + 0.5
            while m._heartbeat_error is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNotNone(m._heartbeat_error)

            # 정지 명령은 하트비트 오류가 있더라도 막히지 않고 벨트를 세운다
            m.belt_stop()
            self.assertEqual(fake.belt_target, 0)

            # 다음 상태 조회·일반 명령에서는 하트비트 오류가 주 흐름에 드러난다
            with self.assertRaisesRegex(MotionError, "하트비트"):
                m.status()

            # 한 번 드러난 뒤 연결이 정상이면 다음 조회는 다시 성공한다
            st = m.status()
            self.assertEqual(st.belt_cmd, 0)

    def test_belt_calibration_keeps_per_command_signed_offset_and_rejects_unmeasured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "motion.yaml"
            MotionConfig(port="/dev/serial/by-id/test-arduino").save_yaml(yaml_path)

            # 1) 50%: t1=0.5->45mm, t2=1.5->125mm => speed=80 mm/s, offset=+5 mm
            self.assertEqual(
                run_cli(
                    [
                        "--config", str(yaml_path),
                        "calibrate-belt", "--dir", "forward", "--cmd", "50",
                        "--short-seconds", "0.5", "--seconds", "1.5", "--yes",
                    ],
                    serial_conn=FakeArduinoSerial(),
                    stdin=io.StringIO("45\n125\n"),
                    stdout=io.StringIO(),
                    sleeper=lambda _: None,
                ),
                0,
            )
            # 2) 70%: t1=0.5->46mm, t2=1.5->146mm => speed=100 mm/s, offset=-4 mm (음수 유지)
            self.assertEqual(
                run_cli(
                    [
                        "--config", str(yaml_path),
                        "calibrate-belt", "--dir", "forward", "--cmd", "70",
                        "--short-seconds", "0.5", "--seconds", "1.5", "--yes",
                    ],
                    serial_conn=FakeArduinoSerial(),
                    stdin=io.StringIO("46\n146\n"),
                    stdout=io.StringIO(),
                    sleeper=lambda _: None,
                ),
                0,
            )

            cfg = MotionConfig.from_yaml(yaml_path)
            self.assertEqual(cfg.belt.default_command, 50)
            p50 = cfg.belt.forward[50]
            p70 = cfg.belt.forward[70]
            self.assertAlmostEqual(p50.speed_mm_s, 80.0, places=3)
            self.assertAlmostEqual(p50.offset_mm, 5.0, places=3)
            self.assertAlmostEqual(p70.speed_mm_s, 100.0, places=3)
            self.assertAlmostEqual(p70.offset_mm, -4.0, places=3)

            # 3) 재 보지 않은 60%는 보간하지 않고 거절한다
            with self.assertRaises(CalibrationError):
                cfg.belt.plan_move(80.0, speed_cmd=60)

            # 4) 음수 offset_mm(-4mm)으로 76mm 이동: (76 - (-4)) / 100 = 0.8초
            now = [0.0]

            def fake_clock() -> float:
                return now[0]

            def fake_sleep(dt: float) -> None:
                now[0] += dt

            fake = FakeArduinoSerial()
            with MotionController(
                cfg, serial_conn=fake, clock=fake_clock, sleeper=fake_sleep, enable_heartbeat=False
            ) as m:
                est = m.belt_move(76.0, speed_cmd=70)
                self.assertAlmostEqual(est.speed_mm_s, 100.0, places=6)
                self.assertAlmostEqual(est.offset_mm, -4.0, places=6)
                self.assertAlmostEqual(est.run_seconds, 0.8, places=6)
                self.assertAlmostEqual(est.estimated_mm, 76.0, places=3)

    def test_non_blocking_turn_start_and_turning_allow_parallel_work_and_report_abort(self) -> None:
        belt = BeltCalibration(default_command=50)
        fake = FakeArduinoSerial(steps_per_rev=4096, steps_per_poll=300)
        with MotionController(_fast_config(belt=belt), serial_conn=fake, enable_heartbeat=False) as m:
            # 홈 전에는 turn_start도 거절
            with self.assertRaises(NotHomedError):
                m.turn_start(90.0)

            m.home()
            # 1) 비차단 시작 직후 바로 돌아오고, 아직 회전 중(turning() == True)
            m.turn_start(90.0)
            self.assertEqual(fake.tt_state, "MOVING")
            self.assertTrue(m.turning())

            # 도는 동안 다른 일(벨트 구동·정지)을 할 수 있고, 중복 회전은 TT_BUSY로 거절
            m.belt_run(1)
            self.assertEqual(fake.belt_target, 50)
            m.belt_stop()
            self.assertEqual(fake.belt_target, 0)
            with self.assertRaises(DeviceCommandError) as busy_ctx:
                m.turn_start(180.0)
            self.assertEqual(busy_ctx.exception.code, "TT_BUSY")

            # 끝날 때까지 turning() 확인
            while m.turning():
                pass
            self.assertEqual(m.status().tt_pos, 1024)

            # 2) 이미 같은 각도면 바로 완료(False)
            m.turn_start(90.0)
            self.assertFalse(m.turning())

            # 3) 회전 중 전체 정지(stop_all)로 중단되면 turning()이 MotionStoppedError를 냄
            fake.steps_per_poll = 0
            m.turn_start(180.0)
            self.assertTrue(m.turning())
            m.stop_all()
            with self.assertRaises(MotionStoppedError):
                m.turning()

    def test_open_serial_port_uses_exclusive_lock(self) -> None:
        captured: dict[str, object] = {}

        class FakePySerial:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)

        fake_mod = types.SimpleNamespace(Serial=FakePySerial)
        with mock.patch.dict(sys.modules, {"serial": fake_mod}):
            _open_serial_port("/dev/serial/by-id/fake-arduino", 115200, 0.1)

        self.assertEqual(captured.get("port"), "/dev/serial/by-id/fake-arduino")
        self.assertEqual(captured.get("baudrate"), 115200)
        self.assertEqual(captured.get("timeout"), 0.1)
        self.assertIs(captured.get("exclusive"), True)

    def test_help_text_of_every_command_can_be_shown(self):
        """argparse는 도움말의 %를 서식으로 읽는다. 하나라도 잘못 쓰면 --help가 오류로 끝난다."""
        parser = build_parser()
        for command in next(a for a in parser._actions if a.choices).choices.values():
            self.assertIn("usage", command.format_help())

    def test_cli_status_motion_announcements_and_belt_calibration_yaml(self) -> None:
        # 1) frame 하위 명령 (시리얼 연결 불필요)
        out = io.StringIO()
        code = run_cli(["frame", "1", "VER"], stdout=out)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "1 VER*00")

        # 2) status 및 belt-pulse 동작 전 안내 출력 확인
        fake = FakeArduinoSerial(steps_per_rev=4096, steps_per_poll=5000)
        out_status = io.StringIO()
        self.assertEqual(run_cli(["status"], serial_conn=fake, stdout=out_status), 0)
        self.assertIn("OMNISCAN_MOTION", out_status.getvalue())

        fake2 = FakeArduinoSerial()
        out_pulse = io.StringIO()
        code = run_cli(
            ["belt-pulse", "--dir", "forward", "--cmd", "45", "--seconds", "0.2"],
            serial_conn=fake2,
            stdout=out_pulse,
            sleeper=lambda _: None,
        )
        self.assertEqual(code, 0)
        self.assertIn("[동작 예고]", out_pulse.getvalue())
        self.assertIn("BELT 45", [cmd for _, cmd in fake2.received_commands])
        self.assertIn("BSTOP", [cmd for _, cmd in fake2.received_commands])

        # 3) calibrate-belt로 두 번 측정 -> 속도·밀림 계산 및 YAML 저장·재로드 확인
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "motion.yaml"
            MotionConfig(port="/dev/serial/by-id/test-arduino").save_yaml(yaml_path)

            fake_cal = FakeArduinoSerial()
            # t1=0.5s -> d1=45mm, t2=1.5s -> d2=125mm => 속도 80 mm/s, 밀림 5 mm
            cal_in = io.StringIO("45\n125\n")
            cal_out = io.StringIO()
            code = run_cli(
                [
                    "--config",
                    str(yaml_path),
                    "calibrate-belt",
                    "--dir",
                    "forward",
                    "--cmd",
                    "50",
                    "--short-seconds",
                    "0.5",
                    "--seconds",
                    "1.5",
                    "--yes",
                ],
                serial_conn=fake_cal,
                stdin=cal_in,
                stdout=cal_out,
                sleeper=lambda _: None,
            )
            self.assertEqual(code, 0)
            self.assertIn("[동작 예고 1/2]", cal_out.getvalue())
            self.assertIn("[동작 예고 2/2]", cal_out.getvalue())

            reloaded = MotionConfig.from_yaml(yaml_path)
            self.assertEqual(reloaded.port, "/dev/serial/by-id/test-arduino")
            self.assertEqual(reloaded.belt.default_command, 50)
            self.assertAlmostEqual(reloaded.belt.forward[50].speed_mm_s, 80.0, places=3)
            self.assertAlmostEqual(reloaded.belt.forward[50].offset_mm, 5.0, places=3)


if __name__ == "__main__":
    unittest.main()
