"""컨베이어 벨트·턴테이블 통합 아두이노 시리얼 드라이버 및 점검 CLI.

sim_isaac 폴더에서 ``python -m real.motion --help``로 실행한다.
실제 시리얼 연결 시에만 pyserial을 import하므로, 테스트·CI 환경에서는 pyserial 없이도
시리얼 객체를 외부에서 주입해 모든 동작을 검증할 수 있다.
"""

from __future__ import annotations

import argparse
import atexit
import math
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, TextIO

import yaml

EXPECTED_DEVICE_ID = "OMNISCAN_MOTION"
EXPECTED_PROTO_VER = 2
_STOP_MAX_ATTEMPTS = 3

_FW_ERR_KO = {
    "BAD_FRAME": "명령 형식이 올바르지 않습니다.",
    "BAD_CHECKSUM": "검사합이 일치하지 않아 아두이노가 명령을 거부했습니다.",
    "BAD_ARG": "명령 인자 값이 허용 범위를 벗어났거나 잘못되었습니다.",
    "TT_BUSY": "턴테이블이 이미 움직이거나 홈을 찾는 중입니다.",
    "UNKNOWN_CMD": "아두이노 펌웨어가 알지 못하는 명령입니다.",
    "LINE_TOO_LONG": "명령 줄 길이가 아두이노 버퍼 한도를 넘었습니다.",
}


class MotionError(RuntimeError):
    """벨트·턴테이블 제어 중 발생하는 오류의 기본 클래스."""


class ProtocolError(MotionError):
    """시리얼 응답 프레임이 깨졌거나 검사합·시퀀스가 맞지 않을 때 발생."""


class WrongDeviceError(MotionError):
    """연결한 포트에 OmniScan 모션 펌웨어가 아닌 장비가 응답했을 때 발생."""


class MotionTimeoutError(MotionError):
    """아두이노 응답 또는 동작 완료 대기 시간이 초과되었을 때 발생."""


class DeviceCommandError(MotionError):
    """아두이노가 명시적 ERR 응답을 반환했을 때 발생."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class CalibrationError(MotionError):
    """벨트 속도·밀림 보정값이 없거나 범위를 벗어났을 때 발생."""


class HomingError(MotionError):
    """턴테이블 홈 찾기에 실패했을 때 발생."""


class NotHomedError(MotionError):
    """홈 찾기 없이 절대 각도 이동(turn_to)을 호출했을 때 발생."""


class MotionStoppedError(MotionError):
    """이동 또는 홈 찾기 중 정지 명령으로 동작이 중단되었을 때 발생."""


# ---------------------------------------------------------------------------
# 프레임 인코딩·디코딩 (아두이노 펌웨어 computeCrc8와 동일 규칙)
# ---------------------------------------------------------------------------
def compute_checksum(payload: str) -> str:
    """CRC-8(다항식 0x07, 초기값 0x00)을 계산해 대문자 16진수 2자리로 반환한다."""
    try:
        raw = payload.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ProtocolError("시리얼 명령·응답에는 ASCII 문자만 사용할 수 있습니다.") from exc
    crc = 0
    for byte in raw:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return f"{crc:02X}"


def encode_frame(seq: int, command: str) -> bytes:
    """시퀀스 번호와 명령 문자열을 검사합이 붙은 한 줄 바이트로 만든다."""
    if not isinstance(seq, int) or seq <= 0:
        raise ValueError("시퀀스 번호는 1 이상의 정수여야 합니다.")
    cmd = command.strip()
    if not cmd or "\n" in cmd or "\r" in cmd or "*" in cmd:
        raise ValueError("명령 문자열이 비어 있거나 허용되지 않는 문자가 들어 있습니다.")
    payload = f"{seq} {cmd}"
    chk = compute_checksum(payload)
    return f"{payload}*{chk}\n".encode("ascii")


def decode_frame(raw_line: bytes | str) -> str:
    """검사합('*HH')을 검증하고 본문 문자열을 반환한다. 깨진 줄이면 ProtocolError."""
    if isinstance(raw_line, (bytes, bytearray)):
        try:
            text = raw_line.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ProtocolError("아두이노 응답에 ASCII가 아닌 깨진 바이트가 들어 있습니다.") from exc
    elif isinstance(raw_line, str):
        text = raw_line
    else:
        raise ProtocolError("시리얼 응답 형식이 문자열이나 바이트가 아닙니다.")

    text = text.rstrip("\r\n")
    if len(text) < 4 or text[-3] != "*":
        raise ProtocolError(f"아두이노 응답 프레임 형식이 깨졌습니다: {text!r}")

    payload = text[:-3]
    given = text[-2:]
    try:
        given_val = int(given, 16)
    except ValueError as exc:
        raise ProtocolError(f"아두이노 응답 검사합이 16진수가 아닙니다: {text!r}") from exc

    expected_hex = compute_checksum(payload)
    if given_val != int(expected_hex, 16):
        raise ProtocolError(
            f"아두이노 응답 검사합 불일치(수신={given.upper()}, 계산={expected_hex}): {text!r}"
        )
    return payload


def _parse_kv(tokens: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for tok in tokens:
        if "=" not in tok:
            raise ProtocolError(f"응답 키=값 형식이 깨졌습니다: {tok!r}")
        key, value = tok.split("=", 1)
        if not key or not value:
            raise ProtocolError(f"응답 키=값이 비어 있습니다: {tok!r}")
        result[key] = value
    return result


# ---------------------------------------------------------------------------
# 데이터 모델 및 설정 YAML
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FirmwareInfo:
    device_id: str
    proto_ver: int
    fw_ver: str
    steps_per_rev: int
    watchdog_ms: int
    belt_max_run_ms: int


@dataclass(frozen=True)
class MotionStatus:
    belt_cmd: int
    belt_cur: int
    tt_pos: int
    tt_rem: int
    tt_state: str
    tt_res: str
    homed: bool
    home_sw: bool
    wd_tripped: bool
    belt_limit_tripped: bool
    steps_per_rev: int

    @property
    def tt_deg(self) -> float:
        """홈 기준 현재 턴테이블 각도(도)."""
        return (self.tt_pos * 360.0) / float(self.steps_per_rev)


@dataclass(frozen=True)
class BeltSpeedPoint:
    """특정 명령%에서 실측한 벨트 속도와 보정 거리(거리 = speed_mm_s * 시간 + offset_mm)."""

    speed_mm_s: float
    offset_mm: float


@dataclass(frozen=True)
class BeltMoveEstimate:
    """엔코더 없는 시간 기반 벨트 이동 결과(항상 추정값)."""

    requested_mm: float
    estimated_mm: float
    direction: int
    command_pct: int
    run_seconds: float
    speed_mm_s: float
    offset_mm: float
    is_estimated: bool = True


def _validate_belt_table(raw: Mapping[Any, Any] | None, label: str) -> dict[int, BeltSpeedPoint]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise CalibrationError(f"{label}은(는) '명령%: {{speed_mm_s, offset_mm}}' 사전 형식이어야 합니다.")
    table: dict[int, BeltSpeedPoint] = {}
    for k, v in raw.items():
        if isinstance(k, bool):
            raise CalibrationError(f"{label} 명령값({k!r})은 1~100 정수여야 합니다.")
        try:
            cmd = int(k)
        except (TypeError, ValueError) as exc:
            raise CalibrationError(f"{label} 명령값({k!r})이 정수가 아닙니다.") from exc
        if not (1 <= cmd <= 100):
            raise CalibrationError(f"{label} 명령값({cmd})은 1~100 정수여야 합니다.")
        if isinstance(v, BeltSpeedPoint):
            speed, offset = v.speed_mm_s, v.offset_mm
        elif isinstance(v, Mapping) and "speed_mm_s" in v and "offset_mm" in v:
            try:
                speed = float(v["speed_mm_s"])
                offset = float(v["offset_mm"])
            except (TypeError, ValueError) as exc:
                raise CalibrationError(f"{label} 항목({cmd}%: {v!r}) 값이 숫자가 아닙니다.") from exc
        else:
            raise CalibrationError(
                f"{label} 항목({cmd}%)은 speed_mm_s와 offset_mm을 함께 가져야 합니다: {v!r}"
            )
        if not math.isfinite(speed) or speed <= 0.0:
            raise CalibrationError(f"{label} 속도값({speed})은 0보다 큰 유한한 숫자여야 합니다.")
        if not math.isfinite(offset):
            raise CalibrationError(f"{label} 보정 거리({offset})는 유한한 숫자여야 합니다.")
        table[cmd] = BeltSpeedPoint(speed_mm_s=speed, offset_mm=offset)
    return dict(sorted(table.items()))


@dataclass
class BeltCalibration:
    default_command: int | None = None
    forward: dict[int, BeltSpeedPoint] = field(default_factory=dict)
    reverse: dict[int, BeltSpeedPoint] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.forward = _validate_belt_table(self.forward, "정방향 벨트 보정표")
        self.reverse = _validate_belt_table(self.reverse, "역방향 벨트 보정표")
        if self.default_command is not None:
            if isinstance(self.default_command, bool):
                raise CalibrationError("belt.default_command는 1~100 정수여야 합니다.")
            cmd = int(self.default_command)
            if not (1 <= cmd <= 100):
                raise CalibrationError("belt.default_command는 1~100 정수여야 합니다.")
            self.default_command = cmd

    def point_for_command(self, direction: int, command_pct: int) -> BeltSpeedPoint:
        """보정표에서 실측한 명령값의 (속도, 보정 거리)를 반환한다(보간하지 않음)."""
        if direction not in (1, -1):
            raise ValueError("방향은 +1(정방향) 또는 -1(역방향)이어야 합니다.")
        table = self.forward if direction > 0 else self.reverse
        dir_label = "정방향" if direction > 0 else "역방향"
        if not table:
            raise CalibrationError(
                f"벨트 {dir_label} 보정표가 비어 있습니다. "
                "`python -m real.motion calibrate-belt`로 먼저 실측하세요."
            )
        if not isinstance(command_pct, int) or isinstance(command_pct, bool) or not (1 <= command_pct <= 100):
            raise ValueError("벨트 명령값은 1~100 정수여야 합니다.")
        if command_pct not in table:
            measured = ", ".join(f"{k}%" for k in sorted(table.keys()))
            raise CalibrationError(
                f"벨트 {dir_label} 명령값 {command_pct}%는 실측되지 않았습니다(실측값: {measured}). "
                "실측한 명령값을 쓰거나 `calibrate-belt`로 해당 명령값을 먼저 측정하세요."
            )
        return table[command_pct]

    def resolve_command(self, direction: int, speed_cmd: int | None) -> int:
        if speed_cmd is not None:
            if not isinstance(speed_cmd, int) or isinstance(speed_cmd, bool) or not (1 <= speed_cmd <= 100):
                raise ValueError("speed_cmd는 1~100 사이의 정수여야 합니다.")
            return speed_cmd
        if self.default_command is not None:
            return self.default_command
        table = self.forward if direction > 0 else self.reverse
        if len(table) == 1:
            return next(iter(table.keys()))
        raise CalibrationError(
            "벨트 기본 명령값(belt.default_command)이 설정되지 않았습니다. "
            "YAML에 지정하거나 speed_cmd를 직접 넘기세요."
        )

    def plan_move(self, mm: float, speed_cmd: int | None = None) -> tuple[int, int, float, float, float]:
        """보정값을 검증하고 (방향, 명령%, 속도 mm/s, 보정 거리 mm, 구동 시간 s)를 계산한다."""
        if not math.isfinite(mm):
            raise ValueError("이동 거리(mm)는 유한한 숫자여야 합니다.")
        if mm == 0:
            raise ValueError("0mm 이동은 별도 처리해야 합니다.")
        direction = 1 if mm > 0 else -1
        dist_mm = abs(float(mm))
        cmd_pct = self.resolve_command(direction, speed_cmd)
        point = self.point_for_command(direction, cmd_pct)
        if dist_mm <= point.offset_mm:
            raise ValueError(
                f"요청 이동 거리({dist_mm:.1f}mm)가 보정 거리({point.offset_mm:.1f}mm) 이하라 "
                "시간 제어로 정확히 이동할 수 없습니다."
            )
        run_seconds = (dist_mm - point.offset_mm) / point.speed_mm_s
        return direction, cmd_pct, point.speed_mm_s, point.offset_mm, run_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_command": self.default_command,
            "forward": {
                cmd: {"speed_mm_s": pt.speed_mm_s, "offset_mm": pt.offset_mm}
                for cmd, pt in sorted(self.forward.items())
            },
            "reverse": {
                cmd: {"speed_mm_s": pt.speed_mm_s, "offset_mm": pt.offset_mm}
                for cmd, pt in sorted(self.reverse.items())
            },
        }


@dataclass
class TurntableConfig:
    steps_per_rev: int | None = None
    home_timeout_s: float = 30.0
    turn_timeout_s: float = 20.0
    poll_interval_s: float = 0.03

    def __post_init__(self) -> None:
        if self.steps_per_rev is not None:
            steps = int(self.steps_per_rev)
            if steps <= 0:
                raise ValueError("turntable.steps_per_rev는 양의 정수여야 합니다.")
            self.steps_per_rev = steps
        if self.home_timeout_s <= 0 or self.turn_timeout_s <= 0 or self.poll_interval_s <= 0:
            raise ValueError("턴테이블 시간 설정은 모두 0보다 커야 합니다.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps_per_rev": self.steps_per_rev,
            "home_timeout_s": self.home_timeout_s,
            "turn_timeout_s": self.turn_timeout_s,
            "poll_interval_s": self.poll_interval_s,
        }


@dataclass
class MotionConfig:
    port: str | None = None
    baudrate: int = 115200
    connect_timeout_s: float = 3.0
    command_timeout_s: float = 0.5
    heartbeat_interval_s: float = 0.25
    belt: BeltCalibration = field(default_factory=BeltCalibration)
    turntable: TurntableConfig = field(default_factory=TurntableConfig)

    def __post_init__(self) -> None:
        if self.baudrate <= 0:
            raise ValueError("baudrate는 양의 정수여야 합니다.")
        if self.connect_timeout_s <= 0 or self.command_timeout_s <= 0 or self.heartbeat_interval_s <= 0:
            raise ValueError("통신 타임아웃과 하트비트 주기는 0보다 커야 합니다.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MotionConfig":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"설정 파일 최상위 구조가 YAML 매핑이 아닙니다: {p}")
        belt_raw = raw.get("belt") or {}
        tt_raw = raw.get("turntable") or {}
        if not isinstance(belt_raw, Mapping) or not isinstance(tt_raw, Mapping):
            raise ValueError("YAML의 belt, turntable 항목은 매핑이어야 합니다.")
        return cls(
            port=raw.get("port"),
            baudrate=int(raw.get("baudrate", 115200)),
            connect_timeout_s=float(raw.get("connect_timeout_s", 3.0)),
            command_timeout_s=float(raw.get("command_timeout_s", 0.5)),
            heartbeat_interval_s=float(raw.get("heartbeat_interval_s", 0.25)),
            belt=BeltCalibration(
                default_command=belt_raw.get("default_command"),
                forward=belt_raw.get("forward"),
                reverse=belt_raw.get("reverse"),
            ),
            turntable=TurntableConfig(
                steps_per_rev=tt_raw.get("steps_per_rev"),
                home_timeout_s=float(tt_raw.get("home_timeout_s", 30.0)),
                turn_timeout_s=float(tt_raw.get("turn_timeout_s", 20.0)),
                poll_interval_s=float(tt_raw.get("poll_interval_s", 0.03)),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "baudrate": self.baudrate,
            "connect_timeout_s": self.connect_timeout_s,
            "command_timeout_s": self.command_timeout_s,
            "heartbeat_interval_s": self.heartbeat_interval_s,
            "belt": self.belt.to_dict(),
            "turntable": self.turntable.to_dict(),
        }

    def save_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# OmniScan 벨트·턴테이블 실물 시리얼 설정\n"
            "# 포트는 /dev/serial/by-id/... 고정 경로 사용을 권장합니다.\n"
        )
        body = yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)
        p.write_text(header + body, encoding="utf-8")


def _open_serial_port(port: str, baudrate: int, read_timeout_s: float) -> Any:
    """실제 시리얼 연결 시에만 pyserial을 지연 import한다."""
    try:
        import serial  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pyserial이 설치되어 있지 않습니다. 실제 아두이노에 연결하려면 "
            "`pip install pyserial`로 설치하세요."
        ) from exc
    return serial.Serial(port=port, baudrate=baudrate, timeout=read_timeout_s, exclusive=True)


def _atexit_close(ref: "weakref.ReferenceType[MotionController]") -> None:
    ctrl = ref()
    if ctrl is not None:
        try:
            ctrl.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 메인 드라이버 클래스
# ---------------------------------------------------------------------------
class MotionController:
    """컨베이어 벨트와 턴테이블을 제어하는 스레드 안전 시리얼 드라이버.

    반드시 ``with MotionController(config) as motion:`` 형태로 사용한다.
    버전 확인(VER)에 실패하면 다른 명령을 절대 보내지 않고 포트를 닫는다.
    정상 종료나 예외 발생 시 검증된 연결에 한해 전체 정지(STOP)를 보낸다.
    """

    def __init__(
        self,
        config: MotionConfig,
        *,
        serial_conn: Any = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        enable_heartbeat: bool = True,
    ) -> None:
        self.config = config
        self._injected_serial = serial_conn
        self._serial: Any = None
        self._clock = clock
        self._sleep = sleeper
        self._enable_heartbeat = enable_heartbeat

        self._io_lock = threading.RLock()
        self._seq = 0
        self._verified = False
        self._firmware: FirmwareInfo | None = None
        self._last_status: MotionStatus | None = None
        self._last_tx_time = 0.0

        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._belt_cancel = threading.Event()
        self._stop_event = threading.Event()
        self._belt_locked = False
        self._heartbeat_error: Exception | None = None

        atexit.register(_atexit_close, weakref.ref(self))

    @property
    def firmware(self) -> FirmwareInfo:
        if self._firmware is None:
            raise MotionError("아두이노에 연결되어 있지 않습니다.")
        return self._firmware

    @property
    def is_connected(self) -> bool:
        return self._verified and self._serial is not None

    def __enter__(self) -> "MotionController":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def connect(self) -> FirmwareInfo:
        """시리얼 포트를 열고 VER 응답으로 펌웨어를 검증한 뒤 하트비트를 시작한다."""
        if self._verified:
            return self.firmware

        if self._injected_serial is not None:
            self._serial = self._injected_serial
        else:
            if not self.config.port:
                raise ValueError(
                    "시리얼 포트가 설정되지 않았습니다. "
                    "YAML의 port 또는 --port에 `/dev/serial/by-id/...` 경로를 지정하세요."
                )
            read_timeout = min(0.1, self.config.command_timeout_s)
            try:
                self._serial = _open_serial_port(
                    self.config.port, self.config.baudrate, read_timeout
                )
            except OSError as exc:
                raise MotionError(
                    f"시리얼 포트({self.config.port})를 열 수 없습니다: {exc}. "
                    "케이블 연결, `/dev/serial/by-id/` 경로, dialout 그룹 권한을 확인하세요."
                ) from exc

        try:
            fw = self._handshake_verify()
            if (
                self.config.turntable.steps_per_rev is not None
                and self.config.turntable.steps_per_rev != fw.steps_per_rev
            ):
                raise MotionError(
                    f"설정 YAML의 steps_per_rev({self.config.turntable.steps_per_rev})와 "
                    f"아두이노 펌웨어 값({fw.steps_per_rev})이 다릅니다. 둘을 일치시키세요."
                )
            self._firmware = fw
            self._verified = True
            self._stop_event.clear()
            self._belt_cancel.clear()
            self._belt_locked = False
            self._heartbeat_error = None
            if self._enable_heartbeat:
                self._start_heartbeat()
            return fw
        except Exception:
            # 버전 확인에 실패하면 STOP 등 다른 명령을 절대 보내지 않고 바로 닫는다.
            self._verified = False
            self._firmware = None
            self._close_serial_only()
            raise

    def close(self) -> None:
        """하트비트를 멈추고, 검증된 연결이면 전체 정지(STOP)를 보낸 뒤 포트를 닫는다."""
        self._stop_heartbeat()
        was_verified = self._verified
        if was_verified and self._serial is not None:
            try:
                self._stop_event.set()
                self._belt_cancel.set()
                self._send_stop_command("STOP", timeout_s=min(0.5, self.config.command_timeout_s))
            except Exception:
                # 예외 종료나 연결 끊김 중에는 최선으로 정지 시도 후 포트 정리를 계속한다.
                pass
        self._verified = False
        self._close_serial_only()

    def _close_serial_only(self) -> None:
        ser = self._serial
        self._serial = None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def _handshake_verify(self) -> FirmwareInfo:
        """VER 명령만 보내 OmniScan 펌웨어인지 확인한다. 실패 시 다른 명령은 보내지 않는다."""
        deadline = self._clock() + self.config.connect_timeout_s
        saw_unexpected_bytes = False
        last_error: str | None = None

        while self._clock() < deadline:
            with self._io_lock:
                self._seq += 1
                seq = self._seq
                frame = encode_frame(seq, "VER")
                self._write_raw(frame)
                self._last_tx_time = self._clock()

            probe_deadline = min(deadline, self._clock() + min(0.4, self.config.command_timeout_s))
            while self._clock() < probe_deadline:
                raw = self._readline_raw()
                if not raw:
                    self._sleep(0.005)
                    continue

                # 유효한 프레임인지 검사
                try:
                    payload = decode_frame(raw)
                except ProtocolError as exc:
                    saw_unexpected_bytes = True
                    last_error = str(exc)
                    continue

                tokens = payload.split()
                if not tokens:
                    continue
                if tokens[0] == "EVT":
                    # 아두이노 부팅 알림(EVT BOOT ...)은 무시하고 VER 응답을 계속 기다린다.
                    continue
                if tokens[0] == "OK" and len(tokens) >= 4:
                    try:
                        resp_seq = int(tokens[1])
                    except ValueError:
                        saw_unexpected_bytes = True
                        continue
                    if resp_seq < seq:
                        continue
                    if resp_seq == seq and tokens[2] == "VER":
                        return self._parse_ver_info(tokens[3:])
                saw_unexpected_bytes = True
                last_error = f"예상치 못한 응답: {payload!r}"

        port_hint = self.config.port or "(주입된 시리얼)"
        if saw_unexpected_bytes:
            raise WrongDeviceError(
                f"포트({port_hint})에서 OmniScan 모션 펌웨어 버전 응답이 오지 않았습니다 "
                f"({last_error or '알 수 없는 데이터 수신'}). "
                "다른 장비(예: SO-101 팔 어댑터)가 꽂혀 있을 수 있으므로 다른 명령을 보내지 않고 닫았습니다. "
                "`/dev/serial/by-id/` 경로를 다시 확인하세요."
            )
        raise MotionTimeoutError(
            f"포트({port_hint})에서 {self.config.connect_timeout_s:.1f}초 동안 버전 응답이 없습니다. "
            "아두이노 전원·USB 케이블·보드레이트(115200)·펌웨어 업로드를 확인하세요."
        )

    @staticmethod
    def _parse_ver_info(kv_tokens: list[str]) -> FirmwareInfo:
        kv = _parse_kv(kv_tokens)
        device_id = kv.get("id")
        if device_id != EXPECTED_DEVICE_ID:
            raise WrongDeviceError(
                f"다른 장비가 연결되어 있습니다(수신 ID={device_id!r}, 필요={EXPECTED_DEVICE_ID!r}). "
                "안전을 위해 다른 명령을 보내지 않고 연결을 종료합니다."
            )
        try:
            proto = int(kv["proto"])
            fw_ver = kv["fw"]
            steps_rev = int(kv["steps_rev"])
            wd_ms = int(kv["wd_ms"])
            belt_max_ms = int(kv["belt_max_ms"])
        except (KeyError, ValueError) as exc:
            raise ProtocolError(f"버전 응답 필드가 누락되었거나 잘못되었습니다: {kv}") from exc
        if proto != EXPECTED_PROTO_VER:
            raise WrongDeviceError(
                f"지원하지 않는 프로토콜 버전입니다(아두이노={proto}, 드라이버={EXPECTED_PROTO_VER})."
            )
        if steps_rev <= 0 or wd_ms <= 0 or belt_max_ms <= 0:
            raise ProtocolError(
                f"펌웨어 설정값이 유효하지 않습니다: steps_rev={steps_rev}, "
                f"wd_ms={wd_ms}, belt_max_ms={belt_max_ms}"
            )
        return FirmwareInfo(
            device_id=device_id,
            proto_ver=proto,
            fw_ver=fw_ver,
            steps_per_rev=steps_rev,
            watchdog_ms=wd_ms,
            belt_max_run_ms=belt_max_ms,
        )

    def _write_raw(self, data: bytes) -> None:
        if self._serial is None:
            raise MotionError("시리얼 포트가 닫혀 있습니다.")
        try:
            self._serial.write(data)
            flush = getattr(self._serial, "flush", None)
            if callable(flush):
                flush()
        except OSError as exc:
            raise MotionError(f"시리얼 전송에 실패했습니다: {exc}") from exc

    def _readline_raw(self) -> bytes:
        if self._serial is None:
            raise MotionError("시리얼 포트가 닫혀 있습니다.")
        try:
            raw = self._serial.readline()
        except OSError as exc:
            raise MotionError(f"시리얼 수신에 실패했습니다: {exc}") from exc
        if isinstance(raw, str):
            return raw.encode("ascii", errors="replace")
        return bytes(raw or b"")

    def _send_command(self, command: str, *, timeout_s: float | None = None) -> list[str]:
        """명령을 전송하고 같은 시퀀스 번호의 OK 응답 본문 토큰을 반환한다."""
        if not self._verified or self._serial is None:
            raise MotionError("아두이노에 연결되어 있지 않습니다. 먼저 connect() 또는 with 문을 사용하세요.")
        effective_timeout = self.config.command_timeout_s if timeout_s is None else timeout_s

        with self._io_lock:
            if command not in ("PING", "BSTOP", "STOP"):
                self._raise_if_heartbeat_error()
            self._seq += 1
            seq = self._seq
            frame = encode_frame(seq, command)
            self._write_raw(frame)
            self._last_tx_time = self._clock()

            deadline = self._clock() + effective_timeout
            while self._clock() < deadline:
                raw = self._readline_raw()
                if not raw:
                    self._sleep(0.002)
                    continue

                payload = decode_frame(raw)
                tokens = payload.split()
                if not tokens:
                    raise ProtocolError("아두이노에서 빈 응답 프레임이 수신되었습니다.")

                kind = tokens[0]
                if kind == "EVT":
                    # 비동기 이벤트(부팅 등)는 건너뛰고 현재 명령 응답을 기다린다.
                    continue
                if kind not in ("OK", "ERR") or len(tokens) < 2:
                    raise ProtocolError(f"알 수 없는 응답 형식입니다: {payload!r}")

                try:
                    resp_seq = int(tokens[1])
                except ValueError as exc:
                    raise ProtocolError(f"응답 시퀀스 번호가 정수가 아닙니다: {payload!r}") from exc

                if kind == "ERR" and resp_seq == 0:
                    code = tokens[2] if len(tokens) >= 3 else "BAD_FRAME"
                    detail = _FW_ERR_KO.get(code, f"아두이노 오류({code})")
                    raise DeviceCommandError(code, f"명령({command}) 전송 오류: {detail}")

                if resp_seq < seq:
                    # 뒤늦게 도착한 이전 명령 응답은 무시하고 현재 시퀀스를 계속 기다린다.
                    continue
                if resp_seq > seq:
                    raise ProtocolError(
                        f"응답 시퀀스 번호가 어긋났습니다(기대={seq}, 수신={resp_seq}): {payload!r}"
                    )

                if kind == "ERR":
                    code = tokens[2] if len(tokens) >= 3 else "UNKNOWN"
                    detail = _FW_ERR_KO.get(code, f"아두이노 오류({code})")
                    raise DeviceCommandError(code, f"명령({command}) 거부: {detail}")

                return tokens[2:]

            raise MotionTimeoutError(
                f"명령({command}, seq={seq})에 대한 아두이노 응답이 "
                f"{effective_timeout:.2f}초 안에 오지 않았습니다."
            )

    def _send_stop_command(self, cmd: str, *, timeout_s: float | None = None) -> None:
        """정지 명령(BSTOP/STOP)을 여러 번 시도하고, 실패 시 하트비트를 끊어 워치독에 맡긴다."""
        last_exc: Exception | None = None
        with self._io_lock:
            for _ in range(_STOP_MAX_ATTEMPTS):
                try:
                    self._send_command(cmd, timeout_s=timeout_s)
                    return
                except MotionError as exc:
                    last_exc = exc
            self._belt_locked = True
            self._hb_stop.set()
        self._stop_heartbeat()
        raise MotionError(
            f"정지 명령({cmd}) 확인에 {_STOP_MAX_ATTEMPTS}회 모두 실패했습니다. "
            "안전을 위해 하트비트를 중단해 워치독이 벨트를 세우게 했으며, "
            f"다시 연결하기 전까지 새 벨트 명령을 거절합니다: {last_exc}"
        ) from last_exc

    def _ensure_belt_unlocked(self) -> None:
        if self._belt_locked:
            raise MotionError(
                "이전 정지 확인 실패로 벨트 제어가 잠겼습니다. 연결을 닫고 다시 연결한 뒤 사용하세요."
            )

    def _raise_if_heartbeat_error(self) -> None:
        with self._io_lock:
            err = self._heartbeat_error
            self._heartbeat_error = None
        if err is not None:
            raise MotionError(f"백그라운드 하트비트(PING) 중 오류가 발생했습니다: {err}") from err

    # -----------------------------------------------------------------------
    # 백그라운드 하트비트 (워치독 유지)
    # -----------------------------------------------------------------------
    def _effective_heartbeat_interval(self) -> float:
        wd_s = self.firmware.watchdog_ms / 1000.0
        return min(self.config.heartbeat_interval_s, max(0.05, wd_s / 4.0))

    def _start_heartbeat(self) -> None:
        self._hb_stop.clear()
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="omniscan-motion-heartbeat",
            daemon=True,
        )
        self._hb_thread.start()

    def _stop_heartbeat(self) -> None:
        self._hb_stop.set()
        thread = self._hb_thread
        self._hb_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _heartbeat_loop(self) -> None:
        interval = self._effective_heartbeat_interval()
        wait_step = min(0.05, interval / 2.0)
        while not self._hb_stop.wait(wait_step):
            with self._io_lock:
                if not self._verified or self._hb_stop.is_set():
                    break
                if (self._clock() - self._last_tx_time) < interval:
                    continue
                try:
                    self._send_command("PING")
                except Exception as exc:
                    self._heartbeat_error = exc

    # -----------------------------------------------------------------------
    # 흐름 코드용 고수준 제어 API
    # -----------------------------------------------------------------------
    def status(self) -> MotionStatus:
        """현재 벨트·턴테이블·홈 센서·워치독 상태를 조회한다."""
        body = self._send_command("STAT")
        if not body or body[0] != "STAT":
            raise ProtocolError(f"STAT 응답 형식이 잘못되었습니다: {body!r}")
        kv = _parse_kv(body[1:])
        try:
            st = MotionStatus(
                belt_cmd=int(kv["belt_cmd"]),
                belt_cur=int(kv["belt_cur"]),
                tt_pos=int(kv["tt_pos"]),
                tt_rem=int(kv["tt_rem"]),
                tt_state=kv["tt_state"],
                tt_res=kv["tt_res"],
                homed=(kv["homed"] == "1"),
                home_sw=(kv["home_sw"] == "1"),
                wd_tripped=(kv["wd"] == "1"),
                belt_limit_tripped=(kv["belt_lim"] == "1"),
                steps_per_rev=self.firmware.steps_per_rev,
            )
        except (KeyError, ValueError) as exc:
            raise ProtocolError(f"STAT 응답 필드가 누락되었거나 잘못되었습니다: {kv}") from exc
        self._last_status = st
        return st

    def _start_belt(self, signed_pct: int) -> None:
        """BELT 명령을 보낸다. 응답을 확인하지 못하면 이미 켜졌을 수 있으므로 정지시킨 뒤 오류를 낸다."""
        try:
            self._send_command(f"BELT {signed_pct}")
        except DeviceCommandError:
            raise  # 아두이노가 거절했다: 이 명령으로는 켜지지 않았다
        except MotionError:
            self._send_stop_command("BSTOP")
            raise

    def belt_run(self, direction: int, speed_cmd: int | None = None) -> int:
        """벨트를 지정 방향(+1 정방향 / -1 역방향)으로 구동한다. 반환값은 전송한 명령%."""
        self._ensure_belt_unlocked()
        if direction not in (1, -1):
            raise ValueError("방향은 +1(정방향) 또는 -1(역방향)이어야 합니다. 정지는 belt_stop()을 쓰세요.")
        cmd_pct = self.config.belt.resolve_command(direction, speed_cmd)
        signed = direction * cmd_pct
        self._stop_event.clear()
        self._belt_cancel.clear()
        self._start_belt(signed)
        return signed

    def belt_stop(self) -> None:
        """벨트만 정지한다(턴테이블 회전은 방해하지 않는다)."""
        self._belt_cancel.set()
        self._send_stop_command("BSTOP")

    def belt_move(self, mm: float, *, speed_cmd: int | None = None) -> BeltMoveEstimate:
        """보정한 속도·보정 거리로 시간을 계산해 벨트를 이동한다.

        벨트에 위치 센서(엔코더)가 없으므로 실제 이동 거리는 추정값이다.
        보정이 되어 있지 않으면 명령을 보내지 않고 CalibrationError를 낸다.
        """
        self._ensure_belt_unlocked()
        if not math.isfinite(mm):
            raise ValueError("이동 거리(mm)는 유한한 숫자여야 합니다.")
        if mm == 0:
            return BeltMoveEstimate(
                requested_mm=0.0,
                estimated_mm=0.0,
                direction=0,
                command_pct=0,
                run_seconds=0.0,
                speed_mm_s=0.0,
                offset_mm=0.0,
                is_estimated=True,
            )

        direction, cmd_pct, speed_mm_s, offset_mm, run_seconds = self.config.belt.plan_move(
            mm, speed_cmd=speed_cmd
        )
        limit_s = self.firmware.belt_max_run_ms / 1000.0
        if run_seconds >= limit_s:
            raise ValueError(
                f"{abs(mm):.0f}mm 이동에는 {run_seconds:.1f}초가 필요한데 펌웨어가 {limit_s:.1f}초에 벨트를 세웁니다. "
                "나눠서 이동하거나 더 빠른 명령값을 쓰세요."
            )
        self._stop_event.clear()
        self._belt_cancel.clear()
        self._start_belt(direction * cmd_pct)
        aborted = False
        start = self._clock()
        deadline = start + run_seconds
        try:
            while True:
                if self._belt_cancel.is_set() or self._stop_event.is_set():
                    aborted = True
                    break
                remaining = deadline - self._clock()
                if remaining <= 0:
                    break
                self._sleep(min(0.02, remaining))
        finally:
            if not self._stop_event.is_set():
                self._send_stop_command("BSTOP")

        if aborted:
            raise MotionStoppedError("벨트 이동 중 정지 명령으로 중단되었습니다.")
        self._raise_if_heartbeat_error()

        actual_run = max(0.0, self._clock() - start)
        estimated_dist = direction * (actual_run * speed_mm_s + offset_mm)
        return BeltMoveEstimate(
            requested_mm=float(mm),
            estimated_mm=estimated_dist,
            direction=direction,
            command_pct=cmd_pct,
            run_seconds=run_seconds,
            speed_mm_s=speed_mm_s,
            offset_mm=offset_mm,
            is_estimated=True,
        )

    def home(self, *, timeout_s: float | None = None) -> MotionStatus:
        """홈 센서를 찾을 때까지 턴테이블을 회전해 기준 위치(0도)를 잡는다."""
        limit = self.config.turntable.home_timeout_s if timeout_s is None else timeout_s
        self._stop_event.clear()
        self._send_command("HOME")
        st = self._wait_turntable_done(limit, action_label="홈 찾기")
        if not st.homed:
            raise HomingError(f"홈 찾기가 정상 완료되지 않았습니다(tt_res={st.tt_res}).")
        return st

    def turn_relative_steps(self, steps: int, *, timeout_s: float | None = None) -> MotionStatus:
        """턴테이블을 현재 위치에서 지정 스텝만큼 상대 회전한다."""
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise ValueError("스텝 수는 정수여야 합니다.")
        if steps == 0:
            return self.status()
        limit = self.config.turntable.turn_timeout_s if timeout_s is None else timeout_s
        self._stop_event.clear()
        self._send_command(f"TREL {steps}")
        return self._wait_turntable_done(limit, action_label="턴테이블 회전")

    def turn_relative_deg(self, deg: float, *, timeout_s: float | None = None) -> MotionStatus:
        """턴테이블을 현재 위치에서 지정 각도만큼 상대 회전한다(홈 전 수동 점검용)."""
        if not math.isfinite(deg):
            raise ValueError("각도는 유한한 숫자여야 합니다.")
        steps = int(round((deg / 360.0) * self.firmware.steps_per_rev))
        return self.turn_relative_steps(steps, timeout_s=timeout_s)

    def turn_start(self, deg: float, *, shortest: bool = False) -> int:
        """홈 기준 절대 각도(도)로 비차단 회전을 시작하고 전송한 스텝 차이를 반환한다."""
        if not math.isfinite(deg):
            raise ValueError("목표 각도는 유한한 숫자여야 합니다.")
        cur = self.status()
        if not cur.homed:
            raise NotHomedError(
                "턴테이블 홈이 잡혀 있지 않습니다. 절대 각도 이동 전에 home()을 먼저 실행하세요."
            )
        steps_per_rev = self.firmware.steps_per_rev
        target_step = int(round((deg / 360.0) * steps_per_rev))
        if shortest:
            delta = (target_step - cur.tt_pos) % steps_per_rev
            if delta > steps_per_rev / 2.0:
                delta -= steps_per_rev
            delta = int(delta)
        else:
            delta = target_step - cur.tt_pos
        self._stop_event.clear()
        self._send_command(f"TREL {delta}")
        return delta

    def turning(self) -> bool:
        """턴테이블이 아직 움직이는 중이면 True, 정상 완료면 False를 반환한다.

        정지 명령으로 중단되었거나 홈 찾기 등에 실패한 상태면 예외를 낸다.
        """
        st = self.status()
        if st.tt_state != "IDLE":
            return True
        if st.tt_res == "ABORTED":
            raise MotionStoppedError("턴테이블 동작 중 전체 정지가 실행되었습니다.")
        if st.tt_res == "HOME_TIMEOUT":
            raise HomingError(
                "턴테이블이 한 바퀴 넘게 돌았지만 홈 센서가 감지되지 않았습니다. "
                "ONE022 센서 배선, 감지편 위치, HOME_ACTIVE_HIGH 설정을 확인하세요."
            )
        if st.tt_res == "HOME_STUCK":
            raise HomingError(
                "홈 센서가 계속 가려진 상태라 홈 찾기를 끝낼 수 없습니다. "
                "센서 슬롯과 감지편 간섭 또는 극성 설정을 확인하세요."
            )
        if st.tt_res != "OK":
            raise MotionError(f"턴테이블 동작이 비정상 종료되었습니다(tt_res={st.tt_res}).")
        return False

    def turn_to(
        self,
        deg: float,
        *,
        timeout_s: float | None = None,
        shortest: bool = False,
    ) -> MotionStatus:
        """홈 기준 절대 각도(도)로 이동하고 완료될 때까지 기다린다."""
        self.turn_start(deg, shortest=shortest)
        limit = self.config.turntable.turn_timeout_s if timeout_s is None else timeout_s
        return self._wait_turntable_done(limit, action_label="턴테이블 회전")

    def stop_all(self) -> None:
        """벨트와 턴테이블을 즉시 모두 정지한다."""
        self._belt_cancel.set()
        self._stop_event.set()
        self._send_stop_command("STOP")

    def _wait_turntable_done(self, timeout_s: float, *, action_label: str) -> MotionStatus:
        deadline = self._clock() + timeout_s
        poll_s = self.config.turntable.poll_interval_s
        while self.turning():
            remaining = deadline - self._clock()
            if remaining <= 0:
                try:
                    self.stop_all()
                except Exception:
                    pass
                raise MotionTimeoutError(
                    f"{action_label}이(가) {timeout_s:.1f}초 안에 끝나지 않아 전체 정지를 보냈습니다."
                )
            self._sleep(min(poll_s, remaining))
        assert self._last_status is not None
        return self._last_status


# ---------------------------------------------------------------------------
# CLI 점검·보정 도구 (`python -m real.motion ...`)
# ---------------------------------------------------------------------------
def _load_cli_config(args: argparse.Namespace) -> MotionConfig:
    if args.config:
        cfg = MotionConfig.from_yaml(args.config)
    else:
        cfg = MotionConfig()
    if args.port:
        cfg.port = args.port
    return cfg


def _format_status(fw: FirmwareInfo, st: MotionStatus) -> str:
    return (
        f"[펌웨어] id={fw.device_id} proto={fw.proto_ver} fw={fw.fw_ver} "
        f"steps_rev={fw.steps_per_rev} wd_ms={fw.watchdog_ms} belt_max_ms={fw.belt_max_run_ms}\n"
        f"[벨트]   목표={st.belt_cmd}% 현재={st.belt_cur}% "
        f"워치독정지={'발생' if st.wd_tripped else '정상'} "
        f"최대구동정지={'발생' if st.belt_limit_tripped else '정상'}\n"
        f"[턴테이블] 상태={st.tt_state} 결과={st.tt_res} "
        f"위치={st.tt_pos}스텝({st.tt_deg:.2f}도) 남은스텝={st.tt_rem} "
        f"홈완료={'예' if st.homed else '아니오'} 홈센서={'감지됨(가려짐)' if st.home_sw else '열림'}"
    )


def _prompt_float(
    prompt: str,
    *,
    stdin: TextIO,
    stdout: TextIO,
    allow_negative: bool = False,
) -> float:
    while True:
        stdout.write(prompt)
        stdout.flush()
        line = stdin.readline()
        if not line:
            raise EOFError("입력이 종료되어 보정을 취소했습니다.")
        try:
            val = float(line.strip())
        except ValueError:
            stdout.write("숫자를 입력해 주세요.\n")
            continue
        if not math.isfinite(val) or (not allow_negative and val <= 0):
            msg = "유한한 숫자를 입력해 주세요.\n" if allow_negative else "0보다 큰 숫자를 입력해 주세요.\n"
            stdout.write(msg)
            continue
        return val


def _run_belt_pulse_duration(
    motion: MotionController,
    direction: int,
    cmd_pct: int,
    seconds: float,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    motion.belt_run(direction, speed_cmd=cmd_pct)
    try:
        sleeper(seconds)
    finally:
        motion.belt_stop()


def _cmd_calibrate_belt(
    args: argparse.Namespace,
    motion: MotionController,
    cfg: MotionConfig,
    *,
    stdin: TextIO,
    stdout: TextIO,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    direction = 1 if args.dir == "forward" else -1
    dir_ko = "정방향(+)" if direction > 0 else "역방향(-)"
    cmd_pct = int(args.cmd)
    if not (1 <= cmd_pct <= 100):
        raise ValueError("--cmd는 1~100 정수여야 합니다.")

    if args.single:
        seconds = float(args.seconds)
        if not (0.1 <= seconds <= 5.0):
            raise ValueError("--seconds는 0.1~5.0초 범위여야 합니다.")
        stdout.write(
            f"[동작 예고] 벨트가 {dir_ko} 명령 {cmd_pct}%로 {seconds:.2f}초 동안 움직입니다. "
            "벨트 위에 테이프 표시만 두고 장애물을 치우세요.\n"
        )
        if not args.yes:
            stdout.write("준비되면 Enter를 누르세요...")
            stdout.flush()
            stdin.readline()
        _run_belt_pulse_duration(motion, direction, cmd_pct, seconds, sleeper=sleeper)
        dist_mm = _prompt_float("이동한 총 거리(mm)를 입력하세요: ", stdin=stdin, stdout=stdout)
        offset_mm = _prompt_float(
            "보정 거리 offset_mm (거리 = 속도×시간 + offset_mm, 음수 가능, 모르면 0): ",
            stdin=stdin,
            stdout=stdout,
            allow_negative=True,
        )
        if dist_mm <= offset_mm:
            raise ValueError("총 이동 거리가 보정 거리보다 커야 속도를 계산할 수 있습니다.")
        speed_mm_s = (dist_mm - offset_mm) / seconds
    else:
        t1 = float(args.short_seconds)
        t2 = float(args.seconds)
        if not (0.1 <= t1 < t2 <= 5.0):
            raise ValueError("구동 시간은 0.1 <= short_seconds < seconds <= 5.0 이어야 합니다.")
        stdout.write(
            f"[벨트 보정] 같은 명령({dir_ko} {cmd_pct}%)으로 두 번({t1:.2f}초, {t2:.2f}초) 돌려 "
            "속도(mm/s)와 보정 거리(offset_mm)를 함께 계산합니다.\n"
        )
        stdout.write(
            f"[동작 예고 1/2] 벨트가 {dir_ko} 명령 {cmd_pct}%로 {t1:.2f}초 동안 움직입니다. "
            "시작 위치를 표시하고 장애물을 치우세요.\n"
        )
        if not args.yes:
            stdout.write("준비되면 Enter를 누르세요...")
            stdout.flush()
            stdin.readline()
        _run_belt_pulse_duration(motion, direction, cmd_pct, t1, sleeper=sleeper)
        d1 = _prompt_float(f"1차({t1:.2f}초) 이동 거리(mm): ", stdin=stdin, stdout=stdout)

        stdout.write(
            f"[동작 예고 2/2] 벨트가 {dir_ko} 명령 {cmd_pct}%로 {t2:.2f}초 동안 움직입니다. "
            "다시 시작 위치를 맞춘 뒤 진행하세요.\n"
        )
        if not args.yes:
            stdout.write("준비되면 Enter를 누르세요...")
            stdout.flush()
            stdin.readline()
        _run_belt_pulse_duration(motion, direction, cmd_pct, t2, sleeper=sleeper)
        d2 = _prompt_float(f"2차({t2:.2f}초) 이동 거리(mm): ", stdin=stdin, stdout=stdout)

        if d2 <= d1:
            raise ValueError(f"2차 이동 거리({d2}mm)가 1차({d1}mm)보다 커야 합니다. 다시 측정하세요.")
        speed_mm_s = (d2 - d1) / (t2 - t1)
        offset_mm = d1 - speed_mm_s * t1

    point = BeltSpeedPoint(speed_mm_s=round(speed_mm_s, 3), offset_mm=round(offset_mm, 3))
    table = cfg.belt.forward if direction > 0 else cfg.belt.reverse
    table[cmd_pct] = point
    if cfg.belt.default_command is None:
        cfg.belt.default_command = cmd_pct

    save_path = Path(args.save or args.config)
    cfg.save_yaml(save_path)
    stdout.write(
        f"[보정 저장 완료] {dir_ko} 명령 {cmd_pct}% -> 속도 {point.speed_mm_s:.2f} mm/s, "
        f"보정 거리 {point.offset_mm:+.2f} mm (파일: {save_path})\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m real.motion",
        description="OmniScan 컨베이어 벨트·턴테이블 시리얼 점검 및 보정 도구",
    )
    parser.add_argument("--config", type=Path, help="설정 YAML 경로 (예: real/motion.yaml)")
    parser.add_argument("--port", help="시리얼 포트 경로 덮어쓰기 (권장: /dev/serial/by-id/...)")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="펌웨어 버전과 현재 상태 조회 (모터를 움직이지 않음)")

    p_pulse = sub.add_parser("belt-pulse", help="벨트를 짧은 시간 동안 시험 구동")
    p_pulse.add_argument("--dir", choices=("forward", "reverse"), default="forward", help="방향")
    p_pulse.add_argument("--cmd", type=int, help="명령값 1~100%% (생략 시 YAML default_command)")
    p_pulse.add_argument("--seconds", type=float, default=0.5, help="구동 시간(초, 최대 5.0)")

    p_move = sub.add_parser("belt-move", help="보정된 속도·보정 거리로 추정 거리만큼 벨트 이동")
    p_move.add_argument("--mm", type=float, required=True, help="이동 거리(mm, 음수면 역방향)")
    p_move.add_argument("--cmd", type=int, help="명령값 1~100%% (생략 시 YAML default_command)")

    p_turn = sub.add_parser("turn", help="턴테이블 회전 (기본은 상대 회전, --absolute는 홈 기준)")
    grp = p_turn.add_mutually_exclusive_group(required=True)
    grp.add_argument("--deg", type=float, help="회전 각도(도)")
    grp.add_argument("--steps", type=int, help="상대 회전 스텝 수")
    p_turn.add_argument("--absolute", action="store_true", help="홈 기준 절대 각도로 이동(turn_to)")

    sub.add_parser("home", help="턴테이블 홈 찾기 실행")
    sub.add_parser("stop", help="벨트와 턴테이블 즉시 전체 정지")

    p_cal = sub.add_parser("calibrate-belt", help="벨트를 정해진 시간 돌려 속도와 보정 거리를 실측·저장")
    p_cal.add_argument("--dir", choices=("forward", "reverse"), default="forward", help="보정할 방향")
    p_cal.add_argument("--cmd", type=int, required=True, help="보정할 명령값(1~100%%)")
    p_cal.add_argument("--short-seconds", type=float, default=0.5, help="1차 짧은 구동 시간(초)")
    p_cal.add_argument("--seconds", type=float, default=1.5, help="2차(또는 단일) 구동 시간(초)")
    p_cal.add_argument("--single", action="store_true", help="1회 구동으로 속도·보정 거리 직접 입력")
    p_cal.add_argument("--save", type=Path, help="저장할 YAML 경로 (생략 시 --config 경로에 저장)")
    p_cal.add_argument("--yes", action="store_true", help="구동 전 Enter 확인 생략")

    p_frame = sub.add_parser("frame", help="시리얼 모니터 수동 입력용 검사합 포함 명령 줄 생성")
    p_frame.add_argument("seq", type=int, help="시퀀스 번호 (1 이상 정수)")
    p_frame.add_argument("cmd_tokens", nargs="+", help="명령어와 인자 (예: VER, BELT 40, STOP)")

    return parser


def run_cli(
    argv: list[str] | None = None,
    *,
    serial_conn: Any = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    in_io = sys.stdin if stdin is None else stdin
    out_io = sys.stdout if stdout is None else stdout
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "frame":
        frame = encode_frame(args.seq, " ".join(args.cmd_tokens)).decode("ascii").rstrip("\n")
        out_io.write(frame + "\n")
        return 0

    if args.command == "calibrate-belt" and not (args.save or args.config):
        parser.error("calibrate-belt는 결과를 저장할 --config 또는 --save YAML 경로가 필요합니다.")

    cfg = _load_cli_config(args)
    if args.command == "belt-pulse" and not (0.05 <= args.seconds <= 5.0):
        parser.error("--seconds는 안전을 위해 0.05~5.0초 사이로 지정하세요.")

    with MotionController(cfg, serial_conn=serial_conn, sleeper=sleeper) as motion:
        if args.command == "status":
            st = motion.status()
            out_io.write(_format_status(motion.firmware, st) + "\n")
            return 0

        if args.command == "stop":
            motion.stop_all()
            out_io.write("[완료] 벨트와 턴테이블 전체 정지(STOP)를 보냈습니다.\n")
            return 0

        if args.command == "belt-pulse":
            direction = 1 if args.dir == "forward" else -1
            dir_ko = "정방향(+)" if direction > 0 else "역방향(-)"
            cmd_pct = cfg.belt.resolve_command(direction, args.cmd)
            out_io.write(
                f"[동작 예고] 벨트가 {dir_ko} 명령 {cmd_pct}%로 {args.seconds:.2f}초 동안 움직입니다. "
                "벨트 위 장애물이 없는지 확인하세요.\n"
            )
            out_io.flush()
            _run_belt_pulse_duration(motion, direction, cmd_pct, args.seconds, sleeper=sleeper)
            out_io.write("[완료] 벨트 시험 구동을 마치고 정지했습니다.\n")
            return 0

        if args.command == "belt-move":
            if args.mm != 0:
                direction, cmd_pct, speed_mm_s, offset_mm, run_s = cfg.belt.plan_move(
                    args.mm, speed_cmd=args.cmd
                )
                dir_ko = "정방향(+)" if direction > 0 else "역방향(-)"
                out_io.write(
                    f"[동작 예고] 벨트가 {dir_ko} 명령 {cmd_pct}%로 약 {run_s:.2f}초 동안 움직입니다 "
                    f"(목표 {args.mm:+.1f}mm, 속도 {speed_mm_s:.1f}mm/s, 보정거리 {offset_mm:+.1f}mm — 엔코더 없는 추정 이동).\n"
                )
                out_io.flush()
            est = motion.belt_move(args.mm, speed_cmd=args.cmd)
            out_io.write(
                f"[완료] 벨트 추정 이동: 요청={est.requested_mm:+.1f}mm, "
                f"추정={est.estimated_mm:+.1f}mm (엔코더 없음: 추정값)\n"
            )
            return 0

        if args.command == "turn":
            if args.steps is not None:
                if args.absolute:
                    parser.error("--absolute는 --deg와 함께 사용하세요.")
                out_io.write(
                    f"[동작 예고] 턴테이블이 상대 {args.steps:+d}스텝 회전합니다. "
                    "상판 주변 간섭이 없는지 확인하세요.\n"
                )
                out_io.flush()
                st = motion.turn_relative_steps(args.steps)
            elif args.absolute:
                out_io.write(
                    f"[동작 예고] 턴테이블이 홈 기준 절대 각도 {args.deg:.2f}도로 회전합니다. "
                    "상판 주변 간섭이 없는지 확인하세요.\n"
                )
                out_io.flush()
                st = motion.turn_to(args.deg)
            else:
                out_io.write(
                    f"[동작 예고] 턴테이블이 상대 {args.deg:+.2f}도 회전합니다. "
                    "상판 주변 간섭이 없는지 확인하세요.\n"
                )
                out_io.flush()
                st = motion.turn_relative_deg(args.deg)
            out_io.write(
                f"[완료] 턴테이블 현재 위치: {st.tt_pos}스텝 ({st.tt_deg:.2f}도)\n"
            )
            return 0

        if args.command == "home":
            out_io.write(
                "[동작 예고] 턴테이블이 홈 센서를 찾을 때까지 최대 한 바퀴 조금 넘게 회전합니다. "
                "상판 위를 비우고 센서 간섭이 없는지 확인하세요.\n"
            )
            out_io.flush()
            st = motion.home()
            out_io.write(
                f"[완료] 턴테이블 홈 찾기 성공: 위치={st.tt_pos}스텝 ({st.tt_deg:.2f}도)\n"
            )
            return 0

        if args.command == "calibrate-belt":
            _cmd_calibrate_belt(args, motion, cfg, stdin=in_io, stdout=out_io, sleeper=sleeper)
            return 0

    return 1


def main() -> None:
    try:
        code = run_cli()
    except (MotionError, ValueError, FileNotFoundError, ImportError, EOFError) as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[중단] 사용자 취소로 전체 정지 후 종료합니다.", file=sys.stderr)
        sys.exit(130)
    sys.exit(code)


if __name__ == "__main__":
    main()
