"""Orbbec Astra S를 LeRobot 0.7.1 `Camera` 인터페이스로 연결하는 어댑터.

실제 장치 입출력은 기존 `real.cameras.AstraBackend`를 그대로 사용한다.
`import openni`는 장치를 여는 `AstraBackend.open()` 안에서만 실행된다.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import CameraConfig, ColorMode, Cv2Rotation
from lerobot.cameras.utils import get_cv2_rotation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from real.cameras import (
    AstraBackend,
    CameraBackend,
    CameraTimeoutError,
    RawFrame,
    _normalize_rgb,
    discover_cameras,
)

logger = logging.getLogger(__name__)

_DEFAULT_WIDTH = 640
_DEFAULT_HEIGHT = 480
_DEFAULT_FPS = 30
_MAX_CONSECUTIVE_ERRORS = 10


@CameraConfig.register_subclass("astra")
@dataclass(kw_only=True)
class AstraCameraConfig(CameraConfig):
    """Orbbec Astra S 컬러 스트림용 LeRobot 카메라 설정."""

    fps: int | None = _DEFAULT_FPS
    width: int | None = _DEFAULT_WIDTH
    height: int | None = _DEFAULT_HEIGHT
    device: str | None = None
    redist_path: str | None = None
    mirror: bool = False
    color_mode: ColorMode = ColorMode.RGB
    rotation: Cv2Rotation = Cv2Rotation.NO_ROTATION
    warmup_frames: int = 5
    read_timeout_s: float = 2.0

    def __post_init__(self) -> None:
        self.color_mode = ColorMode(self.color_mode)
        self.rotation = Cv2Rotation(self.rotation)
        if self.width is not None and int(self.width) <= 0:
            raise ValueError(f"width는 양수여야 합니다: {self.width}")
        if self.height is not None and int(self.height) <= 0:
            raise ValueError(f"height는 양수여야 합니다: {self.height}")
        if self.fps is not None and int(self.fps) <= 0:
            raise ValueError(f"fps는 양수여야 합니다: {self.fps}")
        if self.warmup_frames < 0:
            raise ValueError(f"warmup_frames는 0 이상이어야 합니다: {self.warmup_frames}")
        if self.read_timeout_s <= 0:
            raise ValueError(f"read_timeout_s는 양수여야 합니다: {self.read_timeout_s}")


class AstraCamera(Camera):
    """`AstraBackend`를 감싸 LeRobot 0.7.1 `Camera` 규약을 구현한다.

    - 백그라운드 스레드가 컬러 프레임을 계속 읽고 최신 프레임과 단조 시각을 갱신한다.
    - `read()`는 호출 이후 새로 들어온 프레임만 돌려준다.
    - `async_read()`는 직전 호출에서 이미 소비한 프레임을 다시 주지 않고 새 프레임을 기다린다.
    - `read_latest(max_age_ms)`는 최신 프레임이 `max_age_ms`보다 오래되면 `TimeoutError`를 낸다.
    """

    use_rgb: bool = True

    def __init__(
        self,
        config: AstraCameraConfig,
        *,
        backend_factory: Callable[[str, dict[str, Any]], CameraBackend] | None = None,
    ) -> None:
        super().__init__(config)
        self.config = config
        self.color_mode = config.color_mode
        self.rotation = get_cv2_rotation(config.rotation)
        self._backend_factory = backend_factory or (lambda name, cfg: AstraBackend(name, cfg))

        self.capture_width = int(config.width or _DEFAULT_WIDTH)
        self.capture_height = int(config.height or _DEFAULT_HEIGHT)
        self.fps = int(config.fps or _DEFAULT_FPS)
        if self.rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            self.width, self.height = self.capture_height, self.capture_width
        else:
            self.width, self.height = self.capture_width, self.capture_height

        self._backend: CameraBackend | None = None
        self._connected = False
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_frame: NDArray[Any] | None = None
        self._latest_timestamp: float | None = None
        self._latest_seq = 0
        self._consumed_seq = 0
        self._thread_error: BaseException | None = None

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.config.device or 'any'})"

    @property
    def is_connected(self) -> bool:
        return self._connected and self._backend is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """장치를 열지 않고 sysfs에서 Orbbec USB 장치(VID 2bc5) 연결 목록을 읽는다."""
        found = discover_cameras().get("orbbec", [])
        return [
            {
                "name": item.get("product") or "Orbbec Astra S",
                "type": "astra",
                "id": item.get("bus_path", ""),
                "vid": item.get("vid", ""),
                "pid": item.get("pid", ""),
                "default_stream_profile": {
                    "width": _DEFAULT_WIDTH,
                    "height": _DEFAULT_HEIGHT,
                    "fps": _DEFAULT_FPS,
                },
            }
            for item in found
        ]

    def _backend_config(self) -> dict[str, Any]:
        return {
            "kind": "astra",
            "device": self.config.device,
            "resolution": [self.capture_width, self.capture_height],
            "fps": int(self.fps or _DEFAULT_FPS),
            "mono": False,
            "astra": {
                "redist_path": self.config.redist_path,
                "registration": True,
                "mirror": bool(self.config.mirror),
                "sync": False,
            },
        }

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        backend = self._backend_factory("top", self._backend_config())
        try:
            applied = backend.open()
            act_res = applied.get("resolution") if isinstance(applied, dict) else None
            if act_res is not None:
                act_w, act_h = int(act_res[0]), int(act_res[1])
                if (act_w, act_h) != (self.capture_width, self.capture_height):
                    raise RuntimeError(
                        f"{self} 해상도 불일치: 요청 {self.capture_width}x{self.capture_height}, "
                        f"실제 {act_w}x{act_h}"
                    )

            self._backend = backend
            self._connected = True
            with self._frame_cond:
                self._latest_frame = None
                self._latest_timestamp = None
                self._latest_seq = 0
                self._consumed_seq = 0
                self._thread_error = None

            if warmup and self.config.warmup_frames > 0:
                for _ in range(self.config.warmup_frames):
                    raw = backend.read(depth=False, timeout_s=self.config.read_timeout_s)
                    self._postprocess(raw)

            self._start_read_thread()

            if warmup:
                self.async_read(timeout_ms=max(1000.0, self.config.read_timeout_s * 1000.0))
        except BaseException:
            self._cleanup_resources(backend=backend)
            raise

        logger.info("%s connected.", self)

    def _postprocess(self, raw: RawFrame) -> NDArray[np.uint8]:
        rgb = _normalize_rgb(raw.rgb, raw.color_order, mono=False)
        h, w, c = rgb.shape
        if h != self.capture_height or w != self.capture_width:
            raise RuntimeError(
                f"{self} 프레임 크기 불일치: 기대 {self.capture_width}x{self.capture_height}, 실제 {w}x{h}"
            )
        if c != 3:
            raise RuntimeError(f"{self} 프레임 채널 수 오류: 기대 3, 실제 {c}")

        out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if self.color_mode == ColorMode.BGR else rgb
        if self.rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
            out = cv2.rotate(out, self.rotation)
        return np.ascontiguousarray(out, dtype=np.uint8)

    def _read_loop(self) -> None:
        stop_event = self._stop_event
        backend = self._backend
        if stop_event is None or backend is None:
            return

        failures = 0
        poll_timeout = min(float(self.config.read_timeout_s), 0.5)
        while not stop_event.is_set():
            try:
                raw = backend.read(depth=False, timeout_s=poll_timeout)
                frame = self._postprocess(raw)
                now = time.perf_counter()
                with self._frame_cond:
                    self._latest_frame = frame
                    self._latest_timestamp = now
                    self._latest_seq += 1
                    self._frame_cond.notify_all()
                failures = 0
            except CameraTimeoutError:
                continue
            except DeviceNotConnectedError:
                break
            except Exception as exc:  # noqa: BLE001
                if stop_event.is_set():
                    break
                failures += 1
                logger.warning("%s 프레임 읽기 오류(%d/%d): %s", self, failures, _MAX_CONSECUTIVE_ERRORS, exc)
                if failures > _MAX_CONSECUTIVE_ERRORS:
                    with self._frame_cond:
                        self._thread_error = RuntimeError(f"{self} 연속 읽기 실패 한도 초과: {exc}")
                        self._frame_cond.notify_all()
                    break

    def _start_read_thread(self) -> None:
        self._stop_read_thread()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._read_loop, name=f"{self}_read_loop", daemon=True)
        self._thread.start()

    def _stop_read_thread(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                logger.warning("%s 읽기 스레드가 제한 시간 안에 끝나지 않았습니다.", self)
        self._thread = None
        self._stop_event = None
        with self._frame_cond:
            self._latest_frame = None
            self._latest_timestamp = None
            self._latest_seq = 0
            self._consumed_seq = 0
            self._frame_cond.notify_all()

    def _cleanup_resources(self, *, backend: CameraBackend | None = None) -> None:
        target = backend if backend is not None else self._backend
        thread = self._thread
        self._connected = False
        try:
            self._stop_read_thread()
        finally:
            self._backend = None
            if target is not None:
                try:
                    target.close()
                except Exception:  # noqa: BLE001
                    logger.exception("%s 백엔드 닫기 중 오류", self)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

    def _ensure_thread_alive(self) -> None:
        if self._thread_error is not None:
            raise self._thread_error
        if self._thread is None or not self._thread.is_alive():
            raise RuntimeError(f"{self} 읽기 스레드가 실행 중이 아닙니다.")

    def _wait_for_seq_after(self, min_seq: int, timeout_s: float) -> tuple[NDArray[np.uint8], int]:
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        with self._frame_cond:
            while self._latest_seq <= min_seq:
                if self._thread_error is not None:
                    raise self._thread_error
                if self._thread is None or not self._thread.is_alive():
                    raise RuntimeError(f"{self} 읽기 스레드가 종료되었습니다.")
                remain = deadline - time.perf_counter()
                if remain <= 0:
                    raise TimeoutError(
                        f"{self} 새 프레임 대기 시간 초과 ({timeout_s * 1000.0:.1f} ms)."
                    )
                self._frame_cond.wait(timeout=remain)
            frame = self._latest_frame
            seq = self._latest_seq
        if frame is None:
            raise RuntimeError(f"{self} 내부 오류: 프레임 번호가 증가했지만 프레임이 비어 있습니다.")
        return frame, seq

    @check_if_not_connected
    def read(self) -> NDArray[np.uint8]:
        """호출 시점 이후 새로 도착한 프레임 1장을 동기식으로 읽는다."""
        self._ensure_thread_alive()
        with self._frame_cond:
            start_seq = self._latest_seq
        frame, seq = self._wait_for_seq_after(start_seq, timeout_s=max(2.0, self.config.read_timeout_s))
        with self._frame_cond:
            self._consumed_seq = max(self._consumed_seq, seq)
        return frame

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[np.uint8]:
        """직전에 소비하지 않은 가장 최근의 새 프레임을 반환하고, 없으면 `timeout_ms`까지 기다린다."""
        self._ensure_thread_alive()
        with self._frame_cond:
            min_seq = self._consumed_seq
        frame, seq = self._wait_for_seq_after(min_seq, timeout_s=float(timeout_ms) / 1000.0)
        with self._frame_cond:
            self._consumed_seq = max(self._consumed_seq, seq)
        return frame

    @check_if_not_connected
    def read_latest(self, max_age_ms: int = 500) -> NDArray[np.uint8]:
        """버퍼의 최신 프레임을 즉시 반환한다. `max_age_ms`보다 오래되면 `TimeoutError`를 낸다."""
        self._ensure_thread_alive()
        with self._frame_cond:
            frame = self._latest_frame
            ts = self._latest_timestamp
        if frame is None or ts is None:
            raise RuntimeError(f"{self} 아직 프레임을 한 장도 읽지 못했습니다.")
        age_ms = (time.perf_counter() - ts) * 1000.0
        if age_ms > float(max_age_ms):
            raise TimeoutError(
                f"{self} 최신 프레임이 너무 오래되었습니다: {age_ms:.1f} ms (허용 {max_age_ms} ms)."
            )
        return frame

    def disconnect(self) -> None:
        if not self.is_connected and self._thread is None:
            raise DeviceNotConnectedError(f"{self} not connected.")
        self._cleanup_resources()
        logger.info("%s disconnected.", self)


__all__ = ["AstraCameraConfig", "AstraCamera"]
