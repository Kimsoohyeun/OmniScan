"""진짜 두 팔, 카메라, 벨트·턴테이블을 흐름이 쓰는 셀 장치 하나로 묶는다.

지키는 것
- 무엇이 잘못돼도 벨트와 턴테이블이 서고 두 팔은 그 자리를 지킨다. 어느 스레드에서 알아채든 그 자리에서 바로 세운다(trip).
- 한 번 멈추면 그 뒤의 모든 동작 요청이 DeviceStopped로 끝난다. 흐름은 RuntimeError를 "이 상자만 실패"로 보고 손을 열고
  계속하므로, 장치가 멈춘 것은 흐름이 삼킬 수 없는 BaseException으로 알린다.
- 팔의 시리얼은 팔 스레드 하나만 쓴다. 사진을 찍거나 계산하거나 사람을 기다리는 동안에도 60Hz 감시가 이어진다.
- ticks는 틱을 센 수가 아니라 실제로 지난 시간이다. 셀은 이것으로 벨트가 간 거리를 잰다.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Callable

import numpy as np

from incline import geometry
from real.arms import JOINTS, ArmsStopped, RealArms
from real.clock import TickClock
from real.motion import BeltCalibration

TICK = 1 / 60
FORWARD_TOLERANCE = 0.01  # 설정의 belt.speed와 보정한 정방향 속도의 허용 차이. 넘으면 설정을 고치면 된다
REVERSE_TOLERANCE = 0.03  # 명령은 1% 단위라 두 방향을 똑같이 맞출 수 없다. 셀이 두는 여유(이동량의 5%) 안에 든다
BELT_STALL_S = 1.0  # 벨트가 도는데 흐름이 이만큼 틱을 부르지 않으면 세운다
BELT_CHECK_S = 0.5  # 벨트가 도는 동안 제어기가 아직 살아 있는지 묻는 간격
BELT_SLOW_S = 0.1  # 벨트 명령의 답이 이보다 늦으면 셀이 계산한 거리가 그만큼 틀릴 수 있다
BELT_REPLY_S = 0.02  # 평소 벨트 명령의 답이 오는 데 걸리는 시간의 넉넉한 어림. 그동안 벨트는 서 있거나 돌고 있다
TABLE_SETTLE_S = 0.3  # 턴테이블이 선 뒤 상자가 가라앉기를 기다리는 시간
CAMERA_ERROR_LIMIT = 8  # 흐름의 CameraDown(재촬영을 더해 6장)이 세지 않는 촬영에서도 끝없이 되풀이하지 않게 한다
SHOT_LIMIT_S = 120.0  # 드라이버의 제한 시간과 재시도를 모두 넘긴 촬영. 돌아오지 않는 것으로 본다
SIM_CAMERAS = ("overview", "belt_side", "pile_side", "movie_wide", "movie_line", "movie_flip")


class DeviceStopped(BaseException):
    """장치를 세웠다. kind는 까닭의 종류, 본문은 사람에게 보일 한 줄이다."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind, self.message = kind, message
        super().__init__(message)


class _Task:
    """오래 걸릴 수 있는 장치 호출 하나. thread=False면 그 자리에서 끝낸다(가짜 시계로 돌리는 시험)."""

    def __init__(self, fn: Callable[[], Any], name: str, *, thread: bool = True) -> None:
        self._fn, self.done = fn, threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None
        if thread:
            threading.Thread(target=self._run, name=name, daemon=True).start()
        else:
            self._run()

    def _run(self) -> None:
        try:
            self.value = self._fn()
        except BaseException as exc:  # noqa: BLE001 - 부른 쪽 스레드에서 다시 본다
            self.error = exc
        finally:
            self.done.set()


class _ArmThread:
    """두 팔의 시리얼을 혼자 맡아 60Hz로 돈다. 흐름은 목표만 적고 다음 틱이 끝나기를 기다린다."""

    threaded = True

    def __init__(self, pair: RealArms, on_fault, watch) -> None:
        self.pair, self._on_fault, self._watch = pair, on_fault, watch
        self._changed = threading.Condition()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._freeze: str | None = None
        self._quit = self.running = False
        self._cycles = 0

    def start(self, expected=None) -> None:
        self._thread = threading.Thread(target=self._run, args=(expected,), name="omniscan-arms", daemon=True)
        self._thread.start()
        with self._changed:
            while not self.running and self._error is None:
                self._changed.wait(0.1)
        if self._error is not None:
            raise self._error

    def _run(self, expected) -> None:
        try:
            self.pair.start(expected)
        except BaseException as exc:  # noqa: BLE001
            with self._changed:
                self._error = exc
                self._changed.notify_all()
            return
        with self._changed:
            self.running = True
            self._changed.notify_all()
        try:
            while not self._quit:
                if self._freeze is not None:
                    self.pair.stop(self._freeze)
                self.pair.tick()
                self._watch()
                with self._changed:
                    self._cycles += 1
                    self._changed.notify_all()
        except ArmsStopped as exc:
            self._on_fault("arms", str(exc))
        except BaseException as exc:  # noqa: BLE001 - 감시가 끊기는 어떤 경우도 정지로 다룬다
            self._on_fault("arms", f"팔 감시가 끊겼습니다. {exc}")
            try:
                self.pair.stop(exc)
            except ArmsStopped:
                pass
        finally:
            with self._changed:
                self.running = False
                self._changed.notify_all()

    def cycle(self) -> None:
        """지금 적은 목표가 두 팔에 나가고 한 주기가 끝날 때까지 기다린다."""
        with self._changed:
            seen = self._cycles
            while self.running and (self._cycles == seen or any(a._pending for a in self.pair.arms.values())):
                self._changed.wait(0.1)

    def rest(self, event: threading.Event, seconds: float) -> None:
        event.wait(seconds)

    def freeze(self, reason: str) -> None:
        self._freeze = reason

    def finish(self) -> None:
        self._quit = True

    def join(self, seconds: float) -> bool:
        if self._thread is None or self._thread is threading.current_thread():
            return True
        self._thread.join(seconds)
        return not self._thread.is_alive()


class _ArmInline:
    """스레드 없이 부른 자리에서 한 주기를 돈다. 가짜 시계로 긴 더미를 빠르게 돌리는 시험에 쓴다."""

    threaded = False

    def __init__(self, pair: RealArms, on_fault, watch) -> None:
        self.pair, self._on_fault, self._watch = pair, on_fault, watch
        self.running = False

    def start(self, expected=None) -> None:
        self.pair.start(expected)
        self.running = True

    def cycle(self) -> None:
        if not self.running:
            return
        try:
            self.pair.tick()
        except ArmsStopped as exc:
            self.running = False
            self._on_fault("arms", str(exc))
            return
        self._watch()

    def rest(self, event: threading.Event, seconds: float) -> None:
        self.cycle()

    def freeze(self, reason: str) -> None:
        if self.running:
            self.running = False
            try:
                self.pair.stop(reason)
            except ArmsStopped:
                pass

    def finish(self) -> None:
        self.running = False

    def join(self, seconds: float) -> bool:
        return True


class _NoArms:
    """팔을 연결하지 않고 카메라만 볼 때."""

    threaded, running = True, False

    def __init__(self, clock: TickClock) -> None:
        self.clock = clock

    def cycle(self) -> None:
        self.clock.sleep(TICK)

    def rest(self, event: threading.Event, seconds: float) -> None:
        event.wait(seconds)

    def freeze(self, reason: str) -> None: ...
    def finish(self) -> None: ...

    def join(self, seconds: float) -> bool:
        return True


def belt_command(belt: BeltCalibration, direction: int, speed_mm_s: float) -> int:
    """흐름이 아는 속도와 맞는, 실제로 잰 벨트 명령(%). 없으면 ValueError로 까닭을 알린다."""
    table = belt.forward if direction > 0 else belt.reverse
    word = "앞으로" if direction > 0 else "뒤로"
    if not table:
        raise ValueError(f"벨트를 {word} 돌릴 때의 속도를 아직 재지 않았습니다.")
    command, point = min(table.items(), key=lambda item: abs(item[1].speed_mm_s - speed_mm_s))
    limit = FORWARD_TOLERANCE if direction > 0 else REVERSE_TOLERANCE
    if abs(point.speed_mm_s - speed_mm_s) > limit * speed_mm_s:
        raise ValueError(f"벨트를 {word} 돌린 속도(명령 {command}%에서 {point.speed_mm_s:.1f}mm/s)가 "
                         f"작업 셀 설정의 belt.speed({speed_mm_s:g}mm/s)와 다릅니다.")
    return command


def belt_distance_error(belt: BeltCalibration, direction: int, speed_mm_s: float) -> float:
    """셀이 시간으로 계산한 벨트 거리가 실제와 다를 수 있는 만큼(mm).

    셀은 '켜기 직전부터 세운 직후까지의 시간 x 속도'로 계산하고 보정 거리 offset_mm(가속 손실과 정지 밀림)을 모른다.
    그 값에, 시각을 1/60초 단위로 두 번 읽는 오차와 명령이 오가는 시간을 더한다.
    """
    table = belt.forward if direction > 0 else belt.reverse
    return abs(table[belt_command(belt, direction, speed_mm_s)].offset_mm) + (2 * TICK + BELT_REPLY_S) * speed_mm_s


class RealDevice:
    """TrackedCell 밑에 들어가는 실물 장치. cfg는 카메라 보정값을 합친 실행 설정이다(run_config.merge_cameras)."""

    parking_yaw = 90.0

    def __init__(self, cfg: dict, *, cameras, pair: RealArms | None = None, motion=None, belt: BeltCalibration | None = None,
                 depth_cameras=("top",), camera_names=None, clock: TickClock | None = None, threads: bool = True,
                 notify: Callable[[str], None] = print) -> None:
        self.cfg, self.z0 = cfg, float(cfg["plane_height"])
        self.cameras, self.pair, self.motion = cameras, pair, motion
        self.clock = clock or (pair.clock if pair is not None else TickClock())
        self.arms = dict(pair.arms) if pair is not None else {}
        for arm in self.arms.values():
            arm.tick, arm._send = self.tick, self._guard(arm._send)
        self._notify, self._threads = notify, threads
        self._names = set(cfg["cameras"]) if camera_names is None else set(camera_names)
        self._depth_cameras = set(depth_cameras)
        self.recorder, self.movies, self.jobs = None, [], []
        self.turn_angle = 0.0
        self._in_listeners = False

        self._lock = threading.RLock()
        self._stop: DeviceStopped | None = None
        self._tripped = threading.Event()
        self._halt: _Task | None = None
        self._halt_error: str | None = None
        self._motion_running = 0

        speed = float(cfg["belt"]["speed"])
        self._belt_commands = {d: belt_command(belt, d, speed) for d in (1, -1)} if motion is not None else {}
        self._belt_dir = self._belt_ticks = 0
        self._belt_t0 = self._last_tick = self.clock.now()
        self._belt_watch = False
        self._belt_check: _Task | None = None
        self._belt_checked_at = 0.0

        self._turn_goal: float | None = None  # 흐름이 마지막으로 바란 각도
        self._turn_sent: float | None = None  # 턴테이블에 보낸 각도
        self._turn_fresh = False  # 지난 틱 뒤로 새 각도가 왔는가 (아직 커지는 중)
        self._turn: _Task | None = None

        self._camera_errors: dict[str, int] = {}
        self.report = {"shots": 0, "camera_errors": 0, "slowest_shot_s": 0.0, "belt_runs": 0, "slow_belt_commands": 0,
                       "turns": 0}
        self._loop = _NoArms(self.clock) if pair is None else (_ArmThread if threads else _ArmInline)(
            pair, self._fault, self._watch_belt)
        self._t0 = self.clock.now()

    # ---- 시간 ----
    @property
    def ticks(self) -> int:
        """켠 뒤로 실제로 지난 시간(1/60초 단위). 늦은 틱이 있어도 벨트가 간 거리와 어긋나지 않는다."""
        return int((self.clock.now() - self._t0) * 60 + 1e-6)

    def tick(self) -> None:
        self._check()
        self._last_tick = self.clock.now()
        if self._belt_dir:
            self._belt_tick()
        else:
            self._poll_turn()
            fresh, self._turn_fresh = self._turn_fresh, False
            if not fresh and self._turn_goal != self._turn_sent:
                self._start_turn()
            if not fresh and not self.jobs:
                self._finish_turn()  # 턴테이블 일이 끝났으면 팔이 다가가기 전에 실제로도 서 있어야 한다
            self._loop.cycle()
        self._check()
        self._last_tick = self.clock.now()
        if self._in_listeners:
            return
        self._in_listeners = True
        try:
            if self.recorder is not None:
                self.recorder.on_tick()
            # 턴테이블 촬영은 벨트가 선 뒤에 이어 한다. 벨트가 도는 중에 사진을 기다리면 흐름이 세울 때를 놓친다.
            for listener in (*self.movies, *(() if self._belt_dir else self.jobs)):
                listener.on_tick()
        finally:
            self._in_listeners = False

    def wait(self, seconds: float) -> None:
        end = self.clock.now() + max(seconds, TICK)
        while self.clock.now() < end - TICK / 2:
            self.tick()

    # ---- 멈춤 ----
    def _check(self) -> None:
        if self._stop is not None:
            raise DeviceStopped(self._stop.kind, self._stop.message)

    def _guard(self, send: Callable[[], None]) -> Callable[[], None]:
        """멈춘 팔에 목표를 적으면 드라이버는 RuntimeError(ArmsStopped)를 낸다. 흐름이 삼키지 못하게 바꾼다."""
        def guarded() -> None:
            self._check()
            try:
                send()
            except ArmsStopped as exc:
                self.trip("arms", str(exc))
                self._check()
        return guarded

    def _fault(self, kind: str, message: str) -> None:
        self.trip(kind, message)

    def trip(self, kind: str, message: str) -> None:
        """어느 스레드에서든 부른다. 기다리지 않고 팔과 모션에 정지를 시킨다. 처음 까닭만 남긴다."""
        with self._lock:
            if self._stop is not None:
                return
            self._stop = DeviceStopped(kind, message)
            self._belt_watch = False
        self._loop.freeze(message)
        if self.motion is not None:
            self._halt = _Task(self._halt_motion, "omniscan-halt", thread=self._threads)
        self._tripped.set()
        try:
            self._notify(f"[멈춤] {message}")
        except Exception:  # noqa: BLE001 - 터미널이 닫혀 글을 못 써도 멈추는 일은 이어진다
            pass

    def _halt_motion(self) -> None:
        """벨트와 턴테이블을 세운다. 멈추기 직전에 보낸 명령이 정지보다 늦게 닿을 수 있어, 그 명령이 끝날 때까지 다시 세운다."""
        end = self.clock.now() + 10.0
        while True:
            running = self._motion_running
            try:
                self.motion.stop_all()
                self._halt_error = None
            except Exception as exc:  # noqa: BLE001
                self._halt_error = str(exc)
            if not running or self.clock.now() > end:
                return
            self.clock.sleep(0.02)

    def stop(self, kind: str, message: str) -> list[str]:
        """멈추고, 정말 멈췄는지 기다려 본다. 확인하지 못한 것을 사람이 할 일과 함께 돌려준다."""
        self.trip(kind, message)
        problems = []
        if self._halt is not None:
            if not self._halt.done.wait(15.0):
                self._halt_error = "정지 명령이 끝나지 않았습니다"
            if self._halt_error or self._halt.error:
                problems.append("벨트와 턴테이블이 섰는지 확인하지 못했습니다. 눈으로 보고, 돌고 있으면 벨트 전원을 끄세요. "
                                f"({self._halt_error or self._halt.error})")
        if self.pair is not None:
            if not self._loop.join(5.0):
                problems.append("팔이 멈췄는지 확인하지 못했습니다. 팔에 손을 넣지 말고 팔 전원을 확인하세요.")
            elif "위치 유지 확인 실패" in (self.pair._fault or ""):
                problems.append("팔이 자리를 지키는지 확인하지 못했습니다. 팔이 처질 수 있으니 받칠 준비를 하고 전원과 케이블을 보세요. "
                                f"({self.pair._fault})")
        return problems

    def finish(self) -> None:
        """일이 끝났을 때 부른다. 벨트를 세우고 팔 감시를 끝낸다. 팔의 힘은 풀지 않는다."""
        if self.motion is not None:
            self.belt_stop()
            self._finish_turn()
        self._loop.finish()
        self._loop.join(5.0)

    def close(self, exit_code: int = 0) -> None:
        """연결을 닫는다. 모션 드라이버는 닫을 때 한 번 더 전체 정지를 보낸다."""
        self._loop.finish()
        self._loop.join(5.0)
        for part in (self.motion, self.cameras):
            closer = getattr(part, "close", None) or getattr(part, "close_all", None)
            if closer is not None:
                _Task(closer, "omniscan-close", thread=self._threads).done.wait(10.0)

    # ---- 장치 호출 ----
    def _hold(self, done: threading.Event, limit_s: float, what: str) -> None:
        """장치의 답을 기다리는 동안 팔은 목표를 지키고 감시도 이어진다. 턴테이블 일(jobs)은 부르지 않는다."""
        end = self.clock.now() + limit_s
        while not done.is_set():
            self._check()
            if self.clock.now() > end:
                self.trip("timeout", f"{what}이(가) {limit_s:.0f}초가 지나도 끝나지 않았습니다.")
                self._check()
            self._loop.rest(done, 0.01)
        self._check()

    def hold_while(self, waiting: Callable[[], bool]) -> None:
        """waiting()이 거짓이 될 때까지 팔만 지키며 기다린다. 사람을 기다릴 때 쓴다."""
        while waiting():
            self._check()
            self._loop.rest(self._tripped, 0.02)
        self._check()

    def _motion_task(self, fn: Callable[[], Any], name: str) -> _Task:
        with self._lock:
            self._check()
            if self.motion is None:
                raise LookupError("벨트와 턴테이블을 연결하지 않았습니다.")
            self._motion_running += 1

        def run():
            try:
                return fn()
            finally:
                with self._lock:
                    self._motion_running -= 1

        return _Task(run, name, thread=self._threads)

    def _motion_call(self, fn: Callable[[], Any], what: str, limit_s: float = 30.0) -> Any:
        task = self._motion_task(fn, "omniscan-motion")
        self._hold(task.done, limit_s, what)
        self._raise_motion(task, what)
        return task.value

    def _raise_motion(self, task: _Task, what: str) -> None:
        if task.error is not None:
            self.trip("motion", f"{what} 중 문제가 생겼습니다. {task.error}")
            self._check()

    def motion_status(self):
        return self._motion_call(self.motion.status, "벨트·턴테이블 상태 읽기")

    # ---- 팔 ----
    def start(self, expected=None) -> None:
        """두 팔이 지금 자세를 붙잡게 하고 감시를 시작한다. expected는 사람에게 보여 준 자세다."""
        self._check()
        try:
            self._loop.start(expected)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            self.trip("arms", f"팔을 시작하지 못했습니다. {exc}")
            self._check()

    @property
    def powered(self) -> bool:
        """팔에 힘을 주었는가. 멈춘 뒤에도 서보는 힘을 유지한다."""
        return self.pair is not None and self.pair._active

    def park_slowly(self) -> None:
        """켠 직후 두 팔을 한 대씩 점검 속도로 접고, 다 접혔는지 확인한다."""
        for arm in self.arms.values():
            arm.park_slowly()
        end = self.clock.now() + 5.0
        while not self.arms_clear(math.radians(3.0)):
            if self.clock.now() > end:
                self.trip("arms", "팔이 대기 자세까지 가지 못했습니다. 걸린 것이 없는지 보세요.")
            self.tick()

    def set_pace(self, pace: float) -> None:
        """팔의 공정 속도 배율. 팔의 목표를 만드는 곳에서만 낮추므로 벨트 거리 계산과 섞이지 않는다."""
        if not 0 < pace <= 1:
            raise ValueError("팔 속도 배율은 0보다 크고 1 이하여야 합니다.")
        for arm in self.arms.values():
            arm.pace = float(pace)

    def arms_clear(self, tolerance_rad: float = math.radians(5.0), but: str | None = None) -> bool:
        """두 팔이 대기 자세에 있는가. but: 상자를 쥐고 사람을 기다리는 팔은 보지 않는다."""
        return all(float(np.abs(arm.joints()[:-1] - arm.park_q).max()) <= tolerance_rad for name, arm in self.arms.items() if name != but)

    # ---- 벨트 ----
    def belt_slope(self) -> dict:
        return geometry(self.cfg["belt"], self.z0)

    def belt_run(self, direction: int) -> None:
        self._check()
        direction = 1 if direction > 0 else -1

        def run():
            self.motion.belt_run(direction, speed_cmd=self._belt_commands[direction])
            return self.clock.now()

        self._last_tick = self.clock.now()
        self._belt_t0 = self._belt_call(run, "벨트 켜기")
        self._belt_ticks, self._belt_dir = 0, direction
        self._belt_check, self._belt_checked_at = None, self._belt_t0
        self._last_tick, self._belt_watch = self.clock.now(), True
        self.report["belt_runs"] += 1

    def belt_stop(self) -> None:
        self._check()
        self._belt_watch = False
        self._belt_call(self.motion.belt_stop, "벨트 세우기")
        self._belt_dir, self._belt_check = 0, None

    def _belt_call(self, fn: Callable[[], Any], what: str) -> Any:
        began = self.clock.now()
        value = self._motion_call(fn, what)
        if (took := self.clock.now() - began) > BELT_SLOW_S:
            # 셀은 다음 사진으로 상자 자리를 다시 확인하므로 세우지 않고 알리기만 한다.
            self.report["slow_belt_commands"] += 1
            self._notify(f"[벨트] {what} 명령의 답이 {took:.2f}초 걸렸습니다. 이어지면 벨트 아두이노의 연결을 확인하세요.")
        return value

    def _belt_tick(self) -> None:
        """벨트가 도는 동안의 틱은 팔의 주기가 아니라 시각에 맞춘다. 흐름은 틱 수로 거리를 끊기 때문이다."""
        self._belt_ticks += 1
        due = self._belt_t0 + self._belt_ticks * TICK
        while (left := due - self.clock.now()) > 0:
            self._loop.rest(self._tripped, left)
            self._check()
        check, now = self._belt_check, self.clock.now()
        if check is not None and check.done.is_set():
            self._belt_check = None
            self._raise_motion(check, "벨트 이동")
            if check.value.belt_cmd == 0:
                self.trip("motion", "벨트가 도는 중에 스스로 섰습니다. 벨트 전원과 아두이노 연결을 보세요.")
        elif check is None and now - self._belt_checked_at >= BELT_CHECK_S:
            self._belt_checked_at = now
            self._belt_check = self._motion_task(self.motion.status, "omniscan-belt-check")

    def _watch_belt(self) -> None:
        if self._belt_watch and self.clock.now() - self._last_tick > BELT_STALL_S:
            self.trip("stall", f"벨트가 도는데 프로그램이 {BELT_STALL_S:g}초 넘게 답이 없어 벨트를 세웠습니다.")

    # ---- 턴테이블 ----
    def home(self) -> None:
        self._motion_call(self.motion.home, "턴테이블 원점 찾기", 60.0)
        self._turn_goal = self._turn_sent = 0.0
        self.turn_angle = 0.0

    def turn_to(self, deg: float) -> None:
        """마지막 각도만 적어 둔다. 흐름은 60Hz로 조금씩 커지는 각을 보내는데, 스텝모터는 스스로 그 각까지 돈다."""
        self._check()
        if self._turn_sent is None:
            raise LookupError("턴테이블 원점을 아직 잡지 않았습니다.")
        self._turn_goal, self._turn_fresh = float(deg), True

    def _start_turn(self) -> None:
        self._wait_turn()
        goal = self._turn_goal
        self._turn_sent = goal
        self._turn = self._motion_task(lambda: self.motion.turn_to(goal), "omniscan-turn")
        self.report["turns"] += 1

    def _poll_turn(self) -> None:
        if self._turn is not None and self._turn.done.is_set():
            task, self._turn = self._turn, None
            self._raise_motion(task, "턴테이블 돌리기")

    def _wait_turn(self) -> None:
        """돌고 있으면 설 때까지, 그리고 위의 상자가 가라앉을 때까지 기다린다."""
        if self._turn is None:
            return
        self._hold(self._turn.done, 60.0, "턴테이블 돌리기")
        self._poll_turn()
        end = self.clock.now() + TABLE_SETTLE_S
        self.hold_while(lambda: self.clock.now() < end)

    def _finish_turn(self) -> None:
        if self._turn_goal != self._turn_sent:
            self._start_turn()
        self._wait_turn()

    # ---- 카메라 ----
    def has_camera(self, name: str) -> bool:
        return name in self._names and name in self.cfg["cameras"]

    def _camera_cfg(self, name: str) -> dict:
        if not self.has_camera(name):
            why = "시뮬레이션에서 구경하는 카메라라 실물에는 없습니다" if name in SIM_CAMERAS or name.startswith("movie_") else "연결하지 않았습니다"
            raise LookupError(f"{name} 카메라는 {why}.")
        return self.cfg["cameras"][name]

    def add_fixed_camera(self, name, *args, **kwargs) -> None:
        raise NotImplementedError(f"실물에서는 카메라({name})를 프로그램으로 새로 달 수 없습니다. cameras.yaml에 적고 보정하세요.")

    def camera_model(self, name: str) -> dict:
        """사진의 카메라 자리. 고정 카메라는 보정값이고 손목 카메라는 지금 팔 관절각으로 구한다."""
        c = self._camera_cfg(name)
        eye, target = np.asarray(c["eye"], float), np.asarray(c["target"], float)
        look = (target - eye) / np.linalg.norm(target - eye)
        up = np.asarray(c.get("up", (0, 0, 1)), float)
        if mount := c.get("mount"):
            if mount not in self.arms:
                raise LookupError(f"{name} 카메라가 달린 {mount}을 연결하지 않았습니다.")
            arm = self.arms[mount]
            hand = arm.kin.links(arm.joints()[:-1])["gripper_link"]
            eye, look, up = hand[:3, :3] @ eye + hand[:3, 3], hand[:3, :3] @ look, hand[:3, :3] @ up
        else:
            eye = eye + [0, 0, self.z0]
        return dict(eye=eye, look=look, up=up, hfov=float(c["hfov"]), res=tuple(int(v) for v in c["resolution"]))

    def shoot(self, name: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
        """사진 한 장. segment와 subframes는 시뮬레이션용이라 쓰지 않고, 정답 분할(seg)은 돌려주지 않는다.

        카메라 오류와 시간 초과는 까만 사진으로 돌려준다. 흐름이 '쓸 수 없는 사진'으로 다시 찍고, 이어지면 CameraDown으로 멈춘다.
        USB 카메라는 한 장쯤 놓치는 일이 있어 그때마다 공정을 세우지 않으려는 것이다. 랜선이 빠진 것은 다시 찍어도 소용없고
        벨트도 못 믿으므로, 오류가 나면 모션 연결을 물어보고 그쪽도 답이 없으면 바로 멈춘다.
        깊이가 없는 카메라에 깊이를 달라고 하면 모두 결측(NaN)으로 준다.
        """
        self._check()
        c = self._camera_cfg(name)
        if self._belt_dir:
            self.trip("internal", f"벨트가 도는 중에 {name} 사진을 찍으려 했습니다.")
            self._check()
        if name == "table":
            self._finish_turn()
        elif name == "top":
            self._wait_turn()  # 위 카메라에는 턴테이블 위의 상자도 보인다
        size = tuple(int(v) for v in (res or c["resolution"]))
        want_depth = depth and name in self._depth_cameras
        began = self.clock.now()
        task = _Task(lambda: self.cameras.shoot(name, depth=want_depth, res=size), "omniscan-shot", thread=self._threads)
        self._hold(task.done, SHOT_LIMIT_S, f"{name} 카메라 촬영")
        self.report["shots"] += 1
        self.report["slowest_shot_s"] = round(max(self.report["slowest_shot_s"], self.clock.now() - began), 2)
        if task.error is None and not task.value.get("rectified", True):
            self.trip("camera", f"{name} 카메라 사진의 크기가 보정할 때와 다릅니다. check를 다시 하세요.")
            self._check()
        if task.error is None:
            self._camera_errors[name] = 0
            shot = {"rgb": task.value["rgb"]}
            if want_depth:
                shot["depth"] = task.value["depth"]
        else:
            self._camera_failed(name, task.error)
            shot = {"rgb": np.zeros((size[1], size[0], 3), np.uint8)}
        if depth and "depth" not in shot:
            shot["depth"] = np.full((size[1], size[0]), np.nan, np.float32)
        return shot

    def camera_failing(self, name: str) -> bool:
        """이 카메라의 마지막 촬영이 실패했는가."""
        return self._camera_errors.get(name, 0) > 0

    def _camera_failed(self, name: str, error: BaseException) -> None:
        if not isinstance(error, (OSError, RuntimeError)):
            raise error  # 카메라가 아니라 프로그램의 잘못이다
        count = self._camera_errors[name] = self._camera_errors.get(name, 0) + 1
        self.report["camera_errors"] += 1
        self._notify(f"[카메라] {name} 사진을 받지 못했습니다 (연속 {count}번). {error}")
        if self.motion is not None:
            self.motion_status()
        if count >= CAMERA_ERROR_LIMIT:
            self.trip("camera", f"{name} 카메라가 {count}번 이어서 사진을 주지 않습니다. 케이블을 확인하세요.")
            self._check()

    # ---- 시뮬레이션에만 있는 일 ----
    def _sim_only(self, *args, **kwargs):
        raise NotImplementedError("상자를 순간 이동하거나 손에 붙이는 일은 시뮬레이션에만 있습니다. 실물에서는 팔이나 사람이 옮겨야 합니다.")

    teleport = teleport_pose = attach = release = put_away = clear_pile_for_reference_photos = _sim_only
