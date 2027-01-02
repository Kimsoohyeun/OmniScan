"""모의 셀을 '실제 세계'로 두고, 그 세계에 닿는 가짜 드라이브, 카메라, 벨트·턴테이블.

진짜 드라이버(RealArms, JointMap, CameraManager, MotionController, link)를 그대로 지나가고 맨 끝만 가짜다.
물리도 렌즈 왜곡도 없으므로 여기서 나온 수치는 실물의 성능이 아니다.
"""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mock_cell import MockCell
from real.arms import Limits, MOTORS, build_pair
from real.cameras import CameraManager, RawFrame
from real.clock import TickClock
from real.link import JetsonLinkServer
from real.motion import BeltCalibration, FirmwareInfo, MotionController, MotionStatus
from so101_io import FIELDS, JointMap
from test_real_arms import FakeFollower, FakeTime
from test_real_motion import FakeArduinoSerial, _fast_config
from tracked_cell import shuffled_box_masks

UNITS = 4096 / 360  # 서보 눈금/도
ENCODER_STEPS = True  # 끄면 눈금으로 반올림하지 않는다 (결과 차이가 눈금 때문인지 가를 때)
RAMP_UP_S, RAMP_DOWN_S = 0.2, 0.1
TURN_DEG_S = 360 / 8.192  # 4096걸음 x 2ms
FULL_RANGE = [[-179.0] * 5 + [-12.0], [179.0] * 5 + [100.0]]
FOLLOWER_RANGE = [[-179.0] * 5 + [0.0], [179.0] * 5 + [100.0]]


class World:
    """진짜로 있는 것. 벨트와 턴테이블은 명령과 상관없이 시간에 따라 움직인다."""

    def __init__(self, cfg, faults=(), clock: TickClock | None = None, speed=None):
        self.cfg, self.cell = cfg, MockCell(cfg, faults)
        self.clock = clock
        self.lock = threading.RLock()
        self.top_speed = cfg["belt"]["speed"] if speed is None else speed  # 진짜 벨트 속도(mm/s)
        self.belt_goal = self.belt_speed = 0.0
        self.belt_travel = 0.0
        self.turn, self.turn_goal = 0.0, 0.0
        self.time = clock.now()
        self.segment_shot = None
        self.top_shots = 0
        self._masks = shuffled_box_masks(np.random.default_rng(0))

    # ---- 시간 ----
    def advance(self):
        with self.lock:
            now = self.clock.now()
            while (dt := min(now - self.time, 1 / 60)) > 1e-9:
                self.time += dt
                self._move_belt(dt)
                if self.turn != self.turn_goal:
                    step = TURN_DEG_S * dt
                    self.turn += min(max(self.turn_goal - self.turn, -step), step)
                    self.cell.turn_to(self.turn)

    def _move_belt(self, dt):
        if self.belt_speed == self.belt_goal:
            distance = self.belt_speed * dt
        else:
            rate = self.top_speed / (RAMP_UP_S if self.belt_goal else RAMP_DOWN_S)
            before = self.belt_speed
            gap = self.belt_goal - before
            self.belt_speed += math.copysign(min(abs(gap), rate * dt), gap)
            distance = (before + self.belt_speed) / 2 * dt
        if distance:
            self.belt_travel += distance
            self.cell._belt = distance
            self.cell._belt_tick()
            self.cell._belt = 0.0

    # ---- 명령 ----
    def belt(self, percent):
        """percent는 부호 있는 명령. 가짜 세계에서는 50%가 top_speed다."""
        with self.lock:
            self.advance()
            goal = percent / 50 * self.top_speed
            if goal and not self.belt_goal:
                self.cell.belt_run(1 if goal > 0 else -1)
                self.cell._belt = 0.0
            self.belt_goal = goal

    def cut_belt(self):
        """감시 시간이 지나 아두이노가 가속 없이 바로 끊은 것."""
        with self.lock:
            self.advance()
            self.belt_goal = self.belt_speed = 0.0

    # ---- 카메라 ----
    def shoot(self, name, depth=False, res=None):
        """정답 분할은 세계에만 남기고 사진과 깊이(m, 결측은 NaN)만 준다."""
        with self.lock:
            self.advance()
            shot = self.cell.shoot(name, depth=depth, segment=name == "top", res=res)
            if name == "top":
                self.segment_shot = shot
                self.top_shots += 1
            out = {"rgb": shot["rgb"]}
            if depth:
                d = np.asarray(shot["depth"], np.float32).copy()
                d[~np.isfinite(d) | (d <= 0)] = np.nan
                out["depth"] = d
            return out

    def segment(self, shot):
        """위 카메라의 마지막 사진에서 상자 마스크만 이름 없이 섞어 준다 (분할 모델 자리)."""
        assert "seg" not in shot, "실물 장치가 정답 분할을 돌려주면 안 된다"
        return self._masks(self.segment_shot) if np.any(shot["rgb"]) else []


class WorldFollower(FakeFollower):
    """LeRobot follower 자리. 목표 눈금을 모의 팔에 넣고 모의 팔의 실제 각을 눈금으로 돌려준다."""

    def __init__(self, name, clock, world):
        super().__init__(name, clock)
        self.world, self.arm = world, world.cell.arms[name]
        self.map = JointMap(name, FULL_RANGE, FOLLOWER_RANGE)
        self.goals = self._present()
        self.fail_from = None  # 이 시각부터 통신이 끊긴 것으로 한다
        self.low, self.high = np.full(6, np.inf), np.full(6, -np.inf)  # 받은 목표의 범위와 한 번에 바뀐 가장 큰 양(도)
        self.step = np.zeros(6)
        self.last_goal = None

    def _normalize(self, raw):
        return {i: v / 40.95 if i == len(MOTORS) else (v - 2048) / UNITS for i, v in raw.items()}

    def _units(self, action):
        raw = {n: action[f] * 40.95 if n == MOTORS[-1] else 2048 + action[f] * UNITS for n, f in zip(MOTORS, FIELDS)}
        return {n: round(v) for n, v in raw.items()} if ENCODER_STEPS else raw

    def _present(self):
        return self._units(self.map.encode(self.arm.joints()))

    def sync_read(self, register, motors=MOTORS, *, normalize, num_retry=0):
        if self.fail_from is not None and self.now.now() >= self.fail_from:
            raise OSError("서보가 답하지 않습니다")
        if register != "Present_Position":
            self.registers.append(register)
            values = {"Goal_Position": self.goals, "Present_Load": self.load, "Present_Temperature": self.temperature,
                      "Operating_Mode": dict.fromkeys(MOTORS, 0),
                      "Torque_Enable": dict.fromkeys(MOTORS, int(self.torque_enabled))}[register]
            return {n: values[n] for n in motors}
        if self.delay:
            self.now.sleep(self.delay)
        with self.world.lock:
            self.world.advance()
            return self._present()

    def sync_write(self, register, values, *, normalize, num_retry=0):
        assert register == "Goal_Position", register
        if self.fail_from is not None and self.now.now() >= self.fail_from:
            raise OSError("서보가 답하지 않습니다")
        with self.world.lock:
            self.world.advance()
            self.goals = self.goals | values
            raw = {i: self.goals[n] for i, n in enumerate(MOTORS, 1)}
            q = self.map.decode(dict(zip(FIELDS, self._normalize(raw).values())))
            if q[-1] > self.arm.target[-1] + 1e-6:
                self.arm._pick_checked = False  # 손을 새로 벌렸다
            self.arm.target[:] = q
            self.arm._send()
            q = np.degrees(q)
            self.low, self.high = np.minimum(self.low, q), np.maximum(self.high, q)
            if self.last_goal is not None:
                self.step = np.maximum(self.step, np.abs(q - self.last_goal))
            self.last_goal = q

    def send_action(self, action):
        self.sync_write("Goal_Position", self._units(action), normalize=False)
        return action


def open_arms(world, clock, workcell, *, limits=None):
    """진짜 build_pair로 두 팔을 묶는다. 대응 파일과 한도도 진짜 형식을 거친다."""
    import json
    from tempfile import TemporaryDirectory

    from real.arms import ServoBus

    limits = limits or dict(park_rad_s=0.15, max_step=[3, 3, 3, 3, 3, 8], tracking_deg=[4] * 5, tracking_s=0.5,
                            load=[700] * 6, load_s=1.0, temperature_c=55, read_failures=3, gripper_torque_limit=200)
    followers = {n: WorldFollower(n, clock, world) for n in ("arm1", "arm2")}
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        settings = {}
        for name in followers:
            path = folder / f"{name}.json"
            path.write_text(json.dumps(dict(robot_id=name, model_deg=FULL_RANGE, follower=FOLLOWER_RANGE)))
            settings[name] = dict(robot_id=name, mapping=path.name, limits=limits)
        pair = build_pair(settings, {n: ServoBus(f) for n, f in followers.items()}, folder, workcell, clock)
    return pair, followers


class FakeCameras:
    """CameraManager 자리(가짜 시계용). 한 장에 latency초가 걸린다."""

    def __init__(self, world, latency=0.25):
        self.world, self.latency = world, latency
        self.fail: dict[str, int] = {}  # 카메라 -> 앞으로 실패할 횟수
        self.on_shoot = None
        self.closed = False
        self.names: list[str] = []

    def shoot(self, name, depth=False, res=None):
        from real.cameras import CameraError

        self.names.append(name)
        self.world.clock.sleep(self.latency)
        if self.on_shoot is not None:
            self.on_shoot(name)
        if self.fail.get(name, 0):
            self.fail[name] -= 1
            raise CameraError(f"[{name}] 카메라가 응답하지 않습니다.")
        shot = self.world.shoot(name, depth, res)
        return shot | {"rectified": True, "warnings": []}

    def camera_model(self, name, res=None):
        c = self.world.cfg["cameras"][name]
        return dict(eye=np.asarray(c["eye"], float), hfov=c["hfov"], res=c["resolution"], rectified=True)

    def close_all(self):
        self.closed = True


class FakeMotion:
    """MotionController 자리(가짜 시계용). 명령 한 번에 latency초가 걸린다."""

    firmware = FirmwareInfo("OMNISCAN_MOTION", 2, "0.2.0", 4096, 1000, 12000)

    def __init__(self, world, latency=0.01):
        self.world, self.latency = world, latency
        self.homed = self.dead = False
        self.log: list[tuple] = []
        self.closed = False

    def _say(self, *what):
        self.world.clock.sleep(self.latency)
        if self.dead:
            from real.motion import MotionError
            raise MotionError("원격 연결이 끊겼습니다.")
        self.log.append(what)

    def belt_run(self, direction, speed_cmd=None):
        self._say("run", direction, speed_cmd)
        self.world.belt(direction * speed_cmd)
        return direction * speed_cmd

    def belt_stop(self):
        self._say("stop")
        self.world.belt(0)

    def stop_all(self):
        self._say("stop_all")
        self.world.belt(0)
        with self.world.lock:
            self.world.turn_goal = self.world.turn

    def status(self):
        self._say("status")
        w = self.world
        w.advance()
        turning = w.turn != w.turn_goal
        return MotionStatus(belt_cmd=round(w.belt_goal), belt_cur=round(w.belt_speed), tt_pos=round(w.turn / 360 * 4096),
                            tt_rem=int(turning), tt_state="MOVING" if turning else "IDLE", tt_res="OK", homed=self.homed,
                            home_sw=False, wd_tripped=False, belt_limit_tripped=False, steps_per_rev=4096)

    def home(self, *, timeout_s=None):
        self._say("home")
        self.world.clock.sleep(2.0)
        self.homed = True

    def turn_to(self, deg, *, timeout_s=None, shortest=False):
        self._say("turn", deg)
        w = self.world
        with w.lock:
            w.turn_goal = deg
        while w.turn != deg and w.turn_goal == deg:
            w.clock.sleep(0.02)
            w.advance()

    def close(self):
        self.closed = True


def belt_table(speed, offset=None, command=50):
    """가짜 세계의 벨트를 재었을 때 나올 보정표. 가속 손실과 정지 밀림의 차이가 offset이다."""
    offset = -speed * (RAMP_UP_S - RAMP_DOWN_S) / 2 if offset is None else offset
    point = {command: {"speed_mm_s": speed, "offset_mm": offset}}
    return BeltCalibration(default_command=command, forward=point, reverse=point)


def fake_clock():
    time = FakeTime()
    return time, TickClock(time.now, time.sleep)


class WorldBackend:
    """CameraManager 밑의 카메라 한 대. 여는 시간과 읽는 시간은 0이고 렌즈 왜곡이 없다."""

    def __init__(self, world, name):
        self.world, self.name = world, name

    def open(self):
        return {}

    def read(self, depth=False, timeout_s=2.0):
        shot = self.world.shoot(self.name, depth, self.world.cfg["cameras"][self.name]["resolution"])
        return RawFrame(rgb=shot["rgb"], depth=shot.get("depth"), timestamp=self.world.clock.now(), color_order="RGB")

    def close(self):
        pass


def camera_yaml(cfg):
    """보정이 끝난 cameras.yaml과 같은 내용. 값은 작업 셀 설정의 자리를 그대로 옮긴 것이다."""
    cameras = {}
    for name, c in cfg["cameras"].items():
        w, h = c["resolution"]
        f = w / 2 / math.tan(math.radians(c["hfov"]) / 2)
        cam = dict(kind="astra" if name == "top" else "uvc", device=f"/dev/v4l/by-path/fake-{name}", resolution=[w, h],
                   mono=c.get("color_mode") == "mono", keep_open=True, warmup_frames=0, flush_frames=0,
                   intrinsics=dict(fx=f, fy=f, cx=(w - 1) / 2, cy=(h - 1) / 2, dist=[0.0] * 5),
                   pose={k: [float(v) for v in c.get(k, (0, 0, 1))] for k in ("eye", "target", "up")})
        if c.get("mount"):
            cam["mount"] = c["mount"]
        cameras[name] = cam
    return dict(max_open=None, cameras=cameras)


class WorldArduino(FakeArduinoSerial):
    """펌웨어 규칙대로 답하는 가짜 아두이노. 받은 명령으로 세계의 벨트와 턴테이블을 움직인다 (진짜 시계)."""

    def __init__(self, world, **kw):
        self.world, self.last = world, 0
        super().__init__(**kw)

    def advance_time(self, now=None):
        super().advance_time(now)
        if self.wd_tripped and self.world.belt_goal:
            self.world.cut_belt()

    def _handle_raw_line(self, line):
        super()._handle_raw_line(line)
        if self.belt_target != self.last:
            self.last = self.belt_target
            self.world.belt(self.belt_target)
        if self.homed:
            with self.world.lock:
                self.world.advance()
                self.world.turn_goal = self.tt_pos / 4096 * 360


def open_network(world, cfg, table):
    """Jetson 쪽. CameraManager와 MotionController를 이 컴퓨터 안의 link 서버에 올린다."""
    cameras = CameraManager(camera_yaml(cfg), backend_factory=lambda name, c: WorldBackend(world, name))
    controller = MotionController(_fast_config(belt=table), serial_conn=WorldArduino(world))
    controller.connect()
    server = JetsonLinkServer(port=0, cameras=cameras, motion=controller)
    server.start()
    return server, controller
