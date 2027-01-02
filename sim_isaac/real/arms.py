"""SO-101 실물 팔 두 대의 연결과 점검 명령."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from arm_motion import ArmMotion, JOINT_SPEED
from config import load_config
from real.clock import TickClock
from so101 import GRIPPER, JOINTS, So101, finger_spec
from so101_io import FIELDS, JointMap, SO101Control, positions, vector

ARM_NAMES = ("arm1", "arm2")
MOTORS = (*JOINTS, GRIPPER)
BY_ID = Path("/dev/serial/by-id")
JOG_LIMIT_DEG = 5
PARK_SPEED_LIMIT = 0.2  # rad/s, 처음 움직일 때 쓰는 소프트웨어 상한
START_OUTSIDE_DEG = 1.0  # 기준 자세를 이만큼까지 벗어난 채 시작해도 된다. 대기 자세가 관절 끝이라 접어 둔 팔은 조금씩 벗어난다
START_SLACK_TICKS = 11  # 약 1°. 가만히 있어도 엔코더 값은 한두 눈금씩 바뀐다
TEMPERATURE_EVERY = 60  # 틱. 온도는 천천히 변하므로 1초에 한 번만 읽어 통신을 줄인다


class ArmsStopped(RuntimeError):
    """두 팔에 정지 절차를 실행했고 새 명령을 막았다."""


def positive(value, name, ceiling=math.inf):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not 0 < value <= ceiling):
        raise ValueError(f"{name}에 범위 안의 양수를 입력하세요. 비어 있으면 실측이 필요합니다.")
    return float(value)


def moved(before, after):
    """사람이나 중력이 팔을 움직였는지. 엔코더 떨림은 무시한다."""
    return any(abs(after[name] - before[name]) > START_SLACK_TICKS for name in MOTORS)


class Overrun:
    """한도를 넘은 상태가 seconds초 동안 이어진 축을 찾는다."""

    def __init__(self, axes, seconds):
        self.since, self.seconds = np.full(axes, np.nan), seconds

    def first(self, over, now):
        self.since[~over] = np.nan
        self.since[over & np.isnan(self.since)] = now
        expired = np.flatnonzero(now - self.since >= self.seconds)
        return int(expired[0]) if expired.size else None


@dataclass(frozen=True)
class Limits:
    max_step: np.ndarray            # 팔은 LeRobot 도, 그리퍼는 0~100 위치 단위
    tracking_rad: np.ndarray        # 그리퍼를 제외한 다섯 축
    tracking_s: float
    load: np.ndarray                # 각 서보의 Present_Load 절댓값 (모터에 거는 출력, 1000이 최대)
    load_s: float                   # 출발할 때 잠깐 튀는 부하에는 멈추지 않는다
    temperature_c: float
    read_failures: int
    gripper_torque_limit: int       # 서보 Torque_Limit 레지스터 단위
    park_rad_s: float

    @classmethod
    def from_config(cls, cfg):
        tracking = np.asarray(cfg["tracking_deg"], dtype=float)
        if tracking.shape != (len(JOINTS),) or not np.isfinite(tracking).all() or np.any(tracking <= 0):
            raise ValueError("tracking_deg에 양수 다섯 개를 입력하세요. 실측이 필요합니다.")
        load = vector(cfg["load"])
        step = vector(cfg["max_step"])
        if np.any(load <= 0) or np.any(load > 1000) or np.any(step <= 0):
            raise ValueError("max_step과 load에 축마다 양수를 입력하세요. load의 상한은 1000입니다.")
        failures, torque = cfg["read_failures"], cfg["gripper_torque_limit"]
        if type(failures) is not int or failures < 1:
            raise ValueError("read_failures에 양의 정수를 입력하세요.")
        if type(torque) is not int or not 1 <= torque <= 1000:
            raise ValueError("gripper_torque_limit에 1~1000 사이 정수를 입력하세요.")
        if load[-1] <= torque:
            raise ValueError("그리퍼의 load는 gripper_torque_limit보다 커야 합니다. 작으면 상자를 쥘 때마다 멈춥니다.")
        return cls(step, np.deg2rad(tracking), positive(cfg["tracking_s"], "tracking_s"),
                   load, positive(cfg["load_s"], "load_s"), positive(cfg["temperature_c"], "temperature_c", 60),
                   failures, torque, positive(cfg["park_rad_s"], "park_rad_s", PARK_SPEED_LIMIT))


@dataclass(frozen=True)
class GripperReading:
    radians: float
    load: float
    moving: bool


class ServoBus:
    """이미 보정한 LeRobot 0.7.1 버스를 위치 제어에 쓴다."""

    def __init__(self, follower):
        self.follower = follower
        self.bus = follower.bus

    def read_position(self):
        raw = self.read_raw()
        return raw, self.observation(raw)

    def read_raw(self):
        raw = self.bus.sync_read("Present_Position", normalize=False)
        if any(not 0 <= raw[name] <= 4095 for name in MOTORS):
            raise ValueError("서보의 현재 위치가 단회전 범위를 벗어났습니다.")
        return raw

    def observation(self, raw):
        # 일반 read의 보정 환산을 같은 표본에 적용하고 정지용 원본 눈금도 보관한다.
        ids = {name: self.bus.motors[name].id for name in MOTORS}
        encoded = {ids[name]: raw[name] for name in MOTORS}
        normalized = self.bus._normalize(encoded)
        observation = {field: normalized[ids[name]] for name, field in zip(MOTORS, FIELDS)}
        positions(observation)
        return observation

    def read_load(self):
        return self._read_vector("Present_Load")

    def read_temperature(self):
        return self._read_vector("Present_Temperature")

    def read_moving(self):
        moving = self.bus.read("Moving", GRIPPER, normalize=False, num_retry=2)
        if moving not in (0, 1):
            raise ValueError("그리퍼 움직임 읽기값이 유효하지 않습니다.")
        return bool(moving)

    def _read_vector(self, register):
        values = self.bus.sync_read(register, normalize=False)
        return vector([values[name] for name in MOTORS])

    def prepare_motion(self, torque):
        if np.any(self._read_vector("Operating_Mode") != 0):
            raise ValueError("모든 서보가 위치 모드여야 합니다. LeRobot 설정을 확인하세요.")
        self.bus.write("Torque_Limit", GRIPPER, torque, normalize=False)
        if self.bus.read("Torque_Limit", GRIPPER, normalize=False) != torque:
            raise RuntimeError("그리퍼 토크 제한을 확인하지 못했습니다.")

    def hold_position(self, raw):
        """raw에 적힌 모터만 그 위치에 세운다."""
        self.bus.sync_write("Goal_Position", raw, normalize=False, num_retry=2)
        if self.bus.sync_read("Goal_Position", list(raw), normalize=False, num_retry=2) != raw:
            raise RuntimeError("현재 위치 유지 명령을 확인하지 못했습니다.")


class RealArm(ArmMotion):
    """모델 순서의 목표를 공용 틱에 예약하고 최신 관절 표본을 반환한다."""

    def __init__(self, name, kin, park_pan, drive, joint_map, limits, pair):
        super().__init__(name, kin, park_pan, pair.tick)
        self.drive, self.limits, self.pair = drive, limits, pair
        self.control = SO101Control(drive.follower, joint_map, limits.max_step)
        self._actual = self._sent = self._load = self._temperature = None
        self._pending = False
        self._misses = self._samples = 0
        self._tracking = Overrun(self.n, limits.tracking_s)
        self._overload = Overrun(len(MOTORS), limits.load_s)
        self.release_grip = False  # 그리퍼가 원인인 정지에서는 쥔 힘을 푼다
        self.pace = 1.0  # 공정 속도의 배율. 1보다 작으면 같은 길을 더 잘게 나눠 천천히 간다

    def _send(self):
        self.pair.require_running()
        self._pending = True

    def joints(self) -> np.ndarray:
        if self._actual is None:
            raise RuntimeError(f"{self.name}의 관절을 아직 읽지 않았습니다.")
        return self._actual.copy()

    def move(self, q, speed=1.0):
        super().move(q, speed * self.pace)

    def follow(self, path, mm_per_s, length_mm, *, on_tick=None):
        super().follow(path, mm_per_s * self.pace, length_mm, on_tick=on_tick)

    def gripper(self, angle, seconds=0.5):
        """흐름은 손을 0.15초에 다 벌리기도 한다. 한 틱 한도를 넘는 속도면 멈추지 않고 그만큼 천천히 벌린다."""
        mapping = self.control.joint_map
        scale = abs(np.ptp(mapping.follower[:, -1]) / np.ptp(mapping.model_deg[:, -1]))
        units = scale * abs(math.degrees(angle - self.target[-1]))
        shortest = 1.5 * units / (0.9 * self.control.max_step[-1]) / 60  # 가운데에서 평균의 1.5배로 가장 빠르다
        super().gripper(angle, max(seconds, shortest) / self.pace)

    def hold(self, q, grip=None):
        """한 틱에 갈 거리를 배율만큼 줄이고 나머지는 다음 틱에 나눠 간다."""
        start = self.target.copy()
        goal = np.append(np.asarray(q, float), start[-1] if grip is None else grip)
        steps = math.ceil(1 / self.pace - 1e-9)
        for i in range(1, steps + 1):
            now = start + (goal - start) * i / steps
            super().hold(now[:-1], now[-1])

    def gripper_reading(self) -> GripperReading:
        """각도와 부하는 마지막 틱의 값이고 움직임 여부는 지금 읽는다."""
        if self._load is None:
            raise RuntimeError(f"{self.name}의 그리퍼를 아직 읽지 않았습니다.")
        return GripperReading(float(self._actual[-1]), float(self._load[-1]), self.drive.read_moving())

    def park_slowly(self):
        """점검할 때와 켠 직후에 쓴다. 공정 중의 park()는 평소 속도로 간다."""
        self.move(self.park_q, speed=self.limits.park_rad_s / JOINT_SPEED)

    def _sample(self, raw_positions):
        raw = self.drive.read_raw()
        raw_positions[self.name] = raw
        self._actual = self.control.joint_map.decode(self.drive.observation(raw))
        self._load = self.drive.read_load()
        if self._samples % TEMPERATURE_EVERY == 0:
            self._temperature = self.drive.read_temperature()
        self._samples += 1

    def _check_temperature(self):
        hot = np.flatnonzero(self._temperature >= self.limits.temperature_c)
        if hot.size:
            self.release_grip = MOTORS[hot[0]] == GRIPPER
            raise RuntimeError(f"{self.name} {MOTORS[hot[0]]} 온도 한도 도달 ({self._temperature[hot[0]]:g} °C)")

    def _check_motion(self, now):
        i = self._overload.first(np.abs(self._load) > self.limits.load, now)
        if i is not None:
            self.release_grip = MOTORS[i] == GRIPPER
            raise RuntimeError(f"{self.name} {MOTORS[i]} 부하 초과 지속 ({self._load[i]:g})")
        error = np.abs(self._actual[:-1] - self._sent[:-1])
        i = self._tracking.first(error > self.limits.tracking_rad, now)
        if i is not None:
            raise RuntimeError(f"{self.name} {JOINTS[i]} 추종 오차 지속 ({math.degrees(error[i]):.2f}°)")

    def _flush(self):
        if self._pending:
            reference = self.control.joint_map.encode(self._sent)
            self._sent = self.control.send(self.target, step_reference=reference)
            self.target[:] = self._sent
            self._pending = False


class RealArms:
    """하나의 스레드에서 두 팔의 표본, 목표 전송과 정지를 함께 관리한다."""

    def __init__(self, clock=None):
        self.clock = clock if clock is not None else TickClock()
        self.arms: dict[str, RealArm] = {}
        self._active = False
        self._fault = None

    def add(self, name, kin, park_pan, drive, joint_map, limits) -> RealArm:
        if self._active or self._fault or name not in ARM_NAMES or name in self.arms:
            raise ValueError("시작 전에 arm1과 arm2를 한 번씩 연결하세요.")
        arm = RealArm(name, kin, park_pan, drive, joint_map, limits, self)
        self.arms[name] = arm
        return arm

    def start(self, expected=None):
        if self._active or self._fault or set(self.arms) != set(ARM_NAMES):
            raise RuntimeError("시작하려면 보정된 두 팔이 필요합니다.")
        # 쓰기 전에 두 팔의 모드와 상태를 확인하고 사용자에게 보여 준 자세와 대조한다.
        raw_positions = {}
        for arm in self.arms.values():
            arm._sample(raw_positions)
            arm._check_temperature()
            if expected is not None and moved(expected[arm.name], raw_positions[arm.name]):
                raise RuntimeError(
                    f"{arm.name} 자세가 확인 전에 바뀌었습니다. 현재 자세로 다시 시작하세요.")
        try:
            for arm in self.arms.values():
                arm.drive.prepare_motion(arm.limits.gripper_torque_limit)
            # 제한을 쓰는 동안 움직였는지 두 팔을 다시 읽어 확인한다.
            for arm in self.arms.values():
                before = raw_positions[arm.name]
                arm._sample(raw_positions)
                if moved(before, raw_positions[arm.name]):
                    raise RuntimeError(
                        f"{arm.name} 시작 자세가 바뀌었습니다. 움직임을 멈춘 뒤 다시 시작하세요.")
                inside = arm.control.joint_map.nearest(arm.joints())
                off = np.degrees(np.abs(inside - arm.joints()))
                if off.max() > START_OUTSIDE_DEG:
                    raise RuntimeError(f"{arm.name} {MOTORS[int(off.argmax())]}이 map에서 잰 기준 자세를 {off.max():.1f}° 벗어났습니다. "
                                       "팔을 손으로 안쪽으로 옮기고 다시 시작하세요.")
                arm.target[:] = inside
                arm._sent = inside.copy()
            self._active = True
            for arm in self.arms.values():
                arm.drive.hold_position(raw_positions[arm.name])
                arm.drive.bus.enable_torque()
            self.clock.reset_deadline()
        except (Exception, KeyboardInterrupt) as exc:
            if self._active:
                self.stop(exc, raw_positions)
            raise

    def require_running(self):
        if self._fault is not None:
            raise ArmsStopped(self._fault)
        if not self._active:
            raise RuntimeError("두 팔의 현재 위치에서 제어를 시작하세요.")

    @contextmanager
    def motion(self, expected=None):
        """제어 중 발생한 예외와 Ctrl-C에서도 두 팔의 현재 위치를 유지한다."""
        self.start(expected)
        try:
            yield self
        except ArmsStopped:
            raise
        except (Exception, KeyboardInterrupt) as exc:
            self.stop(exc)
        finally:
            self._active = False

    def tick(self):
        self.require_running()
        while True:
            raw_positions = {}
            try:
                now = self.clock.wait()
                ready = True
                for arm in self.arms.values():
                    try:
                        arm._sample(raw_positions)
                    except (OSError, RuntimeError, ValueError, KeyError) as exc:
                        arm._misses += 1
                        if arm._misses >= arm.limits.read_failures:
                            raise RuntimeError(f"{arm.name} 연속 읽기 실패 {arm._misses}회 ({exc})") from exc
                        ready = False
                        continue
                    arm._misses = 0
                    arm._check_temperature()
                    arm._check_motion(now)
                if ready:
                    for arm in self.arms.values():
                        arm._flush()
                    return
            except (Exception, KeyboardInterrupt) as exc:
                self.stop(exc, raw_positions)

    def stop(self, reason, raw_positions=None):
        """지금 위치를 유지하도록 두 팔에 각각 시도하고 항상 예외를 낸다.

        그리퍼는 마지막 목표를 그대로 둔다. 지금 벌어진 폭을 목표로 바꾸면 쥐는 힘이 사라져 들고 있던 상자가 떨어진다."""
        if self._fault is not None:
            raise ArmsStopped(self._fault)
        reason = "Ctrl-C 입력" if isinstance(reason, KeyboardInterrupt) else str(reason)
        self._fault = f"두 팔 정지. {reason}"
        if self._active:
            raw_positions = raw_positions or {}
            for arm in self.arms.values():
                try:
                    raw = raw_positions.get(arm.name)
                    if raw is None:
                        raw = arm.drive.read_raw()
                    arm.drive.hold_position({m: raw[m] for m in (MOTORS if arm.release_grip else JOINTS)})
                except (Exception, KeyboardInterrupt) as exc:
                    self._fault += f" / {arm.name} 위치 유지 확인 실패 ({exc})"
        raise ArmsStopped(self._fault)

    def settle(self):
        """CLI 종료 전에 모든 팔이 지정된 추종 오차 안에 들어올 때까지 기다린다."""
        while True:
            self.tick()
            if all(np.all(np.abs(arm._sent[:-1] - arm._actual[:-1]) <= arm.limits.tracking_rad)
                   for arm in self.arms.values()):
                return


def load_settings(path: Path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = config["arms"]
    if set(settings) != set(ARM_NAMES):
        raise ValueError("설정에 arm1과 arm2가 각각 필요합니다.")
    paths, ids = set(), set()
    for name, cfg in settings.items():
        robot_id = cfg["robot_id"]
        if not isinstance(robot_id, str) or not robot_id.strip() or robot_id in ids:
            raise ValueError(f"{name}에 서로 다른 LeRobot 보정 ID를 지정하세요.")
        ids.add(robot_id)
        port = Path(cfg["port"] or "")
        if port.parent != BY_ID or not port.is_symlink():
            raise ValueError(f"{name}에 /dev/serial/by-id/ 아래의 연결된 포트를 지정하세요.")
        actual = port.resolve(strict=True)
        if actual in paths:
            raise ValueError("두 팔에 같은 포트가 지정되어 있습니다.")
        paths.add(actual)
    return settings, load_config(config["workcell"])


@contextmanager
def open_drive(cfg):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    follower = SO101Follower(SO101FollowerConfig(
        port=cfg["port"], id=cfg["robot_id"], use_degrees=True, max_relative_target=None,
        num_read_retries=0, disable_torque_on_disconnect=False,
    ))
    try:
        if not follower.calibration:
            raise ValueError(f"{follower.id}의 LeRobot 보정 파일이 없습니다.")
        for name, motor in follower.bus.motors.items():
            if name not in follower.calibration or follower.calibration[name].id != motor.id:
                raise ValueError(f"{follower.id} 보정 파일의 {name} 모터 ID가 다릅니다.")
        follower.bus.connect()
        if not follower.is_calibrated:
            raise ValueError(f"{follower.id} 보정 파일이 모터의 보정과 일치하지 않습니다.")
        yield ServoBus(follower)
    finally:
        if follower.bus.is_connected:
            follower.bus.disconnect(disable_torque=False)


def mapping_path(cfg, directory):
    if not cfg.get("mapping"):
        raise ValueError(f"{cfg['robot_id']}의 mapping 경로를 지정하세요.")
    return directory / cfg["mapping"]


def load_mapping(path):
    return JointMap(**json.loads(path.read_text(encoding="utf-8")))


def read_report(settings, drives, directory):
    report = {}
    for name, drive in drives.items():
        cfg = settings[name]
        _, observation = drive.read_position()
        load, temperature, moving = drive.read_load(), drive.read_temperature(), drive.read_moving()
        info = {"robot_id": cfg["robot_id"], "port": cfg["port"],
                "follower_positions": observation, "load_raw": dict(zip(MOTORS, load.tolist())),
                "temperature_c": dict(zip(MOTORS, temperature.tolist())), "gripper_moving": moving}
        if cfg.get("mapping") and (path := mapping_path(cfg, directory)).is_file():
            mapping = load_mapping(path)
            if mapping.robot_id != cfg["robot_id"]:
                raise ValueError(f"{name}의 관절 대응 파일에 다른 팔 ID가 적혀 있습니다.")
            try:
                info["model_deg"] = dict(zip(MOTORS, np.rad2deg(mapping.decode(observation)).tolist()))
            except ValueError as exc:
                info["model_deg_error"] = str(exc)
        report[name] = info
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


def record_map(name, cfg, drive, directory):
    path = mapping_path(cfg, directory)
    if path.exists():
        raise FileExistsError(f"관절 대응 파일이 이미 있습니다. 새 경로를 지정하세요. {path}")
    model = np.asarray(cfg["model_reference_deg"], dtype=float)
    if model.shape != (2, len(MOTORS)) or not np.isfinite(model).all() or np.any(model[0] == model[1]):
        raise ValueError("model_reference_deg에 여섯 축 모두 다른 두 모델 자세를 지정하세요.")
    print(f"{name} 모델 각도 순서 ({', '.join(MOTORS)})")
    samples = []
    for i, pose in enumerate(model, 1):
        if np.any(drive._read_vector("Torque_Enable") != 0):
            raise RuntimeError("토크가 켜져 있습니다. 팔을 받친 뒤 relax를 실행하세요.")
        input(f"{i}번 자세 {pose.tolist()}°에 팔을 손으로 놓고 움직임이 멎으면 Enter를 누르세요. ")
        if np.any(drive._read_vector("Torque_Enable") != 0):
            raise RuntimeError("기준 자세를 읽기 전에 토크 상태가 바뀌었습니다.")
        _, observation = drive.read_position()
        samples.append(positions(observation).tolist())
    mapping = JointMap(cfg["robot_id"], model, samples)
    with path.open("x", encoding="utf-8") as file:
        json.dump({"robot_id": mapping.robot_id, "model_deg": mapping.model_deg.tolist(),
                   "follower": mapping.follower.tolist()}, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"관절 대응을 저장했습니다. {path}")


def confirm():
    if input("계속하려면 '확인'을 입력하세요. ").strip() != "확인":
        raise RuntimeError("사용자 확인이 없어 취소했습니다.")


def build_pair(settings, drives, directory, workcell, clock=None):
    """팔의 자리·방향·대기 자세는 흐름 코드와 같은 작업 셀 설정에서 읽는다 (arms.ArmDriver와 같은 식)."""
    pair = RealArms(clock)
    trim, _ = finger_spec(workcell)
    for name in ARM_NAMES:
        cfg, place = settings[name], workcell[name]
        kin = So101(place["axis_xy"], place["facing"], workcell["plane_height"] + workcell["arm_riser"],
                    urdf=directory / cfg["urdf"] if cfg.get("urdf") else None, finger_trim=trim)
        pair.add(name, kin, place["park_pan"], drives[name],
                 load_mapping(mapping_path(cfg, directory)), Limits.from_config(cfg["limits"]))
    return pair


def run_motion(args, pair):
    start_raw, start, goals = {}, {}, {}
    print("두 팔에 현재 위치 유지 명령을 보내고 토크를 켭니다.")
    for name, arm in pair.arms.items():
        start_raw[name], observation = arm.drive.read_position()
        start[name] = arm.control.joint_map.decode(observation)
    for name, arm in pair.arms.items():
        if args.arm is not None and name != args.arm:
            continue
        goal = start[name].copy()
        if args.command == "park":
            goal[:-1] = arm.park_q
        else:
            goal[MOTORS.index(args.joint)] += math.radians(args.degrees)
        arm.control.joint_map.encode(goal)
        goals[name] = goal
        delta = ", ".join(f"{motor} {value:+.6g}°" for motor, value in
                          zip(MOTORS, np.rad2deg(goal - start[name])) if value)
        print(f"{name} {delta or '이동 없음'}, 관절 속도 상한 {math.degrees(arm.limits.park_rad_s):.2f}°/s")
    confirm()
    with pair.motion(start_raw):
        for name, goal in goals.items():
            arm = pair.arms[name]
            if args.command == "park":
                arm.park_slowly()
            elif args.joint == GRIPPER:
                seconds = max(0.2, 1.5 * abs(goal[-1] - start[name][-1]) / arm.limits.park_rad_s)
                arm.gripper(goal[-1], seconds)
            else:
                arm.move(goal[:-1], speed=arm.limits.park_rad_s / JOINT_SPEED)
            pair.settle()
    clock = pair.clock
    print(f"완료. {clock.ticks}틱, 지연 {clock.late_ticks}틱, 최대 {clock.max_delay_s * 1000:.2f}ms")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="두 팔의 YAML 설정")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("read", help="두 팔의 각도·부하·온도를 읽습니다.")
    map_parser = sub.add_parser("map", help="두 기준 자세에서 관절 대응을 저장합니다.")
    map_parser.add_argument("arm", choices=ARM_NAMES)
    sub.add_parser("park", help="한 팔 또는 두 팔을 천천히 접습니다.").add_argument(
        "arm", choices=ARM_NAMES, nargs="?")
    jog = sub.add_parser("jog", help="한 관절을 모델 각도로 최대 5° 움직입니다.")
    jog.add_argument("arm", choices=ARM_NAMES)
    jog.add_argument("joint", choices=MOTORS)
    jog.add_argument("degrees", type=float)
    relax = sub.add_parser("relax", help="받쳐 놓은 팔의 토크를 끕니다.")
    relax.add_argument("arm", choices=ARM_NAMES)
    args = parser.parse_args(argv)

    try:
        if args.command == "jog":
            if not 0 < abs(args.degrees) <= JOG_LIMIT_DEG:
                raise ValueError(f"jog 이동량은 0°보다 크고 {JOG_LIMIT_DEG}° 이하여야 합니다. 방향은 부호로 정하세요.")
        settings, workcell = load_settings(args.config)
        directory = args.config.resolve().parent
        with ExitStack() as stack:
            names = (args.arm,) if args.command in ("map", "relax") else ARM_NAMES
            drives = {name: stack.enter_context(open_drive(settings[name])) for name in names}
            if args.command == "read":
                read_report(settings, drives, directory)
            elif args.command == "map":
                record_map(args.arm, settings[args.arm], drives[args.arm], directory)
            elif args.command == "relax":
                print(f"{args.arm}의 여섯 축 토크를 끕니다. "
                      "관절이 중력으로 움직일 수 있으니 팔을 받치세요.")
                confirm()
                drives[args.arm].bus.disable_torque()
                print(f"{args.arm} 토크를 껐습니다.")
            else:
                run_motion(args, build_pair(settings, drives, directory, workcell))
    except KeyboardInterrupt:
        parser.exit(130, "Ctrl-C 입력으로 종료했습니다.\n")
    except (EOFError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"팔 점검 실패. {exc}\n")


if __name__ == "__main__":
    main()
