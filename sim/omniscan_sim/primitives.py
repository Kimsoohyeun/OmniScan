"""밀기, 집기, 놓기 동작.

`RobotArm` 인터페이스와 역기구학만 쓴다. 시뮬레이터를 직접 부르지 않으므로
같은 코드가 실제 Arm 1(URDF 보유)에도 쓰인다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .ik import ArmKinematics, ArmMount, GripperGeometry, angle_diff, wrap_angle
from .interfaces import (
    BoxObservation,
    Clock,
    GraspMonitor,
    Picker,
    PlaceTarget,
    PushAction,
    Pusher,
    RobotArm,
    SkillResult,
)


@dataclass(frozen=True)
class MotionParams:
    free_speed: float
    max_joint_speed: float
    waypoint_step: float
    approach_height: float
    settle_time: float
    transit_height: float

    @classmethod
    def from_config(cls, cfg: Config) -> "MotionParams":
        m = cfg.motion
        return cls(
            float(m.free_speed), float(m.max_joint_speed), float(m.waypoint_step), float(m.approach_height),
            float(m.settle_time), float(m.transit_height),
        )


class ArmDriver:
    """팔 하나를 작업면 좌표로 움직인다. 도구 축은 항상 아래를 향한다."""

    def __init__(
        self,
        arm: RobotArm,
        kin: ArmKinematics,
        mount: ArmMount,
        home: np.ndarray,
        params: MotionParams,
        tool_y_range: tuple[float, float] = (-math.inf, math.inf),
    ):
        self.arm = arm
        self.kin = kin
        self.mount = mount
        self.home = np.asarray(home, dtype=float)
        self.params = params
        self.tool_y_range = tool_y_range  # 상대 팔과 부딪히지 않는 범위
        self.q = self.home.copy()  # 마지막으로 보낸 목표
        self._route_cache: tuple[tuple, list[np.ndarray] | None] | None = None
        # 이동 자세: 대기 자세의 그리퍼 끝 자리에서 도구를 아래로 두고 높이 든 자세.
        # 벨트 위를 오갈 때는 이 높이를 지켜 쌓인 박스를 건드리지 않는다.
        home_tip = self.mount.to_world(self.kin.fk(self.home)[0])
        transit = self.solve([home_tip[0], home_tip[1], params.transit_height], None, self.home)
        if transit is None:
            raise RuntimeError("이동 자세를 만들지 못했다. motion.transit_height를 확인한다.")
        self.transit = transit

    # ---- 계획 ----
    def solve(
        self, point, yaw: float | None, q_init: np.ndarray | None = None, yaw_symmetric: bool = True
    ) -> np.ndarray | None:
        """작업면 좌표의 점에 그리퍼 끝을 두는 관절각. 닿지 않으면 None.

        yaw는 집는 방향(고정 손가락에서 움직이는 손가락 쪽)의 방향각이다.
        yaw_symmetric이면 180도 뒤집힌 방향도 허용한다.
        """
        if not self.tool_y_range[0] <= point[1] <= self.tool_y_range[1]:
            return None
        base_yaw = None if yaw is None else self.mount.yaw_to_base(yaw)
        result = self.kin.solve(
            self.mount.to_base(point), yaw=base_yaw, q_init=q_init, yaw_symmetric=yaw_symmetric, max_iter=120
        )
        return result.q if result.success else None

    def solve_tilted(self, point, tilt: float, q_init: np.ndarray | None = None, roll: float = 0.0) -> np.ndarray | None:
        """작업면 좌표의 점에 그리퍼 끝을 두고 도구 축을 수직에서 `tilt`만큼 바깥쪽으로 기울인 관절각. 닿지 않으면 None.

        기울이는 방향은 팔이 뻗은 쪽으로 정해진다(`ArmKinematics.solve_tilted`).
        """
        if not self.tool_y_range[0] <= point[1] <= self.tool_y_range[1]:
            return None
        result = self.kin.solve_tilted(self.mount.to_base(point), tilt, roll, q_init, max_iter=120)
        return result.q if result.success else None

    def _chain(self, points, yaws, q_init, yaw_symmetric: bool) -> list[np.ndarray] | None:
        path, q = [], q_init
        for point, yaw in zip(points, yaws):
            q = self.solve(point, yaw, q, yaw_symmetric)
            if q is None:
                return None
            if path and np.abs(q - path[-1]).max() > 0.6:
                return None  # 이웃한 점 사이에서 관절이 크게 튀면 경로를 따라가지 못한다
            path.append(q)
        return path

    def plan_line(
        self, start, end, yaw: float | None, q_init: np.ndarray | None, yaw_symmetric: bool = True
    ) -> list[np.ndarray] | None:
        """start에서 end까지 직선으로 가는 관절 경로. start의 해부터 포함한다."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        count = max(1, int(math.ceil(np.linalg.norm(end - start) / self.params.waypoint_step)))
        points = [start + (end - start) * index / count for index in range(count + 1)]
        return self._chain(points, [yaw] * len(points), q_init, yaw_symmetric)

    def plan_arc(self, start, end, yaw_start: float, yaw_end: float, q_init: np.ndarray | None) -> list[np.ndarray] | None:
        """어깨 회전축 둘레로 돌아가는 경로. 반지름·각도·높이·회전각을 고르게 바꾼다.

        직선으로 가면 팔 가까이의 닿지 않는 곳을 지날 수 있어, 멀리 옮길 때는 이 경로를 쓴다.
        """
        origin = np.array([*self.kin.pan_origin, 0.0])
        a = self.mount.to_base(start) - origin
        b = self.mount.to_base(end) - origin
        r0, r1 = math.hypot(a[0], a[1]), math.hypot(b[0], b[1])
        t0, t1 = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
        turn = angle_diff(t1, t0)
        yaw_turn = angle_diff(yaw_end, yaw_start)
        length = max(abs(turn) * max(r0, r1), abs(r1 - r0), abs(b[2] - a[2]), abs(yaw_turn) * 0.03)
        count = max(1, int(math.ceil(length / (self.params.waypoint_step * 1.5))))
        points, yaws = [], []
        for index in range(count + 1):
            f = index / count
            r, t = r0 + (r1 - r0) * f, t0 + turn * f
            base_point = origin + np.array([r * math.cos(t), r * math.sin(t), a[2] + (b[2] - a[2]) * f])
            points.append(self.mount.to_world(base_point))
            yaws.append(wrap_angle(yaw_start + yaw_turn * f))
        return self._chain(points, yaws, q_init, yaw_symmetric=False)

    # ---- 실행 ----
    def _duration(self, q_from: np.ndarray, q_to: np.ndarray, speed: float) -> float:
        tip_from, _ = self.kin.fk(q_from)
        tip_to, _ = self.kin.fk(q_to)
        by_tip = float(np.linalg.norm(tip_to - tip_from)) / speed
        by_joint = float(np.abs(q_to - q_from).max()) / self.params.max_joint_speed
        return max(by_tip, by_joint, 0.02)

    def move_to(self, q: np.ndarray, speed: float | None = None) -> None:
        speed = speed or self.params.free_speed
        self.arm.move_joints(q, self._duration(self.q, q, speed))
        self.q = np.asarray(q, dtype=float).copy()

    def follow(self, path: list[np.ndarray], speed: float | None = None) -> None:
        for q in path:
            move_needed = np.abs(q - self.q).max() > 1e-6
            if move_needed:
                self.move_to(q, speed)

    def _glide(self, q_target: np.ndarray) -> None:
        """지금 자세에서 `q_target`까지 그리퍼 끝이 직선으로 가게 움직인다(도구 축은 아래)."""
        path = self.plan_line(self.tip(), self.mount.to_world(self.kin.fk(q_target)[0]), None, self.q)
        if path:
            self.follow(path[1:])
        self.move_to(q_target)

    def leave_home(self, q_target: np.ndarray) -> None:
        """대기 자세에서 나간다. 제자리에서 들어 올리고, 든 채로 방향을 돌린 뒤, 높이를 지키며 목표 위로 간다."""
        self.move_to(self.transit)
        turned = self.transit.copy()
        turned[0] = q_target[0]
        self.move_to(turned)
        self._glide(q_target)

    def leave_home_time(self, q_target: np.ndarray) -> float:
        """대기 자세에서 `q_target`까지 `leave_home`으로 가는 데 걸리는 시간(초). 움직이지 않고 계산만 한다."""
        turned = self.transit.copy()
        turned[0] = q_target[0]
        steps = [self.home, self.transit, turned]
        line = self.plan_line(
            self.mount.to_world(self.kin.fk(turned)[0]), self.mount.to_world(self.kin.fk(q_target)[0]), None, turned
        )
        steps += (line[1:] if line else []) + [np.asarray(q_target, dtype=float)]
        speed = self.params.free_speed
        return sum(self._duration(a, b, speed) for a, b in zip(steps[:-1], steps[1:]) if np.abs(b - a).max() > 1e-6)

    def at_home(self) -> bool:
        return bool(np.abs(self.q - self.home).max() < 1e-3)

    def _route(self, q_target: np.ndarray) -> list[np.ndarray] | None:
        """대기 자세가 아닌 지금 자리에서 `q_target`까지 바로 가는 경로. 옮기는 높이를 지키며 어깨 둘레로 돈다. 못 만들면 None."""
        q_target = np.asarray(q_target, dtype=float)
        key = (self.q.tobytes(), q_target.tobytes())
        if self._route_cache is not None and self._route_cache[0] == key:
            return self._route_cache[1]
        (p0, r0), (p1, r1) = self.kin.fk(self.q), self.kin.fk(q_target)
        start, end = self.mount.to_world(p0), self.mount.to_world(p1)
        yaw0, yaw1 = self.mount.yaw_to_world(self.kin.tool_yaw(r0)), self.mount.yaw_to_world(self.kin.tool_yaw(r1))
        arc = self.plan_arc(start, end, yaw0, yaw1, self.q)
        path = None
        if arc is not None and np.abs(arc[-1] - q_target).max() < 0.6:
            path = arc[1:] + [q_target]
        self._route_cache = (key, path)
        return path

    def leave(self, q_target: np.ndarray) -> None:
        """지금 있는 자리에서 `q_target`으로 간다. 대기 자세에 있으면 `leave_home`과 같다. 아니면 대기 자세를 거치지 않고 바로 간다."""
        path = None if self.at_home() else self._route(q_target)
        if path is not None:
            self.follow(path)
            return
        if not self.at_home():  # 바로 가는 경로가 없다. 팔을 당겨 방향을 돌린 뒤 다시 편다
            self.pull_in()
        self.leave_home(q_target)

    def leave_time(self, q_target: np.ndarray) -> float:
        """`leave`에 걸리는 시간(초). 움직이지 않고 계산만 한다."""
        if self.at_home():
            return self.leave_home_time(q_target)
        path = self._route(q_target)
        if path is None:
            return self.leave_home_time(q_target) + 2.0  # 팔을 당기는 시간을 넉넉히 더한다
        steps = [self.q, *path]
        return sum(self._duration(a, b, self.params.free_speed) for a, b in zip(steps[:-1], steps[1:]) if np.abs(b - a).max() > 1e-6)

    def pull_in(self) -> None:
        """그 방향 그대로 높이를 지키며 팔을 당긴다."""
        turned = self.transit.copy()
        turned[0] = self.q[0]
        self._glide(turned)

    def go_home(self) -> None:
        """대기 자세로 돌아간다. 높이를 지키며 팔을 당기고, 방향을 돌린 뒤, 내려 접는다."""
        self.pull_in()
        self.move_to(self.transit)
        self.move_to(self.home)

    def settle(self) -> None:
        self.arm.wait(self.params.settle_time)

    def tracking_error(self) -> float:
        """마지막 목표와 실제 관절각의 차이(rad). 크면 무언가에 막힌 것이다."""
        return float(np.abs(self.arm.joint_positions() - self.q).max())

    def tip(self) -> np.ndarray:
        """마지막 목표 자세에서 그리퍼 끝의 위치(작업면 좌표)."""
        return self.mount.to_world(self.kin.fk(self.q)[0])


class IKPusher(Pusher):
    """Arm 1의 밀기: 접근 → 내리기 → 밀기 → 물러나기 → 올리기 → 대기 자세.

    밀다가 관절이 목표를 따라가지 못하면(박스가 끼어 막힘) 그 자리에서 멈춘다.
    결과 status: pushed, stalled, unreachable
    """

    def __init__(self, driver: ArmDriver, clock: Clock, cfg: Config):
        self.driver = driver
        self.clock = clock
        self.speed = float(cfg.push.speed)
        self.closed = math.radians(float(cfg.push.gripper_closed))
        self.retreat = float(cfg.push.retreat)
        self.stall_error = float(cfg.push.stall_error)
        # 납작 푸셔(고정 손가락 바깥면의 판)를 붙였으면 그 면으로 민다. 판은 한쪽에만 있어 방향이 하나로 정해진다.
        pusher = cfg.get("pusher")
        self.plate = bool(pusher) and float(pusher.plate_width) > 0.0
        # PushAction의 시작점은 "미는 면이 tool_half_depth만큼 앞에 있는 기준점"이다. 그리퍼 끝을 그에 맞춰 옮긴다.
        self.tip_ahead = (
            float(pusher.tool_half_depth) - float(pusher.finger_back) - float(pusher.plate_thickness) if self.plate else 0.0
        )
        self._plan_cache: tuple[PushAction, dict] | None = None

    def _plan(self, action: PushAction) -> dict | None:
        if self._plan_cache is not None and self._plan_cache[0] == action:
            return self._plan_cache[1]
        driver = self.driver
        top = driver.params.approach_height
        ahead = np.array([*action.direction, 0.0]) * self.tip_ahead
        start = np.array([*action.start, action.height]) + ahead
        end = np.array([*action.end, action.height]) + ahead
        if self.plate:
            # 판의 바깥 법선(집는 방향의 반대)이 미는 방향을 보게 한다.
            yaw, either = math.atan2(-action.direction[1], -action.direction[0]), False
        else:
            # 닫은 그리퍼의 넓은 면이 미는 방향을 보게 한다(집는 방향이 미는 방향과 직각).
            yaw, either = math.atan2(action.direction[1], action.direction[0]) + math.pi / 2.0, True
        plan = None
        above = driver.solve([start[0], start[1], top], yaw, yaw_symmetric=either)
        down = above is not None and driver.plan_line([start[0], start[1], top], start, yaw, above, either)
        push = down and driver.plan_line(start, end, yaw, down[-1], either)
        if push:
            plan = {"above": above, "down": down, "push": push, "yaw": yaw, "either": either}
        self._plan_cache = (action, plan)
        return plan

    def can_push(self, action: PushAction) -> bool:
        return self._plan(action) is not None

    def push(self, action: PushAction) -> SkillResult:
        started = self.clock.now()
        plan = self._plan(action)
        if plan is None:
            return SkillResult(False, "unreachable", 0.0, "역기구학으로 밀기 경로를 만들지 못했다")
        driver = self.driver
        driver.arm.set_gripper(self.closed, 0.2)
        driver.leave_home(plan["above"])
        driver.follow(plan["down"])
        driver.settle()
        yaw, either = plan["yaw"], plan["either"]
        if driver.tracking_error() > self.stall_error:
            status = "blocked"  # 내려가는 길에 무언가에 걸렸다. 밀지 않고 돌아간다
        else:
            status = "pushed"
            for q in plan["push"][1:]:
                driver.move_to(q, self.speed)
                if driver.tracking_error() > self.stall_error:
                    status = "stalled"
                    break
            driver.settle()
            # 박스 옆면에서 조금 물러난 뒤 올린다. 바로 올리면 패드 마찰로 박스가 딸려 올라간다.
            tip = driver.tip()
            back = tip - np.array([*action.direction, 0.0]) * self.retreat
            driver.follow(driver.plan_line(tip, back, yaw, driver.q, either) or [], self.speed)
        tip = driver.tip()
        up = driver.plan_line(tip, [tip[0], tip[1], driver.params.approach_height], yaw, driver.q, either)
        driver.follow(up or [])
        driver.go_home()
        driver.settle()
        return SkillResult(status != "blocked", status, self.clock.now() - started)


@dataclass(frozen=True)
class GraspChoice:
    """박스를 어느 방향으로 집을지."""

    yaw: float  # 집는 방향의 방향각 (180도 뒤집어도 같은 집기다)
    width: float  # 집는 방향의 박스 폭
    offset: float  # 집는 방향이 박스의 길이 방향과 이루는 각 (0 또는 90도)


class IKPicker(Picker):
    """Arm 2의 집어서 놓기를 스크립트로 구현한 것.

    위에서 내려 집기 → 들어 올리기 → 옮기기 → 방향 맞춰 놓기 → 대기 자세.
    실제 Arm 2는 URDF 없이 모방학습 정책으로 움직인다. 이 구현은 정책을 대신하는 것이 아니라
    배치와 동작 순서가 성립하는지 확인하고 나중에 시연 데이터를 만드는 데 쓰려는 것이다.

    결과 status
      placed        놓았다(바르게 놓였는지는 ScanStation이 판정한다)
      unreachable   역기구학으로 경로를 만들지 못했다
      grasp_failed  집지 못했다(닫았는데 잡힌 것이 없거나, 들어 올렸는데 따라오지 않았다)
      double_pick   두 개 이상이 함께 들렸다. 내려놓고 끝낸다
      dropped       들어 올린 뒤 옮기다가 놓쳤다
    """

    def __init__(self, driver: ArmDriver, clock: Clock, cfg: Config, monitor: GraspMonitor, gripper: GripperGeometry):
        self.driver = driver
        self.clock = clock
        self.monitor = monitor
        self.gripper = gripper
        self.grasp = cfg.grasp
        self.pick = cfg.pick
        self._plan_cache: tuple[tuple, dict | None] | None = None

    # ---- 집는 방법 ----
    def choose_grasp(self, box: BoxObservation) -> GraspChoice | None:
        """인지가 정한 집는 방향을 쓴다. 없으면(파지 불가 판정) 폭이 맞는 좁은 쪽을 고른다."""
        lo, hi = float(self.grasp.min_width), float(self.grasp.max_width)
        if box.grasp_yaw is not None and box.grasp_width is not None:
            offset = abs(angle_diff(box.grasp_yaw, box.yaw, math.pi))
            return GraspChoice(box.grasp_yaw, box.grasp_width, 0.0 if offset < math.pi / 4 else math.pi / 2)
        for width, offset in sorted(((box.size[1], math.pi / 2), (box.size[0], 0.0))):
            if lo <= width <= hi:
                return GraspChoice(wrap_angle(box.yaw + offset), width, offset)
        return None

    def _finger_height(self, box: BoxObservation) -> tuple[float, float]:
        """집을 때 손가락 끝 높이와, 그 높이에서 박스 바닥까지의 거리."""
        depth = min(float(self.grasp.max_depth), box.size[2] - float(self.grasp.floor_clearance))
        finger_z = box.top_height - depth
        return finger_z, box.size[2] - depth

    # ---- 계획 ----
    def _plan(self, box: BoxObservation, target: PlaceTarget | None) -> dict | None:
        key = (box, target)
        if self._plan_cache is not None and self._plan_cache[0] == key:
            return self._plan_cache[1]
        plan = self._make_plan(box, target)
        self._plan_cache = (key, plan)
        return plan

    def _make_plan(self, box: BoxObservation, target: PlaceTarget | None) -> dict | None:
        grasp = self.choose_grasp(box)
        if grasp is None or box.size[2] <= float(self.grasp.floor_clearance) + 0.004:
            return None
        driver = self.driver
        top = driver.params.approach_height
        finger_z, below = self._finger_height(box)
        clearance = float(self.pick.fixed_clearance)
        open_angle = self._open_for(grasp.width, box.top_height - finger_z)
        if open_angle is None:
            return None  # 그리퍼가 이 폭을 감싸지 못한다
        center = np.array(box.position[:2])
        best, best_cost = None, math.inf
        # 두 손가락의 자리가 달라 인지가 한 방향만 된다고 본 박스는 그 방향으로만 잡는다.
        one_way = box.grasp_yaw is not None and not box.grasp_reversible
        for pick_yaw in (grasp.yaw,) if one_way else (grasp.yaw, wrap_angle(grasp.yaw + math.pi)):
            n = np.array([math.cos(pick_yaw), math.sin(pick_yaw)])
            approach = center - n * (grasp.width / 2.0 + clearance)  # 고정 손가락이 박스 옆면에서 떨어진 자리
            touch = center - n * (grasp.width / 2.0 - float(self.pick.press))  # 고정 손가락이 박스 옆면을 살짝 누르는 자리
            above = driver.solve([*approach, top], pick_yaw, yaw_symmetric=False)
            if above is None:
                continue
            down = driver.plan_line([*approach, top], [*approach, finger_z], pick_yaw, above, False)
            slide = down and driver.plan_line([*approach, finger_z], [*touch, finger_z], pick_yaw, down[-1], False)
            lift = slide and driver.plan_line([*touch, finger_z], [*touch, top], pick_yaw, slide[-1], False)
            if not lift:
                continue
            pick = {"above": above, "down": down, "slide": slide, "lift": lift, "yaw": pick_yaw, "width": grasp.width, "open": open_angle}
            if target is None:
                return pick
            place = self._place_paths(touch, pick_yaw, grasp, below, target, lift[-1])
            if place is not None and place[0] < best_cost:
                best_cost = place[0]
                best = {**pick, **place[1]}
        return best

    def _place_paths(
        self, touch, pick_yaw: float, grasp: GraspChoice, below: float, target: PlaceTarget, q_start, lateral: float = 0.0
    ) -> tuple[float, dict] | None:
        """들어 올린 자리(`touch` 위)에서 놓을 자리까지 옮겨 놓는 경로. (관절 이동량, 경로들)을 돌려준다.

        `lateral`은 박스 중심이 잡은 자리에서 옆으로(집는 방향을 왼쪽으로 90° 돌린 쪽) 벗어난 거리다. 박스의 끝 쪽을 잡았을 때 쓴다.
        """
        driver = self.driver
        top = driver.params.approach_height
        best, best_cost = None, math.inf
        for place_yaw in (wrap_angle(target.yaw + grasp.offset), wrap_angle(target.yaw + grasp.offset + math.pi)):
            m = np.array([math.cos(place_yaw), math.sin(place_yaw)])
            spot = np.array(target.center) - m * (grasp.width / 2.0 - float(self.pick.press)) - lateral * np.array([-m[1], m[0]])
            release_z = target.surface_height + float(self.pick.release_height) + below
            carry = driver.plan_arc([*touch, top], [*spot, top], pick_yaw, place_yaw, q_start)
            lower = carry and driver.plan_line([*spot, top], [*spot, release_z], place_yaw, carry[-1], False)
            away = spot - m * float(self.pick.release_backoff)
            back = lower and driver.plan_line([*spot, release_z], [*away, release_z], place_yaw, lower[-1], False)
            rise = back and driver.plan_line([*away, release_z], [*away, top], place_yaw, back[-1], False)
            if not rise:
                continue
            cost = sum(float(np.abs(b - a).sum()) for a, b in zip(carry[:-1], carry[1:]))
            if cost < best_cost:
                best_cost = cost
                best = {"carry": carry, "lower": lower, "back": back, "rise": rise}
        return None if best is None else (best_cost, best)

    def can_pick(self, box: BoxObservation, target: PlaceTarget | None = None) -> bool:
        return self._plan(box, target) is not None

    # ---- 실행 ----
    def _holding(self, width: float) -> bool:
        """서보 각도로 본 손가락 간격이 박스 폭에 가까운가. 다 닫혔으면 잡힌 것이 없다."""
        gap = self.gripper.gap_for_angle(self.driver.arm.gripper_position())
        return gap > width * float(self.pick.hold_ratio)

    def _open_for(self, width: float, depth: float) -> float | None:
        """박스를 여유 있게 감싸는 그리퍼 각도. 손가락이 비스듬히 벌어지므로 깊이까지 따진다."""
        need = width + float(self.pick.fixed_clearance) + float(self.pick.jaw_clearance)
        return self.gripper.angle_to_clear(need, depth)

    def pick_and_place(self, box: BoxObservation, target: PlaceTarget) -> SkillResult:
        started = self.clock.now()
        plan = self._plan(box, target)
        if plan is None:
            return SkillResult(False, "unreachable", 0.0, "역기구학으로 집어서 놓는 경로를 만들지 못했다")
        driver, arm = self.driver, self.driver.arm
        width = plan["width"]
        open_angle = plan["open"]
        closed = self.gripper.closed_angle
        carry_speed = float(self.pick.carry_speed)
        rise = float(self.pick.lift_check)

        def finish(success: bool, status: str, detail: str = "", extra: tuple[int, ...] = ()) -> SkillResult:
            driver.go_home()
            driver.settle()
            return SkillResult(success, status, self.clock.now() - started, detail, extra)

        # 집기
        arm.set_gripper(open_angle, float(self.pick.open_time))
        driver.leave_home(plan["above"])
        driver.follow(plan["down"])
        if driver.tracking_error() > float(self.pick.stall_error):
            # 내려가는 길에 무언가에 걸렸다(틈이 없는 박스를 집으려 한 경우). 누르지 않고 물러난다.
            driver.follow(plan["lift"][-1:])
            return finish(False, "grasp_failed", "내려가다 막혔다")
        driver.follow(plan["slide"], 0.05)
        self.monitor.mark()
        arm.set_gripper(closed, float(self.pick.close_time))
        if not self._holding(width):
            arm.set_gripper(open_angle, float(self.pick.open_time))
            driver.follow(plan["lift"])
            return finish(False, "grasp_failed", "닫았는데 잡힌 것이 없다")
        driver.follow(plan["lift"], carry_speed)
        driver.settle()
        lifted = self.monitor.raised(rise)
        if box.id not in lifted or not self._holding(width):
            arm.set_gripper(open_angle, float(self.pick.open_time))
            return finish(False, "grasp_failed", "들어 올렸는데 박스가 따라오지 않았다")
        extra = tuple(i for i in lifted if i != box.id)
        if extra:
            # 두 개를 함께 집었다. 제자리에 내려놓는다.
            driver.follow(list(reversed(plan["lift"])), carry_speed)
            arm.set_gripper(open_angle, float(self.pick.open_time))
            driver.follow(plan["lift"])
            return finish(False, "double_pick", "두 개 이상이 함께 들렸다", extra)

        # 옮겨서 놓기
        driver.follow(plan["carry"], carry_speed)
        driver.settle()
        if box.id not in self.monitor.raised(rise) or not self._holding(width):
            arm.set_gripper(open_angle, float(self.pick.open_time))
            return finish(False, "dropped", "옮기다가 놓쳤다")
        driver.follow(plan["lower"], carry_speed)
        driver.settle()
        arm.set_gripper(open_angle, float(self.pick.open_time))
        driver.follow(plan["back"], 0.05)
        driver.follow(plan["rise"])
        return finish(True, "placed")
