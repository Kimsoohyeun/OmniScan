"""움직이는 벨트 위의 박스를 따라가며 집어서 놓는 동작과, 따라가며 미는 동작.

멈춘 박스를 집는 `IKPicker`와 순서는 같다(위에서 내려 집기 → 들어 올리기 → 옮기기 → 놓기).
다른 점은 내려가고, 손가락을 대고, 닫고, 들어 올리는 동안 그리퍼가 벨트와 같은 속도로 박스를 따라간다는 것이다.
박스가 흘러갈 자리를 속도로 예측해 집는 시각을 정하고, 그 시각의 자리 위에 먼저 가서 기다린다.

`RobotArm`·`Clock`·`GraspMonitor` 인터페이스와 역기구학만 쓴다. 벨트 속도는 밖에서 받는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .config import Config
from .ik import GripperGeometry, angle_diff, wrap_angle
from .interfaces import BoxObservation, Clock, GraspMonitor, PlaceTarget, PushAction, SkillResult
from .line_interfaces import MovingPicker, MovingPusher, ShowStation
from .primitives import ArmDriver, GraspChoice, IKPicker


REACH_MAX = 0.29  # 어깨 회전축에서 그리퍼 끝까지 닿는 가장 먼 수평 거리보다 조금 큰 값. 먼저 거르는 데만 쓴다
WIDER_THAN_SEEN = 0.04  # 잡은 그리퍼 각도가 본 폭에서 예상한 각도보다 이만큼(rad) 넘게 벌어져 있으면 박스가 본 것보다 넓은 것이다
RELEASE_EXTRA = 0.03  # 그때 놓으면서 더 벌리는 여유(rad)
END_GRIP_MARGIN = 0.003  # 끝 쪽을 잡을 때 손가락을 박스 끝에서 이만큼 안쪽에 둔다


@dataclass(frozen=True)
class TrackParams:
    step: float
    descend_time: float
    slide_time: float
    lift_time: float
    plan_latency: float
    lead_margin: float
    search_step: float
    horizon: float

    @classmethod
    def from_config(cls, cfg: Config) -> "TrackParams":
        p = cfg.conveyor.pick
        return cls(
            float(p.step), float(p.descend_time), float(p.slide_time), float(p.lift_time),
            float(p.plan_latency), float(p.lead_margin), float(p.search_step), float(p.horizon),
        )


class TrackingPicker(IKPicker, MovingPicker):
    """벨트를 따라가며 집는 스크립트 구현.

    결과 status는 `IKPicker`의 것에 더해
      no_window   닿는 범위 안에서 따라가며 집을 시간이 없다(이미 지나갔거나 너무 빠르다)
      late        집는 자리 위에 제때 가지 못했다
    """

    def __init__(self, driver: ArmDriver, clock: Clock, cfg: Config, monitor: GraspMonitor, gripper: GripperGeometry):
        super().__init__(driver, clock, cfg, monitor, gripper)
        self.track = TrackParams.from_config(cfg)
        self.surface_x = tuple(float(v) for v in cfg.surface.x_range)
        self.belt_near = float(cfg.surface.y_range[0])  # 벨트의 팔 쪽 가장자리. 그리퍼가 이보다 팔 쪽에 있으면 상단 카메라가 벨트를 다 본다
        self.continuous = bool(cfg.conveyor.pick.get("continuous", True))
        self._moving_cache: tuple[tuple, dict | None] | None = None
        self._no_window: set[tuple] = set()  # 집을 수 있는 구간을 다 따져 봤는데 안 된 박스. 자세가 그대로면 다시 따지지 않는다
        pan = driver.mount.to_world([*driver.kin.pan_origin, 0.0])
        self._pan_xy = np.array(pan[:2])

    def wait(self, duration: float) -> None:
        self.driver.arm.wait(duration)

    # ---- 계획 ----
    def _schedule(self, rel_approach, rel_touch, top: float, finger_z: float) -> tuple[list[tuple[float, np.ndarray, float]], int, int]:
        """박스를 따라가는 동안의 목표: (집기 시작부터의 시간, 박스 중심에서 본 자리, 높이)의 목록.

        닫기 시작하는 순서와 들어 올리기 시작하는 순서도 함께 돌려준다.
        """
        t = self.track
        step = t.step
        frames: list[tuple[float, np.ndarray, float]] = []

        def phase(duration: float, rel_from, rel_to, z_from: float, z_to: float) -> None:
            count = max(1, int(round(duration / step)))
            start = frames[-1][0] if frames else 0.0
            for index in range(1, count + 1):
                f = index / count
                frames.append((start + step * index, rel_from + (rel_to - rel_from) * f, z_from + (z_to - z_from) * f))

        phase(t.descend_time, rel_approach, rel_approach, top, finger_z)
        phase(t.slide_time, rel_approach, rel_touch, finger_z, finger_z)
        close_at = len(frames)
        phase(float(self.pick.close_time), rel_touch, rel_touch, finger_z, finger_z)
        lift_at = len(frames)
        phase(t.lift_time, rel_touch, rel_touch, finger_z, top)
        return frames, close_at, lift_at

    def _plan_moving(self, box: BoxObservation, stamp: float, velocity, target: PlaceTarget | ShowStation | None) -> dict | None:
        key = (box, stamp, tuple(velocity), target, round(self.clock.now(), 3))
        if self._moving_cache is not None and self._moving_cache[0] == key:
            return self._moving_cache[1]
        # 벨트가 실어 가기만 한 박스는 벨트 위에서 본 자세가 같다. 닿는 구간을 다 지날 때까지 따져 보고도
        # 안 된 박스는 뒤로 갈수록 남은 시간이 줄기만 하므로 다시 계산하지 않는다. 건드려서 자세가 바뀌었으면
        # 다시 따진다. 아직 멀리 있어서 못 집는 박스는 여기에 넣지 않고, 다가온 뒤에 다시 따진다.
        speed = float(np.linalg.norm(velocity))
        across = box.position[1] if speed == 0.0 else (box.position[1] * velocity[0] - box.position[0] * velocity[1]) / speed
        pose = (box.id, round(across, 3), round(box.yaw, 2), round(box.position[2], 3), round(speed, 4), target)
        if pose in self._no_window:
            return None
        plan = self._make_moving_plan(box, stamp, np.array(velocity, dtype=float), target)
        if plan is None and self._passes_reach_within_horizon(box, stamp, np.array(velocity, dtype=float)):
            self._no_window.add(pose)
        self._moving_cache = (key, plan)
        return plan

    def _passes_reach_within_horizon(self, box: BoxObservation, stamp: float, velocity: np.ndarray) -> bool:
        """따져 보는 시간이 끝날 때 박스가 닿는 구간을 이미 지나 있는가(벨트 끝을 넘는 것도 포함)."""
        speed = float(np.linalg.norm(velocity))
        if speed == 0.0:
            return True
        last = np.array(box.position[:2]) + velocity * (self.clock.now() + self.track.horizon - stamp)
        return float((last - self._pan_xy) @ (velocity / speed)) > REACH_MAX or not self.surface_x[0] <= last[0] <= self.surface_x[1]

    def _in_ring(self, point) -> bool:
        """어깨 회전축에서의 거리로 먼저 거른다. 닿을 리 없는 자리의 역기구학을 풀지 않으려는 것이다."""
        return 0.04 <= float(np.linalg.norm(np.asarray(point[:2]) - self._pan_xy)) <= REACH_MAX

    def _make_moving_plan(self, box: BoxObservation, stamp: float, velocity: np.ndarray, target: PlaceTarget | ShowStation | None) -> dict | None:
        grasp = self.choose_grasp(box)
        if grasp is None or box.size[2] <= float(self.grasp.floor_clearance) + 0.004:
            return None
        driver, t = self.driver, self.track
        top = driver.params.approach_height
        finger_z, below = self._finger_height(box)
        open_angle = self._open_for(grasp.width, box.top_height - finger_z)
        if open_angle is None:
            return None
        hold_angle = self.gripper.angle_to_clear(grasp.width, box.top_height - finger_z)  # 본 폭의 박스를 잡았을 때의 각도
        center_seen = np.array(box.position[:2])
        # 들어 보일 박스가 길어서 돌려 잡을 수 없으면 끝 쪽을 잡는다. 가운데를 잡으면 손가락이 긴 옆면의 바코드를 가린다.
        end_shift = self._end_grip(box, grasp, velocity) if isinstance(target, ShowStation) else np.zeros(2)
        center_seen = center_seen + end_shift
        now = self.clock.now()
        one_way = box.grasp_yaw is not None and not box.grasp_reversible
        yaws = (grasp.yaw,) if one_way else (grasp.yaw, wrap_angle(grasp.yaw + math.pi))
        earliest = now + t.plan_latency + float(self.pick.open_time)
        candidates = int(t.horizon / t.search_step) + 1
        for index in range(candidates):
            start = earliest + t.lead_margin + index * t.search_step  # 내려가기 시작하는 시각
            for pick_yaw in yaws:
                n = np.array([math.cos(pick_yaw), math.sin(pick_yaw)])
                rel_approach = -n * (grasp.width / 2.0 + float(self.pick.fixed_clearance))
                rel_touch = -n * (grasp.width / 2.0 - float(self.pick.press))
                frames, close_at, lift_at = self._schedule(rel_approach, rel_touch, top, finger_z)

                def center(when: float) -> np.ndarray:
                    return center_seen + velocity * (when - stamp)

                end_center = center(start + frames[-1][0])
                if not self.surface_x[0] <= end_center[0] <= self.surface_x[1]:
                    continue  # 들어 올리기 전에 벨트 끝을 지난다
                if not (self._in_ring(center(start) + rel_approach) and self._in_ring(end_center + rel_touch)):
                    continue
                above = driver.solve([*(center(start) + rel_approach), top], pick_yaw, yaw_symmetric=False)
                if above is None:
                    continue
                points = [[*(center(start + tau) + rel), z] for tau, rel, z in frames]
                path = driver._chain(points, [pick_yaw] * len(points), above, False)
                if path is None:
                    continue
                if earliest + driver.leave_time(above) + t.lead_margin > start:
                    continue  # 그 시각까지 박스 위에 가 있을 수 없다. 더 늦은 시각을 찾는다
                plan = {
                    "start": start, "above": above, "path": path, "close_at": close_at, "lift_at": lift_at,
                    "yaw": pick_yaw, "width": grasp.width, "open": open_angle, "hold": hold_angle,
                    "grasp": grasp, "below": below,
                    # 박스 중심이 잡은 자리에서 옆으로(집는 방향을 왼쪽으로 90° 돌린 쪽) 벗어난 거리. 끝 쪽을 잡았을 때만 0이 아니다
                    "lateral": float(-end_shift @ np.array([-n[1], n[0]])),
                }
                if target is None:
                    return plan
                touch_end = end_center + rel_touch
                if isinstance(target, ShowStation):  # 판독 자리의 첫 자세까지 갈 수 있어야 한다
                    show = self._first_show(touch_end, pick_yaw, grasp, target, path[-1])
                    if show is not None:
                        return {**plan, "show": show}
                    continue
                place = self._place_paths(touch_end, pick_yaw, grasp, below, target, path[-1])
                if place is not None:
                    return {**plan, **place[1]}
        return None

    def can_pick_moving(self, box: BoxObservation, stamp: float, velocity, target: PlaceTarget) -> bool:
        return self._plan_moving(box, stamp, velocity, target) is not None

    def pick_delay(self, box: BoxObservation, stamp: float, velocity, target: PlaceTarget) -> float | None:
        plan = self._plan_moving(box, stamp, velocity, target)
        return None if plan is None else max(0.0, plan["start"] - self.clock.now())

    def show_delay(self, box: BoxObservation, stamp: float, velocity, station: ShowStation) -> float | None:
        plan = self._plan_moving(box, stamp, velocity, station)
        return None if plan is None else max(0.0, plan["start"] - self.clock.now())

    # ---- 판독 자리 ----
    def _end_grip(self, box: BoxObservation, grasp: GraspChoice, velocity: np.ndarray) -> np.ndarray:
        """잡는 자리를 박스 중심에서 옮기는 양. 잡지 않는 쪽이 그리퍼보다 길 때만 그 끝 쪽으로 옮긴다.

        두 끝 가운데 하류 쪽을 잡는다. 하류의 박스는 먼저 처리해 비어 있고, 상류 쪽 끝에는 뒤따르는 박스가 붙어 있을 수 있다.
        """
        across = grasp.offset > math.pi / 4.0  # 길이 방향과 직각으로 집는다(손가락이 긴 옆면에 닿는다)
        other = box.size[0] if across else box.size[1]
        shift = other / 2.0 - float(self.grasp.finger_width) / 2.0 - END_GRIP_MARGIN
        if other <= float(self.grasp.max_width) or shift <= 0.0:
            return np.zeros(2)
        along = box.yaw if across else box.yaw + math.pi / 2.0
        toward = shift * np.array([math.cos(along), math.sin(along)])
        return -toward if float(toward @ velocity) < 0.0 else toward

    def _show_tip(self, station: ShowStation, yaw: float, width: float) -> np.ndarray:
        """잡은 자리가 판독 자리에 오게 하는 그리퍼 끝의 자리. 그리퍼 끝은 고정 손가락 쪽에 있다.

        끝 쪽을 잡은 박스는 중심이 판독 자리에서 옆으로 벗어난다(카메라의 시야 안이다). 중심을 맞추면 팔이 닿지 않는 자세가 생긴다.
        """
        n = np.array([math.cos(yaw), math.sin(yaw)])
        return np.array([*(np.array(station.center) - n * (width / 2.0 - float(self.pick.press))), self.driver.params.approach_height])

    def _turn(self, start, end, yaw_from: float, yaw_to: float, q_init) -> list[np.ndarray] | None:
        """그리퍼 끝을 `start`에서 `end`로 옮기며 집는 방향을 돌리는 경로. 손목이 못 도는 쪽이 있어 양쪽으로 돌려 본다."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        short = angle_diff(yaw_to, yaw_from)
        turns = [short, short - math.copysign(2.0 * math.pi, short)] if abs(short) > 1e-6 else [0.0]
        if abs(abs(short) - math.pi) < 1e-6:
            turns = [math.pi, -math.pi]
        for turn in turns:
            count = max(2, int(math.ceil(max(abs(turn) / math.radians(8.0), float(np.linalg.norm(end - start)) / (self.driver.params.waypoint_step * 1.5)))))
            points = [start + (end - start) * index / count for index in range(count + 1)]
            yaws = [wrap_angle(yaw_from + turn * index / count) for index in range(count + 1)]
            path = self.driver._chain(points, yaws, q_init, False)
            if path is not None:
                return path
        return None

    def _show_order(self, station: ShowStation, yaw_now: float) -> list[tuple[int, float]]:
        """보이는 자세의 순서: 지금 방향에서 가까운 것부터. (자세 번호, 방향각)."""
        return sorted(enumerate(station.yaws), key=lambda item: abs(angle_diff(item[1], yaw_now)))

    def _first_show(self, touch, pick_yaw: float, grasp: GraspChoice, station: ShowStation, q_start) -> tuple[int, float, list[np.ndarray]] | None:
        """들어 올린 자리에서 판독 자리의 첫 자세까지 가는 경로. (자세 번호, 방향각, 경로)."""
        top = self.driver.params.approach_height
        for index, yaw in self._show_order(station, pick_yaw):
            path = self._turn([*touch, top], self._show_tip(station, yaw, grasp.width), pick_yaw, yaw, q_start)
            if path is not None:
                return index, yaw, path
        return None

    def _follow_until(self, path, speed: float, seen: Callable[[], bool] | None) -> bool:
        """경로를 따라가며 두 걸음마다 `seen`을 묻는다. 참이면 그 자리에서 그만두고 참을 돌려준다."""
        for index, q in enumerate(path):
            self.driver.follow([q], speed)
            if seen is not None and index % 2 == 1 and seen():
                return True
        return False

    def _yaw_now(self) -> float:
        """지금 집는 방향의 방향각(작업면 좌표)."""
        driver = self.driver
        return driver.mount.yaw_to_world(driver.kin.tool_yaw(driver.kin.fk(driver.q)[1]))

    def _place_from(self, tip, yaw: float, grasp: GraspChoice, below: float, target: PlaceTarget, lateral: float = 0.0) -> dict | None:
        """지금 든 자리에서 `target`에 놓는 경로들."""
        place = self._place_paths(np.asarray(tip[:2]), yaw, grasp, below, target, self.driver.q, lateral)
        return None if place is None else place[1]

    def _put_down(self, place: dict, open_angle: float, hold_angle: float | None, box_id: int | None = None) -> bool:
        """옮겨서 내려놓고 물러나 올라온다. 박스가 본 것보다 넓게 잡혀 있으면 그만큼 더 벌린다.

        `box_id`를 주면 놓은 뒤 그 박스가 손가락에 끼어 따라 올라왔는지 본다. 그랬으면 다시 내려가 끝까지 벌린다.
        박스를 손에서 떼었으면 참을 돌려준다.
        """
        driver, arm = self.driver, self.driver.arm
        carry_speed = float(self.pick.carry_speed)
        if place["carry"]:  # 이미 놓을 자리 위에 와 있으면 비어 있다
            driver.follow(place["carry"], carry_speed)
            driver.settle()
        driver.follow(place["lower"], carry_speed)
        driver.settle()
        arm.set_gripper(self._release_angle(open_angle, hold_angle), float(self.pick.open_time))
        driver.follow(place["back"], 0.05)
        driver.follow(place["rise"])
        if box_id is None or box_id not in self.monitor.raised(float(self.pick.lift_check)):
            return True
        # 손가락에 끼어 따라 올라왔다(기울게 놓였거나 옆 박스에 걸렸다). 내려가서 끝까지 벌리고 다시 올라온다
        driver.follow(list(reversed(place["rise"])), 0.05)
        arm.set_gripper(float(self.gripper.angles[-1]), float(self.pick.open_time))
        driver.follow(place["rise"])
        return box_id not in self.monitor.raised(float(self.pick.lift_check))

    def _release_angle(self, open_angle: float, hold_angle: float | None) -> float:
        """놓을 때 벌리는 각도. 벌리는 각도는 본 폭에서 정한 것이라, 박스가 본 것보다 넓으면(잡은 각도가 예상보다
        벌어져 있다) 그 각도로는 박스가 손가락에 끼인 채 끌려 나온다. 그때는 잡은 각도에서 같은 만큼 더 벌린다."""
        held = float(self.driver.arm.gripper_position())
        if hold_angle is not None and held - hold_angle > WIDER_THAN_SEEN:
            return max(open_angle, min(float(self.gripper.angles[-1]), held + (open_angle - hold_angle) + RELEASE_EXTRA))
        return open_angle

    # ---- 실행 ----
    def pick_moving(self, box: BoxObservation, stamp: float, velocity, target: PlaceTarget) -> SkillResult:
        started = self.clock.now()
        plan = self._plan_moving(box, stamp, velocity, target)
        if plan is None:
            return SkillResult(False, "no_window", 0.0, "닿는 범위 안에서 따라가며 집을 시간이 없다")
        failed = self._grab(box, plan, started)
        if failed is not None:
            return failed
        driver, arm = self.driver, self.driver.arm
        width, open_angle = plan["width"], plan["open"]
        # 옮겨서 놓기 (놓을 자리는 멈춰 있다)
        driver.follow(plan["carry"], float(self.pick.carry_speed))
        driver.settle()
        if box.id not in self.monitor.raised(float(self.pick.lift_check)) or not self._holding(width):
            arm.set_gripper(open_angle, float(self.pick.open_time))
            return self._finish(started, False, "dropped", "옮기다가 놓쳤다")
        if not self._put_down({**plan, "carry": []}, open_angle, plan["hold"], box.id):
            return self._finish(started, False, "stuck", "놓았지만 손가락에 끼어 떨어지지 않았다")
        return self._finish(started, True, "placed")

    def _finish(self, started: float, success: bool, status: str, detail: str = "", extra: tuple[int, ...] = ()) -> SkillResult:
        """동작을 마친다. 잘 놓았고 팔이 벨트를 가리지 않으면 그 자리에 머문다(다음 박스로 바로 간다). 아니면 대기 자세로 돌아간다."""
        if not (success and self.continuous and float(self.driver.tip()[1]) < self.belt_near):
            self.driver.go_home()
            self.driver.settle()
        return SkillResult(success, status, self.clock.now() - started, detail, extra)

    def rest(self) -> None:
        if not self.driver.at_home():
            self.driver.go_home()
            self.driver.settle()

    def _grab(self, box: BoxObservation, plan: dict, started: float) -> SkillResult | None:
        """박스가 올 자리 위에서 기다렸다가 벨트를 따라가며 집어 든다. 실패하면 그 결과를, 들었으면 None을 돌려준다."""
        driver, arm, t = self.driver, self.driver.arm, self.track
        width, open_angle = plan["width"], plan["open"]
        closed = self.gripper.closed_angle
        rise = float(self.pick.lift_check)
        path, close_at, lift_at = plan["path"], plan["close_at"], plan["lift_at"]
        descend_steps = max(1, int(round(t.descend_time / t.step)))

        def finish(success: bool, status: str, detail: str = "", extra: tuple[int, ...] = ()) -> SkillResult:
            return self._finish(started, success, status, detail, extra)

        def straight_up() -> None:
            """지금 자리에서 곧게 올라간다(따라가지 않는다)."""
            tip = driver.tip()
            up = driver.plan_line(tip, [tip[0], tip[1], driver.params.approach_height], plan["yaw"], driver.q, False)
            if up:
                driver.follow(up[1:])

        # 박스가 올 자리 위에 먼저 가서 기다린다.
        arm.wait(t.plan_latency)
        arm.set_gripper(open_angle, float(self.pick.open_time))
        driver.leave(plan["above"])
        remaining = plan["start"] - self.clock.now()
        if remaining < -t.step:
            return finish(False, "late", "집는 자리 위에 제때 가지 못했다")
        if remaining > 0:
            arm.wait(remaining)

        # 벨트를 따라가며 내려가서 닫고 들어 올린다.
        for index, q in enumerate(path):
            if index == close_at:
                self.monitor.mark()
                arm.set_gripper(closed, 0.0)  # 닫으라는 지령만 내리고 계속 따라간다
            if index == lift_at and not self._holding(width):
                arm.set_gripper(open_angle, float(self.pick.open_time))
                straight_up()
                return finish(False, "grasp_failed", "닫았는데 잡힌 것이 없다")
            arm.move_joints(q, t.step)
            driver.q = np.asarray(q, dtype=float).copy()
            if index == descend_steps - 1 and driver.tracking_error() > float(self.pick.stall_error):
                straight_up()
                return finish(False, "grasp_failed", "내려가다 막혔다")
        driver.settle()
        lifted = self.monitor.raised(rise)
        if box.id not in lifted or not self._holding(width):
            arm.set_gripper(open_angle, float(self.pick.open_time))
            return finish(False, "grasp_failed", "들어 올렸는데 박스가 따라오지 않았다")
        extra = tuple(i for i in lifted if i != box.id)
        if extra:
            # 두 개를 함께 집었다. 벨트에 다시 내려놓는다.
            tip = driver.tip()
            down = driver.plan_line(tip, [tip[0], tip[1], float(self._finger_height(box)[0])], plan["yaw"], driver.q, False)
            if down:
                driver.follow(down[1:], float(self.pick.carry_speed))
            arm.set_gripper(open_angle, float(self.pick.open_time))
            straight_up()
            return finish(False, "double_pick", "두 개 이상이 함께 들렸다", extra)
        return None

    def pick_show_place(
        self,
        box: BoxObservation,
        stamp: float,
        velocity,
        station: ShowStation,
        read: Callable[[], PlaceTarget | None],
        fallback: PlaceTarget,
        regrasp: bool = False,
        show_all: bool = False,
        glance: Callable[[], bool] | None = None,
    ) -> SkillResult:
        started = self.clock.now()
        plan = self._plan_moving(box, stamp, velocity, station)
        if plan is None:
            return SkillResult(False, "no_window", 0.0, "닿는 범위 안에서 따라가며 집어 판독 자리로 가져갈 시간이 없다")
        failed = self._grab(box, plan, started)
        if failed is not None:
            return failed
        driver, arm = self.driver, self.driver.arm
        grasp, below, width, open_angle, hold_angle = plan["grasp"], plan["below"], plan["width"], plan["open"], plan["hold"]
        lateral = plan["lateral"]
        speed = float(self.pick.carry_speed)

        def lost() -> bool:
            return box.id not in self.monitor.raised(float(self.pick.lift_check)) or not self._holding(width)

        def show(first: tuple[int, float, list[np.ndarray]] | None, yaw_now: float, tag: str) -> tuple[PlaceTarget | None, float, str]:
            """자세를 차례로 보인다. (읽혀서 놓을 자리 또는 None, 지금 집는 방향, 읽힌 때의 표시)."""
            order = [(first[0], first[1])] + [item for item in self._show_order(station, first[1]) if item[0] != first[0]] if first else self._show_order(station, yaw_now)
            found, note = None, "unread"
            for step, (index, yaw) in enumerate(order):
                path = first[2] if first and step == 0 else self._turn(driver.tip(), self._show_tip(station, yaw, width), yaw_now, yaw, driver.q)
                if path is None:
                    continue  # 그 자세로는 돌릴 수 없다
                stopped = self._follow_until(path, speed, glance)
                if stopped:
                    yaw_now = self._yaw_now()  # 돌리는 도중에 다 알았다. 멈추지 않고 여기서 바로 놓으러 간다
                else:
                    yaw_now = yaw
                    if not show_all:  # 모든 면을 볼 때는 지나가며 본다. 멈추지 않는다
                        arm.wait(station.dwell)
                target = read()
                if target is not None:
                    if found is None:
                        note = f"read:{tag}{index}"
                    found = target
                    if stopped or not show_all or (glance is not None and glance()):
                        break  # 놓을 자리를 알았다. 모든 면을 볼 것이 아니면 남은 자세는 보이지 않는다
            return found, yaw_now, note

        target, yaw_now, note = show(plan["show"], plan["yaw"], "")
        if lost():
            arm.set_gripper(open_angle, float(self.pick.open_time))
            return self._finish(started, False, "dropped", "판독 자리에서 놓쳤다")
        if target is None and regrasp and lateral == 0.0:
            again = self._regrasp(box, grasp, below, yaw_now, fallback, open_angle, hold_angle)
            if again is not None:
                grasp, below, width, open_angle, hold_angle, yaw_now = again
                lateral = 0.0  # 다시 잡을 때는 가운데를 잡는다
                target, yaw_now, note = show(None, yaw_now, "regrasp:")
                if lost():
                    arm.set_gripper(open_angle, float(self.pick.open_time))
                    return self._finish(started, False, "dropped", "다시 잡은 뒤 판독 자리에서 놓쳤다")
        place = self._place_from(driver.tip(), yaw_now, grasp, below, fallback if target is None else target, lateral)
        if place is None and target is not None:  # 읽었지만 그 자리에 놓는 경로가 없다. 다른 자세로 돌려서 다시 찾는다
            for _, yaw in self._show_order(station, yaw_now)[1:]:
                path = self._turn(driver.tip(), self._show_tip(station, yaw, width), yaw_now, yaw, driver.q)
                if path is None:
                    continue
                driver.follow(path, speed)
                yaw_now = yaw
                place = self._place_from(driver.tip(), yaw_now, grasp, below, target, lateral)
                if place is not None:
                    break
        if place is None:
            arm.set_gripper(open_angle, float(self.pick.open_time))
            return self._finish(started, False, "dropped", "판독 자리에서 놓을 자리로 가는 경로가 없어 그 자리에서 놓았다")
        if not self._put_down(place, open_angle, hold_angle, box.id):
            return self._finish(started, False, "stuck", "놓았지만 손가락에 끼어 떨어지지 않았다")
        return self._finish(started, True, "placed", note)

    def _regrasp(self, box: BoxObservation, grasp: GraspChoice, below: float, yaw_now: float, pad: PlaceTarget, open_angle: float, hold_angle: float | None):
        """받침에 내려놓고 다른 방향(90° 돌린 쪽)으로 다시 잡는다. 못 하면 None(이때는 아무것도 하지 않은 상태다).

        다시 잡았으면 (집는 방법, 손가락 아래의 높이, 본 폭, 벌리는 각도, 잡은 각도의 예상값, 집는 방향)을 돌려준다.
        """
        driver, arm = self.driver, self.driver.arm
        other_width = box.size[0] if grasp.offset > math.pi / 4.0 else box.size[1]  # 지금 잡지 않은 쪽의 폭
        if not float(self.grasp.min_width) <= other_width <= float(self.grasp.max_width):
            return None
        # 받침에 놓였을 때의 박스(길이 방향이 받침의 방향을 따른다)를 다른 방향으로 잡는 계획을 먼저 세운다.
        other_offset = 0.0 if grasp.offset > math.pi / 4.0 else math.pi / 2.0
        lying = replace(
            box,
            position=(pad.center[0], pad.center[1], pad.surface_height + box.size[2] / 2.0),
            yaw=pad.yaw,
            grasp_yaw=wrap_angle(pad.yaw + other_offset),
            grasp_width=other_width,
            grasp_reversible=True,
            graspable=True,
            reason="",
        )
        pick = self._make_plan(lying, None)
        place = self._place_from(driver.tip(), yaw_now, grasp, below, pad)
        if pick is None or place is None:
            return None
        self._put_down(place, open_angle, hold_angle)
        arm.set_gripper(pick["open"], float(self.pick.open_time))
        driver._glide(pick["above"])
        driver.follow(pick["down"])
        driver.follow(pick["slide"], 0.05)
        driver.settle()
        self.monitor.mark()
        arm.set_gripper(self.gripper.closed_angle, float(self.pick.close_time))
        driver.follow(pick["lift"], float(self.pick.carry_speed))
        driver.settle()
        new_grasp = GraspChoice(pick["yaw"], other_width, other_offset)
        finger_z, new_below = self._finger_height(lying)
        return new_grasp, new_below, other_width, pick["open"], self.gripper.angle_to_clear(other_width, lying.top_height - finger_z), pick["yaw"]


class TrackingPusher(MovingPusher):
    """벨트를 따라가며 미는 스크립트 구현. 닫은 그리퍼의 넓은 면으로 민다(`IKPusher`와 같은 방식).

    미는 자리 위에 먼저 가서 기다렸다가, 벨트와 같은 속도로 따라가며 내려가서 밀고, 조금 물러나 올라온다.
    밀기의 좌표는 본 시각의 것이므로, 실행하는 동안 벨트가 실어 간 만큼을 더해 준다.
    """

    def __init__(self, driver: ArmDriver, clock: Clock, cfg: Config):
        self.driver = driver
        self.clock = clock
        self.track = TrackParams.from_config(cfg)
        self.speed = float(cfg.push.speed)  # 벨트 위에서 본 미는 속도
        self.closed = math.radians(float(cfg.push.gripper_closed))
        self.retreat = float(cfg.push.retreat)
        self.stall_error = float(cfg.push.stall_error)
        self.descend_time = float(cfg.conveyor.push.descend_time)
        self.rise_time = float(cfg.conveyor.push.rise_time)
        self.surface_x = tuple(float(v) for v in cfg.surface.x_range)
        pan = driver.mount.to_world([*driver.kin.pan_origin, 0.0])
        self._pan_xy = np.array(pan[:2])
        self._cache: tuple[tuple, dict | None] | None = None

    def _frames(self, action: PushAction) -> tuple[list[tuple[float, np.ndarray]], int, int]:
        """벨트 위에서 본 목표: (시작부터의 시간, 자리)의 목록. 밀기 시작하는 순서와 끝나는 순서도 돌려준다."""
        step = self.track.step
        top = self.driver.params.approach_height
        direction = np.array([*action.direction, 0.0])
        start = np.array([*action.start, action.height])
        end = start + direction * action.distance
        back = end - direction * self.retreat
        frames: list[tuple[float, np.ndarray]] = []

        def phase(duration: float, a: np.ndarray, b: np.ndarray) -> None:
            count = max(1, int(round(duration / step)))
            t0 = frames[-1][0] if frames else 0.0
            for index in range(1, count + 1):
                frames.append((t0 + step * index, a + (b - a) * index / count))

        phase(self.descend_time, np.array([start[0], start[1], top]), start)
        push_from = len(frames)
        phase(action.distance / self.speed, start, end)
        push_to = len(frames)
        phase(max(step, self.retreat / self.speed), end, back)
        phase(self.rise_time, back, np.array([back[0], back[1], top]))
        return frames, push_from, push_to

    def _plan(self, action: PushAction, stamp: float, velocity) -> dict | None:
        key = (action, stamp, tuple(velocity), round(self.clock.now(), 3))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        plan = self._make_plan(action, stamp, np.array([*velocity, 0.0], dtype=float))
        self._cache = (key, plan)
        return plan

    def _make_plan(self, action: PushAction, stamp: float, velocity: np.ndarray) -> dict | None:
        driver, t = self.driver, self.track
        top = driver.params.approach_height
        yaw = math.atan2(action.direction[1], action.direction[0]) + math.pi / 2.0  # 넓은 면이 미는 방향을 본다
        frames, push_from, push_to = self._frames(action)
        first = np.array([action.start[0], action.start[1], top])
        earliest = self.clock.now() + t.plan_latency + 0.2  # 0.2초는 그리퍼를 닫는 시간
        for index in range(int(t.horizon / t.search_step) + 1):
            start = earliest + t.lead_margin + index * t.search_step
            shift = velocity * (start - stamp)
            last = frames[-1][1] + shift + velocity * frames[-1][0]
            if not self.surface_x[0] <= last[0] <= self.surface_x[1]:
                continue
            if any(not 0.04 <= float(np.linalg.norm(p[:2] - self._pan_xy)) <= REACH_MAX for p in (first + shift, last)):
                continue
            above = driver.solve(first + shift, yaw, yaw_symmetric=True)
            if above is None:
                continue
            points = [point + shift + velocity * tau for tau, point in frames]
            path = driver._chain(points, [yaw] * len(points), above, True)
            if path is None:
                continue
            if earliest + driver.leave_time(above) + t.lead_margin > start:
                continue
            return {"start": start, "above": above, "path": path, "push_from": push_from, "push_to": push_to, "yaw": yaw}
        return None

    def can_push_moving(self, action: PushAction, stamp: float, velocity) -> bool:
        return self._plan(action, stamp, velocity) is not None

    def push_moving(self, action: PushAction, stamp: float, velocity) -> SkillResult:
        started = self.clock.now()
        plan = self._plan(action, stamp, velocity)
        if plan is None:
            return SkillResult(False, "no_window", 0.0, "닿는 범위 안에서 따라가며 밀 시간이 없다")
        driver, arm, t = self.driver, self.driver.arm, self.track

        def finish(status: str) -> SkillResult:
            driver.go_home()
            driver.settle()
            return SkillResult(status in ("pushed", "stalled"), status, self.clock.now() - started)

        arm.wait(t.plan_latency)
        arm.set_gripper(self.closed, 0.2)
        driver.leave(plan["above"])
        remaining = plan["start"] - self.clock.now()
        if remaining < -t.step:
            return finish("late")
        if remaining > 0:
            arm.wait(remaining)
        status = "pushed"
        for index, q in enumerate(plan["path"]):
            arm.move_joints(q, t.step)
            driver.q = np.asarray(q, dtype=float).copy()
            pushing = plan["push_from"] <= index < plan["push_to"]
            if (index == plan["push_from"] - 1 or pushing) and driver.tracking_error() > self.stall_error:
                status = "stalled" if pushing else "blocked"  # 밀다가 막혔거나, 내려가다 걸렸다
                break
        if status != "pushed":  # 그 자리에서 곧게 올라온다
            tip = driver.tip()
            up = driver.plan_line(tip, [tip[0], tip[1], driver.params.approach_height], plan["yaw"], driver.q, True)
            driver.follow(up[1:] if up else [])
        return finish(status)
