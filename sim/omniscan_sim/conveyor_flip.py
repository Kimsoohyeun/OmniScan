"""뒤집기 받침에서 박스를 굴려 다른 면이 위로 오게 하는 동작.

받침은 벨트 건너편에 붙은 경사판이다(벨트 쪽이 낮다). 바코드가 위에서 읽히지 않는 박스를 여기에 놓고,
한 번에 90°씩 굴려 가며 상단 카메라로 읽는다. Isaac Sim 일렬 배치(`sim_isaac`)의 뒤집기 받침과 같은 생각이다.

굴리는 방법
  1. 굴리는 축의 양 끝 면을 위에서 집는다(두 손가락을 잇는 선이 굴리는 축이다).
  2. 조금 들어 올려, 집는 방향이 벨트와 나란해지게 손목을 돌린다.
  3. 도구 축을 팔이 뻗은 쪽으로 기울이며 놓을 자리로 옮긴다. 박스의 윗면이 팔 쪽으로 눕는다.
     5자유도 팔은 도구 축을 팔이 뻗은 수직 평면 안에서만 기울일 수 있어서, 굴리는 방향은 늘 팔 쪽이다.
  4. 박스의 팔 쪽 아래 모서리를 받침에 대고 손가락을 벌린다. 박스가 남은 각만큼 넘어가 받침에 눕는다.
  5. 손가락을 도구 축을 따라 빼고, 그 자리에서 올라가며 도구 축을 세운다. 대기 자세로 돌아가지 않고 다음 동작을 잇는다.

멈추거나 되돌아가지 않게 하려고 이렇게 한다
  - 받침 카메라가 팔 반대편에 있어, 팔이 비키지 않아도 윗면, 먼 쪽 옆면, 양 끝면이 한꺼번에 보인다.
  - 남는 두 면(아랫면, 팔 쪽 옆면)은 박스를 90° 돌려 한 번 굴리면 함께 드러난다(아랫면은 먼 쪽으로, 팔 쪽 옆면은 끝으로 간다).
  - 들고 있는 동안(받침 위로 가져올 때, 기울일 때) 읽히면 내려놓지 않고 바로 목적지로 간다.

앞뒤 면(팔 쪽과 먼 쪽)을 집고 굴리는 방법은 쓰지 않는다. 놓을 때 팔 쪽 손가락이 박스 밑에 깔려, 빼는 동안 박스가
끌려 나와 결과가 들쭉날쭉했다. 양 끝 면을 집으면 손가락이 박스 밑에 깔리지 않는다. 대신 그 축의 길이가 그리퍼가
벌어지는 폭보다 긴 박스는 그 축으로 굴릴 수 없다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import Config
from .conveyor_pick import TrackingPicker
from .ik import GripperGeometry, angle_diff, wrap_angle
from .interfaces import BoxObservation, Clock, GraspMonitor, PlaceTarget, SkillResult
from .line_interfaces import Flipper
from .primitives import ArmDriver, GraspChoice
from .scene import flip_config, flip_plate


@dataclass(frozen=True)
class FlipParams:
    """뒤집기 받침의 자리와 굴리는 동작의 값."""

    x_range: tuple[float, float]
    y_range: tuple[float, float]  # 첫 값이 벨트 쪽 가장자리(높이 0)
    slope: float  # 경사각(rad). 벨트에서 멀어질수록 높다
    edge: float  # 놓인 박스와 받침의 벨트 쪽 가장자리 사이에 남기는 거리
    tilt: float  # 굴릴 때 도구 축을 기울이는 각(rad)
    lift: float  # 굴리기 전에 들어 올리는 높이
    clear: float  # 기울여 옮기는 동안 박스의 가장 낮은 모서리와 받침 사이에 남기는 높이
    max_aspect: float  # 굴린 뒤의 높이가 받침에 닿는 깊이의 이 배수를 넘으면 굴리지 않는다(세워진 박스가 경사에서 넘어간다)
    switch_aspect: float  # 박스를 돌려서 굴릴 때의 같은 한도
    release_extra: float  # 놓을 때 집는 폭보다 이만큼 더 벌린다
    tilt_speed: float

    @classmethod
    def from_config(cls, cfg: Config) -> "FlipParams | None":
        flip, plate = flip_config(cfg), flip_plate(cfg)
        if flip is None or plate is None:
            return None
        x_range, y_range, slope = plate
        return cls(
            x_range, y_range, slope, float(flip["edge"]), math.radians(float(flip["tilt"])), float(flip["lift"]), float(flip["hover"]),
            float(flip["max_aspect"]), float(flip["switch_aspect"]), float(flip["release_extra"]), float(flip["tilt_speed"]),
        )

    @property
    def x(self) -> float:
        return (self.x_range[0] + self.x_range[1]) / 2.0

    def height(self, y: float) -> float:
        """받침 윗면의 높이."""
        return max(0.0, y - self.y_range[0]) * math.tan(self.slope)

    def contains(self, position, margin: float = 0.0) -> bool:
        return self.x_range[0] - margin <= position[0] <= self.x_range[1] + margin and self.y_range[0] - margin <= position[1] <= self.y_range[1] + margin


class FlippingPicker(TrackingPicker, Flipper):
    """벨트를 따라가며 집는 기술에 뒤집기 받침에서 굴리는 기술을 더한 것."""

    def __init__(self, driver: ArmDriver, clock: Clock, cfg: Config, monitor: GraspMonitor, gripper: GripperGeometry):
        super().__init__(driver, clock, cfg, monitor, gripper)
        params = FlipParams.from_config(cfg)
        if params is None:
            raise ValueError("뒤집기 받침의 설정(conveyor.scan.flip)이 없다")
        self.flip = params
        self._roll_cache: tuple[tuple, dict | None] | None = None

    # ---- 박스의 치수 ----
    def _radial(self, point) -> np.ndarray:
        """어깨 회전축에서 그 점을 향하는 수평 단위 벡터(팔이 뻗는 방향)."""
        out = np.asarray(point[:2], dtype=float) - self._pan_xy
        return out / np.linalg.norm(out)

    def _axes(self, box: BoxObservation) -> tuple[int, int]:
        """박스의 수평 두 축 가운데 (팔이 뻗는 방향에 가까운 축, 벨트와 나란한 쪽의 축)의 번호. 0은 길이 방향, 1은 폭 방향이다."""
        along = np.array([math.cos(box.yaw), math.sin(box.yaw)])
        radial = 0 if abs(float(along @ self._radial(box.position))) >= math.cos(math.pi / 4.0) else 1
        return radial, 1 - radial

    def _dims(self, box: BoxObservation, switch: bool) -> tuple[int, float, float, float]:
        """굴릴 때 (집는 축의 번호, 집는 폭, 굴러 넘어가는 쪽의 길이, 높이)."""
        radial, tangent = self._axes(box)
        jaw = radial if switch else tangent
        return jaw, float(box.size[jaw]), float(box.size[1 - jaw]), float(box.size[2])

    def _allowed(self, grip: float, depth: float, height: float, switch: bool) -> bool:
        """치수로 본 굴릴 수 있는 조건: 집는 폭이 그리퍼에 맞고, 굴린 뒤 세워진 모양이 너무 높지 않다."""
        if not float(self.grasp.min_width) <= grip <= float(self.grasp.max_width):
            return False
        if height <= float(self.grasp.floor_clearance) + 0.004:
            return False
        return depth / height <= (self.flip.switch_aspect if switch else self.flip.max_aspect) + 1e-9

    def can_flip(self, box: BoxObservation) -> bool:
        # 받침에는 긴 쪽이 벨트와 나란하게 놓인다. 그 자세에서 굴릴 방법이 있는지 본다.
        long_side, short_side, height = max(box.size[:2]), min(box.size[:2]), float(box.size[2])
        return self._allowed(long_side, short_side, height, False) or self._allowed(short_side, long_side, height, True)

    def landing(self, box: BoxObservation) -> PlaceTarget:
        f = self.flip
        long_first = box.size[0] >= box.size[1]
        depth = float(box.size[1] if long_first else box.size[0])  # 받침의 경사 방향으로 놓이는 쪽
        center = (f.x, f.y_range[0] + f.edge + depth / 2.0)
        radial = self._radial(center)
        tangent = math.atan2(radial[1], radial[0]) + math.pi / 2.0
        # 놓이는 자리의 받침 높이. 경사 때문에 먼 쪽 모서리가 먼저 닿으므로 그만큼 높여 놓는다
        surface = f.height(center[1]) + depth / 2.0 * math.sin(f.slope)
        return PlaceTarget(center, wrap_angle(tangent if long_first else tangent + math.pi / 2.0), surface)

    # ---- 계획 ----
    def _pick_on_plate(self, center, top_height: float, finger_z: float, width: float, yaws) -> dict | None:
        """받침 위의 박스를 위에서 집는 경로. `yaws`의 방향을 차례로 해 본다.

        받침의 먼 쪽은 그리퍼를 높이 든 채로는 닿지 않는다. 그때는 박스 바로 위까지만 올라간 자리에서 내려간다.
        """
        driver = self.driver
        clearance, press = float(self.pick.fixed_clearance), float(self.pick.press)
        for pick_yaw in yaws:
            n = np.array([math.cos(pick_yaw), math.sin(pick_yaw)])
            approach = center - n * (width / 2.0 + clearance)
            touch = center - n * (width / 2.0 - press)
            for top in (driver.params.approach_height, top_height + 0.03):
                if top <= finger_z:
                    continue
                above = driver.solve([*approach, top], pick_yaw, yaw_symmetric=False)
                down = above is not None and driver.plan_line([*approach, top], [*approach, finger_z], pick_yaw, above, False)
                slide = down and driver.plan_line([*approach, finger_z], [*touch, finger_z], pick_yaw, down[-1], False)
                if slide:
                    return {"above": above, "down": down, "slide": slide, "yaw": pick_yaw, "touch": touch, "top": top}
        return None

    def _roll_plan(self, box: BoxObservation, switch: bool) -> dict | None:
        key = (box, switch)
        if self._roll_cache is not None and self._roll_cache[0] == key:
            return self._roll_cache[1]
        plan = self._make_roll_plan(box, switch)
        self._roll_cache = (key, plan)
        return plan

    def _make_roll_plan(self, box: BoxObservation, switch: bool) -> dict | None:
        f, driver = self.flip, self.driver
        jaw, grip, depth, height = self._dims(box, switch)
        if not self._allowed(grip, depth, height, switch):
            return None
        finger_z, below = self._finger_height(box)
        hold = height - below  # 손가락이 박스를 잡은 깊이
        open_angle = self._open_for(grip, hold)
        if open_angle is None:
            return None
        press = float(self.pick.press)
        center = np.array(box.position[:2])
        # 놓을 자리: 넘어간 박스의 벨트 쪽 가장자리가 받침 가장자리에서 `edge`만큼 떨어진다. E는 박스가 딛고 넘어가는 모서리다
        pivot = np.array([f.x, f.y_range[0] + f.edge + height * math.cos(f.slope)])
        if pivot[1] > f.y_range[1] - 0.002:
            return None  # 넘어간 박스가 받침에 다 들어가지 않는다
        radial = self._radial(pivot)
        left = np.array([-radial[1], radial[0]])
        base = box.yaw + (math.pi / 2.0 if jaw == 1 else 0.0)  # 집는 축의 방향각
        z_lift = finger_z + f.lift
        for sign in (1.0, -1.0):  # 기울일 때 집는 방향이 왼쪽을 볼지 오른쪽을 볼지. 손목이 도는 범위 때문에 한쪽만 되는 때가 있다
            jaw_dir = np.array([*(sign * left), 0.0])
            roll = sign * math.pi / 2.0
            target_yaw = math.atan2(jaw_dir[1], jaw_dir[0])
            yaws = sorted((wrap_angle(base), wrap_angle(base + math.pi)), key=lambda yaw: abs(angle_diff(target_yaw, yaw)))
            pick = self._pick_on_plate(center, box.top_height, finger_z, grip, yaws)
            if pick is None:
                continue
            pick_yaw, touch = pick["yaw"], pick["touch"]
            up = driver.plan_line([*touch, finger_z], [*touch, z_lift], pick_yaw, pick["slide"][-1], False)
            if not up:
                continue
            # 제자리에서 손목을 돌려 집는 방향을 벨트와 나란하게 한다(박스 중심은 그대로 둔다)
            turn = angle_diff(target_yaw, pick_yaw)
            steps = max(1, int(math.ceil(abs(turn) / math.radians(8.0))))
            q, turned = up[-1], []
            for index in range(1, steps + 1):
                yaw = pick_yaw + turn * index / steps
                n = np.array([math.cos(yaw), math.sin(yaw)])
                q = driver.solve([*(center - n * (grip / 2.0 - press)), z_lift], yaw, q, yaw_symmetric=False)
                if q is None:
                    break
                turned.append(q)
            if q is None:
                continue

            def tip_at(corner, tilt: float):
                """박스의 팔 쪽 아래 모서리가 `corner`에 있고 도구 축이 `tilt`만큼 기울었을 때의 그리퍼 끝, 도구 축 방향."""
                axis = np.array([math.sin(tilt) * radial[0], math.sin(tilt) * radial[1], -math.cos(tilt)])
                across = np.array([math.cos(tilt) * radial[0], math.cos(tilt) * radial[1], math.sin(tilt)])
                return corner + across * depth / 2.0 - axis * below - jaw_dir * (grip / 2.0 - press), axis

            # 기울이며 옮긴다. 기운 박스에서는 팔 쪽 아래 모서리가 가장 낮다. 그 모서리를 받침 위로 띄운 채 옮긴다
            start = np.array([*(center - self._radial(center) * depth / 2.0), z_lift - below])
            hover = np.array([pivot[0], pivot[1], f.height(pivot[1]) + f.clear])
            count = max(2, int(math.ceil(math.degrees(f.tilt) / 4.0)))
            tilted = []
            for index in range(1, count + 1):
                ratio = index / count
                q = driver.solve_tilted(tip_at(start + (hover - start) * ratio, f.tilt * ratio)[0], f.tilt * ratio, q, roll=roll)
                if q is None:
                    break
                tilted.append(q)
            if q is None:
                continue
            low, axis = tip_at(hover - np.array([0.0, 0.0, f.clear + 0.001]), f.tilt)
            lowered = driver.solve_tilted(low, f.tilt, q, roll=roll)
            if lowered is None:
                continue
            # 손가락을 도구 축을 따라 뺀다. 고정 손가락은 박스 끝 면에서 조금 뗀다. 손목이 닿는 데까지만 뺀다
            low = low - jaw_dir * 0.003
            pull, reached, back, q = hold + 0.02, 0.0, [], lowered
            pulls = int(math.ceil(pull / 0.005))
            for index in range(1, pulls + 1):
                moved = driver.solve_tilted(low - axis * pull * index / pulls, f.tilt, q, roll=roll)
                if moved is None:
                    break
                q, reached = moved, pull * index / pulls
                back.append(q)
            if reached < hold:
                continue  # 손가락이 박스에서 다 빠지지 않는다
            # 올라가며 도구 축을 세운다. 그리퍼 끝은 팔 쪽으로 조금 더 물러난다(눕힌 박스 위로 지나가지 않는다)
            out = low - axis * reached
            high = np.array([out[0] - radial[0] * 0.02, out[1] - radial[1] * 0.02, max(driver.params.approach_height, out[2] + 0.03)])
            rise = []
            for index in range(1, 11):
                ratio = index / 10.0
                q = driver.solve_tilted(out + (high - out) * ratio, f.tilt * (1.0 - ratio), q, roll=roll)
                if q is None:
                    break
                rise.append(q)
            if q is None:
                continue
            wide = self.gripper.angle_to_clear(grip + f.release_extra, hold)
            return {
                **pick, "up": up, "turn": turned, "tilt": tilted, "lowered": lowered, "back": back, "rise": rise,
                "jaw": jaw, "below": below, "width": grip, "open": open_angle, "release": open_angle if wide is None else max(open_angle, wide),
            }
        return None

    def can_roll(self, box: BoxObservation, switch: bool = False) -> bool:
        return self._roll_plan(box, switch) is not None

    # ---- 실행 ----
    def bring(self, box: BoxObservation, stamp: float, velocity, read: Callable[[], PlaceTarget | None]) -> SkillResult:
        started = self.clock.now()
        landing = self.landing(box)
        plan = self._plan_moving(box, stamp, velocity, landing)
        if plan is None:
            return SkillResult(False, "no_window", 0.0, "닿는 범위 안에서 따라가며 집을 시간이 없다")
        failed = self._grab(box, plan, started)
        if failed is not None:
            return failed
        driver, arm = self.driver, self.driver.arm
        target = self._carry_reading(plan["carry"], read)
        driver.settle()
        if box.id not in self.monitor.raised(float(self.pick.lift_check)) or not self._holding(plan["width"]):
            arm.set_gripper(plan["open"], float(self.pick.open_time))
            return self._finish(started, False, "dropped", "옮기다가 놓쳤다")
        if target is not None:
            place = self._place_from(driver.tip(), self._yaw_now(), plan["grasp"], plan["below"], target)
            if place is not None:
                self._put_down(place, plan["open"], plan["hold"])
                return self._finish(started, True, "placed", "read:hand")
            driver.follow(plan["carry"], float(self.pick.carry_speed))  # 여기서 바로 가는 경로가 없다. 받침에 놓고 다시 집는다
        self._put_down({**plan, "carry": []}, plan["open"], plan["hold"])
        return SkillResult(True, "landed", self.clock.now() - started)

    def _carry_reading(self, path, read: Callable[[], PlaceTarget | None]) -> PlaceTarget | None:
        """옮기면서 뒤쪽 절반(받침에 가까운 쪽)에서 읽어 본다. 읽히면 그 자리에서 멈추고 놓을 자리를 돌려준다."""
        speed = float(self.pick.carry_speed)
        for index, q in enumerate(path):
            self.driver.follow([q], speed)
            if index >= len(path) // 2 and (index % 2 == 0 or index == len(path) - 1):
                target = read()
                if target is not None:
                    return target
        return None

    def _deliver(self, plan: dict, box: BoxObservation, target: PlaceTarget, hold: float | None) -> bool:
        """기울여 든 박스를 되세워 `target`에 놓는다. 경로가 없으면 움직이지 않고 거짓을 돌려준다."""
        driver = self.driver
        speed = float(self.pick.carry_speed)
        upright = [*reversed(plan["tilt"][:-1]), plan["turn"][-1]]
        q = upright[-1]
        tip, rot = driver.kin.fk(q)
        tip, yaw = driver.mount.to_world(tip), driver.mount.yaw_to_world(driver.kin.tool_yaw(rot))
        top = driver.params.approach_height
        over = np.array([tip[0], min(tip[1], self.flip.y_range[0] - 0.02), top])
        out = driver.plan_line(tip, over, yaw, q, False)  # 받침의 먼 쪽에서는 높이 들 수 없다. 벨트 쪽으로 물러나며 올라간다
        if not out:
            return False
        grasp = GraspChoice(wrap_angle(box.yaw + (math.pi / 2.0 if plan["jaw"] == 1 else 0.0)), plan["width"], math.pi / 2.0 if plan["jaw"] == 1 else 0.0)
        place = self._place_paths(over[:2], yaw, grasp, plan["below"], target, out[-1])
        if place is None:
            return False
        driver.follow(upright, self.flip.tilt_speed)
        driver.follow(out, speed)
        self._put_down(place[1], plan["open"], hold)
        return True

    def roll(self, box: BoxObservation, switch: bool = False, read: Callable[[], PlaceTarget | None] | None = None) -> SkillResult:
        started = self.clock.now()
        plan = self._roll_plan(box, switch)
        if plan is None:
            return SkillResult(False, "unreachable", 0.0, "굴리는 경로를 만들지 못했다")
        driver, arm = self.driver, self.driver.arm
        speed = float(self.pick.carry_speed)
        arm.set_gripper(plan["open"], float(self.pick.open_time))
        driver.leave(plan["above"])
        driver.follow(plan["down"])
        if driver.tracking_error() > float(self.pick.stall_error):
            self._straight_up(plan["yaw"])
            return self._finish(started, False, "grasp_failed", "내려가다 막혔다")
        driver.follow(plan["slide"], 0.05)
        driver.settle()
        self.monitor.mark()
        arm.set_gripper(self.gripper.closed_angle, float(self.pick.close_time))
        driver.follow(plan["up"], speed)
        driver.settle()
        if box.id not in self.monitor.raised(min(float(self.pick.lift_check), self.flip.lift * 0.6)) or not self._holding(plan["width"]):
            arm.set_gripper(plan["open"], float(self.pick.open_time))
            self._straight_up(plan["yaw"])
            return self._finish(started, False, "grasp_failed", "들어 올렸는데 박스가 따라오지 않았다")
        driver.follow(plan["turn"], speed)
        driver.follow(plan["tilt"], self.flip.tilt_speed)
        target = None if read is None else read()  # 기울인 지금 아랫면이 카메라 쪽을 본다
        if target is not None and self._holding(plan["width"]):
            hold = self.gripper.angle_to_clear(plan["width"], float(box.size[2]) - plan["below"])
            if self._deliver(plan, box, target, hold):
                return self._finish(started, True, "placed", "read:tilt")
        driver.settle()
        driver.follow([plan["lowered"]], 0.05)
        arm.set_gripper(plan["release"], float(self.pick.open_time))
        arm.wait(0.15)  # 박스가 받침에 눕기를 기다린다
        driver.follow(plan["back"], 0.1)
        driver.follow(plan["rise"], speed)
        return SkillResult(True, "rolled", self.clock.now() - started)  # 대기 자세로 가지 않는다. 다시 보고 바로 다음 동작을 잇는다

    def _straight_up(self, yaw: float) -> None:
        """지금 자리에서 곧게 올라간다."""
        driver = self.driver
        tip = driver.tip()
        up = driver.plan_line(tip, [tip[0], tip[1], driver.params.approach_height], yaw, driver.q, False)
        if up:
            driver.follow(up[1:])

    def _take_plan(self, box: BoxObservation, target: PlaceTarget) -> dict | None:
        """받침 위의 박스를 집어 `target`에 놓는 경로. 벨트와 나란한 쪽의 두 면을 먼저 해 본다(경사 때문에 그 면이 수직이다)."""
        driver = self.driver
        radial_axis, tangent_axis = self._axes(box)
        finger_z, below = self._finger_height(box)
        center = np.array(box.position[:2])
        for axis in (tangent_axis, radial_axis):
            width = float(box.size[axis])
            if not float(self.grasp.min_width) <= width <= float(self.grasp.max_width):
                continue
            open_angle = self._open_for(width, box.top_height - finger_z)
            if open_angle is None:
                continue
            offset = math.pi / 2.0 if axis == 1 else 0.0
            grasp = GraspChoice(wrap_angle(box.yaw + offset), width, offset)
            # 박스가 받침의 먼 쪽까지 놓여 가운데가 닿지 않으면 팔 쪽 끝을 잡는다(잡지 않는 쪽의 축을 따라 팔 쪽으로 옮겨 잡는다)
            other = np.array([math.cos(grasp.yaw + math.pi / 2.0), math.sin(grasp.yaw + math.pi / 2.0)])
            toward = -other if float(other @ self._radial(center)) > 0.0 else other
            reach = float(box.size[1 - axis]) / 2.0 - float(self.grasp.finger_width) / 2.0 - 0.003
            shifts = (0.0,) if axis == radial_axis or reach <= 0.0 else (0.0, reach / 2.0, reach)
            for shift in shifts:
                held, plans = center + toward * shift, []
                for yaw in (grasp.yaw, wrap_angle(grasp.yaw + math.pi)):
                    pick = self._pick_on_plate(held, box.top_height, finger_z, width, (yaw,))
                    if pick is None:
                        continue
                    touch, top = pick["touch"], driver.params.approach_height
                    # 벨트 위로 물러나며 옮기는 높이까지 올라간 뒤, 거기서 놓을 자리로 간다
                    over = np.array([touch[0], min(touch[1], self.flip.y_range[0] - 0.02)])
                    lift = driver.plan_line([*touch, finger_z], [*touch, pick["top"]], yaw, pick["slide"][-1], False)
                    out = lift and driver.plan_line([*touch, pick["top"]], [*over, top], yaw, lift[-1], False)
                    if not out:
                        continue
                    lateral = float((center - held) @ np.array([-math.sin(yaw), math.cos(yaw)]))  # 박스 중심이 잡은 자리에서 왼쪽으로 벗어난 거리
                    place = self._place_paths(over, yaw, grasp, below, target, out[-1], lateral)
                    if place is None:
                        continue
                    hold = self.gripper.angle_to_clear(width, box.top_height - finger_z)
                    plans.append({**pick, "lift": lift + out[1:], "width": width, "open": open_angle, "hold": hold, **place[1]})
                if plans:  # 지금 자리에서 빨리 닿는 쪽으로 집는다(손목을 멀리 돌리지 않는다)
                    return min(plans, key=lambda plan: driver.leave_time(plan["above"]))
        return None

    def take(self, box: BoxObservation, target: PlaceTarget) -> SkillResult:
        started = self.clock.now()
        plan = self._take_plan(box, target)
        if plan is None:
            return SkillResult(False, "unreachable", 0.0, "받침에서 집어 놓는 경로를 만들지 못했다")
        driver, arm = self.driver, self.driver.arm
        speed = float(self.pick.carry_speed)
        arm.set_gripper(plan["open"], float(self.pick.open_time))
        driver.leave(plan["above"])
        driver.follow(plan["down"])
        if driver.tracking_error() > float(self.pick.stall_error):
            self._straight_up(plan["yaw"])
            return self._finish(started, False, "grasp_failed", "내려가다 막혔다")
        driver.follow(plan["slide"], 0.05)
        driver.settle()
        self.monitor.mark()
        arm.set_gripper(self.gripper.closed_angle, float(self.pick.close_time))
        driver.follow(plan["lift"], speed)
        driver.settle()
        if box.id not in self.monitor.raised(float(self.pick.lift_check)) or not self._holding(plan["width"]):
            arm.set_gripper(plan["open"], float(self.pick.open_time))
            return self._finish(started, False, "grasp_failed", "들어 올렸는데 박스가 따라오지 않았다")
        driver.follow(plan["carry"], speed)
        driver.settle()
        if box.id not in self.monitor.raised(float(self.pick.lift_check)) or not self._holding(plan["width"]):
            arm.set_gripper(plan["open"], float(self.pick.open_time))
            return self._finish(started, False, "dropped", "옮기다가 놓쳤다")
        self._put_down({**plan, "carry": []}, plan["open"], plan["hold"])
        return self._finish(started, True, "placed")
