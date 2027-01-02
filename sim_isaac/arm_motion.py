"""팔의 관절 목표열을 60Hz로 만들어 장비 구현에 보낸다."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
if TYPE_CHECKING:
    from so101 import So101

JOINT_SPEED = 1.6  # 빈 곳을 움직일 때 관절의 최고 속도 (rad/s)
LINE_STEP = 5.0  # 직선 이동을 나누는 간격 (mm)
PARK_DEG = (0, -100, 92, 70, 0)  # 대기 자세: 팔을 어깨 위로 접는다. 어깨 회전은 설정에서 정한다
PARK_GRIPPER_DEG = -10


def park_q(kin: So101, pan_deg: float) -> np.ndarray:
    """대기 자세의 관절각 (rad)."""
    return kin.expand(np.radians([pan_deg, *PARK_DEG[1:]]))


def smooth(u: float) -> float:
    """0에서 1까지 부드럽게 출발하고 멈추는 비율."""
    return u * u * (3 - 2 * u)


def line_points(start, end):
    """직선을 따라갈 때 역기구학을 푸는 점과 이동 거리."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = float(np.linalg.norm(end - start))
    n = max(1, math.ceil(length / LINE_STEP))
    return [start + (end - start) * i / n for i in range(1, n + 1)], length


class ArmMotion(ABC):
    """tick은 제어 주기 한 번(1/60초)을 진행시키는 함수다."""

    def __init__(self, name: str, kin: So101, park_pan: float, tick) -> None:
        self.name, self.tick = name, tick
        self.kin = kin
        self.n = self.kin.n
        self.park_q = park_q(self.kin, park_pan)
        self.target = np.array([*self.park_q, math.radians(PARK_GRIPPER_DEG)])

    @abstractmethod
    def _send(self) -> None:
        """현재 target의 관절각(rad)을 장비에 보낸다."""

    @abstractmethod
    def joints(self) -> np.ndarray:
        """지금 관절각 (관절 n개, 그리퍼), rad."""

    # ---- 동작 ----
    def wait(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * 60))):
            self.tick()

    def move(self, q, speed: float = 1.0) -> None:
        """관절 보간으로 q까지 간다. 가장 많이 도는 관절이 JOINT_SPEED*speed를 넘지 않게 시간을 정한다."""
        start, goal = self.target[:-1].copy(), np.asarray(q, float)
        seconds = max(0.2, 1.5 * float(np.abs(goal - start).max()) / (JOINT_SPEED * speed))
        n = max(1, round(seconds * 60))
        for i in range(1, n + 1):
            self.target[:-1] = start + (goal - start) * smooth(i / n)
            self._send()
            self.tick()

    def follow(self, path: list[np.ndarray], mm_per_s: float, length_mm: float, *, on_tick=None) -> None:
        """촘촘한 관절각 목록을 일정한 손끝 속도로 따라간다."""
        path = [self.target[:-1].copy(), *path]
        n = max(len(path), round(length_mm / mm_per_s * 60))
        for i in range(1, n + 1):
            u = smooth(i / n) * (len(path) - 1)
            k = min(int(u), len(path) - 2)
            self.target[:-1] = path[k] + (path[k + 1] - path[k]) * (u - k)
            self._send()
            self.tick()
            if on_tick is not None:
                on_tick(i, n)

    def line(self, solve, start, end, mm_per_s: float = 80.0, *, on_tick=None) -> None:
        """start에서 end까지 직선으로 간다. solve(점) -> 관절각. 도중에 못 가는 점이 있으면 움직이지 않고 오류를 낸다."""
        points, length = line_points(start, end)
        path = []
        for point in points:
            q = solve(point)
            if q is None:
                raise Unreachable(f"{self.name}이 {np.round(point).tolist()}에 닿지 않는다")
            path.append(q)
        self.follow(path, mm_per_s, length, on_tick=on_tick)

    def through(self, solve, points, mm_per_s: float = 80.0) -> None:
        """점 목록을 차례로 지난다. 도중에 못 가는 점이 있으면 움직이지 않고 오류를 낸다."""
        points = [np.asarray(p, float) for p in points]
        path = []
        for point in points:
            q = solve(point)
            if q is None:
                raise Unreachable(f"{self.name}이 {np.round(point).tolist()}에 닿지 않는다")
            path.append(q)
        length = float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))
        self.follow(path, mm_per_s, length)

    def hold(self, q, grip: float | None = None) -> None:
        """관절 목표를 바로 정하고 한 번(1/60초) 진행한다. 정해진 속도로 따라가야 하는 동작(굴리며 놓기)에서 쓴다."""
        self.target[:-1] = np.asarray(q, float)
        if grip is not None:
            self.target[-1] = grip
        self._send()
        self.tick()

    def gripper(self, angle: float, seconds: float = 0.5) -> None:
        start, n = float(self.target[-1]), max(1, round(seconds * 60))
        for i in range(1, n + 1):
            self.target[-1] = start + (angle - start) * smooth(i / n)
            self._send()
            self.tick()

    def park(self) -> None:
        self.move(self.park_q)


class Unreachable(RuntimeError):
    """팔이 닿지 않는 자리로 가라는 요청."""
