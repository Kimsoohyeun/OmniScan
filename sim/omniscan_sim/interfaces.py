"""로봇암·카메라·인지·작업 기술의 추상 인터페이스.

작업 논리(`task.py`, `push_policy.py`, `metrics.py`)는 이 파일만 쓴다. `mujoco`를 직접 부르지 않는다.
시뮬레이션은 `sim_backend.py`가 이 인터페이스를 구현하고, 실제 SO-101과 Astra S용 구현을
나중에 같은 인터페이스로 끼워 넣는다.

좌표계: 작업면이 z=0, 벨트 진행 방향이 +x. 길이는 m, 각도는 rad, 시간은 초.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np


class BarcodeFace(str, Enum):
    """바코드 면의 상태."""

    TOP = "top"  # 상: 위를 향하고 카메라에 보인다
    SIDE = "side"  # 측: 옆을 향한다
    BOTTOM = "bottom"  # 하: 바닥을 향한다
    OCCLUDED = "occluded"  # 가려짐: 위를 향하지만 다른 물체에 가려 보이지 않는다


@dataclass(frozen=True)
class BoxObservation:
    """박스 하나의 인지 결과. 이 형식은 고정이다.

    지금은 시뮬레이션 정답으로 채우고, 나중에 실제 세그멘테이션 모델이 같은 형식을 낸다.
    """

    # ---- 고정 필드 ----
    id: int
    position: tuple[float, float, float]  # 박스 중심
    yaw: float  # 박스의 길이 방향이 +x와 이루는 각 (수직축 둘레)
    occlusion_ratio: float  # 1 - (보이는 픽셀 수 / 그 박스만 있을 때의 픽셀 수)
    graspable: bool
    barcode_face: BarcodeFace
    # ---- 부가 필드 (판단과 동작 계획에 쓴다) ----
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)  # 길이, 폭, 높이
    tilt: float = 0.0  # 박스의 윗면이 수평에서 기운 각
    has_box_on_top: bool = False
    grasp_yaw: float | None = None  # 집는 방향(두 손가락을 잇는 선)의 방향각
    grasp_width: float | None = None  # 집는 방향의 박스 폭
    grasp_reversible: bool = True  # 180도 뒤집어 잡아도 되는가. 거짓이면 고정 손가락이 grasp_yaw의 반대쪽에 와야 한다
    reason: str = ""  # 파지 불가 사유. 파지 가능이면 빈 문자열

    @property
    def top_height(self) -> float:
        """박스 윗면의 높이(기울지 않았다고 볼 때)."""
        return self.position[2] + self.size[2] / 2.0


@dataclass(frozen=True)
class HeightMap:
    """상단 뎁스에서 만든 높이 지도. 빈 공간과 손가락이 들어갈 틈을 판단하는 데 쓴다."""

    points: np.ndarray  # (N, 3) 작업면 좌표계의 점들
    owner: np.ndarray  # (N,) 그 점이 속한 박스 id. 박스가 아니면 -1

    def max_height_in_rect(self, center, half, yaw: float, exclude_id: int | None = None) -> float:
        """회전 직사각형 안에서 가장 높은 점의 높이. 점이 없으면 0."""
        from .geometry import points_in_rect

        mask = points_in_rect(self.points[:, :2], center, half, yaw)
        if exclude_id is not None:
            mask &= self.owner != exclude_id
        if not mask.any():
            return 0.0
        return float(self.points[mask, 2].max())

    def max_height_in_disc(self, center, radius: float, exclude_id: int | None = None) -> float:
        delta = self.points[:, :2] - np.asarray(center, dtype=float)[:2]
        mask = (delta**2).sum(axis=1) <= radius * radius
        if exclude_id is not None:
            mask &= self.owner != exclude_id
        if not mask.any():
            return 0.0
        return float(self.points[mask, 2].max())


@dataclass(frozen=True)
class Observation:
    """한 번의 관측 결과."""

    boxes: tuple[BoxObservation, ...]
    heightmap: HeightMap
    stamp: float  # 관측 시각 (Clock 기준)
    compute_ms: float  # 인지 계산에 든 시간. 계산한 컴퓨터의 값이다

    def by_id(self, box_id: int) -> BoxObservation | None:
        for box in self.boxes:
            if box.id == box_id:
                return box
        return None

    @property
    def graspable(self) -> tuple[BoxObservation, ...]:
        return tuple(box for box in self.boxes if box.graspable)


@dataclass(frozen=True)
class CameraFrame:
    """상단 카메라의 한 장면. 카메라는 아래(-z)를 보고, 영상의 오른쪽이 +x, 위쪽이 +y다."""

    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) 광축 방향 거리 (m)
    fx: float
    fy: float
    cx: float
    cy: float
    position: tuple[float, float, float]  # 카메라 위치
    segmentation: np.ndarray | None = None  # (H, W) 박스 id, 박스가 아니면 -1. 시뮬레이션에서만 정답으로 준다

    def to_points(self) -> np.ndarray:
        """뎁스를 작업면 좌표계의 점 (H, W, 3)으로 바꾼다."""
        height, width = self.depth.shape
        u = np.arange(width) + 0.5
        v = np.arange(height) + 0.5
        x = self.position[0] + (u[None, :] - self.cx) / self.fx * self.depth
        y = self.position[1] - (v[:, None] - self.cy) / self.fy * self.depth
        z = self.position[2] - self.depth
        return np.stack([x, y, z], axis=-1)


# ---------------------------------------------------------------- 장비


class Clock(ABC):
    @abstractmethod
    def now(self) -> float:
        """현재 시각(초). 시뮬레이션에서는 시뮬레이션 시간이다."""


class Camera(ABC):
    @abstractmethod
    def capture(self) -> CameraFrame:
        ...


class RobotArm(ABC):
    """관절 위치 제어 로봇암. 관절 순서는 SO-101의 팔 5개이고 그리퍼는 따로 다룬다."""

    name: str

    @abstractmethod
    def joint_positions(self) -> np.ndarray:
        """팔 관절 5개의 현재 각도."""

    @abstractmethod
    def gripper_position(self) -> float:
        """그리퍼 관절의 현재 각도."""

    @abstractmethod
    def move_joints(self, target: np.ndarray, duration: float) -> None:
        """현재 목표에서 `target`까지 `duration`초에 걸쳐 움직이고 끝날 때까지 기다린다."""

    @abstractmethod
    def set_gripper(self, target: float, duration: float) -> None:
        """그리퍼 목표 각도를 바꾸고 `duration`초 기다린다."""

    @abstractmethod
    def wait(self, duration: float) -> None:
        """목표를 유지한 채 기다린다."""


class Perception(ABC):
    @abstractmethod
    def observe(self) -> Observation:
        """상단 카메라로 작업 구역을 보고 박스별 인지 결과를 낸다."""


# ---------------------------------------------------------------- 작업 기술


@dataclass(frozen=True)
class PushAction:
    """밀기 한 번. 시작점에서 방향으로 거리만큼, 정해진 높이로 민다."""

    start: tuple[float, float]
    direction: tuple[float, float]  # 단위 벡터
    distance: float
    height: float  # 푸셔 끝의 작업면 기준 높이
    target_id: int | None = None  # 드러내려는 박스 (기록용)

    @property
    def end(self) -> tuple[float, float]:
        return (
            self.start[0] + self.direction[0] * self.distance,
            self.start[1] + self.direction[1] * self.distance,
        )


@dataclass(frozen=True)
class SkillResult:
    success: bool
    status: str  # 결과 종류. 기술마다 정해진 문자열
    duration: float = 0.0
    detail: str = ""
    extra_ids: tuple[int, ...] = ()  # 함께 집힌 박스 등


class Pusher(ABC):
    """Arm 1의 밀기 기술."""

    @abstractmethod
    def can_push(self, action: PushAction) -> bool:
        """이 밀기를 팔이 수행할 수 있는가(도달 범위)."""

    @abstractmethod
    def push(self, action: PushAction) -> SkillResult:
        ...


@dataclass(frozen=True)
class PlaceTarget:
    """박스를 놓을 자리."""

    center: tuple[float, float]
    yaw: float  # 박스의 길이 방향이 놓일 방향각
    surface_height: float = 0.0


class Picker(ABC):
    """Arm 2의 집어서 놓기 기술.

    시뮬레이션은 스크립트 제어로 구현한다. 실제 Arm 2는 모방학습 정책이 이 자리에 들어간다.
    결과 status: placed, unreachable, grasp_failed, dropped, double_pick
    """

    @abstractmethod
    def can_pick(self, box: BoxObservation, target: PlaceTarget | None = None) -> bool:
        """이 박스를 집을 수 있는가. `target`을 주면 거기에 놓는 것까지 본다."""

    @abstractmethod
    def pick_and_place(self, box: BoxObservation, target: PlaceTarget) -> SkillResult:
        ...


class GraspMonitor(ABC):
    """집은 뒤 무엇이 따라 올라왔는지 알려 준다. 못 집었는지, 두 개를 함께 집었는지 판단하는 데 쓴다.

    시뮬레이션은 박스의 정답 높이를 쓴다. 실제로는 손목 카메라, 상단 뎁스, 서보 부하로 대신한다.
    """

    @abstractmethod
    def mark(self) -> None:
        """집기 직전의 상태를 기억한다."""

    @abstractmethod
    def raised(self, min_rise: float) -> tuple[int, ...]:
        """`mark()` 뒤로 `min_rise` 넘게 올라간 박스의 id."""


@dataclass(frozen=True)
class PlacementJudgement:
    """스캔 슬롯에 놓인 박스가 읽을 수 있는 상태인가."""

    success: bool
    normal_error: float  # 바코드 면 법선이 수직에서 벗어난 각 (rad)
    position_error: float  # 박스 중심과 슬롯 중심의 거리 (m)
    yaw_error: float  # 회전 오차 (rad)
    detail: str = ""


class ScanStation(ABC):
    """스캔 슬롯. 판독 가능 판정과 박스 배출을 맡는다.

    시뮬레이션은 박스의 정답 자세로 판정한다. 실제로는 판독 카메라의 디코딩 결과가 들어간다.
    """

    @abstractmethod
    def judge(self, box_id: int) -> PlacementJudgement:
        ...

    @abstractmethod
    def discharge(self, box_id: int) -> None:
        """판독이 끝난 박스를 내보낸다(벨트를 다시 움직이는 것에 해당)."""


class IsolationStation(ABC):
    """격리 트레이와 사람에게 넘기기.

    시뮬레이션은 박스의 정답 위치로 트레이 안인지 보고, 넘긴 박스는 장면에서 치운다.
    실제로는 사람에게 알리고 치워질 때까지 기다리는 것이 들어간다.
    """

    @abstractmethod
    def contains(self, box_id: int) -> bool:
        """박스가 격리 트레이 안에 있는가."""

    @abstractmethod
    def hand_over(self, box_id: int) -> None:
        """사람이 박스를 가져간다(트레이에 있든, 벨트에 남았든, 바닥에 떨어졌든)."""


@dataclass
class Workcell:
    """작업 논리가 쓰는 장비 묶음."""

    clock: Clock
    perception: Perception
    pusher: Pusher
    work_zone: tuple[tuple[float, float], tuple[float, float]]  # (x 범위, y 범위)
    surface: tuple[tuple[float, float], tuple[float, float]]
    picker: Picker | None = None
    scan_station: ScanStation | None = None
    scan_target: PlaceTarget | None = None
    tray_target: PlaceTarget | None = None
    isolation: IsolationStation | None = None
