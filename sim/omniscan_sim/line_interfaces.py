"""움직이는 컨베이어 라인의 작업 논리가 쓰는 추상 인터페이스.

`interfaces.py`(공용 파일)에 있는 것은 그대로 쓰고, 컨베이어 라인에만 필요한 것을 여기에 둔다.
작업 논리(`conveyor_task.py`)는 이 파일과 `interfaces.py`만 쓴다. 시뮬레이션 구현은 `sim_conveyor.py`와
`conveyor_pick.py`에 있고, 실제 장비용 구현을 같은 인터페이스로 끼울 수 있다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .interfaces import BoxObservation, Clock, Perception, PlacementJudgement, PlaceTarget, PushAction, SkillResult


class Belt(ABC):
    """계속 도는 컨베이어 벨트."""

    @abstractmethod
    def velocity(self) -> tuple[float, float]:
        """벨트 윗면이 움직이는 속도 (m/s, 작업면 좌표). 실제 장비에서는 엔코더나 지령 속도다."""

    @abstractmethod
    def more_coming(self) -> bool:
        """아직 들어올 박스가 있거나 벨트 위에 박스가 남아 있는가."""

    @abstractmethod
    def set_speed_ratio(self, ratio: float) -> None:
        """벨트 속도를 기준 속도의 `ratio`배로 지령한다(1이 기준). 실제 장비에서는 인버터에 내리는 속도 지령이다."""


class Sorter(ABC):
    """박스의 목적지를 알려 준다. 실제 장비에서는 상류의 스캐너가 바코드를 읽어 정한다."""

    @abstractmethod
    def destination(self, box_id: int) -> str | None:
        """목적지 이름. 읽지 못했으면 None."""


@dataclass(frozen=True)
class PalletSlot:
    """팔레트 위의 놓을 자리 하나."""

    destination: str
    index: int
    target: PlaceTarget


class PalletStation(ABC):
    """목적지별 팔레트."""

    @abstractmethod
    def next_slot(self, destination: str) -> PalletSlot | None:
        """그 목적지의 다음 빈자리. 팔레트가 가득 찼으면 새 팔레트로 바꾼 뒤의 첫 자리. 그런 목적지가 없으면 None."""

    @abstractmethod
    def judge(self, box_id: int, slot: PalletSlot) -> PlacementJudgement:
        """박스가 그 자리에 바르게 놓였는지 판정한다."""

    @abstractmethod
    def commit(self, slot: PalletSlot, box_id: int) -> None:
        """그 자리에 박스를 놓았다고 기록한다."""


class MovingPicker(ABC):
    """움직이는 벨트 위의 박스를 따라가며 집어서 놓는 기술."""

    @abstractmethod
    def can_pick_moving(self, box: BoxObservation, stamp: float, velocity: tuple[float, float], target: PlaceTarget) -> bool:
        """`stamp` 시각에 본 박스를 벨트가 `velocity`로 실어 갈 때, 닿는 범위를 벗어나기 전에 집어서 놓을 수 있는가."""

    def pick_delay(self, box: BoxObservation, stamp: float, velocity: tuple[float, float], target: PlaceTarget) -> float | None:
        """집을 수 있으면, 지금부터 그리퍼가 박스로 내려가기 시작할 때까지의 시간(초). 집을 수 없으면 None.

        그사이에 다른 일(밀기)을 할 수 있는지 따지는 데 쓴다. 따로 구현하지 않으면 "곧바로"(0)라고 답한다.
        """
        return 0.0 if self.can_pick_moving(box, stamp, velocity, target) else None

    @abstractmethod
    def pick_moving(self, box: BoxObservation, stamp: float, velocity: tuple[float, float], target: PlaceTarget) -> SkillResult:
        """집어서 `target`에 놓는다."""

    @abstractmethod
    def wait(self, duration: float) -> None:
        """그 시간만큼 기다린다."""


class MovingPusher(ABC):
    """움직이는 벨트 위의 박스를 따라가며 미는 기술. 붙거나 기운 박스를 집을 수 있게 만든다.

    `PushAction`의 좌표는 `stamp` 시각에 본 자리다. 실행하는 동안 벨트가 실어 간 만큼 함께 옮겨서 민다.
    """

    @abstractmethod
    def can_push_moving(self, action: PushAction, stamp: float, velocity: tuple[float, float]) -> bool:
        """닿는 범위를 벗어나기 전에 그 밀기를 할 수 있는가."""

    @abstractmethod
    def push_moving(self, action: PushAction, stamp: float, velocity: tuple[float, float]) -> SkillResult:
        """민다. 결과 status: pushed, stalled(밀다가 막혔다), blocked(내려가다 걸렸다), no_window, late"""


@dataclass
class LineCell:
    """컨베이어 라인의 작업 논리가 쓰는 장비 묶음."""

    clock: Clock
    perception: Perception
    belt: Belt
    sorter: Sorter
    pallets: PalletStation
    picker: MovingPicker
    pusher: MovingPusher | None = None
