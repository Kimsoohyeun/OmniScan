"""움직이는 컨베이어 라인의 작업 논리가 쓰는 추상 인터페이스.

`interfaces.py`(공용 파일)에 있는 것은 그대로 쓰고, 컨베이어 라인에만 필요한 것을 여기에 둔다.
작업 논리(`conveyor_task.py`)는 이 파일과 `interfaces.py`만 쓴다. 시뮬레이션 구현은 `sim_conveyor.py`와
`conveyor_pick.py`에 있고, 실제 장비용 구현을 같은 인터페이스로 끼울 수 있다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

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


EXCEPTION = "exception"  # 끝내 읽지 못한 박스를 두는 자리의 이름. `PalletStation.next_slot`에 목적지처럼 준다
NEW_PRODUCT = "new_product"  # 바코드는 읽었지만 DB에 없는 상품. `Sorter.destination`이 목적지 대신 이 이름을 준다(자리 이름이 아니다)
DEFECT = "defect"  # 겉면이 파손된 박스(불량품)를 두는 자리의 이름. `Sorter.destination`이 목적지 대신 이 이름을 준다


class Sorter(ABC):
    """박스의 목적지를 알려 준다. 바코드를 읽어야 안다.

    벨트 위의 박스는 상단 판독 카메라에 바코드 면이 보일 때 읽힌다. 그 전에는 None이다.
    카메라에 보인 면에서 파손이 발견된 박스는 바코드를 읽었든 아니든 `DEFECT`다.
    바코드를 읽었는데 상품 DB에 없으면 `NEW_PRODUCT`다. 등록하고 나면 목적지를 준다.
    """

    @abstractmethod
    def destination(self, box_id: int) -> str | None:
        """목적지 이름. 파손이 발견됐으면 `DEFECT`, DB에 없는 상품이면 `NEW_PRODUCT`. 아직 읽지 못했으면 None."""


class HandScanner(ABC):
    """팔이 집은 박스를 들어 보이는 판독 카메라들(아랫면과 옆면을 본다)."""

    @abstractmethod
    def read(self, box_id: int) -> bool:
        """지금 그 박스의 바코드가 어느 카메라에든 읽히는가. 읽히면 그때부터 `Sorter.destination`이 목적지를 안다.

        이 카메라들에 파손이 보이면 그것도 이때 적는다(읽히지 않았어도 `Sorter.destination`이 `DEFECT`를 준다).
        """


class ProductDesk(ABC):
    """상품 DB를 맡는 쪽. 신상품을 찍어 등록하고, 바코드를 못 읽은 박스를 외관으로 알아본다."""

    @abstractmethod
    def photograph(self, box_id: int) -> bool:
        """판독 자리에 들고 있는 신상품을 지금 자세에서 카메라마다 한 장씩 찍는다. 모은 사진이 충분해 등록됐으면 참.

        바코드가 읽히기 전에 `look(box_id, True)`로 찍어 둔 사진도 함께 쓴다.
        등록되면 그때부터 `Sorter.destination`이 그 상품의 목적지를 안다(뒤따라 오는 같은 상품도 마찬가지다).
        """

    @abstractmethod
    def look(self, box_id: int, in_hand: bool) -> None:
        """바코드가 읽히지 않는 박스의 겉모습을 봐 둔다. `in_hand`면 판독 자리의 카메라로, 아니면 벨트 위 상단 카메라로 본다."""

    @abstractmethod
    def identify(self, box_id: int) -> tuple[int | None, float]:
        """지금까지 본 겉모습으로 알아낸 (상품 번호, 유사도). 기준을 넘는 상품이 없으면 번호가 None이다."""


@dataclass(frozen=True)
class ShowStation:
    """집은 박스를 판독 카메라에 들어 보이는 자리."""

    center: tuple[float, float]  # 박스의 중심을 두는 자리
    yaws: tuple[float, ...]  # 보이는 자세: 집는 방향의 방향각(rad). 차례로 해 본다
    dwell: float  # 한 자세에서 읽기를 기다리는 시간(초)


class FlipStation(ABC):
    """뒤집기 받침을 보는 카메라들. 받침은 벨트 옆의 경사판이고, 팔이 그 위에서 박스를 굴려 안 보이던 면을 드러낸다.

    카메라는 팔의 반대편에 있어, 팔이 받침 옆에 있어도 윗면, 먼 쪽 옆면, 양 끝면을 본다. 안 보이는 것은 아랫면과 팔 쪽 옆면이다.
    """

    @abstractmethod
    def look(self) -> tuple[BoxObservation, ...]:
        """받침 위에 놓인 박스들. 바코드 면이 카메라에 보이면 그때 읽힌다(그때부터 `Sorter.destination`이 목적지를 안다).

        보이는 면에 파손이 있으면 그것도 이때 적는다.
        """

    @abstractmethod
    def read(self, box_id: int) -> bool:
        """팔이 받침 위에 들고 있는 박스의 바코드가 지금 카메라에 읽히는가(옮기거나 기울이는 도중에 묻는다)."""

    def seen_all(self, box_id: int) -> bool:
        """그 박스의 여섯 면을 벨트 위와 받침에서 다 보았는가. 다 보고도 못 읽었으면 바코드가 훼손된 것이다."""
        return False


class Flipper(ABC):
    """뒤집기 받침 위의 박스를 굴려 다른 면이 위로 오게 하는 기술.

    박스의 마주 보는 두 면을 집고, 그 두 면을 잇는 축 둘레로 박스를 팔 쪽으로 한 번(90°) 굴린다.
    팔에서 먼 쪽의 옆면이 위로 온다.
    """

    @abstractmethod
    def can_flip(self, box: BoxObservation) -> bool:
        """이 박스를 받침에서 굴릴 방법이 하나라도 있는가(치수로만 본다). 없으면 받침에 올릴 것 없이 예외로 처리한다."""

    @abstractmethod
    def landing(self, box: BoxObservation) -> PlaceTarget:
        """벨트에서 집은 그 박스를 받침에 처음 놓을 자리."""

    @abstractmethod
    def bring(
        self, box: BoxObservation, stamp: float, velocity: tuple[float, float], read: Callable[[], PlaceTarget | None]
    ) -> SkillResult:
        """벨트에서 집어 받침 위로 가져간다. 가는 동안 `read`가 놓을 자리를 주면 내려놓지 않고 바로 거기에 놓는다.

        결과 status: placed(읽혀서 놓았다), landed(읽히지 않아 받침에 놓았다), 그 밖은 `MovingPicker.pick_moving`의 실패와 같다.
        """

    @abstractmethod
    def can_roll(self, box: BoxObservation, switch: bool = False) -> bool:
        """받침 위의 그 박스를 굴릴 수 있는가. `switch`의 뜻은 `roll`과 같다."""

    @abstractmethod
    def roll(self, box: BoxObservation, switch: bool = False, read: Callable[[], PlaceTarget | None] | None = None) -> SkillResult:
        """받침 위의 박스를 한 번 굴린다. `box`는 `FlipStation.look`이 준 것이다.

        기울이는 동안 아랫면이 카메라 쪽을 본다. 그때 `read`가 놓을 자리를 주면 놓지 않고 바로 거기로 가져간다(status: placed).

        `switch`가 거짓이면 벨트와 나란한 쪽의 두 면을 집고 굴린다(거듭하면 같은 축으로 계속 굴러 네 면이 차례로 위로 온다).
        참이면 다른 두 면을 집고, 박스를 수직축 둘레로 90° 돌린 뒤 굴린다(지금까지 집고 있던 두 면 가운데 하나가 위로 온다).
        결과 status: rolled(굴리는 동작을 마쳤다. 면이 바뀌었는지는 다시 봐야 안다), unreachable, grasp_failed
        """

    @abstractmethod
    def take(self, box: BoxObservation, target: PlaceTarget) -> SkillResult:
        """받침 위의 박스를 집어 `target`에 놓는다. 결과 status는 `Picker.pick_and_place`의 것과 같다."""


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

    def ships(self, destination: str | None) -> bool:
        """그 목적지는 벨트가 실어 내보내는가(팔이 옮기지 않아도 된다). 들어 보인 박스는 벨트에 다시 놓는다."""
        return False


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

    def show_delay(self, box: BoxObservation, stamp: float, velocity: tuple[float, float], station: ShowStation) -> float | None:
        """집어서 판독 자리로 가져갈 수 있으면, 지금부터 그리퍼가 박스로 내려가기 시작할 때까지의 시간(초). 아니면 None."""
        return None

    def pick_show_place(
        self,
        box: BoxObservation,
        stamp: float,
        velocity: tuple[float, float],
        station: ShowStation,
        read: Callable[[], PlaceTarget | None],
        fallback: PlaceTarget,
        regrasp: bool = False,
        show_all: bool = False,
        glance: Callable[[], bool] | None = None,
    ) -> SkillResult:
        """바코드가 위에서 읽히지 않는 박스를 집어 판독 자리에 들어 보이고, 읽힌 목적지에 놓는다.

        자세마다 `read`를 부른다. `read`는 놓을 자리를 알면 그 자리를, 아니면 None을 돌려준다. 끝내 모르면 `fallback`에 놓는다.
        `regrasp`가 참이면 그 전에 `fallback`에 잠깐 내려놓고 다른 방향으로 다시 잡아 한 번 더 보인다(손가락이 가린 면을 보이려는 것).
        `glance`를 주면 자세를 바꾸는 도중에도 묻는다. 참이면(지나가다 읽혔거나, 더 볼 것 없이 파손이 보였다) 멈추지 않고 바로 놓으러 간다.
        `show_all`이 참이면 놓을 자리를 안 뒤에도 남은 자세를 모두 보이고, 마지막에 `read`가 준 자리에 놓는다
        (모든 면의 파손을 보려는 것. 보는 동안 놓을 자리가 불량 받침으로 바뀔 수 있다).
        결과 status는 `pick_moving`의 것과 같다. detail에 읽힌 때(`read:<자세 번호>`, `read:regrasp:<자세 번호>`)나 `unread`를 적는다.
        """
        return SkillResult(False, "unsupported", 0.0, "들어 보이는 동작이 없다")

    @abstractmethod
    def wait(self, duration: float) -> None:
        """그 시간만큼 기다린다."""

    def rest(self) -> None:
        """할 일이 없을 때 팔을 대기 자세로 치운다. 집고 놓을 때마다 대기 자세로 돌아가는 구현이면 할 일이 없다."""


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
    scanner: HandScanner | None = None  # 집은 박스를 들어 보이는 판독 카메라. 없으면 위에서 읽히지 않는 박스를 건드리지 않는다
    station: ShowStation | None = None
    flip: FlipStation | None = None  # 뒤집기 받침. 있으면(`flipper`와 함께) 위에서 읽히지 않는 박스를 받침에서 굴려 읽는다
    flipper: Flipper | None = None
    products: ProductDesk | None = None  # 상품 DB. 없으면 읽힌 바코드는 모두 아는 상품으로 본다
