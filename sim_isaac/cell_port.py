"""흐름이 사용하는 셀과 팔의 약속."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Callable, ContextManager, Protocol

import numpy as np

if TYPE_CHECKING:
    from cell_logic import Box
    from so101 import So101


class Ask(Enum):
    LIFTED = "lifted"
    HELD = "held"
    PLACED = "placed"
    ARRIVED = "arrived"
    ROLLED = "rolled"
    EXITED = "exited"


class Check(Enum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"

    def __bool__(self):
        raise TypeError("Check는 YES, NO, UNKNOWN 중 하나와 명시적으로 비교하세요.")


@dataclass(frozen=True)
class Verdict:
    check: Check
    reason: str
    neighbors: tuple[str, ...] = ()  # NO면 함께 사라진 이웃, YES면 움직여서 다시 볼 이웃
    pose: Box | None = None  # 확인에 사용한 새 관측


class Unconfirmed(RuntimeError):
    """확인하지 못한 상자는 공정의 사람 호출 경로로 보낸다."""

    def __init__(self, ask: Ask, name: str, verdict: Verdict):
        self.ask, self.name, self.verdict = ask, name, verdict
        super().__init__(f"{name} {ask.value} 확인 {verdict.check.value} ({verdict.reason})")


CAMERA_DOWN_STREAK = 3


class CameraDown(Exception):
    """같은 카메라가 재촬영까지 연속 실패해 공정을 멈추고 사람을 불러야 할 때 일으킨다."""

    def __init__(self, camera: str, failures: int = CAMERA_DOWN_STREAK) -> None:
        self.camera = camera
        self.failures = failures
        super().__init__(f"{camera} 카메라가 연속 {failures}번 빈 영상을 돌려주어 중단한다. 카메라를 확인하세요")


class ArmPort(Protocol):
    """관절 배열은 모델의 관절 순서이며 그리퍼는 별도 또는 마지막 값이다."""

    name: str
    kin: So101  # 순기구학과 역기구학. 작업 셀 좌표(mm), 관절각(rad).
    park_q: np.ndarray  # 그리퍼를 뺀 대기 관절각(rad)
    target: np.ndarray  # 그리퍼를 포함한 마지막 명령값(rad)

    def joints(self) -> np.ndarray:
        """그리퍼를 포함한 현재 관절각(rad)을 즉시 읽는다."""
        ...

    def move(self, q, speed: float = 1.0) -> None:
        """관절각(rad)까지 기본 속도의 speed 배로 보간하고 명령열이 끝나면 돌아온다."""
        ...

    def follow(self, path: list[np.ndarray], mm_per_s: float, length_mm: float, *,
               on_tick: Callable[[int, int], None] | None = None) -> None:
        """관절각(rad) 경로를 지정한 길이(mm)와 손끝 속도(mm/s)로 따라간다. 마지막 틱까지 기다린다."""
        ...

    def line(self, solve, start, end, mm_per_s: float = 80.0, *,
             on_tick: Callable[[int, int], None] | None = None) -> None:
        """작업 셀 좌표(mm)의 직선을 미리 푼 뒤 따라간다. solve는 관절각(rad) 또는 None을 준다."""
        ...

    def through(self, solve, points, mm_per_s: float = 80.0) -> None:
        """작업 셀 좌표(mm)의 점들을 미리 푼 뒤 마지막 점의 명령까지 따라간다."""
        ...

    def hold(self, q, grip: float | None = None) -> None:
        """관절각과 선택한 그리퍼 각(rad)을 보내고 한 틱 기다린다."""
        ...

    def gripper(self, angle: float, seconds: float = 0.5) -> None:
        """그리퍼 각(rad)까지 seconds초 동안 목표를 보간한다."""
        ...

    def park(self) -> None:
        """대기 관절각까지 보간한다. 그리퍼 명령은 유지한다."""
        ...

    def wait(self, seconds: float) -> None:
        """제어와 셀 콜백을 진행하며 지정한 시간(초)을 기다린다."""
        ...


class TickListener(Protocol):
    def on_tick(self) -> None: ...


class CellPort(Protocol):
    arms: dict[str, ArmPort]
    observes_face_ids: bool  # 자세에서 앞·뒤 등 실제 면의 이름까지 구별할 수 있는가
    meta: dict[str, dict]  # 시뮬레이션의 상품·바코드 면·크기(mm)·파손 정답 포함
    park_slot: dict[str, int]  # 시뮬레이션 등록·재투입 상자의 보관 슬롯
    parking_yaw: float  # 보관 자리에서 작업 셀 +Z축 둘레 각(도)
    turn_angle: float  # 흐름에서 마지막으로 완료한 회전 목표(도)
    recorder: TickListener | None

    def box(self, name: str) -> Box:
        """현재 위치와 크기(mm), 박스 좌표에서 작업 셀 좌표로의 회전 행렬을 읽는다. Isaac은 물리 정답을 쓴다."""
        ...

    def pile(self) -> list[Box]:
        """입력 구역 위 박스들의 현재 상태를 읽는다. Isaac은 물리 정답을 쓴다."""
        ...

    def loaded_boxes(self) -> list[str]:
        """처음 올려 둔 박스 이름. 시뮬레이션은 벨트 밖으로 떨어진 것도 알고, 실물은 처음 본 것만 안다."""
        ...

    def confirm(self, ask: Ask, name: str, *, arm: ArmPort | None = None) -> Verdict:
        """움직인 뒤 새로 본 것으로 결과를 답한다. box()의 자세는 계획용이라 근거로 쓰지 않는다."""
        ...

    def gripping(self, arm: ArmPort, name: str) -> None:
        """name을 집으려고 손가락을 닫기 직전에 알린다."""
        ...

    def gripped(self, arm: ArmPort, name: str, box_in_grip: np.ndarray) -> None:
        """쥔 뒤 알린다. box_in_grip은 잡는 점 좌표계에서 본 박스 자세(4x4, mm)의 추정값이다."""
        ...

    def placed(self, arm: ArmPort, name: str, goal: Box, zone: str) -> None:
        """손가락을 연 직후 놓으려던 자세를 알린다. zone은 belt, table, storage, plate, spot(정상 자리) 중 하나다."""
        ...

    def touched(self, names: tuple[str, ...]) -> None:
        """손끝이 밀거나 막아서 자리가 달라질 수 있는 박스를 알린다."""
        ...

    def look(self) -> None:
        """차례를 시작할 때 새로 본다. 팔은 비켜 있다."""
        ...

    def take_identity_changes(self) -> set[str]:
        """이전 관측과 같은 상자인지 보장할 수 없어진 이름을 가져오고 목록을 비운다."""
        ...

    def parking(self, k: int) -> tuple[float, float, float]:
        """시뮬레이션 보관 슬롯의 박스 중심을 작업 셀 좌표(mm)로 돌려준다."""
        ...

    def teleport(self, name: str, xyz, yaw: float = 0.0, roll: float = 0.0) -> None:
        """시뮬레이션 전용. 중심은 작업 셀 좌표(mm), 회전은 Rz(yaw) Rx(roll)(rad). 틱을 진행하지 않는다."""
        ...

    def put_away(self, name: str) -> None:
        """벨트 끝을 지난 박스를 시뮬레이션 장면에서 치운다. 벨트가 도는 중에도 부르며 나갔다는 확인이 아니다.
        Isaac은 보관 위치로 즉시 옮기고, 실물은 저절로 떨어지므로 할 일이 없다. 나갔는지는 confirm(EXITED)으로 묻는다."""
        ...

    def ask_person(self, name: str, why: str, *, also: tuple[str, ...] = ()) -> None:
        """사람에게 이 박스와 also의 박스를 한 번에 치워 달라고 하고, 치웠다고 할 때까지 기다린다. 사람이 손을 넣기 전에 벨트를 멈추고,
        턴테이블 촬영이 끝나기를 기다리고, 쥐지 않은 팔을 비키는 것은 셀이 맡는다. why는 사람이 읽을 짧은 까닭이다.
        시뮬레이션은 put_away와 같다."""
        ...

    def hand_over(self, arm: ArmPort, name: str, why: str, open_angle: float) -> bool:
        """팔이 공중에서 쥔 박스를 사람이 받친 다음 그리퍼를 open_angle(rad)까지 벌리고, 사람이 빼낼 때까지 기다린다.
        안전하게 하는 일은 ask_person과 같다. 사람이 받아 갔으면 True. 시뮬레이션은 아무것도 하지 않고 False를 돌려준다."""
        ...

    def has_camera(self, name: str) -> bool:
        """이 이름으로 촬영할 수 있는지 돌려준다."""
        ...

    def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
        """영상이 준비되면 RGB, 요청한 깊이(m)와 분할을 반환한다. subframes와 정답 분할은 시뮬레이션용이다."""
        ...

    def camera_model(self, cam: str) -> dict:
        """eye는 작업 셀 좌표(mm), look과 up은 방향 벡터, hfov는 도, res는 픽셀이다."""
        ...

    def tick(self) -> None:
        """제어 주기를 한 번(1/60초) 진행하고 등록한 콜백을 호출한다."""
        ...

    def wait(self, seconds: float) -> None:
        """틱을 진행하며 지정한 시간(초)을 기다린다."""
        ...

    def belt_run(self, direction: int) -> None:
        """지정된 속도로 벨트를 켠다. +1은 셀 +X축, -1은 -X축이며 이동을 기다리지 않는다."""
        ...

    def belt_stop(self) -> None:
        """벨트 정지 명령을 즉시 보내고 임시 역방향 설정을 복원한다."""
        ...

    def turn_to(self, deg: float) -> None:
        """작업 셀 +Z축 기준의 절대 각도(도)를 보내고 도착은 기다리지 않는다."""
        ...

    def attach(self, arm: ArmPort, name: str) -> None:
        """시뮬레이션의 집기 복구용 임시 고정. 틱을 진행하지 않는다."""
        ...

    def release(self, name: str) -> None:
        """임시 고정을 해제한다. 틱을 진행하지 않는다."""
        ...

    def close(self, exit_code: int = 0) -> None:
        """셀을 종료한다. Isaac 명령줄에서는 종료 코드를 넘긴다."""
        ...


class LineCellPort(CellPort, Protocol):
    """일렬 배치의 검사·기록·인지 추적에서 추가로 쓰는 기능."""

    ticks: int  # 경과 제어 틱 수(60Hz)
    movies: list[TickListener]
    jobs: list[TickListener]
    hidden_names: list[str]  # 시뮬레이션 재투입 대용 상자
    observed: dict[str, Box]  # 인지 추적 ID별 최신 관측
    track_bodies: dict[str, str]  # 인지 추적 ID에서 시뮬레이션 물리 상자 ID로

    def teleport_pose(self, name: str, xyz, rot: np.ndarray) -> None:
        """시뮬레이션 전용. 작업 셀 중심(mm)과 회전 행렬을 즉시 설정한다."""
        ...

    def clear_pile_for_reference_photos(self) -> ContextManager[None]:
        """시뮬레이션 등록 촬영 동안 더미를 숨기고 종료 시 자세를 복원한다."""
        ...

    def settle_box(self, name: str) -> None:
        """굴린 뒤 잠든 상자를 깨운다. 시뮬레이션 보정이며 안착을 기다리지 않는다."""
        ...

    def add_fixed_camera(self, name: str, eye, target, hfov: float, resolution, *, up) -> None:
        """고정 대체 카메라를 배치한다. 작업 셀 좌표(mm), 화각(도), 해상도(픽셀). 촬영은 별도다."""
        ...

    def belt_slope(self) -> dict:
        """기록용 경사 정보. 높이 차는 mm, 방향은 작업 셀 기준이다."""
        ...
