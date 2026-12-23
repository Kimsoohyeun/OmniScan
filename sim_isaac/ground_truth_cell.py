"""정답 자세를 읽을 수 있는 셀의 공용 확인 구현."""

from cell_port import ArmPort, Ask, Check, Verdict


class GroundTruthConfirmation:
    def confirm(self, ask: Ask, name: str, *, arm: ArmPort | None = None) -> Verdict:
        # 들어 올린 높이·위치·각도에 적용하는 기준은 흐름이 갖고 있다.
        return Verdict(Check.YES, "시뮬레이션 자세를 읽음", pose=self.box(name))

    def gripping(self, arm: ArmPort, name: str) -> None:
        """시뮬레이션의 집기 전에는 별도 관측이 필요 없다."""

    def gripped(self, arm: ArmPort, name: str, box_in_grip) -> None:
        """시뮬레이션은 쥔 상자를 자체적으로 추적한다."""

    def placed(self, arm: ArmPort, name: str, goal, zone: str) -> None:
        """놓는 목표로 시뮬레이션 자세를 덮어쓰지 않는다."""

    def touched(self, names: tuple[str, ...]) -> None:
        """시뮬레이션은 접촉을 자체적으로 처리한다."""

    def look(self) -> None:
        """틀을 진행하지 않고 현재 자세를 읽을 수 있다."""
