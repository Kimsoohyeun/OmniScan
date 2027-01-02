"""정답 자세를 읽을 수 있는 셀의 공용 확인 구현."""

from cell_port import ArmPort, Ask, Check, Verdict


class GroundTruthConfirmation:
    observes_face_ids = True

    def loaded_boxes(self) -> list[str]:
        """보관 자리가 없는 박스가 더미로 올려 둔 박스다."""
        return [name for name in self.meta if name not in self.park_slot]

    def confirm(self, ask: Ask, name: str, *, arm: ArmPort | None = None) -> Verdict:
        # 들어 올린 높이·위치·각도에 적용하는 기준은 흐름이 갖고 있다.
        neighbors = ()
        if ask is Ask.LIFTED and arm is not None:
            target, heights = getattr(self, "_lift_start", {}).get(arm.name, (None, {}))
            if target == name:
                neighbors = tuple(n for n, z in heights.items() if self.box(n).center[2] > z)
        return Verdict(Check.YES, "시뮬레이션 자세를 읽음", neighbors, self.box(name))

    def gripping(self, arm: ArmPort, name: str) -> None:
        """이웃 중 높이가 달라진 상자를 확인 응답에 붙이기 위해 집기 직전 자세를 읽는다."""
        if not hasattr(self, "_lift_start"):
            self._lift_start = {}
        self._lift_start[arm.name] = (name, {b.id: float(b.center[2]) for b in self.pile() if b.id != name})

    def gripped(self, arm: ArmPort, name: str, box_in_grip) -> None:
        """시뮬레이션은 쥔 상자를 자체적으로 추적한다."""

    def placed(self, arm: ArmPort, name: str, goal, zone: str) -> None:
        """놓는 목표로 시뮬레이션 자세를 덮어쓰지 않는다."""

    def touched(self, names: tuple[str, ...]) -> None:
        """시뮬레이션은 접촉을 자체적으로 처리한다."""

    def ask_person(self, name: str, why: str, *, also: tuple[str, ...] = ()) -> None:
        """사람이 바로 치운 것으로 본다."""
        for each in (name, *also):
            self.put_away(each)

    def hand_over(self, arm: ArmPort, name: str, why: str, open_angle: float) -> bool:
        """받아 줄 사람이 없다. 흐름이 하던 대로 손을 벌린다."""
        return False

    def look(self) -> None:
        """항상 현재 자세를 읽을 수 있어 새로 볼 필요가 없다."""

    def take_identity_changes(self) -> set[str]:
        return set()
