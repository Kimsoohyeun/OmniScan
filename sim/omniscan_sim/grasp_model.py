"""집을 때 손가락이 내려갈 자리의 크기. 인지와 밀기 정책이 같은 값을 쓴다.

두 손가락의 자리는 박스 옆면에 붙은 직사각형이다. `reach`는 박스 옆면에서 바깥으로의 길이,
`width`는 옆면을 따라가는 폭이다. 고정 손가락에 납작 푸셔를 붙이면 그쪽 자리만 넓어진다.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config


@dataclass(frozen=True)
class FingerSlots:
    fixed_reach: float
    fixed_width: float
    jaw_reach: float
    jaw_width: float

    @property
    def symmetric(self) -> bool:
        """두 손가락의 자리가 같은가. 같으면 180도 뒤집어 잡아도 필요한 틈이 같다."""
        return self.fixed_reach == self.jaw_reach and self.fixed_width == self.jaw_width

    @classmethod
    def from_config(cls, cfg: Config) -> "FingerSlots":
        grasp = cfg.grasp
        default_reach = float(grasp.finger_clearance) + float(grasp.finger_thickness)
        width = float(grasp.finger_width)
        fixed_reach = float(grasp.get("finger_reach") or default_reach)
        fixed_width = width
        pusher = cfg.get("pusher")
        if pusher and float(pusher.plate_width) > 0.0:
            fixed_reach += float(pusher.plate_thickness)
            fixed_width = max(width, float(pusher.plate_width) + float(pusher.slot_margin))
        return cls(
            fixed_reach=fixed_reach,
            fixed_width=fixed_width,
            jaw_reach=float(grasp.get("jaw_reach") or default_reach),
            jaw_width=float(grasp.get("jaw_width") or width),
        )

    def rects(self, center, axis, width: float, flip: float):
        """박스 중심·집는 방향·집는 폭에서 두 손가락 자리의 (중심, 반치수)를 낸다.

        `flip`이 +1이면 고정 손가락이 `axis`의 반대쪽에, -1이면 `axis` 쪽에 놓인다.
        """
        fixed = (center - flip * axis * (width / 2.0 + self.fixed_reach / 2.0), (self.fixed_reach / 2.0, self.fixed_width / 2.0))
        jaw = (center + flip * axis * (width / 2.0 + self.jaw_reach / 2.0), (self.jaw_reach / 2.0, self.jaw_width / 2.0))
        return fixed, jaw
