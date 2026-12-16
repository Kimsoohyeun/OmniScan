"""인지 오차의 흉내: 정답으로 만든 인지 결과에, 실제 분할 모델이 내는 것과 같은 종류의 오차를 씌운다.

`interfaces.py`만 쓴다. 어떤 `Perception`이든 감쌀 수 있다. 오차의 크기는 설정(`conveyor.perception_error`)에서 받는다.
기본값은 Isaac Sim 쪽 상부 RGB-D 인지 시험(`sim_isaac/README.md`의 "상부 RGB-D 인지")에서 잰 값이다.
그 값은 렌더 영상으로 잰 것이라 실제 카메라의 오차는 더 클 수 있다. 그래서 배수(`scale`)를 두고 키워 가며 본다.

씌우는 오차
  못 찾음         박스가 결과에서 빠진다. 뎁스에는 그대로 보이므로 높이 지도의 점은 남고 "박스가 아닌 것"이 된다.
                 같은 박스를 한동안(`miss_hold`) 이어서 못 찾는다(연속한 장면은 비슷하게 보이므로).
  잘못 찾음       박스 옆에 없는 박스가 하나 더 보인다(한 박스를 둘로 나눠 본 경우). 번호는 음수다.
  위치·방향       볼 때마다 조금씩 다르게 잰다(정규분포).
  크기(종류)      크기가 비슷한 다른 종류로 잘못 안다. 윗면의 높이는 뎁스로 재므로 그대로다. 박스마다 한 번 정해진다.
  층              다른 박스 위에 얹힌 박스를 벨트에 놓인 것으로 안다(더미 전체 높이의 박스 하나로 본다). 박스마다 한 번 정해진다.

박스의 번호(id)는 정답 그대로다. 실제로는 상류 스캐너부터 박스를 따라가며 번호를 이어 붙여야 하고, 그 오차는 여기에 없다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .config import Config
from .interfaces import BoxObservation, HeightMap, Observation, Perception

PERMS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))  # 놓인 자세(어느 변이 위를 향하는가)에 따른 (길이, 폭, 높이)의 순서
RAISED = 0.008  # 박스 바닥이 벨트에서 이보다 높으면 다른 박스 위에 얹힌 것이다


@dataclass(frozen=True)
class ErrorParams:
    miss_rate: float = 0.0  # 한 박스를 못 찾을 확률(`miss_hold`마다 새로 정한다)
    miss_hold: float = 1.0  # 못 찾는 상태가 이어지는 시간(초)
    false_rate: float = 0.0  # 박스 하나당 없는 박스가 하나 더 보일 확률(`miss_hold`마다 새로 정한다)
    position_sigma: float = 0.0  # 위치 오차의 표준편차(m, 축마다)
    yaw_sigma: float = 0.0  # 방향 오차의 표준편차(rad)
    size_error_rate: float = 0.0  # 크기가 비슷한 종류가 있는 박스를 그 종류로 잘못 알 확률
    size_confusion: float = 0.010  # 모든 변의 차이가 이 안인 종류끼리 헷갈린다(m)
    layer_error_rate: float = 0.0  # 얹힌 박스를 벨트에 놓인 것으로 알 확률

    @classmethod
    def from_config(cls, cfg: Config) -> "ErrorParams | None":
        """설정에서 읽는다. 오차를 쓰지 않으면(`scale`이 0이거나 설정이 없으면) None."""
        block = (cfg.get("conveyor") or {}).get("perception_error")
        if not block:
            return None
        scale = float(block.get("scale") or 0.0)
        if scale <= 0.0:
            return None

        def rate(name: str) -> float:
            return min(0.95, scale * float(block.get(name) or 0.0))

        return cls(
            miss_rate=rate("miss_rate"),
            miss_hold=float(block.get("miss_hold") or 1.0),
            false_rate=rate("false_rate"),
            position_sigma=scale * float(block.get("position_sigma") or 0.0),
            yaw_sigma=scale * math.radians(float(block.get("yaw_sigma") or 0.0)),
            size_error_rate=rate("size_error_rate"),
            size_confusion=float(block.get("size_confusion") or 0.010),
            layer_error_rate=rate("layer_error_rate"),
        )


def confused_size(size, types, within: float, pick: float) -> tuple[float, float, float] | None:
    """본 크기 (길이, 폭, 높이)를 크기가 비슷한 다른 종류의 것으로 바꾼다. 놓인 자세는 그대로 둔다.

    `types`는 종류별 (길이, 폭, 높이)이고, `pick`(0~1)으로 비슷한 종류 가운데 하나를 고른다.
    표에 없는 크기이거나 비슷한 종류가 없으면 None.
    """
    for spec in types:
        for perm in PERMS:
            if all(abs(spec[perm[k]] - size[k]) < 5e-4 for k in range(3)):
                near = [o for o in types if o != spec and max(abs(a - b) for a, b in zip(o, spec)) <= within + 1e-9]
                if not near:
                    return None
                other = near[min(len(near) - 1, int(pick * len(near)))]
                return tuple(float(other[perm[k]]) for k in range(3))
    return None


class NoisyPerception(Perception):
    """다른 `Perception`의 결과에 오차를 씌운다. 같은 시드는 같은 오차를 낸다."""

    def __init__(self, inner: Perception, params: ErrorParams, seed: int = 0, types=()):
        self.inner, self.params = inner, params
        self.seed = int(seed)
        self.types = [tuple(float(v) for v in size) for size in types]
        self._rng = np.random.default_rng([9003, self.seed])
        self._fates: dict[int, tuple[bool, bool, float]] = {}
        self.counts = {"seen": 0, "missed": 0, "false": 0, "size": 0, "layer": 0}  # 씌운 오차의 수(확인용)

    def _fate(self, box_id: int) -> tuple[bool, bool, float]:
        """박스마다 한 번 정해지는 것: (크기를 잘못 아는가, 층을 잘못 아는가, 어느 종류로 잘못 아는가)."""
        fate = self._fates.get(box_id)
        if fate is None:
            draws = np.random.default_rng([9004, self.seed, int(box_id)]).random(3)
            fate = (bool(draws[0] < self.params.size_error_rate), bool(draws[1] < self.params.layer_error_rate), float(draws[2]))
            self._fates[box_id] = fate
        return fate

    def _window_draws(self, box_id: int, stamp: float) -> np.ndarray:
        """`miss_hold` 동안 같은 값이 나오는 난수(못 찾음, 잘못 찾음, 잘못 찾은 자리의 방향)."""
        window = int(stamp // self.params.miss_hold)
        return np.random.default_rng([9005, self.seed, int(box_id), window]).random(3)

    def _distort(self, box: BoxObservation) -> BoxObservation:
        p = self.params
        wrong_size, wrong_layer, pick = self._fate(box.id)
        size, top = box.size, box.top_height
        if wrong_size:
            other = confused_size(size, self.types, p.size_confusion, pick)
            if other is not None:
                size = other
                self.counts["size"] += 1
        if wrong_layer and top - size[2] > RAISED:
            size = (size[0], size[1], float(top))  # 벨트에서 윗면까지가 박스 하나라고 본다
            self.counts["layer"] += 1
        dx, dy, dz = (self._rng.normal(0.0, p.position_sigma, 3) if p.position_sigma > 0 else (0.0, 0.0, 0.0))
        turn = float(self._rng.normal(0.0, p.yaw_sigma)) if p.yaw_sigma > 0 else 0.0
        top += float(dz)
        grasp_width = box.grasp_width
        if box.grasp_yaw is not None and grasp_width is not None and size != box.size:
            # 집는 폭도 잘못 안 크기에서 나온다. 집는 방향이 길이 쪽인지 폭 쪽인지는 그대로다.
            along_length = abs(math.remainder(box.grasp_yaw - box.yaw, math.pi)) < math.pi / 4.0
            grasp_width = size[0] if along_length else size[1]
        return replace(
            box,
            position=(box.position[0] + float(dx), box.position[1] + float(dy), top - size[2] / 2.0),
            yaw=box.yaw + turn,
            size=size,
            grasp_yaw=None if box.grasp_yaw is None else box.grasp_yaw + turn,
            grasp_width=grasp_width,
        )

    def observe(self) -> Observation:
        obs = self.inner.observe()
        p = self.params
        boxes, missed = [], []
        for box in obs.boxes:
            draws = self._window_draws(box.id, obs.stamp)
            self.counts["seen"] += 1
            if draws[0] < p.miss_rate:
                missed.append(box.id)
                self.counts["missed"] += 1
                continue
            seen = self._distort(box)
            boxes.append(seen)
            if draws[1] < p.false_rate:
                # 한 박스를 둘로 나눠 본 것: 길이 방향으로 반쯤 옮긴 자리에 같은 박스가 하나 더 보인다.
                shift = (1.0 if draws[2] < 0.5 else -1.0) * seen.size[0] / 2.0
                ghost = (seen.position[0] + shift * math.cos(seen.yaw), seen.position[1] + shift * math.sin(seen.yaw), seen.position[2])
                boxes.append(replace(seen, id=-1 - box.id, position=ghost))
                self.counts["false"] += 1
        heightmap = obs.heightmap
        if missed:
            owner = np.where(np.isin(heightmap.owner, missed), -1, heightmap.owner)
            heightmap = HeightMap(points=heightmap.points, owner=owner)
        return replace(obs, boxes=tuple(boxes), heightmap=heightmap)
