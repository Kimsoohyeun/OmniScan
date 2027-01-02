"""모의 셀을 실물 장치처럼 보이게 감싼다. 정답 접근을 막고 깊이 카메라의 오차를 넣는다. 시험과 채점에만 쓴다."""

from __future__ import annotations

import numpy as np

from perception import astra_noise

_DEVICE_METHODS = frozenset({
    "has_camera", "shoot", "camera_model", "tick", "wait",
    "belt_run", "belt_stop", "turn_to", "add_fixed_camera", "belt_slope", "close",
})
_DEVICE_ATTRS = frozenset({
    "arms", "ticks", "recorder", "movies", "jobs", "parking_yaw", "turn_angle",
})


class BlindDevice:
    """정답 접근(box, pile, confirm, meta, track_bodies, 순간 이동 등)을 막는 장치 감싸기.

    위 카메라의 깊이에는 Astra S를 흉내 낸 잡음과, 보정이 어긋난 만큼의 높이 치우침(height_bias_mm)을 넣는다.
    """

    def __init__(self, device, rng: np.random.Generator | None = None, *, depth_noise: bool = True,
                 height_bias_mm: float = 0.0) -> None:
        for name, value in dict(_raw=device, _rng=rng or np.random.default_rng(0), _noise=depth_noise,
                                _bias=height_bias_mm).items():
            object.__setattr__(self, name, value)

    def __getattr__(self, name: str):
        if name in _DEVICE_METHODS or name in _DEVICE_ATTRS:
            return getattr(object.__getattribute__(self, "_raw"), name)
        raise PermissionError(f"정답을 숨긴 셀에서 장치의 '{name}' 접근은 금지되어 있습니다.")

    def __setattr__(self, name: str, value) -> None:
        if name in ("recorder", "movies", "jobs", "turn_angle"):
            setattr(object.__getattribute__(self, "_raw"), name, value)
            return
        raise PermissionError(f"정답을 숨긴 셀에서 장치의 '{name}' 수정은 금지되어 있습니다.")

    def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
        shot = dict(self._raw.shoot(cam, depth=depth, segment=segment, subframes=subframes, res=res))
        if cam == "top" and depth:
            mm = np.where(np.isfinite(shot["depth"]) & (shot["depth"] > 0), shot["depth"] * 1000.0, 0.0).astype(np.float32)
            mm[mm > 0] -= self._bias  # 위에서 내려다보므로 가깝게 재면 그만큼 높게 보인다.
            shot["depth"] = (astra_noise(mm, self._rng, float(self._raw.cfg.get("depth_sigma_scale", 1.0)))
                             if self._noise else mm) / 1000.0
        return shot


def shuffled_box_masks(rng: np.random.Generator):
    """모의 셀의 분할 영상에서 상자 마스크만 이름 없이 추출해 순서를 섞어 돌려준다."""

    def segment(shot: dict) -> list[np.ndarray]:
        ids, labels = shot["seg"]
        masks = [ids == k for k, v in labels.items() if "/Boxes/" in str(v)]
        masks = [m for m in masks if np.count_nonzero(m) >= 15]
        if not masks:
            return []
        order = rng.permutation(len(masks))
        return [masks[int(i)] for i in order]

    return segment
