"""학습한 분할 모델을 셀이 바라는 모양(사진 -> 상자 마스크 목록)으로 감싼다. torch는 처음 쓸 때 불러온다."""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEVICES = ("auto", "cuda", "cpu")


class Segmenter:
    def __init__(self, weights: str | Path, device: str = "auto", score: float = 0.6) -> None:
        if device not in DEVICES:
            raise ValueError(f"segment.device는 {', '.join(DEVICES)} 가운데 하나로 적으세요.")
        self.weights, self.device, self.score = Path(weights), device, float(score)
        self._model = None

    def load(self) -> str:
        """가중치를 올리고 실제로 쓰는 장치 이름을 돌려준다. 팔을 움직이기 전에 불러 기다림과 오류를 미리 겪는다."""
        if self._model is None:
            import torch

            import seg_train

            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = seg_train.load_model(self.weights, device=self.device)
        return self.device

    def __call__(self, shot: dict) -> list[np.ndarray]:
        rgb = shot["rgb"]
        if not np.any(rgb):
            return []  # 카메라가 답하지 않아 까맣게 바꾼 사진
        self.load()
        import seg_train

        found = seg_train.predict(self._model, np.ascontiguousarray(rgb), score=self.score, device=self.device)
        return [np.asarray(f["mask"], bool) for f in found]
