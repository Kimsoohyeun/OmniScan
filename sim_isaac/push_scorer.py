"""Arm 1 밀기 후보에 점수를 매기는 작은 학습 모델 (Stage 1).

규칙(cell_logic.pushes, Stage1Planning.push_options)이 안전하다고 거른 밀기 후보에만 순위를 매긴다. 모델이 틀려도
위에 얹힌 박스, 팔 도달 범위, 푸셔 뒤쪽 손가락 같은 규칙 검사를 통과한 밀기만 고른다.

학습 데이터는 push_learn.py가 만든다. 한 상태의 밀기 후보마다 '그 밀기를 하고 기존 규칙으로 끝까지 갔을 때
줄 세운 박스 수 - 사람이 치운 박스 수'를 기록한다 (한 단계 정책 개선, 롤아웃 기반).
입력은 박스 배치에서 계산한 특징 몇 개라 카메라 영상을 직접 보지 않는다. 장비가 바뀌어도 같은 박스 관측이면 쓸 수 있다.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from cell_logic import Box, Push, _sep_axis_overlap, moved

FEATURES = (
    "gain", "distance", "dir_x", "dir_y", "length", "width", "layer0", "x_rel", "y_rel",
    "gap_before", "gap_after", "touch_before", "touch_after", "free_before", "free_after",
    "todo", "lined", "edge_after",
)
GAP_CAP = 60.0  # 이보다 넓은 틈은 같게 본다
FREE_GAP = 30.0  # 이웃과 이만큼 떨어지면 손가락이 들어갈 여유가 있는 박스로 센다
TOUCH_GAP = 5.0  # 이보다 가까우면 붙은 이웃으로 센다


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def poly_gap(p: np.ndarray, q: np.ndarray) -> float:
    """볼록 사각형 두 개 사이의 수평 거리 (mm). 겹치면 0."""
    if _sep_axis_overlap(p, q):
        return 0.0
    best = math.inf
    for s, t in ((p, q), (q, p)):
        for v in s:
            for i in range(len(t)):
                best = min(best, _seg_dist(v, t[i], t[(i + 1) % len(t)]))
    return best


def _gaps(boxes: list[Box], layer_top: float) -> dict[str, tuple[float, int]]:
    """박스마다 (가장 가까운 이웃까지 틈, 붙은 이웃 수). 바닥 층 박스끼리만 본다 (위층 박스는 손가락 높이 위에 있다)."""
    low = [b for b in boxes if b.bottom < layer_top]
    out = {}
    for b in boxes:
        fp = b.footprint()
        ds = [poly_gap(fp, o.footprint()) for o in low if o.id != b.id]
        out[b.id] = (min([GAP_CAP, *ds]), sum(d < TOUCH_GAP for d in ds))
    return out


def features(planner, boxes: list[Box], todo: list[Box], p: Push) -> np.ndarray:
    """밀기 후보 하나의 특징 (FEATURES 순서)."""
    z0 = planner.z0
    layer_top = z0 + 5.0
    todo_ids = {b.id for b in todo}
    by_id = {b.id: b for b in boxes}
    b = by_id[p.box_id]
    after_box = moved(b, p.direction * p.distance)
    after = [after_box if o.id == b.id else o for o in boxes]
    g0, g1 = _gaps(boxes, layer_top), _gaps(after, layer_top)
    n_todo = max(1, len(todo))
    free0 = sum(g0[i][0] >= FREE_GAP for i in todo_ids) / n_todo
    free1 = sum(g1[i][0] >= FREE_GAP for i in todo_ids) / n_todo
    belt = planner.cfg["belt"]
    half_w = belt["width"] / 2
    edge = half_w - float(np.abs(after_box.footprint()[:, 1]).max())
    length, width, _ = b.dims
    return np.array([
        float(p.gain), p.distance / 45.0, float(p.direction[0]), float(p.direction[1]),
        length / 150.0, width / 40.0, float(b.bottom < layer_top),
        (b.center[0] - planner.belt_start) / belt["length"], b.center[1] / half_w,
        g0[b.id][0] / GAP_CAP, g1[b.id][0] / GAP_CAP, g0[b.id][1] / 3.0, g1[b.id][1] / 3.0,
        free0, free1, len(todo) / 7.0, (len(boxes) - len(todo)) / 7.0, edge / half_w,
    ], np.float32)


class PushScorer:
    """push_learn.py가 저장한 모델 (torch state_dict + 특징 평균·표준편차)."""

    def __init__(self, path: str | Path):
        import torch

        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        if tuple(blob["features"]) != FEATURES:
            raise ValueError(f"모델의 특징 목록이 코드와 다릅니다: {path}")
        self.mean = np.asarray(blob["mean"], np.float32)
        self.std = np.asarray(blob["std"], np.float32)
        self.net = make_net(len(FEATURES), blob.get("hidden", 64))
        self.net.load_state_dict(blob["state"])
        self.net.eval()
        self.path = str(path)

    def score(self, planner, boxes: list[Box], todo: list[Box], cands: list[Push]) -> np.ndarray:
        import torch

        x = np.stack([features(planner, boxes, todo, p) for p in cands])
        with torch.no_grad():
            return self.net(torch.from_numpy((x - self.mean) / self.std)).squeeze(-1).numpy()


def make_net(n_in: int, hidden: int = 64):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
