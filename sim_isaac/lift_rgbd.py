"""측면 RGB-D의 박스 관측만으로 시험 들림과 동반 상승을 확인한다."""

from dataclasses import dataclass

import numpy as np

from cell_logic import Box
from perception import camera, to_world


@dataclass(frozen=True)
class SideBox:
    points: np.ndarray
    center: np.ndarray
    span: np.ndarray


def side_boxes(cam, depth, masks, target, travel_mm: float = 0.0) -> list[SideBox]:
    """집기 지점 주변의 박스 마스크를 벨트 좌표(mm)로 변환한다."""
    w, h = cam["res"]
    if depth.shape != (h, w) or masks.ndim != 3 or masks.shape[1:] != depth.shape:
        return []
    low = target.footprint().min(axis=0) - 35
    high = target.footprint().max(axis=0) + 35
    candidates = []
    for mask in masks:
        pts = to_world(cam, depth, mask)
        if len(pts) < 40 or len(pts) < mask.sum() / 2:
            continue
        middle = np.median(pts, axis=0)
        # 높이 차가 큰 구조물 검출은 집기 주변 비교에 넣지 않는다.
        if middle[2] > target.top + travel_mm + 50 or np.any((middle[:2] < low) | (middle[:2] > high)):
            continue
        lo, hi = np.percentile(pts, [5, 95], axis=0)
        candidates.append((mask, SideBox(pts, middle, hi - lo)))
    kept = []
    for mask, box in sorted(candidates, key=lambda row: (-len(row[1].points), tuple(row[1].center), tuple(row[1].span))):
        # 같은 면을 거의 그대로 다시 분할한 중복 검출은 한 상자로 관측한다.
        if any(np.count_nonzero(mask & prior) >= 0.85 * np.count_nonzero(mask | prior) for prior, _ in kept):
            continue
        kept.append((mask, box))
    return [box for _, box in kept]


def check_lift(before, after, target, travel_mm: float, *, neighbor_expected: bool = False) -> dict:
    """관측 대응이 모호하면 운반을 보류한다. 시뮬레이터 물체 ID와 자세는 쓰지 않는다."""
    uncertain = {"result": "uncertain"}
    if not before or len(before) != len(after) or (neighbor_expected and len(before) < 2):
        return uncertain | {"reason": "missing_or_merged_side_detection"}

    candidates = []
    for old in before:
        pairs = []
        for j, new in enumerate(after):
            delta = new.center - old.center
            if (np.linalg.norm(delta[:2]) <= 12 and -8 <= delta[2] <= travel_mm + 10
                    and np.all(np.abs(old.span - new.span) <= 10)):
                pairs.append((j, float(delta[2])))
        candidates.append(pairs)
    if any(len(pairs) != 1 for pairs in candidates) or len({pairs[0][0] for pairs in candidates}) != len(before):
        return uncertain | {"reason": "ambiguous_side_track"}

    rises = [round(pairs[0][1], 2) for pairs in candidates]
    if sum(z > 10 for z in rises) >= 2:
        return {"result": "double", "observed_rises_mm": rises}

    targets = []
    half = np.asarray(target.size) / 2 + 5
    for i, box in enumerate(before):
        local = (box.points - target.center) @ target.rot
        if np.mean(np.all(np.abs(local) <= half, axis=1)) >= 0.65:
            targets.append(i)
    if len(targets) != 1:
        return uncertain | {"reason": "missing_or_merged_target", "observed_rises_mm": rises}
    target_index = targets[0]
    rise = rises[target_index]
    others = [z for i, z in enumerate(rises) if i != target_index]
    if any(z > 10 for z in others):
        result = "other_lift"
    elif rise > 15:
        result = "single"
    elif abs(rise) <= 8:
        result = "no_lift"
    else:
        return uncertain | {"reason": "uncertain_target_rise", "rise_mm": rise}
    return {"result": result, "rise_mm": rise, "other_rises_mm": others}


def verify_lift_log(cfg, folder, events, *, reverse: bool = False) -> None:
    """측면 관측을 저장한 실행에서 들림과 중단의 판단을 다시 계산한다."""
    cam = camera(cfg, "support")
    frame = None
    for event in events:
        if event["kind"] == "관측 판단":
            frame = event["frame"]
        if event["kind"] != "측면 들림 확인":
            continue
        if frame is None:
            raise ValueError("측면 들림 확인에 대응하는 관측 순번이 없습니다.")
        observations = []
        for phase in ("before", event["phase"]):
            with np.load(folder / f"step_{frame:02d}_{phase}.npz", allow_pickle=False) as capture:
                target = Box(event["box"], -1, capture["center"], capture["rotation"], tuple(capture["size"]))
                masks = capture["masks"][::-1] if reverse else capture["masks"]
                travel = float(capture["travel_mm"])
                observations.append(side_boxes(cam, capture["depth_mm"], masks, target, travel))
        result = check_lift(*observations, target, travel, neighbor_expected=event["neighbor_expected"])
        fields = ("result", "reason", "rise_mm", "observed_rises_mm", "other_rises_mm")
        recorded = {key: event[key] for key in fields if key in event}
        for evidence in (recorded, result):
            for key in ("observed_rises_mm", "other_rises_mm"):
                if key in evidence:
                    evidence[key] = sorted(evidence[key])
        if recorded != result:
            raise ValueError(f"{frame}번 {event['phase']} 측면 들림 확인의 재생이 다릅니다. {result}")
