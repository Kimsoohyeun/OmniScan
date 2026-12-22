"""저장된 턴테이블 RGB를 Grounding DINO와 SAM 2로 라벨링한다."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .dataset import DEFAULT_ROOT, View, _pixel_hash, load_dataset, read_pixels
from .label_audit import (
    BOX_THRESHOLD, CENTER_X_RANGE, CENTER_Y_RANGE, DEFAULT_PROMPT, DEFAULT_REVIEW_THRESHOLD,
    GDINO_MODEL, GDINO_REVISION, MAX_BOX_AREA_FRACTION, SAM2_MODEL, SAM2_REVISION,
    TEXT_THRESHOLD, GdinoSam2Auditor, Prediction, _write_json, mask_iou,
)

CLOSE_FRACTION = 0.02
SESSION_AREA_RATIO = (0.4, 2.5)
MIN_SESSION_REFERENCE = 4


def _largest(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax()) if count > 1 else mask.astype(bool)


def postprocess(mask: np.ndarray, *, close: bool = True) -> np.ndarray:
    """가장 큰 성분의 내부 구멍을 채우고, 짧은 경계 파임을 닫는다."""
    mask = _largest(mask).astype(np.uint8)
    # 한 픽셀 바깥 테두리에서 배경을 채우면 영상 경계에 닿는 물체도 처리한다.
    padded = np.pad(mask, 1)
    cv2.floodFill(padded, None, (0, 0), 2, flags=4)
    filled = (padded[1:-1, 1:-1] != 2).astype(np.uint8)
    if close:
        radius = max(1, round(min(mask.shape) * CLOSE_FRACTION / 2))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel)
    return filled.astype(bool)


def _geometry_reason(mask: np.ndarray) -> str | None:
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return "empty_mask"
    height, width = mask.shape
    if (rows.min() == 0 or columns.min() == 0
            or rows.max() == height - 1 or columns.max() == width - 1):
        return "touches_frame"
    area = (rows.max() - rows.min() + 1) * (columns.max() - columns.min() + 1)
    center_x = (columns.min() + columns.max() + 1) / (2 * width)
    center_y = (rows.min() + rows.max() + 1) / (2 * height)
    if (area > MAX_BOX_AREA_FRACTION * height * width
            or not CENTER_X_RANGE[0] <= center_x <= CENTER_X_RANGE[1]
            or not CENTER_Y_RANGE[0] <= center_y <= CENTER_Y_RANGE[1]):
        return "outside_object_geometry"
    return None


def _mask_reason(mask: np.ndarray, reference_area: float | None) -> str | None:
    reason = _geometry_reason(mask)
    if reason is None and reference_area is not None:
        ratio = np.count_nonzero(mask) / reference_area
        if not SESSION_AREA_RATIO[0] <= ratio <= SESSION_AREA_RATIO[1]:
            return "session_area_outlier"
    return reason


def decide_label(sam: np.ndarray | None, diff: np.ndarray,
                 reference_area: float | None) -> tuple[str, str | None, np.ndarray | None]:
    reason = "no_detection" if sam is None else _mask_reason(sam, reference_area)
    if reason is not None:
        diff_reason = _mask_reason(diff, reference_area)
        if diff_reason is None:
            return "fallback", reason, diff
        return "excluded", f"{reason}+{diff_reason}", None
    if mask_iou(sam, diff) < DEFAULT_REVIEW_THRESHOLD:
        return "review", "diff_disagreement", sam
    return "auto", None, sam


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise OSError(f"마스크 저장에 실패했습니다. {path}")


def _label_trial(auditor: GdinoSam2Auditor, views: tuple[View, ...], trial_id: str,
                 output: Path, save_raw: bool) -> list[dict]:
    observations: list[tuple[View, Prediction | None, np.ndarray | None, np.ndarray]] = []
    usable_areas = []
    for view in views:
        rgb, diff = read_pixels(view.image, view.mask)
        prediction = auditor.predict(rgb)
        sam = postprocess(prediction.mask) if prediction is not None else None
        if sam is not None and _geometry_reason(sam) is None:
            usable_areas.append(np.count_nonzero(sam))
        observations.append((view, prediction, sam, diff))

    reference = float(np.median(usable_areas)) if len(usable_areas) >= MIN_SESSION_REFERENCE else None
    records = []
    for view, prediction, sam, diff in observations:
        status, reason, chosen = decide_label(sam, diff, reference)
        name = view.image.with_suffix(".png").name
        if chosen is not None:
            _save_mask(output / "masks" / trial_id / name, chosen)
        if save_raw and prediction is not None:
            _save_mask(output / "raw_masks" / trial_id / name, prediction.mask)
        records.append({
            "image": view.image.name, "angle": view.angle, "image_hash": view.image_hash,
            "diff_mask_hash": view.mask_hash, "status": status, "reason": reason,
            "mask_hash": _pixel_hash(chosen) if chosen is not None else None,
            "sam_diff_iou": mask_iou(sam, diff) if sam is not None else None,
            "sam_raw_diff_iou": mask_iou(prediction.mask, diff) if prediction is not None else None,
            "bbox": prediction.bbox if prediction is not None else None,
            "detection_score": prediction.detection_score if prediction is not None else None,
            "predicted_iou": prediction.predicted_iou if prediction is not None else None,
            "sam_area": np.count_nonzero(sam) if sam is not None else None,
            "diff_area": np.count_nonzero(diff), "session_reference_area": reference,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="턴테이블 자료가 있는 out 루트")
    parser.add_argument("--output", type=Path, required=True, help="원본과 별도로 만들 새 라벨 폴더")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--local-files-only", action="store_true", help="캐시된 가중치만 사용")
    parser.add_argument("--save-raw", action="store_true", help="후처리 전 SAM 2 마스크도 저장")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error("--output은 아직 존재하지 않는 새 폴더여야 합니다.")
    if args.threads < 1:
        parser.error("--threads는 1 이상이어야 합니다.")
    dataset = load_dataset(args.root)
    if not dataset.trials:
        parser.error("라벨링할 Stage 3 trial이 없습니다.")

    import torch

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    start = perf_counter()
    auditor = GdinoSam2Auditor(device=args.device, prompt=args.prompt,
                              local_files_only=args.local_files_only)
    cuda = auditor.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(auditor.device)
    model_load_seconds = perf_counter() - start
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".primary-labels-") as temporary:
        staging = Path(temporary) / "labels"
        staging.mkdir()
        sessions = {}
        for index, trial in enumerate(dataset.trials, 1):
            start = perf_counter()
            records = _label_trial(auditor, trial.views, trial.trial_id, staging, args.save_raw)
            sessions[trial.trial_id] = {
                "label": trial.label, "records": records, "seconds": perf_counter() - start,
            }
            print(f"라벨 {index}/{len(dataset.trials)} · {trial.trial_id}", flush=True)
        _write_json(staging / "labels.json", {
            "schema_version": 1,
            "source": {
                "grounding_dino": {"repo": GDINO_MODEL, "revision": GDINO_REVISION, "prompt": auditor.prompt,
                                   "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD},
                "sam2": {"repo": SAM2_MODEL, "revision": SAM2_REVISION},
                "postprocess": {"largest_component": True, "fill_holes": True,
                                "close_fraction": CLOSE_FRACTION},
                "review_iou_below": DEFAULT_REVIEW_THRESHOLD, "session_area_ratio": SESSION_AREA_RATIO,
                "min_session_reference": MIN_SESSION_REFERENCE,
                "max_box_area_fraction": MAX_BOX_AREA_FRACTION,
                "center_x_range": CENTER_X_RANGE, "center_y_range": CENTER_Y_RANGE,
            },
            "runtime": {
                "device": str(auditor.device), "model_load_seconds": model_load_seconds,
                "gpu": torch.cuda.get_device_name(auditor.device) if cuda else None,
                "peak_allocated_mib": torch.cuda.max_memory_allocated(auditor.device) / 2**20 if cuda else None,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(auditor.device) / 2**20 if cuda else None,
            },
            "counts": dict(Counter(row["status"] for session in sessions.values() for row in session["records"])),
            "sessions": sessions,
        })
        staging.rename(output)


if __name__ == "__main__":
    main()
