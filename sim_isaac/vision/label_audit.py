"""저장된 Stage 3 차이 마스크를 독립적인 RGB 검출·분할 결과와 비교한다."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .dataset import DEFAULT_ROOT, View, load_dataset, read_pixels

GDINO_MODEL = "IDEA-Research/grounding-dino-tiny"
GDINO_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
SAM2_MODEL = "facebook/sam2.1-hiera-tiny"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
DEFAULT_PROMPT = "cardboard box."
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25
MAX_BOX_AREA_FRACTION = 0.25
CENTER_X_RANGE = (0.30, 0.70)
CENTER_Y_RANGE = (0.25, 0.75)
DEFAULT_REVIEW_THRESHOLD = 0.80
GT_BOUND_THRESHOLD = 0.70
WARMUP_VIEWS = 3


@dataclass(frozen=True)
class Prediction:
    bbox: tuple[float, float, float, float]
    detection_score: float
    mask: np.ndarray
    predicted_iou: float | None = None


@dataclass(frozen=True)
class AuditRecord:
    trial_id: str
    image: str
    diff_mask: str
    angle: float
    mask_kind: str
    iou_diff_gt: float
    iou_sam_diff: float | None
    gt_iou_lower_bound: float | None
    bbox: tuple[float, float, float, float] | None = None
    detection_score: float | None = None
    inference_ms: float | None = None


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """0이 아닌 픽셀을 전경으로 본다. 빈 마스크끼리는 일치한다."""
    first, second = np.asarray(mask_a, dtype=bool), np.asarray(mask_b, dtype=bool)
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("두 마스크는 크기가 같은 2차원 배열이어야 합니다.")
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 1.0


def _check_unit_interval(value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"0 이상 1 이하의 값이 필요합니다. 입력값 {value}")


def gt_iou_lower_bound(iou_sam_diff: float, iou_diff_gt: float) -> float:
    """Jaccard 거리 삼각부등식에서 얻은 SAM–GT IoU 하한이다."""
    _check_unit_interval(iou_sam_diff)
    _check_unit_interval(iou_diff_gt)
    return max(0.0, iou_sam_diff + iou_diff_gt - 1.0)


def audit_view_result(
    trial_id: str,
    mask_kind: str,
    view: View,
    diff_mask: np.ndarray,
    sam_mask: np.ndarray | None,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    detection_score: float | None = None,
    inference_ms: float | None = None,
) -> AuditRecord:
    if mask_kind not in {"color", "depth"}:
        raise ValueError(f"지원하지 않는 마스크 종류입니다. {mask_kind}")
    diff_gt = view.iou_color if mask_kind == "color" else view.iou_depth
    _check_unit_interval(diff_gt)
    sam_diff = mask_iou(sam_mask, diff_mask) if sam_mask is not None else None
    bound = gt_iou_lower_bound(sam_diff, diff_gt) if sam_diff is not None else None
    return AuditRecord(trial_id, view.image.name, view.mask.name, view.angle, mask_kind,
                       diff_gt, sam_diff, bound, bbox, detection_score, inference_ms)


def _distribution(values: list[float]) -> dict:
    if not values:
        return dict(mean=None, median=None, p10=None, min=None, max=None)
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p10=float(np.percentile(values, 10)), min=min(values), max=max(values))


def _aggregate(rows: list[dict]) -> dict:
    ious = [row["iou_sam_diff"] for row in rows if row["status"] != "no_detection"]
    bounds = [row["gt_iou_lower_bound"] for row in rows if row["status"] != "no_detection"]
    count = len(rows)
    review_count = sum(row["status"] != "pass" for row in rows)
    return {
        "views": count,
        "detections": len(ious),
        "no_detection": count - len(ious),
        "low_iou": sum(row["status"] == "low_iou" for row in rows),
        "detection_rate": len(ious) / count if count else None,
        "review_count": review_count,
        "review_rate": review_count / count if count else None,
        "iou_sam_diff": _distribution(ious),
        "gt_iou_lower_bound": {
            "mean": float(np.mean(bounds)) if bounds else None,
            "median": float(np.median(bounds)) if bounds else None,
            "ge_0_70_rate": sum(value >= GT_BOUND_THRESHOLD for value in bounds) / len(bounds)
            if bounds else None,
        },
    }


def summarize_audit(records: Iterable[AuditRecord], threshold: float = DEFAULT_REVIEW_THRESHOLD) -> dict:
    """IoU 통계는 검출된 시점, 검출률과 사람 확인 비율은 전체 시점을 분모로 삼는다."""
    _check_unit_interval(threshold)
    rows, review_queue = [], []
    by_mask_kind = {"color": [], "depth": []}
    by_trial = defaultdict(list)
    for record in records:
        if record.iou_sam_diff is None:
            status = "no_detection"
        elif record.iou_sam_diff < threshold:
            status = "low_iou"
        else:
            status = "pass"
        row = {**asdict(record), "status": status}
        rows.append(row)
        by_mask_kind[record.mask_kind].append(row)
        by_trial[record.trial_id].append(row)
        if status != "pass":
            review_queue.append(row)
    return {
        "threshold": threshold,
        "overall": _aggregate(rows),
        "by_mask_kind": {key: _aggregate(group) for key, group in by_mask_kind.items()},
        "by_trial": {key: _aggregate(group) for key, group in sorted(by_trial.items())},
        "records": rows,
        "review_queue": review_queue,
    }


def select_box(
    boxes: np.ndarray, scores: np.ndarray, shape: tuple[int, int]
) -> tuple[tuple[float, float, float, float], float] | None:
    """고정 턴테이블 구도에 맞는 검출 중 최고 점수 박스를 고른다."""
    height, width = shape
    clipped = boxes.clip(0, [width, height, width, height])
    max_area = MAX_BOX_AREA_FRACTION * height * width
    for index in np.argsort(-scores, kind="stable"):
        left, top, right, bottom = map(float, clipped[index])
        area = (right - left) * (bottom - top)
        center_x = (left + right) / (2 * width)
        center_y = (top + bottom) / (2 * height)
        if (right > left and bottom > top and area <= max_area
                and CENTER_X_RANGE[0] <= center_x <= CENTER_X_RANGE[1]
                and CENTER_Y_RANGE[0] <= center_y <= CENTER_Y_RANGE[1]):
            return (left, top, right, bottom), float(scores[index])
    return None


class GdinoSam2Auditor:
    """RGB에서 Grounding DINO가 고른 박스 하나로만 SAM 2에 프롬프트를 준다."""

    def __init__(
        self, *, device: str = "cuda", prompt: str = DEFAULT_PROMPT, local_files_only: bool = False
    ):
        import torch
        import transformers
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        self.torch = torch
        self.transformers_version = transformers.__version__
        self.device = torch.device(device)
        self.prompt = prompt.strip().lower()
        if not self.prompt:
            raise ValueError("검출 프롬프트를 입력해야 합니다.")
        if not self.prompt.endswith("."):
            self.prompt += "."
        grounding = dict(revision=GDINO_REVISION, local_files_only=local_files_only)
        segmenter = dict(revision=SAM2_REVISION, local_files_only=local_files_only)
        self.detector_processor = AutoProcessor.from_pretrained(GDINO_MODEL, **grounding)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            GDINO_MODEL, use_safetensors=True, disable_custom_kernels=True, **grounding
        ).to(self.device).eval()
        self.mask_processor = Sam2Processor.from_pretrained(SAM2_MODEL, **segmenter)
        self.segmenter = Sam2Model.from_pretrained(
            SAM2_MODEL, use_safetensors=True, **segmenter
        ).to(self.device).eval()

    def detect(self, rgb: np.ndarray) -> tuple[tuple[float, float, float, float], float] | None:
        with self.torch.inference_mode():
            inputs = self.detector_processor(images=rgb, text=self.prompt, return_tensors="pt")
            inputs = inputs.to(self.device)
            candidates = self.detector_processor.post_process_grounded_object_detection(
                self.detector(**inputs), inputs.input_ids, threshold=BOX_THRESHOLD,
                text_threshold=TEXT_THRESHOLD, target_sizes=[rgb.shape[:2]],
            )[0]
        return select_box(candidates["boxes"].cpu().numpy(), candidates["scores"].cpu().numpy(),
                          rgb.shape[:2])

    def predict(self, rgb: np.ndarray) -> Prediction | None:
        detection = self.detect(rgb)
        if detection is None:
            return None
        bbox, score = detection
        with self.torch.inference_mode():
            inputs = self.mask_processor(images=rgb, input_boxes=[[list(bbox)]], return_tensors="pt")
            outputs = self.segmenter(**inputs.to(self.device), multimask_output=True)
            scores = outputs.iou_scores[0, 0]
            best_index = scores.argmax().item()
            best_mask = outputs.pred_masks[:, :, best_index:best_index + 1]
            masks = self.mask_processor.post_process_masks(best_mask, inputs["original_sizes"])
            mask = masks[0][0, 0].cpu().numpy().astype(bool, copy=False)
            predicted_iou = float(scores[best_index].item())
        return Prediction(bbox, score, mask, predicted_iou)


def _write_json(path: Path, payload: dict | list) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Stage 3 저장 데이터 루트")
    parser.add_argument("--output", type=Path, required=True, help="JSON 보고서 저장 폴더")
    parser.add_argument("--device", default="cuda", help="PyTorch 장치 이름")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Grounding DINO 검출 문구")
    parser.add_argument("--threshold", type=float, default=DEFAULT_REVIEW_THRESHOLD,
                        help="사람 확인 목록에 포함하는 IoU 기준")
    parser.add_argument("--local-files-only", action="store_true", help="캐시된 가중치만 사용")
    parser.add_argument("--save-masks", action="store_true", help="오버레이용 SAM 2 마스크 PNG 저장")
    args = parser.parse_args()
    _check_unit_interval(args.threshold)

    dataset = load_dataset(args.root)
    if not dataset.trials:
        parser.error("검산에 사용할 Stage 3 trial이 없습니다.")
    auditor = GdinoSam2Auditor(device=args.device, prompt=args.prompt,
                              local_files_only=args.local_files_only)
    torch = auditor.torch
    cuda = auditor.device.type == "cuda"
    first_view = dataset.trials[0].views[0]
    first_rgb, _ = read_pixels(first_view.image, first_view.mask)
    for _ in range(WARMUP_VIEWS):
        auditor.predict(first_rgb)
    if cuda:
        torch.cuda.synchronize(auditor.device)
        torch.cuda.reset_peak_memory_stats(auditor.device)

    records = []
    for index, trial in enumerate(dataset.trials, 1):
        for view in trial.views:
            rgb, diff = read_pixels(view.image, view.mask)
            start = perf_counter()
            prediction = auditor.predict(rgb)
            if cuda:
                torch.cuda.synchronize(auditor.device)
            elapsed_ms = (perf_counter() - start) * 1000
            records.append(audit_view_result(
                trial.trial_id, trial.mask_kind, view, diff,
                prediction.mask if prediction else None,
                bbox=prediction.bbox if prediction else None,
                detection_score=prediction.detection_score if prediction else None,
                inference_ms=elapsed_ms,
            ))
            if args.save_masks and prediction is not None:
                from PIL import Image

                path = args.output / "sam_masks" / trial.trial_id / f"{view.image.stem}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prediction.mask).save(path)
        print(f"검산 {index}/{len(dataset.trials)} trial · {len(records)}장", flush=True)

    report = summarize_audit(records, args.threshold)
    times = [record.inference_ms for record in records]
    report.update({
        "dataset": {"trials": len(dataset.trials), "views": len(records),
                    "excluded": dataset.excluded, "duplicate_trials": dataset.duplicates},
        "grounding_dino": {"repo": GDINO_MODEL, "revision": GDINO_REVISION, "prompt": auditor.prompt,
                           "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD,
                           "max_box_area_fraction": MAX_BOX_AREA_FRACTION,
                           "center_x_range": CENTER_X_RANGE, "center_y_range": CENTER_Y_RANGE},
        "sam2": {"repo": SAM2_MODEL, "revision": SAM2_REVISION},
        "runtime": {
            "device": str(auditor.device),
            "gpu": torch.cuda.get_device_name(auditor.device) if cuda else None,
            "cuda": torch.version.cuda if cuda else None,
            "torch": torch.__version__,
            "transformers": auditor.transformers_version,
            "torch_cpu_threads": torch.get_num_threads(),
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(auditor.device) / 2**20
            if cuda else None,
            "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(auditor.device) / 2**20
            if cuda else None,
            "warmup_views": WARMUP_VIEWS,
            "inference_ms": {"mean": float(np.mean(times)), "p50": float(np.median(times)),
                             "p95": float(np.percentile(times, 95))},
        },
    })
    args.output.mkdir(parents=True, exist_ok=True)
    _write_json(args.output / "audit.json", report)
    _write_json(args.output / "review_queue.json", report["review_queue"])


if __name__ == "__main__":
    main()
