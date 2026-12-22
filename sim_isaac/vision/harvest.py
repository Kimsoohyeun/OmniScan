"""바코드가 정상 판독된 스캔 사진을 학습 후보로 모은다.

이 모듈은 조건을 모두 만족한 사진만 저장하고 사유별 제외 수를 남긴다.
모델을 자동으로 학습하거나 교체하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from ..handling import FACES
from .dataset import Trial, View, _pixel_hash, read_pixels
from .extractors import is_monochrome, normalize_camera_mode

SCHEMA_VERSION = 1
HARVEST_LABELER = "harvest"
STATS_FILENAME = "stats.json"

EXCLUDE_REASONS: tuple[str, ...] = (
    "barcode_failed",
    "verdict_not_normal",
    "damaged",
    "non_color_camera",
    "invalid_mask",
)


def valid_ean13(code: str | None) -> bool:
    """EAN-13 13자리 형식과 체크 숫자가 맞는지 확인한다."""
    if not isinstance(code, str) or len(code) != 13 or not code.isdigit():
        return False
    digits = [int(ch) for ch in code]
    checksum = (10 - sum(v * (3 if i % 2 else 1) for i, v in enumerate(digits[:12])) % 10) % 10
    return digits[12] == checksum


def format_product_label(product: int | str) -> str:
    """상품 번호를 dataset.py의 클래스 라벨 형식으로 정규화한다."""
    if isinstance(product, int) and not isinstance(product, bool):
        if product < 0:
            raise ValueError(f"상품 번호는 0 이상이어야 합니다: {product}")
        return f"product:{product}"
    if isinstance(product, str) and product.strip():
        text = product.strip()
        if text.startswith(("product:", "code:")):
            return text
        if text.isdigit():
            return f"product:{int(text)}"
        return f"product:{text}"
    raise ValueError(f"상품 번호가 올바르지 않습니다: {product!r}")


def is_harvest_trial(trial: Trial) -> bool:
    """수집 폴더에서 읽은 학습 후보 trial인지 확인한다."""
    return trial.labeler == HARVEST_LABELER or trial.mask_kind == HARVEST_LABELER


@dataclass(frozen=True)
class HarvestOutcome:
    saved: bool
    reason: str | None = None
    sample_id: str | None = None
    record_path: Path | None = None


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    file = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _valid_mask(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.shape != image.shape[:2]:
        return None
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        return None
    inside = arr.astype(bool)
    if not inside.any():
        return None
    return inside


def _bbox(inside: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(inside)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


class BarcodeHarvester:
    """스캔 완료 상자의 사진을 조건 검사 뒤 저장하고 사유별 제외 수를 집계한다."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self._stats = self._load_stats()

    def _stats_path(self) -> Path:
        return self.root / STATS_FILENAME

    def _load_stats(self) -> dict:
        path = self._stats_path()
        if not path.is_file():
            return {"version": SCHEMA_VERSION, "saved": 0, "excluded": dict.fromkeys(EXCLUDE_REASONS, 0)}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != SCHEMA_VERSION:
            raise ValueError(f"지원하지 않는 수집 통계 버전입니다: {data.get('version')!r}")
        excluded = dict.fromkeys(EXCLUDE_REASONS, 0)
        for key, value in data.get("excluded", {}).items():
            excluded[key] = int(value)
        return {"version": SCHEMA_VERSION, "saved": int(data.get("saved", 0)), "excluded": excluded}

    def _save_stats(self) -> None:
        _atomic_json(self._stats_path(), self._stats)

    @property
    def saved_count(self) -> int:
        return int(self._stats["saved"])

    @property
    def excluded_counts(self) -> dict[str, int]:
        return dict(self._stats["excluded"])

    def _record_excluded(self, reason: str) -> HarvestOutcome:
        self._stats["excluded"][reason] = self._stats["excluded"].get(reason, 0) + 1
        self._save_stats()
        return HarvestOutcome(saved=False, reason=reason)

    def collect(
        self,
        *,
        image: np.ndarray,
        mask: np.ndarray | None,
        product: int | str,
        barcode: str | None,
        verdict: str,
        damaged: bool,
        camera: str,
        face: str,
        camera_mode: str = "color",
        timestamp: str | None = None,
        damage_kind: str | None = None,
    ) -> HarvestOutcome:
        """다섯 가지 수집 조건을 모두 통과할 때만 저장한다."""
        label = format_product_label(product)
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError("camera 이름은 비어 있지 않은 문자열이어야 합니다.")
        if face not in FACES:
            raise ValueError(f"알 수 없는 면 이름입니다: {face!r}")
        mode = normalize_camera_mode(camera_mode)

        if not valid_ean13(barcode):
            return self._record_excluded("barcode_failed")
        if verdict != "normal":
            return self._record_excluded("verdict_not_normal")
        if damaged or (damage_kind is not None and str(damage_kind).strip()):
            return self._record_excluded("damaged")

        arr = np.asarray(image)
        if arr.dtype != np.uint8 or arr.ndim not in (2, 3):
            return self._record_excluded("non_color_camera")
        if mode == "mono" or is_monochrome(arr, camera_mode=mode):
            return self._record_excluded("non_color_camera")

        inside = _valid_mask(arr, mask)
        if inside is None:
            return self._record_excluded("invalid_mask")

        seq = self._stats["saved"] + 1
        safe = label.replace(":", "_")
        sample_id = f"{seq:06d}_{safe}_{face}"
        folder = self.root / "samples" / sample_id
        folder.mkdir(parents=True, exist_ok=False)

        image_path = folder / "image.png"
        mask_path = folder / "mask.png"
        if not cv2.imwrite(str(image_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)):
            raise OSError(f"컬러 사진을 저장하지 못했습니다: {image_path}")
        if not cv2.imwrite(str(mask_path), inside.astype(np.uint8) * 255):
            raise OSError(f"마스크를 저장하지 못했습니다: {mask_path}")

        ts = timestamp or datetime.now(timezone.utc).isoformat()
        record = {
            "version": SCHEMA_VERSION,
            "source": HARVEST_LABELER,
            "sample_id": sample_id,
            "label": label,
            "product": product,
            "barcode": barcode,
            "verdict": verdict,
            "damaged": False,
            "camera": camera.strip(),
            "camera_mode": "color",
            "face": face,
            "timestamp": ts,
            "image": image_path.name,
            "mask": mask_path.name,
            "bbox": _bbox(inside),
            "image_hash": _pixel_hash(arr),
            "mask_hash": _pixel_hash(inside),
        }
        record_path = folder / "record.json"
        _atomic_json(record_path, record)

        self._stats["saved"] = seq
        self._save_stats()
        return HarvestOutcome(saved=True, reason=None, sample_id=sample_id, record_path=record_path)


def load_harvested_trials(root: Path | str) -> tuple[Trial, ...]:
    """수집 폴더를 vision/dataset.py의 Trial 형식으로 읽는다.

    오염된 기록(흑백·파손·비정상 판정·체크 숫자 실패·빈 마스크)이 섞여 있으면 제외한다.
    """
    base = Path(root)
    samples_dir = base / "samples"
    if not samples_dir.is_dir():
        return ()

    trials: list[Trial] = []
    for record_path in sorted(samples_dir.glob("*/record.json")):
        rec = json.loads(record_path.read_text(encoding="utf-8"))
        if rec.get("version") != SCHEMA_VERSION or rec.get("source") != HARVEST_LABELER:
            continue
        if rec.get("verdict") != "normal" or rec.get("damaged"):
            continue
        if not valid_ean13(rec.get("barcode")):
            continue
        if rec.get("camera_mode") != "color" or rec.get("face") not in FACES:
            continue

        image_path = record_path.parent / rec["image"]
        mask_path = record_path.parent / rec["mask"]
        if not image_path.is_file() or not mask_path.is_file():
            continue
        rgb, inside = read_pixels(image_path, mask_path)
        if is_monochrome(rgb, camera_mode="color") or not inside.any():
            continue

        img_hash = _pixel_hash(rgb)
        msk_hash = _pixel_hash(inside)
        view = View(
            angle=0.0,
            image=image_path,
            mask=mask_path,
            iou_color=1.0,
            iou_depth=1.0,
            code=rec["barcode"],
            image_hash=img_hash,
            mask_hash=msk_hash,
        )
        trial_id = f"{HARVEST_LABELER}/{rec['sample_id']}"
        trials.append(Trial(
            trial_id=trial_id,
            label=str(rec["label"]),
            result="normal",
            damage_kind=None,
            labeler=HARVEST_LABELER,
            mask_kind=HARVEST_LABELER,
            views=(view,),
            wrist=None,
            aliases=(),
            original_trials=(),
            image_hashes=frozenset((img_hash,)),
        ))
    return tuple(trials)
