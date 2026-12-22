"""Stage 3의 RGB와 마스크, 스캔 슬롯 사진의 경로를 수집한다."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "out"


@dataclass(frozen=True)
class View:
    angle: float
    image: Path
    mask: Path
    iou_color: float
    iou_depth: float
    code: str | None
    image_hash: str
    mask_hash: str


@dataclass(frozen=True)
class Trial:
    trial_id: str
    label: str
    result: str
    damage_kind: str | None
    labeler: str
    mask_kind: str
    views: tuple[View, ...]
    wrist: tuple[Path, ...] | None
    aliases: tuple[str, ...]
    original_trials: tuple[str, ...]
    image_hashes: frozenset[str]


@dataclass(frozen=True)
class Dataset:
    trials: tuple[Trial, ...]
    scanned: int
    excluded: dict[str, int]
    unusable_views: int
    identical_content_duplicates: int

    @property
    def duplicates(self) -> int:
        return self.scanned - sum(self.excluded.values()) - len(self.trials)

    @property
    def class_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(t.label for t in self.trials).items()))


@dataclass(frozen=True)
class TrialSplit:
    train: tuple[Trial, ...]
    evaluation: tuple[Trial, ...]

    @property
    def train_only_classes(self) -> tuple[str, ...]:
        return tuple(sorted({t.label for t in self.train} - {t.label for t in self.evaluation}))


def read_pixels(image: Path, mask: Path) -> tuple[np.ndarray, np.ndarray]:
    """저장 형식에 관계없이 특징 추출기의 RGB uint8, 불리언 마스크를 돌려준다."""
    rgb = cv2.imread(str(image), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION)
    gray = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None or gray is None or rgb.shape[:2] != gray.shape:
        raise ValueError(f"RGB/마스크를 읽을 수 없거나 크기가 다릅니다. {image}")
    return rgb, gray != 0


def _pixel_hash(pixels: np.ndarray) -> str:
    digest = hashlib.sha256(str((pixels.shape, pixels.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(pixels))
    return digest.hexdigest()


def _damage_by_box(run: Path) -> dict[str, str | None]:
    path = run / "summary.json"
    if not path.is_file():
        return {}
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {item["box"]: item.get("damage") for item in summary.get("outcomes", [])}


def _wrist_files(run: Path, box: str) -> tuple[Path, ...] | None:
    # 파일명은 flow_line.wrist_read의 <촬영번호>_<박스>_<시점>_<면> 형식이다.
    folder = run / "wrist"
    return tuple(sorted([
        *folder.glob(f"[0-9]*_{box}_*.jpg"),
        *folder.glob(f"[0-9]*_{box}_*_flat.png"),
    ])) or None


def _components(items, keys):
    """어떤 키라도 직접 또는 간접으로 공유하는 항목을 묶는다."""
    parents = list(range(len(items)))
    owners = {}

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, item in enumerate(items):
        for key in keys(item):
            other = find(owners.setdefault(key, index))
            parents[other] = find(index)
    groups = {}
    for index, item in enumerate(items):
        groups.setdefault(find(index), []).append(item)
    return list(groups.values())


def _original_trial(run: Path, box: str, raw_views: list[dict]) -> str | None:
    # 예전 GT 배치의 보관본에도 trials.py가 쓴 원래 out/flow_trial_<seed> 경로가 남아 있다.
    # 폴더명만 일치하는 외부 데이터셋은 이 규칙으로 합치지 않는다.
    if re.fullmatch(r"flow_trial_[0-9]+", run.name) and raw_views:
        original = Path("out") / run.name / "stage3" / box
        if all(Path(view["image"]).parent == original for view in raw_views):
            return original.as_posix()
    return None


def load_dataset(root: Path = DEFAULT_ROOT) -> Dataset:
    """박스 한 건이 trial이다. 복사본과 확인 가능한 같은 시드의 재촬영을 합친다."""
    root = Path(root)
    paths = sorted(root.glob("**/stage3/*/label.json"))
    excluded = Counter()
    candidates = []
    damage = {}
    unusable_views = 0
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        verdict, product, code = record["result"], record.get("product"), record.get("code")
        if verdict == "hold":
            excluded["hold"] += 1
            continue
        if verdict == "new_product" and code:
            label = f"code:{code}"
        elif verdict in {"normal", "item_damage", "barcode_damage"} and product is not None:
            label = f"product:{product}"
        else:
            excluded["no_class"] += 1
            continue

        labeler = record["labeler"]
        if "색 차이" in labeler:
            mask_kind = "color"
        elif "깊이 차이" in labeler:
            mask_kind = "depth"
        else:
            raise ValueError(f"지원하지 않는 labeler입니다. {path}")
        run, box = path.parents[2], record["box"]
        if run not in damage:
            damage[run] = _damage_by_box(run)
        raw_views = record["views"]
        views = []
        for raw in raw_views:
            image = path.parent / Path(raw["image"]).name
            mask = image.with_name(f"{image.stem}_mask.png")
            if not raw.get("bbox") or not image.is_file() or not mask.is_file():
                unusable_views += 1
                continue
            rgb, inside = read_pixels(image, mask)
            if not inside.any():
                unusable_views += 1
                continue
            iou_color, iou_depth = ((raw["iou"], raw["iou_depth"]) if mask_kind == "color"
                                    else (raw["iou_color"], raw["iou"]))
            views.append(View(raw["angle"], image, mask, iou_color, iou_depth, raw.get("code"),
                              _pixel_hash(rgb), _pixel_hash(inside)))
        if not views:
            excluded["no_usable_views"] += 1
            continue
        trial_id = path.parent.relative_to(root).as_posix()
        views.sort(key=lambda v: v.angle)
        trial = Trial(trial_id, label, verdict, record.get("damage", damage[run].get(box)), labeler,
                      mask_kind, tuple(views), _wrist_files(run, box), (), (),
                      frozenset(v.image_hash for v in views))
        content = tuple(sorted(v.image_hash for v in views))
        candidates.append((trial, content, _original_trial(run, box, raw_views)))

    labels_by_content = {}
    for trial, content, _ in candidates:
        if labels_by_content.setdefault(content, trial.label) != trial.label:
            raise ValueError(f"RGB 촬영 내용이 같은 trial의 클래스가 다릅니다. {trial.trial_id}")

    def duplicate_keys(item):
        trial, content, original = item
        yield ("content", content)
        if original:
            yield ("original", original, trial.label)

    trials = []
    for group in _components(candidates, duplicate_keys):
        # 관측이 많은 기록을 우선한다. 동률이면 정렬된 경로의 첫 기록을 고른다.
        trial, _, _ = max(group, key=lambda item: len(item[0].views))
        members = [item[0] for item in group]
        trials.append(replace(
            trial,
            aliases=tuple(t.trial_id for t in members if t is not trial),
            original_trials=tuple(sorted({original for _, _, original in group if original})),
            image_hashes=frozenset().union(*(t.image_hashes for t in members)),
            wrist=trial.wrist or next((t.wrist for t in members if t.wrist), None),
        ))
    return Dataset(tuple(sorted(trials, key=lambda t: t.trial_id)), len(paths), dict(excluded),
                   unusable_views, len(candidates) - len(labels_by_content))


def trial_groups(trials: tuple[Trial, ...]) -> list[list[Trial]]:
    """같은 세션이나 RGB를 공유해 독립적으로 평가할 수 없는 trial을 묶는다."""
    def split_keys(trial):
        yield from (("trial", key) for key in (trial.trial_id, *trial.aliases))
        yield from (("image", key) for key in trial.image_hashes)
        # 같은 원본 시드/박스인데 판정이 달라 별도 레코드로 남은 경우도 함께 둔다.
        yield from (("original", key) for key in trial.original_trials)

    return _components(trials, split_keys)


def split_trials(dataset: Dataset, *, seed: int = 42, eval_fraction: float = 0.25) -> TrialSplit:
    """공유 RGB 및 같은 trial ID가 있는 묶음을 함께 두고, 모든 클래스의 학습 표본을 남긴다."""
    if not 0 < eval_fraction < 1:
        raise ValueError("eval_fraction은 0보다 크고 1보다 작아야 합니다.")

    groups = trial_groups(dataset.trials)
    random.Random(seed).shuffle(groups)
    counts = Counter(t.label for t in dataset.trials)
    targets = {label: min(n - 1, max(1, math.floor(n * eval_fraction + 0.5)))
               for label, n in counts.items()}
    remaining = counts.copy()
    train, evaluation = [], []
    for group in groups:
        members = Counter(t.label for t in group)
        preserves_training = all(remaining[label] > n for label, n in members.items())
        improves_target = sum(
            abs(targets[label] - (counts[label] - remaining[label]))
            - abs(targets[label] - (counts[label] - remaining[label] + n))
            for label, n in members.items()
        ) > 0
        adds_class = any(remaining[label] == counts[label] for label in members)
        if preserves_training and (improves_target or adds_class):
            evaluation.extend(group)
            remaining.subtract(members)
        else:
            train.extend(group)
    return TrialSplit(tuple(train), tuple(evaluation))
