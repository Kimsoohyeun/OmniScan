"""학습 세션으로 보정한 최근접 코사인 판정. 미등록 라벨은 None이다."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

from ..cell_logic import SIZE_TOL
from .deploy import APPEARANCE_FILENAME, validate_bundle
from .extractors import (BACKBONE_NAMES, FeatureExtractor, backbone_uses_color, is_monochrome,
                         normalize_camera_mode)


UNAVAILABLE_MONOCHROME = "monochrome_input"


@dataclass(frozen=True)
class AppearanceDecision:
    label: str | None
    score: float | None
    threshold: float | None
    nearest: str | None
    reason: str | None = None

    @property
    def unavailable(self) -> bool:
        return self.reason is not None


def _normalize(features):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not all(features.shape):
        raise ValueError("외관 특징은 비어 있지 않은 행렬이어야 합니다.")
    lengths = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("외관 특징에 비유한값 또는 영벡터가 있습니다.")
    return features / lengths


def calibrate(features: np.ndarray, class_ids: np.ndarray, groups: np.ndarray) -> tuple[float | None, int]:
    """다른 독립 세션의 같은 상품과의 최근접 점수에서 전체 5백분위를 정한다."""
    vectors = _normalize(features)
    class_ids, groups = np.asarray(class_ids), np.asarray(groups)
    if class_ids.shape != (len(vectors),) or groups.shape != (len(vectors),):
        raise ValueError("학습 특징과 클래스·세션 수가 다릅니다.")
    scores = []
    for group in np.unique(groups):
        held = groups == group
        if held.all():
            continue
        same_class = class_ids[held, None] == class_ids[~held]
        cosine = np.clip(vectors[held] @ vectors[~held].T, -1, 1)
        scores.extend(np.max(cosine, axis=1, where=same_class, initial=-np.inf))
    valid = np.asarray(scores)
    valid = valid[np.isfinite(valid)]
    return (float(np.quantile(valid, 0.05, method="higher")), len(valid)) if len(valid) else (None, 0)


class AppearanceMatcher:
    """한 장 또는 여러 장을 받고 같은 1장 규칙으로 각각 판정한다."""

    def __init__(self, features, class_ids, classes, sizes_mm, threshold, *,
                 uses_color: bool = True, backbone_name: str | None = None):
        self._features = _normalize(features)
        self._classes = tuple(classes)
        self._class_ids = np.array(class_ids, copy=True)
        sizes = np.asarray(sizes_mm, dtype=float)
        if (self._class_ids.shape != (len(self._features),)
                or not np.issubdtype(self._class_ids.dtype, np.integer)
                or set(self._class_ids) != set(range(len(self._classes)))):
            raise ValueError("갤러리의 클래스 번호가 manifest와 다릅니다.")
        if sizes.shape != (len(self._classes), 3):
            raise ValueError("상품별 규격은 세 변이어야 합니다.")
        valid = np.isnan(sizes).all(axis=1) | (np.isfinite(sizes) & (sizes > 0)).all(axis=1)
        if not valid.all():
            raise ValueError("저장된 규격은 모두 미측정이거나 세 변이 양의 유한값이어야 합니다.")
        self._sizes_mm = np.sort(sizes, axis=1)
        self._threshold = threshold
        self._uses_color = bool(uses_color)
        self._backbone_name = backbone_name

    @property
    def uses_color(self) -> bool:
        return self._uses_color

    def predict(self, features, size=None, *, camera_mode: str | None = None) -> AppearanceDecision | tuple[AppearanceDecision, ...]:
        """크기는 mm 단위 세 변이며, 여러 장을 한 번에 판정할 때 같은 크기를 적용한다."""
        mode = normalize_camera_mode(camera_mode)
        matrix = np.asarray(features, dtype=np.float32)
        single = matrix.ndim == 1
        if self._uses_color and mode == "mono":
            count = 1 if single else (matrix.shape[0] if matrix.ndim == 2 else 0)
            if count == 0:
                raise ValueError("외관 특징은 비어 있지 않은 행렬이어야 합니다.")
            unavailable = AppearanceDecision(None, None, self._threshold, None, reason=UNAVAILABLE_MONOCHROME)
            return unavailable if single else (unavailable,) * count
        vectors = _normalize(np.atleast_2d(matrix))
        if vectors.shape[1] != self._features.shape[1]:
            raise ValueError("입력 외관 특징의 차원이 갤러리와 다릅니다.")
        refs = np.arange(len(self._features))
        if size is not None:
            measured = np.asarray(size, dtype=float)
            if measured.shape != (3,) or not (np.isfinite(measured) & (measured > 0)).all():
                raise ValueError("관측 규격은 양의 유한값인 세 변이어야 합니다.")
            fits = (np.abs(self._sizes_mm - np.sort(measured)) <= SIZE_TOL).all(axis=1)
            refs = refs[(fits | np.isnan(self._sizes_mm[:, 0]))[self._class_ids]]
        if len(refs):
            cosines = np.clip(vectors @ self._features[refs].T, -1, 1)
            nearest = cosines.argmax(axis=1)
            decisions = tuple(self._decision(self._class_ids[refs[column]], float(row[column]))
                              for row, column in zip(cosines, nearest, strict=True))
        else:
            decisions = (AppearanceDecision(None, None, self._threshold, None),) * len(vectors)
        return decisions[0] if single else decisions

    def predict_image(self, image: np.ndarray, mask: np.ndarray, extractor: FeatureExtractor, *,
                      size=None, camera_mode: str | None = None) -> AppearanceDecision:
        """영상과 마스크로 외관을 판정한다. 색을 쓰는 특징에 흑백 입력이 오면 판정 불가로 돌려준다."""
        needs_color = self._uses_color or bool(getattr(extractor, "uses_color", True))
        if is_monochrome(image, camera_mode=camera_mode) and needs_color:
            return AppearanceDecision(None, None, self._threshold, None, reason=UNAVAILABLE_MONOCHROME)
        if self._backbone_name is not None and extractor.name != self._backbone_name:
            raise ValueError(f"추출기 백본({extractor.name})이 판정기 백본({self._backbone_name})과 다릅니다.")
        if extractor.dim != self._features.shape[1]:
            raise ValueError("추출기 특징 차원이 판정기 갤러리와 다릅니다.")
        feature = extractor.extract(image, mask)
        return self.predict(feature, size=size)

    def _decision(self, nearest, score):
        label = self._classes[nearest]
        accepted = self._threshold is not None and score >= self._threshold
        return AppearanceDecision(label if accepted else None, score, self._threshold, label)


def load_matcher(bundle: Path) -> AppearanceMatcher:
    """검증된 학습·배포 묶음에서 판정용 참조와 기준값을 읽는다."""
    manifest = validate_bundle(bundle)
    policy = manifest["appearance_reject"]
    backbone_name = manifest["backbone"]["name"]
    uses_color = backbone_uses_color(backbone_name) if backbone_name in BACKBONE_NAMES else True
    payload = (bundle / APPEARANCE_FILENAME).read_bytes()
    if hashlib.sha256(payload).hexdigest() != policy["sha256"]:
        raise ValueError("읽는 동안 외관 참조의 SHA256이 변경됐습니다.")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        features = data["features"]
        if features.ndim != 2 or features.shape[1] != manifest["backbone"]["dim"]:
            raise ValueError("외관 참조 특징의 차원이 백본과 다릅니다.")
        return AppearanceMatcher(features, data["class_ids"], manifest["classes"],
                                 data["sizes_mm"], policy["threshold"],
                                 uses_color=uses_color, backbone_name=backbone_name)
