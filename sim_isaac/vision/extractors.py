"""교체 가능한 외관 특징 추출기와 NPZ 캐시."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .dataset import Trial, read_pixels


@runtime_checkable
class FeatureExtractor(Protocol):
    name: str
    dim: int
    spec_hash: str

    def extract(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """RGB uint8과 불리언 마스크에서 고정 길이 벡터 한 개를 뽑는다."""
        ...


DEFAULT_BACKBONE = "resnet18-hsv"
CAMERA_COLOR_MODES = ("color", "mono")
_IMAGE_SIZE = 224
_CROP_SPEC = (
    "inclusive bbox;empty mask=full;background=128;RGB224x224 INTER_AREA;"
    "mean=.485,.456,.406;std=.229,.224,.225"
)
_HSV_SPEC = (
    "masked HSV on original crop 12x4x4 [0,180)x[0,256)x[0,256);sqrt L1;"
    "L2 each;concat deep then HSV;scale 1/sqrt(2)"
)


def normalize_camera_mode(camera_mode: str | None) -> str | None:
    """카메라 색상 설정을 검증하고 소문자로 정규화한다."""
    if camera_mode is None:
        return None
    if not isinstance(camera_mode, str) or camera_mode.lower() not in CAMERA_COLOR_MODES:
        raise ValueError(f"camera_mode는 {CAMERA_COLOR_MODES} 중 하나여야 합니다: {camera_mode!r}")
    return camera_mode.lower()


def is_monochrome(image: np.ndarray, *, camera_mode: str | None = None) -> bool:
    """단일 채널, 세 채널이 모두 같은 영상, 또는 mono 카메라 설정이면 참이다."""
    mode = normalize_camera_mode(camera_mode)
    arr = np.asarray(image)
    if arr.ndim == 2:
        return True
    if arr.ndim == 3 and arr.shape[2] == 1:
        return True
    if arr.ndim == 3 and arr.shape[2] >= 3:
        if mode == "mono":
            return True
        return bool(np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]))
    raise ValueError(f"영상 형식이 올바르지 않습니다: shape={arr.shape}")


def to_grayscale_rgb(image: np.ndarray) -> np.ndarray:
    """오프라인 흑백 질의 평가를 위해 영상을 3채널 흑백(R=G=B)으로 바꾼다."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"영상 형식이 올바르지 않습니다: shape={arr.shape}")
    return np.repeat(gray[..., None], 3, axis=2)


def _masked_crop(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        mask = np.ones(rgb.shape[:2], bool)
        ys, xs = np.nonzero(mask)
    rows = slice(ys.min(), ys.max() + 1)
    cols = slice(xs.min(), xs.max() + 1)
    box = rgb[rows, cols].copy()
    inside = mask[rows, cols]
    box[~inside] = 128
    return box, inside


def _with_hsv(deep: np.ndarray, box: np.ndarray, inside: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(box, cv2.COLOR_RGB2HSV)
    color = cv2.calcHist([hsv], [0, 1, 2], inside.astype(np.uint8),
                         [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    color = np.sqrt(color / max(1.0, color.sum()))
    return np.concatenate([deep, color / max(1e-9, np.linalg.norm(color))]) / math.sqrt(2)


class _ImageExtractor:
    uses_color: bool = True

    def __init__(self) -> None:
        import torch

        self.torch = torch
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def _tensor(self, box: np.ndarray):
        im = cv2.resize(box, (_IMAGE_SIZE, _IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return (self.torch.from_numpy(im).permute(2, 0, 1).float() / 255 - self.mean) / self.std

    def extract(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        box, _ = _masked_crop(rgb, mask)
        return self._deep(box)


class _HsvMixin:
    def extract(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        box, inside = _masked_crop(rgb, mask)
        return _with_hsv(self._deep(box), box, inside)


class ResNet18Extractor(_ImageExtractor):
    """ResNet18의 512차원 특징을 L2 정규화한다."""

    name = "resnet18"
    dim = 512
    _weights_spec = "ResNet18 IMAGENET1K_V1 resnet18-f37072fd.pth"
    _spec = f"v1;{_weights_spec};{_CROP_SPEC};L2"
    spec_hash = hashlib.sha256(_spec.encode("ascii")).hexdigest()

    def __init__(self) -> None:
        from torchvision.models import ResNet18_Weights, resnet18

        super().__init__()
        self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        self.model.fc = self.torch.nn.Identity()

    def _deep(self, box: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            deep = self.model(self._tensor(box)[None])[0].numpy()
        return deep / np.linalg.norm(deep)


class ResNet18HsvExtractor(_HsvMixin, ResNet18Extractor):
    """flow.Features와 동일한 ResNet18 512차원 및 HSV 192차원."""

    name = DEFAULT_BACKBONE
    dim = 512 + 192
    # PR1·PR2 캐시와 배포 manifest의 해시를 유지한다.
    _spec = f"v1;{ResNet18Extractor._weights_spec};{_CROP_SPEC};{_HSV_SPEC}"
    spec_hash = hashlib.sha256(_spec.encode("ascii")).hexdigest()


class DinoV2SmallExtractor(_ImageExtractor):
    """DINOv2-small의 마지막 CLS 토큰을 L2 정규화한다."""

    name = "dinov2-small"
    dim = 384
    model_id = "facebook/dinov2-small"
    revision = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
    _spec = f"v1;{model_id}@{revision};{_CROP_SPEC};last_hidden_state CLS;L2"
    spec_hash = hashlib.sha256(_spec.encode("ascii")).hexdigest()

    def __init__(self, *, local_files_only: bool = False) -> None:
        from transformers import AutoModel

        super().__init__()
        torch = self.torch
        backbone = AutoModel.from_pretrained(
            self.model_id, revision=self.revision, use_safetensors=True,
            attn_implementation="eager", local_files_only=local_files_only,
        ).eval()

        class ClsFeatures(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.backbone = model

            def forward(self, pixel_values):
                tokens = self.backbone(pixel_values=pixel_values).last_hidden_state
                return torch.nn.functional.normalize(tokens[:, 0], dim=1)

        self.model = ClsFeatures(backbone).eval()

    def prepare(self, rgb: np.ndarray, mask: np.ndarray):
        """ONNX 입력과 같은 정규화된 CHW 텐서를 만든다."""
        box, _ = _masked_crop(rgb, mask)
        return self._tensor(box)

    def _deep(self, box: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            return self.model(self._tensor(box)[None])[0].numpy()


class DinoV2SmallHsvExtractor(_HsvMixin, DinoV2SmallExtractor):
    """DINOv2 CLS 384차원에 HSV 192차원을 결합한다."""

    name = "dinov2-small-hsv"
    dim = 384 + 192
    _spec = f"{DinoV2SmallExtractor._spec};{_HSV_SPEC}"
    spec_hash = hashlib.sha256(_spec.encode("ascii")).hexdigest()


_EXTRACTORS = {
    cls.name: cls
    for cls in (ResNet18HsvExtractor, ResNet18Extractor, DinoV2SmallExtractor, DinoV2SmallHsvExtractor)
}
BACKBONE_NAMES = tuple(_EXTRACTORS)


def get_extractor_class(name: str) -> type[FeatureExtractor]:
    try:
        return _EXTRACTORS[name]
    except KeyError:
        raise ValueError(f"지원하지 않는 백본입니다. {name}") from None


def create_extractor(name: str) -> FeatureExtractor:
    return get_extractor_class(name)()


def backbone_uses_color(name: str) -> bool:
    return bool(getattr(get_extractor_class(name), "uses_color", True))


@dataclass(frozen=True)
class ExtractorSpec:
    name: str
    dim: int
    spec_hash: str

    @classmethod
    def from_extractor(cls, extractor: FeatureExtractor | type[FeatureExtractor]) -> ExtractorSpec:
        return cls(extractor.name, extractor.dim, extractor.spec_hash)


@dataclass(frozen=True)
class EmbeddingSample:
    label: str
    trial_id: str
    angle: float
    damage_kind: str | None
    image_hash: str
    mask_hash: str


@dataclass(frozen=True)
class Embeddings:
    spec: ExtractorSpec
    samples: tuple[EmbeddingSample, ...]
    vectors: np.ndarray

    def __post_init__(self):
        if self.vectors.shape != (len(self.samples), self.spec.dim):
            raise ValueError("임베딩의 행 수 또는 차원이 메타데이터와 다릅니다.")
        if not np.isfinite(self.vectors).all() or np.any(np.linalg.norm(self.vectors, axis=1) == 0):
            raise ValueError("임베딩에 유한하지 않은 값 또는 영벡터가 있습니다.")


def sample_metadata(trials: tuple[Trial, ...]) -> tuple[EmbeddingSample, ...]:
    return tuple(
        EmbeddingSample(t.label, t.trial_id, v.angle, t.damage_kind, v.image_hash, v.mask_hash)
        for t in trials for v in t.views
    )


def embed(trials: tuple[Trial, ...], extractor: FeatureExtractor) -> Embeddings:
    vectors = [extractor.extract(*read_pixels(v.image, v.mask)) for t in trials for v in t.views]
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.empty((0, extractor.dim), np.float32)
    return Embeddings(ExtractorSpec.from_extractor(extractor), sample_metadata(trials), matrix)


def embed_grayscale(trials: tuple[Trial, ...], extractor: FeatureExtractor) -> Embeddings:
    """평가 영상을 흑백 3채널로 변환해 임베딩한다."""
    vectors = []
    for trial in trials:
        for view in trial.views:
            rgb, mask = read_pixels(view.image, view.mask)
            vectors.append(extractor.extract(to_grayscale_rgb(rgb), mask))
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.empty((0, extractor.dim), np.float32)
    return Embeddings(ExtractorSpec.from_extractor(extractor), sample_metadata(trials), matrix)


def save_cache(path: Path, embeddings: Embeddings) -> None:
    """데이터와 메타데이터가 담긴 NPZ를 원자적으로 교체한다."""
    path = Path(path)
    metadata = json.dumps({
        "version": 1,
        "spec": asdict(embeddings.spec),
        "samples": [asdict(sample) for sample in embeddings.samples],
    }, ensure_ascii=False)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        np.savez_compressed(temp_path, vectors=embeddings.vectors, metadata=metadata)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_cache(path: Path, extractor: FeatureExtractor | type[FeatureExtractor]) -> Embeddings:
    """백본, 차원과 전처리 해시를 확인하고 pickle 없이 캐시를 읽는다."""
    with np.load(path, allow_pickle=False) as cache:
        metadata = json.loads(cache["metadata"].item())
        if metadata["version"] != 1:
            raise ValueError("지원하지 않는 임베딩 캐시 버전입니다.")
        spec = ExtractorSpec(**metadata["spec"])
        if spec != ExtractorSpec.from_extractor(extractor):
            raise ValueError("임베딩 캐시의 백본 또는 전처리 사양이 다릅니다.")
        samples = tuple(EmbeddingSample(**sample) for sample in metadata["samples"])
        return Embeddings(spec, samples, cache["vectors"])
