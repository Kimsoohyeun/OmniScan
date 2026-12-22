"""상품별 취급 카드: 바코드 면 근거, 굴림 기록, 탐색·굴림 힌트 계획.

Isaac Sim과 실제 장비가 같은 모듈을 쓰도록 numpy와 표준 라이브러리만 사용한다.
면 이름 규칙은 box_model.FACES 및 flow_line.face_toward/rollable_faces와 같다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

import numpy as np

SCHEMA_VERSION = 1

FACES: tuple[str, ...] = ("top", "bottom", "front", "back", "side", "side2")
FACE_NORMALS: dict[str, np.ndarray] = {
    "top": np.array([0.0, 0.0, 1.0]),
    "bottom": np.array([0.0, 0.0, -1.0]),
    "front": np.array([1.0, 0.0, 0.0]),
    "back": np.array([-1.0, 0.0, 0.0]),
    "side": np.array([0.0, 1.0, 0.0]),
    "side2": np.array([0.0, -1.0, 0.0]),
}
OPPOSITE_FACE: dict[str, str] = {
    "top": "bottom",
    "bottom": "top",
    "front": "back",
    "back": "front",
    "side": "side2",
    "side2": "side",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_face(face: str) -> str:
    if not isinstance(face, str) or face not in FACE_NORMALS:
        raise ValueError(f"알 수 없는 면 이름입니다: {face!r}")
    return face


def _validate_rot(rot: np.ndarray) -> np.ndarray:
    arr = np.asarray(rot, dtype=float)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        raise ValueError("rot은 유한한 3x3 회전 행렬이어야 합니다.")
    return arr


def face_toward(rot: np.ndarray, direction) -> str:
    """작업 셀의 direction을 가장 똑바로 보는 면 이름."""
    r = _validate_rot(rot)
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) == 0:
        raise ValueError("direction은 영벡터가 아닌 3차원 벡터여야 합니다.")
    return max(FACES, key=lambda f: float((r @ FACE_NORMALS[f]) @ d))


def rollable_faces(rot: np.ndarray) -> tuple[str, ...]:
    """벨트 방향(x)을 축으로 굴려 위로 올릴 수 있는 면 (바깥 법선이 x축에 수직인 면)."""
    r = _validate_rot(rot)
    return tuple(f for f in FACES if abs(float((r @ FACE_NORMALS[f])[0])) < 0.5)


@dataclass(frozen=True)
class BoxPose:
    """스캔 지점 상자의 현재 자세 (면 이름 기준)."""

    up_face: str
    far_face: str | None = None
    near_face: str | None = None
    rollable: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        up = _validate_face(self.up_face)
        down = OPPOSITE_FACE[up]
        far = _validate_face(self.far_face) if self.far_face is not None else None
        near = _validate_face(self.near_face) if self.near_face is not None else None
        if far is not None and near is None:
            near = OPPOSITE_FACE[far]
        elif near is not None and far is None:
            far = OPPOSITE_FACE[near]
        if far is not None:
            if far in (up, down) or near != OPPOSITE_FACE[far]:
                raise ValueError(f"상자 자세의 면 배치가 모순됩니다: up={up}, far={far}, near={near}")
        if self.rollable is None:
            rollable = (up, down, far, near) if far is not None else (up, down)
        else:
            rollable = tuple(_validate_face(f) for f in self.rollable)
            if len(set(rollable)) != len(rollable):
                raise ValueError("rollable에 중복된 면이 있습니다.")
        object.__setattr__(self, "far_face", far)
        object.__setattr__(self, "near_face", near)
        object.__setattr__(self, "rollable", rollable)

    @classmethod
    def from_rot(cls, rot: np.ndarray) -> BoxPose:
        r = _validate_rot(rot)
        return cls(
            up_face=face_toward(r, (0.0, 0.0, 1.0)),
            far_face=face_toward(r, (0.0, -1.0, 0.0)),
            near_face=face_toward(r, (0.0, 1.0, 0.0)),
            rollable=rollable_faces(r),
        )


@dataclass(frozen=True)
class RollStats:
    """굴린 방향·깊이별 성공/실패 횟수."""

    direction: str
    depth_mm: float
    success: int = 0
    fail: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.direction, str) or not self.direction:
            raise ValueError("굴림 방향은 비어 있지 않은 문자열이어야 합니다.")
        depth = float(self.depth_mm)
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError(f"굴림 깊이는 양의 유한값(mm)이어야 합니다: {self.depth_mm!r}")
        if type(self.success) is not int or self.success < 0 or type(self.fail) is not int or self.fail < 0:
            raise ValueError("성공·실패 횟수는 0 이상의 정수여야 합니다.")
        object.__setattr__(self, "depth_mm", round(depth, 2))

    @property
    def total(self) -> int:
        return self.success + self.fail

    @property
    def success_rate(self) -> float | None:
        return self.success / self.total if self.total else None


@dataclass(frozen=True)
class HandlingCard:
    """상품 하나의 취급 카드."""

    product: str
    barcode_counts: dict[str, int]
    rolls: tuple[RollStats, ...]
    updated_at: str

    def __post_init__(self) -> None:
        if not isinstance(self.product, str) or not self.product:
            raise ValueError("product는 비어 있지 않은 문자열이어야 합니다.")
        if not isinstance(self.updated_at, str) or not self.updated_at:
            raise ValueError("updated_at은 비어 있지 않은 문자열이어야 합니다.")
        cleaned: dict[str, int] = {}
        for face, count in self.barcode_counts.items():
            _validate_face(face)
            if type(count) is not int or count <= 0:
                raise ValueError(f"바코드 근거 횟수는 양의 정수여야 합니다: {face}={count!r}")
            cleaned[face] = count
        seen_keys: set[tuple[str, float]] = set()
        rolls = tuple(self.rolls)
        for item in rolls:
            if not isinstance(item, RollStats):
                raise ValueError("rolls 원소는 RollStats여야 합니다.")
            key = (item.direction, item.depth_mm)
            if key in seen_keys:
                raise ValueError(f"중복된 굴림 항목이 있습니다: {key}")
            seen_keys.add(key)
        object.__setattr__(self, "barcode_counts", cleaned)
        object.__setattr__(self, "rolls", rolls)

    @property
    def barcode_status(self) -> str:
        """unknown(근거 없음) | confirmed(단일 면 확정) | uncertain(서로 다른 면 관측)."""
        if not self.barcode_counts:
            return "unknown"
        if len(self.barcode_counts) == 1:
            return "confirmed"
        return "uncertain"

    @property
    def barcode_face(self) -> str | None:
        """서로 다른 면이 섞이지 않고 단일 면만 확인됐을 때만 면 이름을 돌려준다."""
        if len(self.barcode_counts) == 1:
            return next(iter(self.barcode_counts))
        return None

    @property
    def barcode_evidence(self) -> int:
        face = self.barcode_face
        return self.barcode_counts[face] if face is not None else 0


@dataclass(frozen=True)
class HandlingPlan:
    """취급 카드 기반 탐색·굴림 힌트. 힌트를 쓰지 못하면 빈 튜플을 돌려준다."""

    use_hint: bool
    target_face: str | None
    inspect_order: tuple[str, ...]
    roll_order: tuple[str, ...]
    reason: str | None = None


def new_card(product: str, *, now: str | None = None) -> HandlingCard:
    return HandlingCard(product=product, barcode_counts={}, rolls=(), updated_at=now or _now_iso())


def record_barcode(card: HandlingCard, face: str | None, *, read_ok: bool,
                   now: str | None = None) -> HandlingCard:
    """실제로 바코드를 읽은 면만 근거로 센다. 서로 다른 면이 나오면 둘 다 남겨 '확실하지 않음'이 된다."""
    if not read_ok or face is None:
        return card
    _validate_face(face)
    counts = dict(card.barcode_counts)
    counts[face] = counts.get(face, 0) + 1
    return HandlingCard(card.product, counts, card.rolls, now or _now_iso())


def record_roll(card: HandlingCard, direction: str, depth_mm: float, *, success: bool,
                damaged: bool = False, now: str | None = None) -> HandlingCard:
    """정상 상자의 굴림 성공/실패만 기록한다. 파손 상자의 굴림 기록은 섞지 않는다."""
    if damaged:
        return card
    probe = RollStats(direction, depth_mm, 1 if success else 0, 0 if success else 1)
    key = (probe.direction, probe.depth_mm)
    updated: list[RollStats] = []
    found = False
    for item in card.rolls:
        if (item.direction, item.depth_mm) == key:
            updated.append(RollStats(
                item.direction, item.depth_mm,
                item.success + (1 if success else 0),
                item.fail + (0 if success else 1),
            ))
            found = True
        else:
            updated.append(item)
    if not found:
        updated.append(probe)
    updated.sort(key=lambda r: (r.direction, r.depth_mm))
    return HandlingCard(card.product, dict(card.barcode_counts), tuple(updated), now or _now_iso())


def _direction_success_rate(card: HandlingCard, direction: str) -> float | None:
    succ = sum(r.success for r in card.rolls if r.direction == direction)
    total = sum(r.total for r in card.rolls if r.direction == direction)
    return succ / total if total else None


def preferred_roll_depth(card: HandlingCard | None, direction: str) -> float | None:
    """해당 굴림 방향에서 성공률이 가장 높은 깊이를 돌려준다. 기록이 없으면 None."""
    if card is None:
        return None
    candidates = [r for r in card.rolls if r.direction == direction and r.total > 0]
    if not candidates:
        return None
    best = max(candidates, key=lambda r: (r.success / r.total, r.success, -r.depth_mm))
    return best.depth_mm


def default_search_order(pose: BoxPose) -> tuple[str, ...]:
    """기존 탐색과 같은 면 순서: 윗면 → 먼 옆면 → 가까운 옆면 → 바닥면 → 양 끝면."""
    ordered: list[str] = []
    for face in (pose.up_face, pose.far_face, pose.near_face, OPPOSITE_FACE[pose.up_face], *FACES):
        if face is not None and face not in ordered:
            ordered.append(face)
    return tuple(ordered)


def fallback_inspect_order(pose: BoxPose, seen_faces: Iterable[str] = ()) -> tuple[str, ...]:
    """힌트가 없거나 틀렸을 때 기존 탐색 순서로 돌아가며, 이미 본 면은 건너뛴다."""
    seen = {_validate_face(face) for face in seen_faces}
    return tuple(face for face in default_search_order(pose) if face not in seen)


def plan_handling(
    card: HandlingCard | None,
    pose: BoxPose,
    *,
    appearance_accepted: bool,
    seen_faces: Iterable[str] = (),
    can_roll: bool = True,
) -> HandlingPlan:
    """카드·현재 자세·외관 신뢰를 바탕으로 먼저 볼 면 순서와 굴림 순서를 정한다.

    카드가 없거나 바코드 면이 불확실하거나 외관이 거부됐거나, 힌트 면을 이미 확인했다면
    빈 힌트를 돌려준다. 호출 쪽은 fallback_inspect_order로 기존 탐색을 이어가면 된다.
    """
    seen = {_validate_face(face) for face in seen_faces}
    if not appearance_accepted:
        return HandlingPlan(False, None, (), (), "appearance_rejected")
    if card is None:
        return HandlingPlan(False, None, (), (), "no_card")
    if card.barcode_status == "unknown":
        return HandlingPlan(False, None, (), (), "barcode_unknown")
    if card.barcode_status == "uncertain":
        return HandlingPlan(False, None, (), (), "barcode_uncertain")

    target = card.barcode_face
    assert target is not None
    if target in seen:
        return HandlingPlan(False, None, (), (), "target_already_seen")

    up = pose.up_face
    down = OPPOSITE_FACE[up]
    rollable = set(pose.rollable or ())

    if target == up:
        return HandlingPlan(True, target, (up,), (), None)
    if target == pose.far_face:
        rolls = (target,) if can_roll and target in rollable else ()
        return HandlingPlan(True, target, (target,), rolls, None)
    if target == pose.near_face:
        rolls = (target,) if can_roll and target in rollable else ()
        return HandlingPlan(True, target, (target,), rolls, None)
    if target == down:
        rolls: tuple[str, ...] = ()
        if can_roll and down in rollable and pose.far_face is not None and pose.near_face is not None:
            far_rate = _direction_success_rate(card, pose.far_face)
            near_rate = _direction_success_rate(card, pose.near_face)
            first = pose.far_face
            if near_rate is not None and (far_rate is None or near_rate > far_rate):
                first = pose.near_face
            rolls = (first, down)
        return HandlingPlan(True, target, (down,), rolls, None)

    rolls = (target,) if can_roll and target in rollable else ()
    return HandlingPlan(True, target, (target,), rolls, None)


def _card_to_dict(card: HandlingCard) -> dict:
    return {
        "product": card.product,
        "barcode_counts": dict(sorted(card.barcode_counts.items())),
        "rolls": [
            {"direction": r.direction, "depth_mm": r.depth_mm, "success": r.success, "fail": r.fail}
            for r in card.rolls
        ],
        "updated_at": card.updated_at,
    }


def _card_from_dict(product: str, raw: dict) -> HandlingCard:
    if not isinstance(raw, dict):
        raise ValueError(f"카드 항목 형식이 잘못됐습니다: {product}")
    if raw.get("product") != product:
        raise ValueError(f"카드 키({product})와 내부 product({raw.get('product')!r})가 다릅니다.")
    counts = raw.get("barcode_counts")
    if not isinstance(counts, dict):
        raise ValueError(f"barcode_counts 형식이 잘못됐습니다: {product}")
    raw_rolls = raw.get("rolls")
    if not isinstance(raw_rolls, list):
        raise ValueError(f"rolls 형식이 잘못됐습니다: {product}")
    rolls = []
    for item in raw_rolls:
        if not isinstance(item, dict):
            raise ValueError(f"roll 항목 형식이 잘못됐습니다: {product}")
        rolls.append(RollStats(item["direction"], item["depth_mm"], item["success"], item["fail"]))
    return HandlingCard(product=product, barcode_counts=counts, rolls=tuple(rolls), updated_at=raw["updated_at"])


def save_cards(path: Path | str, cards: dict[str, HandlingCard]) -> None:
    """상품별 취급 카드를 JSON 파일로 원자적으로 저장한다."""
    target = Path(path)
    payload = {
        "version": SCHEMA_VERSION,
        "cards": {key: _card_to_dict(card) for key, card in sorted(cards.items())},
    }
    for key, card in cards.items():
        if key != card.product:
            raise ValueError(f"저장 키({key})와 카드 product({card.product})가 다릅니다.")
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=target.parent, mode="w", encoding="utf-8", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def load_cards(path: Path | str, *, missing_ok: bool = False) -> dict[str, HandlingCard]:
    """저장된 취급 카드 JSON을 읽고 버전과 스키마를 검증한다."""
    target = Path(path)
    if not target.is_file():
        if missing_ok:
            return {}
        raise FileNotFoundError(f"취급 카드 파일이 없습니다: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != SCHEMA_VERSION:
        raise ValueError(f"지원하지 않는 취급 카드 버전입니다: {data.get('version')!r}")
    raw_cards = data.get("cards")
    if not isinstance(raw_cards, dict):
        raise ValueError("cards 필드가 객체가 아닙니다.")
    return {product: _card_from_dict(product, raw) for product, raw in raw_cards.items()}
