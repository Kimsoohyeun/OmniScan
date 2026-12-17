"""상품 DB와 판정 규칙. 시뮬레이터 없이 numpy만 쓴다.

Isaac Sim 쪽(`sim_isaac/cell_logic.py`의 `judge`, `Gallery`)과 같은 생각이다. 두 시뮬레이션은 코드를 공유하지 않으므로 여기에 따로 둔다.

  바코드      상품 번호를 매장용 EAN-13(앞자리 2)으로 만든다. DB에 없는 바코드면 신상품이다
  외관        카메라 영상에서 박스 자리만 잘라 만든 색 분포. 바코드를 못 읽은 박스가 어느 상품인지 알아보는 데 쓴다
  자동 라벨   박스가 있는 영상과 없는 영상의 색 차이로 박스 자리를 찾는다(사람이 칠하지 않는다)
  등록        신상품을 여러 면에서 찍은 외관을 바코드와 함께 DB에 넣는다. 그 뒤로는 아는 상품이다
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NORMAL = "normal"  # 정상
ITEM_DAMAGE = "item_damage"  # 겉면 파손
NEW = "new_product"  # DB에 없는 바코드(처음 보는 상품)
BARCODE_DAMAGE = "barcode_damage"  # 바코드는 못 읽었지만 외관으로 어느 상품인지 안다
HOLD = "hold"  # 바코드도 못 읽고 외관으로도 모른다(사람이 판단한다)

SIZE_TOLERANCE = 0.005  # 세 변이 모두 이 안에서 맞아야 같은 상품 후보로 본다(m)
BINS = 12  # 색 분포의 칸 수(축마다)


def barcode_of(product: int) -> str:
    """상품 번호의 EAN-13. 맨 앞 2는 매장 안에서 쓰는 번호라는 뜻이다."""
    body = f"2{product:011d}"
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(body))
    return body + str((10 - total % 10) % 10)


def valid_barcode(code: str) -> bool:
    return len(code) == 13 and code.isdigit() and sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(code)) % 10 == 0


def appearance(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """박스 자리의 색 분포(길이 1인 벡터). 밝기는 빼고 색의 비율만 써서 그늘진 면과 밝은 면이 같게 나온다.

    칸의 경계에서 값이 튀지 않게 이웃한 네 칸에 나눠 담는다. 박스 자리가 너무 작으면 None.
    """
    pixels = rgb[mask].astype(float)
    if len(pixels) < 50:
        return None
    total = pixels.sum(axis=1)
    pixels = pixels[total > 30.0]  # 아주 어두운 자리는 색의 비율을 믿을 수 없다
    if len(pixels) < 50:
        return None
    share = pixels[:, :2] / pixels.sum(axis=1, keepdims=True)  # R과 G의 비율. B는 나머지다
    at = np.clip((share - 0.10) / 0.60, 0.0, 1.0) * (BINS - 1)  # 실제 박스 색은 이 범위(0.1~0.7)에 든다
    low = np.minimum(np.floor(at).astype(int), BINS - 2)
    part = at - low
    hist = np.zeros((BINS, BINS))
    for dr in (0, 1):
        for dg in (0, 1):
            weight = np.abs(1 - dr - part[:, 0]) * np.abs(1 - dg - part[:, 1])
            np.add.at(hist, (low[:, 0] + dr, low[:, 1] + dg), weight)
    feature = np.sqrt(hist.ravel() / hist.sum())
    return feature / np.linalg.norm(feature)


def auto_label(with_box: np.ndarray, empty: np.ndarray, threshold: float = 22.0) -> np.ndarray:
    """박스가 있는 영상과 같은 자세의 빈 영상을 견줘 박스 자리를 찾는다.

    세 채널이 같은 비율로 어두워진 자리(색은 그대로이고 밝기만 준 곳)는 그림자로 보고 뺀다.
    """
    a, b = with_box.astype(float), empty.astype(float)
    changed = np.linalg.norm(a - b, axis=2) > threshold
    ratio = (a + 1.0) / (b + 1.0)
    shadow = (ratio.max(axis=2) < 0.98) & (ratio.max(axis=2) - ratio.min(axis=2) < 0.04)
    return changed & ~shadow


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 0.0


@dataclass
class ProductDatabase:
    """등록된 상품: 바코드와 외관."""

    threshold: float = 0.8  # 외관이 이만큼 비슷하면 같은 상품으로 본다
    codes: dict[str, int] = field(default_factory=dict)  # 바코드 → 상품 번호
    sizes: dict[int, tuple[float, ...]] = field(default_factory=dict)  # 상품 번호 → 세 변(작은 것부터)
    looks: dict[int, list[np.ndarray]] = field(default_factory=dict)  # 상품 번호 → 외관들
    added: list[int] = field(default_factory=list)  # 돌아가는 동안 새로 등록한 상품(순서대로)

    def knows(self, code: str) -> bool:
        return code in self.codes

    def register(self, code: str, product: int, size, looks: list[np.ndarray], new: bool = False) -> None:
        if not valid_barcode(code):
            raise ValueError(f"EAN-13이 아니다: {code}")
        self.codes[code] = product
        self.sizes[product] = tuple(sorted(float(v) for v in size))
        self.looks.setdefault(product, []).extend(looks)
        if new:
            self.added.append(product)

    def nearest(self, look: np.ndarray, size) -> tuple[int | None, float]:
        """크기가 맞는 상품 가운데 외관이 가장 비슷한 것과 그 유사도(0~1)."""
        wanted, best = np.array(sorted(float(v) for v in size)), (None, 0.0)
        for product, looks in self.looks.items():
            if np.any(np.abs(np.array(self.sizes[product]) - wanted) > SIZE_TOLERANCE + 1e-9):
                continue
            score = max((float(look @ other) for other in looks), default=0.0)
            if score > best[1]:
                best = (product, score)
        return best

    def identify(self, looks: list[np.ndarray], size) -> tuple[int | None, float]:
        """여러 장에서 본 외관으로 상품을 알아본다. 장마다 가장 비슷한 상품에 표를 주고, 평균 유사도가 기준을 넘어야 안다고 한다."""
        votes: dict[int, list[float]] = {}
        for look in looks:
            product, score = self.nearest(look, size)
            if product is not None:
                votes.setdefault(product, []).append(score)
        if not votes:
            return None, 0.0
        product = max(votes, key=lambda p: (len(votes[p]), sum(votes[p]) / len(votes[p])))
        score = sum(votes[product]) / len(votes[product])
        return (product if score >= self.threshold else None), score

    def judge(self, code: str | None, identified: int | None, damaged: bool = False) -> str:
        """바코드와 외관과 파손 검사로 판정한다."""
        if code is not None and not self.knows(code):
            return NEW
        if damaged:
            return ITEM_DAMAGE
        if code is not None:
            return NORMAL
        return BARCODE_DAMAGE if identified is not None else HOLD
