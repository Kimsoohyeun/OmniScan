"""속 물건이 든 박스의 질량 특성과 겉면 무늬. Isaac Sim 없이도 시험할 수 있는 순수 계산 모듈.

박스 좌표계: 원점은 박스 중심, x 길이 / y 폭 / z 높이. 입력 길이는 mm, 무게는 g.
출력 질량 특성은 Isaac Sim에 맞춰 SI 단위(kg, m, kg·m^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

MODULE_MM = 0.33  # EAN-13 표준 크기에서 가장 얇은 막대의 폭
PX_PER_MODULE = 3
PX_PER_MM = PX_PER_MODULE / MODULE_MM
BARCODE_MODULES = 95
QUIET_LEFT, QUIET_RIGHT = 11, 7
BAR_HEIGHT_MM = 20.0

# 면 이름 -> (법선 축, 부호, 텍스처 u 방향, v 방향). u x v = 바깥 법선
FACES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "top": (np.array([1, 0, 0]), np.array([0, 1, 0])),
    "bottom": (np.array([1, 0, 0]), np.array([0, -1, 0])),
    "front": (np.array([0, 1, 0]), np.array([0, 0, 1])),
    "back": (np.array([0, -1, 0]), np.array([0, 0, 1])),
    "side": (np.array([-1, 0, 0]), np.array([0, 0, 1])),
    "side2": (np.array([1, 0, 0]), np.array([0, 0, 1])),
}

PALETTE = [
    ((214, 69, 65), (255, 226, 140)),
    ((38, 110, 180), (235, 245, 255)),
    ((56, 142, 84), (250, 240, 120)),
    ((242, 153, 32), (70, 40, 20)),
    ((120, 70, 160), (240, 220, 250)),
    ((30, 150, 160), (255, 255, 255)),
]


@dataclass(frozen=True)
class Content:
    """박스 속 물건 하나."""

    shape: str  # "box" 또는 "ball"
    size_mm: tuple[float, float, float]  # ball이면 세 값 모두 지름
    mass_g: float
    offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)  # 박스 중심에서 속 물건 중심까지

    def volume_cm3(self) -> float:
        x, y, z = self.size_mm
        return (math.pi / 6 if self.shape == "ball" else 1.0) * x * y * z / 1000.0


@dataclass(frozen=True)
class MassProperties:
    mass_kg: float
    com_m: np.ndarray  # (3,)
    inertia_kgm2: np.ndarray  # (3,) 무게중심 기준 주관성
    axes_wxyz: np.ndarray  # (4,) 박스 축에서 주관성 축으로 가는 회전


def inner_size_mm(size_mm: list[float], wall_mm: float) -> np.ndarray:
    inner = np.asarray(size_mm, float) - 2 * wall_mm
    if np.any(inner <= 0):
        raise ValueError("벽 두께가 박스 크기보다 크다")
    return inner


def sample_content(rng: np.random.Generator, box_cfg: dict, cfg: dict) -> Content:
    """모양, 크기, 무게, 위치를 무작위로 뽑는다. 현실에 없는 밀도가 나오면 다시 뽑는다."""
    inner = inner_size_mm(box_cfg["size"], box_cfg["wall"])
    for _ in range(1000):
        shape = str(rng.choice(cfg["shapes"]))
        if shape == "ball":
            size = np.full(3, rng.uniform(*cfg["ball_diameter"]))
        elif shape == "box":
            size = np.array([rng.uniform(*cfg["box_long"]), *rng.uniform(*cfg["box_short"], size=2)])
        else:
            raise ValueError(f"content.shapes에는 box와 ball만 쓸 수 있다: {shape}")
        free = inner - size
        if np.any(free < 0):
            continue
        xy = rng.uniform(-0.5, 0.5, size=2) * free[:2]
        content = Content(shape, tuple(map(float, size)), float(rng.uniform(*cfg["mass"])),
                          (float(xy[0]), float(xy[1]), float(-free[2] / 2)))  # 바닥에 놓인 상태
        lo, hi = cfg["density"]
        if lo <= content.mass_g / content.volume_cm3() <= hi:
            return content
    raise ValueError("설정한 크기·무게·밀도 범위를 함께 만족하는 내용물이 없다")


def _solid_box_inertia(mass: float, size_m: np.ndarray) -> np.ndarray:
    sq = size_m**2
    return mass / 12.0 * np.diag([sq[1] + sq[2], sq[0] + sq[2], sq[0] + sq[1]])


def content_inertia(content: Content) -> np.ndarray:
    """(3, 3) 속 물건 자체의 관성. 속이 꽉 찬 균일한 물체로 본다."""
    size, mass = np.asarray(content.size_mm) / 1000.0, content.mass_g / 1000.0
    if content.shape == "ball":
        return np.eye(3) * 0.4 * mass * (size[0] / 2) ** 2
    return _solid_box_inertia(mass, size)


def box_mass_properties(size_mm: list[float], wall_mm: float, shell_g: float, content: Content | None) -> MassProperties:
    """빈 껍데기와 그 안에 고정된 속 물건을 합친 질량 특성. content가 None이면 빈 박스."""
    if shell_g <= 0 or (content and content.mass_g <= 0):
        raise ValueError("무게는 0보다 커야 한다")
    outer, inner = np.asarray(size_mm, float) / 1000.0, inner_size_mm(size_mm, wall_mm) / 1000.0
    shell = shell_g / 1000.0
    # 속이 빈 껍데기 = 꽉 찬 바깥 상자 - 꽉 찬 안쪽 상자
    density = shell / (outer.prod() - inner.prod())
    inertia = _solid_box_inertia(density * outer.prod(), outer) - _solid_box_inertia(density * inner.prod(), inner)
    total, com = shell, np.zeros(3)
    if content:
        offset = np.asarray(content.offset_mm) / 1000.0
        if np.any(np.abs(offset) > (inner - np.asarray(content.size_mm) / 1000.0) / 2 + 1e-9):
            raise ValueError("속 물건이 박스 밖으로 나간다")
        mass = content.mass_g / 1000.0
        total = shell + mass
        com = mass * offset / total

        def shift(m: float, r: np.ndarray) -> np.ndarray:  # 평행축 정리
            return m * (r @ r * np.eye(3) - np.outer(r, r))

        inertia = inertia + shift(shell, -com) + content_inertia(content) + shift(mass, offset - com)
    values, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return MassProperties(total, com, values, matrix_to_wxyz(axes))


def matrix_to_wxyz(r: np.ndarray) -> np.ndarray:
    """(3, 3) 회전 행렬 -> 쿼터니언 (w, x, y, z). 가장 큰 성분으로 나눠 수치 오차를 줄인다."""
    q2 = np.array([1 + r[0, 0] + r[1, 1] + r[2, 2], 1 + r[0, 0] - r[1, 1] - r[2, 2],
                   1 - r[0, 0] + r[1, 1] - r[2, 2], 1 - r[0, 0] - r[1, 1] + r[2, 2]])
    k = int(np.argmax(q2))
    s = 2 * math.sqrt(q2[k])
    rows = [
        [q2[0], r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
        [r[2, 1] - r[1, 2], q2[1], r[0, 1] + r[1, 0], r[0, 2] + r[2, 0]],
        [r[0, 2] - r[2, 0], r[0, 1] + r[1, 0], q2[2], r[1, 2] + r[2, 1]],
        [r[1, 0] - r[0, 1], r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], q2[3]],
    ]
    q = np.array(rows[k]) / s
    return q / np.linalg.norm(q)


def wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


_L = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
_R = ["".join("1" if c == "0" else "0" for c in s) for s in _L]
_G = [s[::-1] for s in _R]
_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def ean13(product: int) -> tuple[str, str]:
    """시연용 EAN-13. 실제 상품과 겹치지 않게 매장 내부용 앞자리 2를 쓴다. (숫자, 95칸 막대열)"""
    d = [int(c) for c in f"2{product:011d}"]
    d.append((10 - sum(v * (3 if i % 2 else 1) for i, v in enumerate(d)) % 10) % 10)
    left = "".join((_L if p == "L" else _G)[v] for v, p in zip(d[1:7], _PARITY[d[0]]))
    right = "".join(_R[v] for v in d[7:])
    return "".join(map(str, d)), f"101{left}01010{right}101"


def face_size_mm(face: str, size_mm: list[float]) -> tuple[float, float]:
    u, v = FACES[face]
    s = np.asarray(size_mm, float)
    return float(np.abs(u) @ s), float(np.abs(v) @ s)


def _draw_face(product: int, w_mm: float, h_mm: float, with_barcode: bool) -> Image.Image:
    base, accent = PALETTE[product % len(PALETTE)]
    w, h = round(w_mm * PX_PER_MM), round(h_mm * PX_PER_MM)
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    m = min(w, h)
    kind = product % 3
    if kind == 0:
        for k in range(-h, w, m // 3):
            d.line([(k, h), (k + h, 0)], fill=accent, width=m // 12)
    elif kind == 1:
        r = m // 9
        for cx in range(r * 2, w, r * 4):
            for cy in range(r * 2, h, r * 4):
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=accent)
    else:
        d.polygon([(w // 2, h // 8), (w * 7 // 8, h * 7 // 8), (w // 8, h * 7 // 8)], fill=accent)
    d.rectangle([0, 0, w - 1, h - 1], outline=(25, 25, 25), width=max(4, m // 45))
    if with_barcode:
        _, bits = ean13(product)
        bw = (BARCODE_MODULES + QUIET_LEFT + QUIET_RIGHT) * PX_PER_MODULE
        bh = round(BAR_HEIGHT_MM * PX_PER_MM) + 4 * PX_PER_MODULE
        if bw > w or bh > h:
            raise ValueError(f"바코드({bw / PX_PER_MM:.1f}mm)가 면({w_mm}x{h_mm}mm)보다 크다")
        x0, y0 = (w - bw) // 2, (h - bh) // 2
        d.rectangle([x0, y0, x0 + bw - 1, y0 + bh - 1], fill=(250, 250, 250))
        for i, b in enumerate(bits):
            if b == "1":
                x = x0 + (QUIET_LEFT + i) * PX_PER_MODULE
                d.rectangle([x, y0 + 6, x + PX_PER_MODULE - 1, y0 + bh - 7], fill=(10, 10, 10))
    return img


def make_atlas(product: int, size_mm: list[float], barcode_face: str) -> tuple[Image.Image, dict[str, tuple]]:
    """여섯 면을 세로로 쌓은 텍스처와 면별 UV 범위 (u0, v0, u1, v1). v는 아래가 0."""
    if barcode_face not in FACES and barcode_face != "none":
        raise ValueError(f"barcode는 {list(FACES)} 중 하나이거나 none(바코드를 가림)이어야 한다: {barcode_face}")
    tiles = {f: _draw_face(product, *face_size_mm(f, size_mm), f == barcode_face) for f in FACES}
    width, height = max(t.width for t in tiles.values()), sum(t.height for t in tiles.values())
    atlas = Image.new("RGB", (width, height))
    uv, y = {}, 0
    for f, t in tiles.items():
        atlas.paste(t, (0, y))
        uv[f] = (0.0, 1 - (y + t.height) / height, t.width / width, 1 - y / height)
        y += t.height
    return atlas, uv


def box_mesh(size_mm: list[float], uv: dict[str, tuple]) -> tuple[list, list]:
    """면마다 꼭짓점 4개를 따로 둔 사각형 6개. (꼭짓점 m 24개, UV 24개)"""
    half = np.asarray(size_mm, float) / 2000.0
    pts, sts = [], []
    for f, (u, v) in FACES.items():
        n = np.cross(u, v)
        u0, v0, u1, v1 = uv[f]
        for a, b, st in ((-1, -1, (u0, v0)), (1, -1, (u1, v0)), (1, 1, (u1, v1)), (-1, 1, (u0, v1))):
            pts.append(tuple(float(c) for c in (n + a * u + b * v) * half))
            sts.append(st)
    return pts, sts


if __name__ == "__main__":
    size, wall = [80, 40, 40], 1.5
    empty = box_mass_properties(size, wall, 10, None)
    assert np.allclose(empty.com_m, 0) and np.isclose(empty.mass_kg, 0.010)

    # 합친 질량 특성을 작은 덩어리로 쪼개 직접 더한 값과 비교
    rng = np.random.default_rng(0)
    item = Content("box", (30, 20, 25), 50, (20, 5, -6))
    p = box_mass_properties(size, wall, 10, item)
    pts = rng.uniform(-0.5, 0.5, (400_000, 3)) * np.array(size) / 1000
    pts = pts[np.any(np.abs(pts) > inner_size_mm(size, wall) / 2000, axis=1)]
    inside = (rng.uniform(-0.5, 0.5, (200_000, 3)) * item.size_mm + item.offset_mm) / 1000
    x = np.vstack([pts, inside])
    m = np.concatenate([np.full(len(pts), 0.010 / len(pts)), np.full(len(inside), 0.050 / len(inside))])
    com = m @ x / m.sum()
    r = x - com
    brute = (m[:, None, None] * ((r**2).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
    rot = wxyz_to_matrix(p.axes_wxyz)
    assert np.allclose(p.com_m, com, atol=1e-4)
    assert np.allclose(rot @ np.diag(p.inertia_kgm2) @ rot.T, brute, rtol=0.02, atol=1e-7)

    cfg = dict(shapes=["box", "ball"], mass=[20, 80], density=[0.3, 8.0], box_long=[20, 60],
               box_short=[15, 33], ball_diameter=[18, 34])
    box_cfg = dict(size=size, wall=wall)
    items = [sample_content(rng, box_cfg, cfg) for _ in range(2000)]
    for c in items:
        box_mass_properties(size, wall, 10, c)  # 밖으로 나가면 오류가 난다
    assert {c.shape for c in items} == {"box", "ball"}
    for bad in (lambda: box_mass_properties(size, wall, 10, Content("box", (30, 20, 25), 50, (30, 0, 0))),
                lambda: sample_content(rng, box_cfg, cfg | {"density": [100, 200]}),
                lambda: sample_content(rng, box_cfg, cfg | {"shapes": ["cone"]})):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("잘못된 값을 통과시켰다")
    code, bits = ean13(4)
    assert len(code) == 13 and len(bits) == 95
    reach = [c.mass_g / (c.mass_g + 10) * (77 - c.size_mm[0]) / 2 for c in items]
    print("통과. 속 물건이 끝까지 쏠렸을 때 무게중심 치우침(mm) 중앙값 / 95% / 최대:",
          np.percentile(reach, [50, 95, 100]).round(1))
