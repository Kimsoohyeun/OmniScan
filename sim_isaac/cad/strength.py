"""뒤집기 받침의 처짐·응력 어림. 화소 유한요소로 바꾸기 전과 후를 같은 조건에서 비교한다.

STL을 0.5 mm 칸으로 채우고 1×1×2.5 mm 육면체로 묶는다. 벽 겹수와 위아래 1 mm는 꽉 찬 재료,
나머지는 채움 비율의 제곱을 곱한 탄성계수로 둔다. 책상 접촉은 빼고 볼트 자리만 고정하므로
실제보다 많이 휘는 쪽으로 계산된다.
"""

import argparse
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

from . import specs
from .weight import FINE, LINE_WIDTH, SKIN, occupancy

BLOCK = (2, 2, 5)
CELL = FINE * np.array(BLOCK, dtype=float)
POISSON = 0.36
# 강성은 공개 자료의 낮은 값(PETG 1,500, PLA+ 1,973 MPa)에 0.8을 곱했다.
# 층 사이 인장강도도 공개 자료 값이다. 출처는 cad/README.md의 '강도 어림'에 적었다.
MATERIALS = {"PETG": {"modulus": 1200.0, "layer_strength": 29.4},
             "PLA+": {"modulus": 1580.0, "layer_strength": 31.2}}
FLIP_LOAD = 20.0


def modulus_field(solid, fill, perimeters):
    """벽과 위아래 껍질은 1, 속은 채움 비율의 제곱인 상대 탄성계수를 요소 크기로 평균한다."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    skin = round(SKIN / FINE)
    line = np.zeros((3, 3, 3), dtype=bool)
    line[1, 1, :] = True
    # 바닥 아래는 빈 공간으로 본다.
    padded = np.pad(solid, ((0, 0), (0, 0), (skin, skin)))
    inner = binary_erosion(padded, line, iterations=skin)[:, :, skin:-skin]
    value = np.zeros(solid.shape, dtype=np.float32)
    for k in range(solid.shape[2]):
        layer = solid[:, :, k]
        depth = distance_transform_edt(layer) * FINE - FINE / 2
        core = inner[:, :, k] & (depth > perimeters * LINE_WIDTH)
        value[:, :, k] = np.where(layer, np.where(core, fill**2, 1.0), 0.0)
    a, b, c = BLOCK
    nx, ny, nz = (n // s for n, s in zip(value.shape, BLOCK))
    return value.reshape(nx, a, ny, b, nz, c).mean(axis=(1, 3, 5))


def _brick():
    """비적합 변형 9개를 더한 8절점 육면체. 얇은 판의 휨을 요소 한 겹으로도 잡는다."""
    signs = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=float)
    lam = POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    mu = 1 / (2 * (1 + POISSON))
    elastic = np.diag([2 * mu] * 3 + [mu] * 3)
    elastic[:3, :3] += lam

    def strain(gradient):
        rows = np.zeros((6, 3 * len(gradient)))
        for n, (x, y, z) in enumerate(gradient):
            rows[:, 3*n:3*n+3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        return rows

    scale = 2 / CELL
    full = np.zeros((33, 33))
    for point in signs / np.sqrt(3):
        shape = np.array([[s[0] * (1+s[1]*point[1]) * (1+s[2]*point[2]),
                           s[1] * (1+s[0]*point[0]) * (1+s[2]*point[2]),
                           s[2] * (1+s[0]*point[0]) * (1+s[1]*point[1])] for s in signs]) / 8 * scale
        bubble = np.diag(-2 * point) * scale
        b = np.hstack((strain(shape), strain(bubble)))
        full += b.T @ elastic @ b * CELL.prod() / 8
    stiffness = full[:24, :24] - full[:24, 24:] @ np.linalg.solve(full[24:, 24:], full[24:, :24])
    center = np.array([[s[0], s[1], s[2]] for s in signs]) / 8 * scale
    return stiffness, elastic @ strain(center), signs


class Structure:
    def __init__(self, solid, low, fill, perimeters):
        self.relative = modulus_field(solid, fill, perimeters)
        self.elements = np.argwhere(self.relative > 0.02)
        self.scale = self.relative[tuple(self.elements.T)].astype(float)
        self.stiffness, self.stress_matrix, signs = _brick()
        dims = np.array(self.relative.shape) + 1
        corners = self.elements[:, None, :] + ((signs + 1) / 2).astype(int)[None]
        ids = np.ravel_multi_index(corners.reshape(-1, 3).T, dims)
        used, inverse = np.unique(ids, return_inverse=True)
        self.connect = inverse.reshape(-1, 8)
        self.nodes = np.array(np.unravel_index(used, dims)).T * CELL + low
        self.centers = (self.elements + 0.5) * CELL + low

    def solve(self, fixed, loads, tolerance=1e-6):
        """고정 자유도(참·거짓 배열)와 여러 하중 열에 대한 단위 탄성계수 변위."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu

        dof = (3 * self.connect[:, :, None] + np.arange(3)).reshape(len(self.connect), 24)
        rows = np.repeat(dof, 24, axis=1).ravel()
        columns = np.tile(dof, (1, 24)).ravel()
        values = (self.scale[:, None] * self.stiffness.ravel()).ravel()
        n = 3 * len(self.nodes)
        matrix = sp.csr_matrix((values, (rows, columns)), shape=(n, n))
        del rows, columns, values
        free = ~fixed
        matrix = matrix[free][:, free]
        # 12 mm 덩어리의 강체 운동을 거친 격자로 쓰는 2단계 전처리.
        points = self.nodes
        blocks = np.floor((points - points.min(0)) / 12).astype(int)
        _, group = np.unique(blocks, axis=0, return_inverse=True)
        group = group.ravel()
        middle = np.stack([np.bincount(group, points[:, a]) for a in range(3)], 1)
        middle /= np.bincount(group)[:, None]
        x, y, z = (points - middle[group]).T / 6
        one, zero = np.ones_like(x), np.zeros_like(x)
        rigid = np.array([[one, zero, zero, zero, z, -y], [zero, one, zero, -z, zero, x],
                          [zero, zero, one, y, -x, zero]]).transpose(2, 0, 1)
        r = np.repeat(np.arange(3 * len(points)), 6)
        c = (6 * group[:, None, None] + np.arange(6)).repeat(3, 1).ravel()
        coarse = sp.csr_matrix((rigid.ravel(), (r, c)), shape=(3 * len(points), 6 * (group.max() + 1)))
        coarse = coarse[free]
        small = (coarse.T @ matrix @ coarse).tocsc()
        small += sp.eye(small.shape[0], format="csc") * small.diagonal().max() * 1e-8
        factor = splu(small)
        diagonal = 1 / matrix.diagonal()[:, None]

        def precondition(v):
            return 0.7 * diagonal * v + coarse @ factor.solve(coarse.T @ v)

        b = loads[free]
        x = np.zeros_like(b)
        r = b.copy()
        z = precondition(r)
        p = z.copy()
        rho = (r * z).sum(0)
        target = tolerance * np.linalg.norm(b, axis=0)
        for step in range(6000):
            q = matrix @ p
            alpha = rho / (p * q).sum(0)
            x += alpha * p
            r -= alpha * q
            if (np.linalg.norm(r, axis=0) < target).all():
                break
            z = precondition(r)
            new = (r * z).sum(0)
            p = z + new / rho * p
            rho = new
        else:
            raise RuntimeError("유한요소 풀이가 수렴하지 않음")
        result = np.zeros((n, loads.shape[1]))
        result[free] = x
        return result

    def clamp(self, nodes):
        fixed = np.zeros(3 * len(self.nodes), dtype=bool)
        fixed[(3 * np.asarray(nodes)[:, None] + np.arange(3)).ravel()] = True
        return fixed

    def stress(self, displacement):
        """요소 중심 응력(xx, yy, zz, xy, yz, zx). 탄성계수와 무관한 값이다."""
        local = displacement.reshape(-1, 3)[self.connect].reshape(-1, 24)
        return local @ self.stress_matrix.T * self.scale[:, None]


def _near(points, xy, radius):
    return np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1]) <= radius


def _stress_summary(structure, field, keep, strength):
    normal = field[:, 2]
    mises = np.sqrt(0.5 * ((field[:, 0]-field[:, 1])**2 + (field[:, 1]-field[:, 2])**2
                           + (field[:, 2]-field[:, 0])**2) + 3 * (field[:, 3:]**2).sum(1))
    worst = np.flatnonzero(keep)[normal[keep].argmax()]
    return {"layer_tension_max_mpa": float(normal[worst]),
            "layer_tension_at_mm": structure.centers[worst].round(1).tolist(),
            "layer_strength_ratio": float(strength / normal[worst]),
            "von_mises_max_mpa": float(mises[keep].max())}


def analyze_flip(mesh, fill, perimeters):
    solid, low = occupancy(mesh)
    structure = Structure(solid, low, fill, perimeters)
    nodes = structure.nodes
    screws = [specs.FLIP_MOVED_M4, (82, -13), (-82, 93), (82, 93)]
    fixed = structure.clamp(np.flatnonzero(
        (nodes[:, 2] < 0.1) & np.any([_near(nodes, p, 6) for p in screws], axis=0)))
    slope = np.tan(np.radians(specs.FLIP_ANGLE))
    top = specs.BELT_Z + np.maximum(nodes[:, 1], 0) * slope
    surface = (nodes[:, 2] > top - 5.6) & (nodes[:, 2] < top + 2.6)
    points = [(x, y) for x in (-70, 0, 23, 90) for y in (-15, 50, 95)]
    columns, labels = [], []
    for x, y in points:
        patch = np.flatnonzero(surface & _near(nodes, (x, y), 5))
        for name, axis in (("누름", 2), ("옆", 0), ("앞뒤", 1)):
            load = np.zeros(3 * len(nodes))
            load[3 * patch + axis] = -FLIP_LOAD / len(patch)
            columns.append(load)
            labels.append((name, x, y, patch, axis))
    # 세 방향 모두에 대해 가장 불리한 자리를 찾는다.
    keep = structure.scale > 0.5
    for point in screws:
        keep &= ~(_near(structure.centers, point, 9) & (structure.centers[:, 2] < 6))
    best, fields = {}, {}
    for start in range(0, len(columns), 12):
        displacement = structure.solve(fixed, np.array(columns[start:start+12]).T, 1e-5)
        for column, (name, x, y, patch, axis) in enumerate(labels[start:start+12]):
            local = displacement[:, column].reshape(-1, 3)[patch]
            motion = float(np.linalg.norm(local.mean(0)))
            if motion > best.get(name, (0,))[0]:
                best[name] = (motion, x, y)
                fields[name] = structure.stress(displacement[:, column])
    result = {"elements": len(structure.elements), "load_n": FLIP_LOAD, "materials": {}}
    for material, data in MATERIALS.items():
        result["materials"][material] = {
            name: {"at_xy_mm": best[name][1:], "motion_mm": best[name][0] / data["modulus"],
                   **_stress_summary(structure, fields[name], keep, data["layer_strength"])}
            for name in best}
    return result


def screw_seat(torque=0.3, kept=0.2):
    """M4 너트가 2 mm 홈 바닥을 누르는 압력. torque는 N·m, kept는 재료가 눌려 풀린 뒤 남는 조임 비율이다."""
    preload = torque * 1000 / (0.2 * 4)
    area = 7**2 * sqrt(3) / 2 - pi * 4.5**2 / 4
    return {"torque_nm": torque, "preload_n": preload, "nut_area_mm2": area, "pressure_mpa": preload / area,
            "strength_ratio": {name: data["layer_strength"] * area / preload for name, data in MATERIALS.items()},
            "kept_fraction": kept, "kept_preload_n": preload * kept}


def section_table(solid, low, step=5.0):
    """수평 단면마다 넓이와 두 축 단면계수를 구해 가장 약한 높이를 찾는다."""
    rows = []
    for k in range(0, solid.shape[2], round(step / FINE)):
        points = np.argwhere(solid[:, :, k]) * FINE
        if not len(points):
            continue
        centered = points - points.mean(0)
        inertia = (centered**2).sum(0) * FINE**2
        modulus = inertia / abs(centered).max(0)
        rows.append({"z_mm": float(low[2] + (k + 0.5) * FINE), "area_mm2": float(len(points) * FINE**2),
                     "section_modulus_mm3": [float(modulus[1]), float(modulus[0])]})
    return rows


def main():
    from .verify_parts import load_stl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stl", type=Path, help="뒤집기 받침 STL")
    parser.add_argument("output", type=Path, help="결과 JSON")
    parser.add_argument("--fill", type=int, help="카탈로그와 다른 채움 비율로 계산")
    args = parser.parse_args()
    part = next(part for part in specs.PARTS if part.key == "flip")
    fill = args.fill or part.fill
    mesh = load_stl(args.stl)
    result = analyze_flip(mesh, fill / 100, part.perimeters)
    rows = section_table(*occupancy(mesh))
    middle = [row for row in rows if row["z_mm"] < specs.BELT_Z - specs.FLIP_PLATE - 1]
    result["weakest_section"] = min(middle, key=lambda row: min(row["section_modulus_mm3"]))
    result["m4_seat"] = screw_seat()
    result.update(fill_percent=fill, perimeters=part.perimeters, volume_cm3=mesh.volume / 1000)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
