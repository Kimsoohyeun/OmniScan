"""STL에서 필라멘트 무게와 서포트 양을 어림한다. 슬라이서 값이 아니라 부품끼리 비교하는 값이다."""

import argparse
import json
from pathlib import Path

import numpy as np

LINE_WIDTH = 0.45
SKIN = 1.0
FINE = 0.5
BRIDGE_LIMIT = 45.0  # 양 끝이 받쳐진 천장은 이 길이까지 서포트 없이 잇는다.
SUPPORT_DENSITY = 0.15
DENSITY = {"PLA": 1.24, "PLA+": 1.24, "PETG": 1.27, "TPU 95A": 1.21}


def occupancy(mesh, cell=FINE):
    """세로 광선의 홀짝으로 메시 내부를 채운 3차원 배열과 원점을 돌려준다."""
    low = np.floor(mesh.bounds[0]) - 1
    low[2] = 0
    size = np.ceil((mesh.bounds[1] - low) / cell).astype(int) + np.array([2, 2, 1])
    size[:2] += -size[:2] % 4
    size[2] += -size[2] % 5
    counts = np.zeros(size + [0, 0, 1], dtype=np.int16)
    # 꼭짓점과 모서리를 피하도록 광선을 아주 조금 옮긴다.
    shift = np.array([0.00137, 0.00211])
    for tri in mesh.triangles:
        a, b, c = tri
        det = (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])
        if abs(det) < 1e-9:
            continue
        first = np.maximum(np.floor((tri[:, :2].min(0) - low[:2]) / cell - 1).astype(int), 0)
        last = np.minimum(np.ceil((tri[:, :2].max(0) - low[:2]) / cell + 1).astype(int), size[:2])
        i, j = np.mgrid[first[0]:last[0], first[1]:last[1]]
        x = low[0] + (i + 0.5) * cell + shift[0] - a[0]
        y = low[1] + (j + 0.5) * cell + shift[1] - a[1]
        u = (x * (c[1]-a[1]) - y * (c[0]-a[0])) / det
        v = (y * (b[0]-a[0]) - x * (b[1]-a[1])) / det
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[2] + u[hit] * (b[2]-a[2]) + v[hit] * (c[2]-a[2])
        k = np.clip(np.ceil((z - low[2]) / cell - 0.5 - 1e-6).astype(int), 0, size[2])
        np.add.at(counts, (i[hit], j[hit], k), 1)
    return (np.cumsum(counts, axis=2)[:, :, :-1] % 2).astype(bool), low


def filament_grams(mesh, fill, perimeters, material):
    """옆면은 벽 겹수, 위아래 면은 1 mm를 꽉 찬 것으로 보고 나머지에 채움 비율을 곱한다."""
    volume = mesh.volume / 1000
    side = mesh.area_faces[abs(mesh.face_normals[:, 2]) < 0.7].sum() / 100
    flat = mesh.area / 100 - side
    shell = min(volume, side * perimeters * LINE_WIDTH / 10 + flat * SKIN / 10)
    return (shell + (volume - shell) * fill) * DENSITY[material]


def _chords(ceiling, held, axis):
    """천장 화소를 지나는 직선에서 받쳐진 두 끝 사이의 길이. 한쪽이라도 허공이면 무한대다."""
    ceiling, held = np.moveaxis(ceiling, axis, 0), np.moveaxis(held, axis, 0)
    n = len(ceiling)
    index = np.arange(n)[:, None]
    # 붙어 있는 천장 구간의 앞뒤에서 처음 만나는 칸을 찾는다.
    before = np.maximum.accumulate(np.where(ceiling, -1, index), axis=0)
    after = np.minimum.accumulate(np.where(ceiling, n, index)[::-1], axis=0)[::-1]
    columns = np.arange(ceiling.shape[1])[None]
    ok = (before >= 0) & (after < n)
    ok &= held[np.clip(before, 0, n-1), columns] & held[np.clip(after, 0, n-1), columns]
    length = np.where(ceiling & ok, (after - before - 1) * FINE, np.inf)
    return np.moveaxis(length, 0, axis)


def printability(mesh):
    """1 mm 층마다 받쳐지지 않는 자리를 찾아 브리지 길이, 서포트, 떨어진 섬, 막힌 공간을 잰다."""
    from scipy.ndimage import binary_dilation, label

    solid, low = occupancy(mesh)
    y, x = np.ogrid[-3:4, -3:4]
    disk = x * x + y * y <= 2.5**2  # 1 mm 위에서 1.25 mm까지. 45° 면은 통과하고 눈금 오차를 허용한다.
    longest, support, islands, spots = 0.0, 0.0, 0, []
    for k in range(2, solid.shape[2], 2):
        layer, below = solid[:, :, k], solid[:, :, k-2]
        if not layer.any():
            continue
        reach = binary_dilation(below, disk)
        hanging = layer & ~reach
        parts, count = label(layer, np.ones((3, 3)))
        rested = set(np.unique(parts[reach & layer]))
        islands += sum(number not in rested for number in range(1, count + 1))
        if not hanging.any():
            continue
        span = np.minimum(_chords(hanging, layer & reach, 0), _chords(hanging, layer & reach, 1))
        bridge = hanging & (span <= BRIDGE_LIMIT)
        if bridge.any():
            longest = max(longest, float(span[bridge].max()))
        for i, j in np.argwhere(hanging & ~bridge):
            column = np.flatnonzero(solid[i, j, :k])
            support += (k - (column[-1] + 1 if len(column) else 0)) * FINE**3 / 1000
        if (hanging & ~bridge).sum() * FINE**2 > 4:
            spots.append({"z_mm": k * FINE, "area_mm2": float((hanging & ~bridge).sum() * FINE**2)})
    outside, _ = label(np.pad(~solid, 1, constant_values=True))
    closed = float((outside[1:-1, 1:-1, 1:-1][~solid] != outside[0, 0, 0]).sum() * FINE**3)
    return {"longest_bridge_mm": longest, "support_volume_cm3": support, "support_layers": spots,
            "floating_islands": islands, "closed_void_mm3": closed}


def main():
    from .order import part_path
    from .specs import PARTS
    from .verify_parts import load_stl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="generate가 만든 발주 폴더")
    parser.add_argument("output", type=Path, help="결과 JSON")
    args = parser.parse_args()
    rows, totals = [], {}
    for part in (part for part in PARTS if part.ordered):
        mesh = load_stl(part_path(args.directory, part, "stl"))
        checks = printability(mesh)
        grams = filament_grams(mesh, part.fill / 100, part.perimeters, part.material)
        support = checks["support_volume_cm3"] * SUPPORT_DENSITY * DENSITY[part.material]
        rows.append({"part": part.stem, "color": part.color, "fill": part.fill, "perimeters": part.perimeters,
                     "quantity": part.qty, "each_g": grams, "each_support_g": support,
                     "volume_cm3": mesh.volume / 1000, **checks})
        key = f"{part.material} {part.color}"
        total = totals.setdefault(key, {"part_g": 0.0, "with_support_g": 0.0})
        total["part_g"] += grams * part.qty
        total["with_support_g"] += (grams + support) * part.qty
    everything = {name: sum(total[name] for total in totals.values()) for name in ("part_g", "with_support_g")}
    report = {"parts": rows, "totals": totals, "all": everything}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in sorted(rows, key=lambda row: -row["each_g"] * row["quantity"]):
        print(f"{row['each_g'] * row['quantity']:6.0f} g  서포트 {row['each_support_g'] * row['quantity']:4.0f} g  {row['part']}")
    print(json.dumps({"totals": totals, "all": everything}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
