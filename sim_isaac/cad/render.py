"""출력 메시의 정면·측면·평면·등각 확인 시트."""

from pathlib import Path

VIEWS = (("정면", 0, 0), ("측면", 90, 0), ("평면", 0, 90), ("등각", 34, 28))
ARM_STAND_VIEWS = (("아래 등각", 34, -48), ("아래", 0, -90), ("위", 0, 90), ("등각", 34, 28))
PALETTE = {"PETG": (82, 159, 176), "PLA": (127, 167, 115), "TPU 95A": (234, 162, 92)}


def font(size):
    from PIL import ImageFont

    noto = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if noto.is_file():
        return ImageFont.truetype(str(noto), size=size, index=1)
    return ImageFont.load_default(size=size)


def project(mesh, azimuth, elevation):
    import numpy as np

    a, e = np.deg2rad([azimuth, elevation])
    view = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    right = np.array([np.cos(a), np.sin(a), 0])
    up = np.cross(view, right)
    return mesh.vertices @ np.array([right, up, view]).T, view


def draw_mesh(image, mesh, view, color, bounds, ghost=None):
    import numpy as np
    from PIL import ImageDraw

    x, y, width, height = bounds
    projected, normal = project(mesh, *view)
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    scale = min((width - 12) / max(hi[0] - lo[0], 0.1),
                (height - 12) / max(hi[1] - lo[1], 0.1))
    if ghost is not None:
        projection, _ = project(ghost, *view)
        lo, hi = projection.min(axis=0), projection.max(axis=0)
        scale = min((width-12)/max(hi[0]-lo[0], 0.1), (height-12)/max(hi[1]-lo[1], 0.1))
    center = (lo + hi) / 2
    draw = ImageDraw.Draw(image)

    def points(triangle):
        xy = (triangle[:, :2] - center[:2]) * scale
        xy[:, 1] *= -1
        return [tuple(p) for p in xy + [x + width / 2, y + height / 2]]

    if ghost is not None:
        original_hull = ghost.convex_hull
        hull_projection, _ = project(original_hull, *view)
        for triangle in hull_projection[original_hull.faces]:
            draw.polygon(points(triangle), fill=(219, 225, 231))
    pixels = np.asarray(image.crop((x, y, x + width, y + height))).copy()
    depth_buffer = np.full((height, width), -np.inf)
    screen = projected.copy()
    screen[:, :2] = (screen[:, :2] - center[:2]) * (scale, -scale) + (width/2, height/2)
    light = np.array([-0.35, -0.55, 0.76])
    lighting = 0.64 + 0.36 * np.clip(mesh.face_normals @ light, -0.7, 1)
    for index in np.flatnonzero(mesh.face_normals @ normal > 1e-7):
        triangle = screen[mesh.faces[index]]
        left, top = np.maximum(0, np.floor(triangle[:, :2].min(axis=0)).astype(int))
        right, bottom = np.minimum((width, height), np.ceil(triangle[:, :2].max(axis=0)).astype(int))
        if left >= right or top >= bottom:
            continue
        a, b, c = triangle
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-10:
            continue
        rows, columns = np.ogrid[top:bottom, left:right]
        dy, dx = rows + 0.5 - a[1], columns + 0.5 - a[0]
        u = (dx * ac[1] - dy * ac[0]) / det
        v = (dy * ab[0] - dx * ab[1]) / det
        depth = a[2] + u * ab[2] + v * ac[2]
        current = depth_buffer[top:bottom, left:right]
        draw_here = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (depth > current)
        current[draw_here] = depth[draw_here]
        pixels[top:bottom, left:right][draw_here] = np.array(color) * lighting[index]
    from PIL import Image

    image.paste(Image.fromarray(pixels), (x, y))


def part_sheet(part, mesh, path, original=None):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1080, 820), "#f0f3f6")
    draw = ImageDraw.Draw(image)
    draw.text((27, 18), f"{part.number}  {part.name.replace('_', ' ')}", fill="#182730", font=font(28))
    extents = " × ".join(f"{value:.2f}" for value in mesh.extents)
    draw.text((27, 55), f"{extents} mm   /   출력 {part.orientation}", fill="#435767", font=font(18))
    views = ARM_STAND_VIEWS if part.number == "05" else VIEWS
    for index, (name, azimuth, elevation) in enumerate(views):
        x, y = 20 + (index % 2) * 520, 95 + (index // 2) * 355
        draw.rounded_rectangle((x, y, x + 510, y + 345), radius=12, fill="white")
        draw.text((x + 16, y + 10), name, fill="#435767", font=font(19))
        draw_mesh(image, mesh, (azimuth, elevation), PALETTE[part.material],
                  (x+20, y+44, 470, 276), ghost=original)
    image.save(path, optimize=True)


def finger_sections(key, original, mesh, path):
    from PIL import Image, ImageDraw
    import numpy as np

    axis = 2 if key == "fixed" else 1
    positions = (-47, -60, -77, -91) if axis == 2 else (-20, -39, -59, -72)
    image = Image.new("RGB", (1000, 750), "#f0f3f6")
    draw = ImageDraw.Draw(image)
    draw.text((22, 20), "SO-101 단면 비교   회색 원본 · 파란색 수정", font=font(25), fill="#182730")
    for index, position in enumerate(positions):
        x, y = 22 + (index % 2)*485, 66 + (index // 2)*325
        draw.rectangle((x, y, x+469, y+311), fill="white")
        draw.text((x+12, y+8), f"{'xyz'[axis]} = {position} mm", font=font(20), fill="#182730")
        direction = np.eye(3)[axis]
        other = [i for i in range(3) if i != axis]
        for candidate, color in ((original, "#a8aab3"), (mesh, "#167b98")):
            section = candidate.section(direction, direction * position)
            if section is None:
                continue
            for entity in section.entities:
                xy = section.vertices[entity.points][:, other] * [3.5, -3.5]
                draw.line([tuple(p) for p in xy+[x+242, y+164]], fill=color, width=2)
    image.save(path, optimize=True)


def overview(parts, path):
    from PIL import Image, ImageDraw

    columns = 6
    rows = (len(parts) + columns - 1) // columns
    image = Image.new("RGB", (1476, 103 + 190 * rows), "#e8eef2")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "OmniScan  실물 스캔 셀", fill="#182730", font=font(31))
    draw.text((24, 61), "파라메트릭 출력 부품 · 등각도 · 치수 단위 mm", fill="#526573", font=font(17))
    for index, (part, mesh) in enumerate(parts):
        x, y = 12 + index % columns * 244, 96 + index // columns * 190
        draw.rounded_rectangle((x, y, x+235, y+181), radius=9, fill="white")
        draw_mesh(image, mesh, (34, 28), PALETTE[part.material], (x+8, y+9, 218, 126))
        draw.text((x+10, y+134), f"{part.number}  {part.name.replace('_', ' ')}",
                  fill="#182730", font=font(13))
        draw.text((x+10, y+155), " × ".join(f"{d:.1f}" for d in mesh.extents),
                  fill="#526573", font=font(13))
    image.quantize(colors=192).save(path, optimize=True)
