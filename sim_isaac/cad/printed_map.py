"""전체 셀에서 3D 출력 부품과 합판·기성품이 들어가는 자리를 그린 안내도.

실행:
    SO101_DIR=<SO101 경로> python -m sim_isaac.cad.printed_map sim_isaac/images/printed_parts_map.png
"""

import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import assembly, plywood, plywood_check, specs, turntable
from .geometry import Axis, box, cylinder, hex_prism

PALETTE = {
    "print": (255, 128, 32),
    "plywood": (200, 156, 102),
    "wood": (232, 218, 192),
    "gray": (176, 182, 190),
    "arm": (120, 132, 150),
}
GRAY_LAYOUT = {
    "벨트", "검사 아크릴", "홈 센서 PCB", "OV5640", "카메라 하향 배선",
    "상류 벨트 프레임", "하류 벨트 프레임", "뒤 테이프", "앞 테이프",
    "뒤 옆단면", "앞 옆단면", "뒤 날개", "앞 날개",
}


def _tessellate(shape, tol=0.15):
    vertices, faces = shape.tessellate(tol, 0.25)
    return np.array([[p.X, p.Y, p.Z] for p in vertices]), np.array(faces)


def _raster(tris, width, height):
    """삼각형 배열 (n, 3, 3)의 화면 (x, y)와 깊이 z(작을수록 앞)를 래스터화한다."""
    zb = np.full(width * height, np.inf, np.float32)
    ib = np.full(width * height, -1, np.int32)
    lo = np.floor(tris[:, :, :2].min(1)).astype(int)
    hi = np.ceil(tris[:, :, :2].max(1)).astype(int)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = (np.abs(den) > 1e-9) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < width) & (lo[:, 1] < height)
    size = (hi - lo).max(1) + 1

    def frag(k, x, y):
        px, py = x + 0.5, y + 0.5
        d = den[k][:, None]
        va, vb, vc = a[k], b[k], c[k]
        w0 = ((vb[:, 1] - vc[:, 1])[:, None] * (px - vc[:, 0][:, None])
              + (vc[:, 0] - vb[:, 0])[:, None] * (py - vc[:, 1][:, None])) / d
        w1 = ((vc[:, 1] - va[:, 1])[:, None] * (px - vc[:, 0][:, None])
              + (va[:, 0] - vc[:, 0])[:, None] * (py - vc[:, 1][:, None])) / d
        w2 = 1 - w0 - w1
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (x >= 0) & (y >= 0) & (x < width) & (y < height)
        z = (w0 * va[:, 2][:, None] + w1 * vb[:, 2][:, None] + w2 * vc[:, 2][:, None])[mask].astype(np.float32)
        idx = (y * width + x)[mask]
        tri_id = np.broadcast_to(k[:, None], mask.shape)[mask]
        order = np.lexsort((z, idx))
        idx, z, tri_id = idx[order], z[order], tri_id[order]
        first = np.ones(len(idx), bool)
        first[1:] = idx[1:] != idx[:-1]
        idx, z, tri_id = idx[first], z[first], tri_id[first]
        near = z < zb[idx]
        zb[idx[near]] = z[near]
        ib[idx[near]] = tri_id[near]

    prev = 0
    for n in (3, 5, 9, 17, 33, 65):
        ids = np.nonzero(ok & (size <= n) & (size > prev))[0]
        prev = n
        if not len(ids):
            continue
        step = max(1, int(6e6 // (n * n)))
        gx, gy = np.meshgrid(np.arange(n), np.arange(n))
        gx, gy = gx.ravel(), gy.ravel()
        for s in range(0, len(ids), step):
            k = ids[s:s + step]
            frag(k, lo[k, 0][:, None] + gx, lo[k, 1][:, None] + gy)
    for k in np.nonzero(ok & (size > 65))[0]:
        x0, y0 = max(lo[k, 0], 0), max(lo[k, 1], 0)
        x1, y1 = min(hi[k, 0], width - 1), min(hi[k, 1], height - 1)
        for ys in range(y0, y1 + 1, 400):
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(ys, min(ys + 400, y1 + 1)))
            frag(np.array([k]), gx.ravel()[None], gy.ravel()[None])
    return zb.reshape(height, width), ib.reshape(height, width)


class Camera:
    def __init__(self, az, el, target, dist, focal, width, height):
        a, e = np.radians([az, el])
        direction = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
        self.pos = np.array(target, float) + direction * dist
        self.fw = -direction
        self.r = np.array([np.cos(a), np.sin(a), 0.0])
        self.u = np.cross(self.r, self.fw)
        self.f, self.W, self.H = focal, width, height

    def __call__(self, points):
        q = np.asarray(points, float) - self.pos
        z = q @ self.fw
        return np.stack([self.W / 2 + self.f * (q @ self.r) / z,
                         self.H / 2 - self.f * (q @ self.u) / z, z], -1)


def _flatten(parts):
    verts = [p[2][p[3]] for p in parts]
    colors = [np.tile(PALETTE[p[1]], (len(p[3]), 1)) for p in parts]
    pids = [np.full(len(p[3]), i) for i, p in enumerate(parts)]
    return np.vstack(verts).astype(float), np.vstack(colors).astype(float), np.concatenate(pids)


def _render(parts, ghost, cam, light=(-0.45, -0.5, 0.95), bg=(255, 255, 255), alpha=0.38):
    verts, col, pid = _flatten(parts)
    w, h = cam.W, cam.H
    proj = cam(verts.reshape(-1, 3)).reshape(-1, 3, 3)
    q = proj.copy()
    q[..., 2] = -1 / proj[..., 2]
    zb, ib = _raster(q, w, h)
    normals = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    ldir = np.array(light) / np.linalg.norm(light)
    lr = np.cross([0, 0, 1], ldir)
    lr /= np.linalg.norm(lr)
    lu = np.cross(ldir, lr)
    all_v = verts.reshape(-1, 3)
    sx, sy, sz = all_v @ lr, all_v @ lu, -(all_v @ ldir)
    sm = 2600
    scale = (sm - 20) / max(np.ptp(sx), np.ptp(sy))
    ox, oy = sx.min(), sy.min()
    sproj = np.stack([(sx - ox) * scale + 10, (sy - oy) * scale + 10, sz], -1).reshape(-1, 3, 3)
    sb, _ = _raster(sproj, sm, sm)

    mask = ib >= 0
    tri = ib[mask]
    z = -1 / zb[mask]
    yy, xx = np.nonzero(mask)
    ray = ((xx + 0.5 - w / 2) / cam.f)[:, None] * cam.r + (-(yy + 0.5 - h / 2) / cam.f)[:, None] * cam.u + cam.fw
    pos = cam.pos + ray * z[:, None]
    n = normals[tri]
    n = np.where((n * ray).sum(1)[:, None] > 0, -n, n)
    lx, ly, lz = ((pos @ lr) - ox) * scale + 10, ((pos @ lu) - oy) * scale + 10, -(pos @ ldir)
    sh = np.zeros(len(pos))
    samples = 0
    for dx in (-2, -0.7, 0.7, 2):
        for dy in (-2, -0.7, 0.7, 2):
            i = np.clip((lx + dx).astype(int), 0, sm - 1)
            j = np.clip((ly + dy).astype(int), 0, sm - 1)
            sh += lz < sb[j, i] + 2.2 + 2.0 * (1 - np.abs(n @ ldir))
            samples += 1
    sh /= samples
    lam = np.clip(n @ ldir, 0, 1)
    lit = 0.60 + 0.10 * n[:, 2] + 0.36 * lam * sh
    img = np.empty((h, w, 3))
    img[:] = bg
    img[mask] = np.clip(col[tri] * lit[:, None], 0, 255)

    nm = np.zeros((h, w, 3))
    nm[mask] = n
    zm = np.full((h, w), 1e5)
    zm[mask] = z
    pm = np.full((h, w), -1)
    pm[mask] = pid[tri]
    edge = np.zeros((h, w), bool)
    for ax in (0, 1):
        dn = (nm * np.roll(nm, 1, ax)).sum(-1) < 0.80
        dp = pm != np.roll(pm, 1, ax)
        dz = np.abs(zm - np.roll(zm, 1, ax)) > zm * 0.008
        edge |= (dn | dp | dz) & (mask | np.roll(mask, 1, ax))
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3))) > 0
    img[edge] *= 0.42

    if ghost:
        v2, c2, _ = _flatten(ghost)
        p2 = cam(v2.reshape(-1, 3)).reshape(-1, 3, 3)
        p2[..., 2] = -1 / p2[..., 2]
        z2, i2 = _raster(p2, w, h)
        n2 = np.cross(v2[:, 1] - v2[:, 0], v2[:, 2] - v2[:, 0])
        n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12
        g = (i2 >= 0) & (z2 < zb)
        s = 0.72 + 0.28 * np.abs(n2[i2[g]] @ ldir)
        img[g] = img[g] * (1 - alpha) + np.clip(c2[i2[g]] * s[:, None] * 1.15, 0, 255) * alpha
        occ = i2 >= 0
        ed = occ ^ (cv2.erode(occ.astype(np.uint8), np.ones((3, 3))) > 0)
        ed &= g
        img[ed] *= 0.6
    return np.clip(img, 0, 255).astype(np.uint8)


def _load_arms(so101_dir):
    if not so101_dir:
        return [], (180.0, 225.0, 295.0)
    import trimesh

    urdf_path = Path(so101_dir) / "so101_new_calib.urdf"
    if not urdf_path.is_file():
        return [], (180.0, 225.0, 295.0)
    root = ET.parse(urdf_path).getroot()

    def origin_matrix(elem):
        mat = np.eye(4)
        if elem is not None:
            mat = trimesh.transformations.euler_matrix(*map(float, elem.get("rpy", "0 0 0").split()))
            mat[:3, 3] = list(map(float, elem.get("xyz", "0 0 0").split()))
        return mat

    joints = {j.find("child").get("link"): j for j in root.iter("joint") if j.find("child") is not None}

    def fk(link, q):
        if link not in joints:
            return np.eye(4)
        j = joints[link]
        mat = fk(j.find("parent").get("link"), q) @ origin_matrix(j.find("origin"))
        if j.get("type") == "revolute":
            mat = mat @ trimesh.transformations.rotation_matrix(np.radians(q.get(j.get("name"), 0)), [0, 0, 1])
        return mat

    def build_arm(xy, q):
        base = trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 0, 1])
        base[:3, 3] = [xy[0], xy[1] + specs.ARM2_BASE_AXIS_X, specs.ARM_Z]
        vs, fs, count = [], [], 0
        for link in root.iter("link"):
            for vis in link.findall("visual"):
                mesh = trimesh.load(Path(so101_dir) / vis.find("geometry/mesh").get("filename"))
                mat = fk(link.get("name"), q) @ origin_matrix(vis.find("origin"))
                v = (mesh.vertices @ mat[:3, :3].T + mat[:3, 3]) * 1000
                v = v @ base[:3, :3].T + base[:3, 3]
                vs.append(v)
                fs.append(mesh.faces + count)
                count += len(v)
        tip = fk("gripper_frame_link", q)[:3, 3] * 1000 @ base[:3, :3].T + base[:3, 3]
        return np.vstack(vs), np.vstack(fs), tip

    ghosts = []
    arm2_tip = (180.0, 225.0, 295.0)
    poses = (
        ("흰 팔", -125, dict(shoulder_pan=130, shoulder_lift=-45, elbow_flex=35, wrist_flex=70, gripper=20)),
        ("검은 팔", 125, dict(shoulder_pan=-130, shoulder_lift=-45, elbow_flex=35, wrist_flex=70, gripper=20)),
    )
    for name, x, q in poses:
        v, f, tip = build_arm((x, specs.ARM_AXES_Y), q)
        ghosts.append((name, "arm", v, f))
        if name == "검은 팔":
            arm2_tip = tuple(tip)
    return ghosts, arm2_tip


def _build_scene(so101_dir):
    layout = assembly.layout_parts(specs.CRADLE_LIFT[0])
    main = []
    for key, shape in layout.items():
        if key in ("Arm 1 받침", "Arm 2 받침"):
            continue
        color = "gray" if key in GRAY_LAYOUT else "print"
        main.append((key, color, *_tessellate(shape)))
    # 두 팔 받침은 12 mm 합판 직접 제작 형상으로 교체한다.
    for stand in plywood.STANDS:
        for name, shape in plywood_check.solids(stand).items():
            if name.startswith("팔 "):
                continue
            placed = shape.translate((*stand.origin, 0))
            kind = "gray" if "꺾쇠" in name else "plywood"
            main.append((f"{stand.name} {name}", kind, *_tessellate(placed)))
    board_y = plywood.BOARD[1] / 2 - plywood.BELT_ON_BOARD[1]
    main.append(("바닥판", "wood", *_tessellate(box(*plywood.BOARD, plywood.THICKNESS, y=board_y, z=-plywood.THICKNESS))))
    ab = layout["Astra S 어댑터"].bounding_box()
    main.append(("Astra 카메라", "gray", *_tessellate(box(165, 40, 30, y=ab.min.Y + 27, z=ab.min.Z - 32))))

    ghosts, arm2_tip = _load_arms(so101_dir)

    # 턴테이블 분해도
    exploded = []

    def put(name, color, shape):
        exploded.append((name, color, *_tessellate(shape, 0.08)))

    plat = turntable.platter(0).shape
    ring = turntable.ring(22.15).shape

    def bearing(z):
        return cylinder(22, 7, z=z) - cylinder(8, 7.2, z=z - 0.1)

    z = 330
    put("볼트", "gray", cylinder(8, 50, z=z + 45) + hex_prism(13, 5.3, z + 95))
    put("상판", "print", plat.translate((0, 0, z)))
    put("감지편 블록", "print", turntable.flag_mount(0).shape.translate((0, -53, z - 24)))
    put("감지편", "print", turntable.flag(0).shape.rotate(Axis.Z, 180).translate((0, -74, z - 34)))
    put("위 스페이서", "print", turntable.spacer(specs.TOP_SPACER_LENGTH).shape.translate((0, 0, z - 22)))
    put("위 베어링", "gray", bearing(z - 42))
    put("위 링", "print", ring.translate((0, 0, z - 64)))
    put("중간 스페이서", "print", turntable.spacer(specs.BEARING_SPACER_LENGTH).shape.translate((0, 0, z - 92)))
    put("하우징", "print", turntable.housing(0).shape.rotate(Axis.Z, 180).translate((0, 0, z - 190)))
    put("센서 브래킷", "print", turntable.sensor(0).shape.rotate(Axis.Z, 180).translate((0, -125, z - 190 + 51)))
    put("아래 링", "print", ring.rotate(Axis.X, 180).translate((0, 0, z - 200)))
    put("아래 베어링", "gray", bearing(z - 226))
    put("아래 스페이서", "print", turntable.spacer(specs.LOWER_SPACER_LENGTH).shape.translate((0, 0, z - 238)))
    put("커플러", "print", turntable.coupler(3.0).shape.translate((0, 0, z - 264)))
    put("모터", "gray", (cylinder(28, 19, z=z - 300) + cylinder(9, 1.5, z=z - 281)
                         + cylinder(5, 9, z=z - 280) + box(42, 7, 1, z=z - 282)))
    return main, ghosts, exploded, arm2_tip


def _font(size, bold=True):
    name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    path = Path("/usr/share/fonts/opentype/noto") / name
    if path.is_file():
        return ImageFont.truetype(str(path), size, index=1)
    return ImageFont.load_default(size=size)


def render_map(output: Path, so101_dir=None):
    main, ghosts, exploded, arm2_tip = _build_scene(so101_dir)
    ss = 2
    mw, mh = 1840, 1620
    ew, eh = 760, 1400
    cam = Camera(22, 40, (18, 28, 205), 2300, 3000 * ss, mw * ss, mh * ss)
    img_main = Image.fromarray(_render(main, ghosts, cam)).resize((mw, mh), Image.LANCZOS)
    cam_ex = Camera(22, 24, (0, -14, 205), 1500, 4650 * ss, ew * ss, eh * ss)
    img_ex = Image.fromarray(_render(exploded, None, cam_ex)).resize((ew, eh), Image.LANCZOS)

    tw, th = 2680, 1780
    canvas = Image.new("RGB", (tw, th), "white")
    ox, oy = 0, 130
    canvas.paste(img_main, (ox, oy))
    px, py = 1875, 330
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((1865, 195, 2650, 1705), 24, fill=(246, 247, 249), outline=(205, 210, 216), width=2)
    mask = Image.fromarray(255 - np.asarray(img_ex.convert("L").point(lambda v: 255 if v >= 254 else 0)))
    canvas.paste(img_ex, (px, py), mask)
    draw = ImageDraw.Draw(canvas)

    ink = (28, 34, 42)
    col_map = {
        "print": (214, 92, 0),
        "wood": (138, 90, 38),
        "gray": (110, 118, 128),
    }

    def scr(p):
        q = cam(np.array([p], float))[0]
        return (ox + q[0] / ss, oy + q[1] / ss)

    def esc(p):
        q = cam_ex(np.array([p], float))[0]
        return (px + q[0] / ss, py + q[1] / ss)

    def dash(a, b, color=(120, 128, 138)):
        a, b = np.array(a), np.array(b)
        n = int(np.linalg.norm(b - a) // 18)
        for i in range(0, n, 2):
            draw.line([tuple(a + (b - a) * i / n), tuple(a + (b - a) * min(1, (i + 1) / n))], fill=color, width=3)

    def label(badge, name, sub, at, pos, size=32, kind="print"):
        f_main, f_sub = _font(size), _font(int(size * 0.72), False)
        f_badge = _font(int(size * 0.76))
        bh = int(size * 1.32)
        bw = int(draw.textlength(badge, f_badge)) + 20 if badge else 0
        bw = max(bw, bh) if badge else 0
        tw_text = max(draw.textlength(name, f_main), draw.textlength(sub, f_sub) if sub else 0)
        h = int(size * 1.45) + (int(size * 1.04) if sub else 0)
        x, y = pos
        pad = 12
        left = (bw + 12) if badge else 0
        bx = (x - pad, y - 8, x + left + tw_text + pad, y + h + 4)
        col = col_map[kind]
        ax = min(max(at[0], bx[0]), bx[2])
        ay = min(max(at[1], bx[1]), bx[3])
        draw.line([(ax, ay), at], fill=col, width=4)
        draw.ellipse((at[0] - 8, at[1] - 8, at[0] + 8, at[1] + 8), fill=col, outline="white", width=2)
        draw.rounded_rectangle(bx, 12, fill="white", outline=col, width=3)
        if badge:
            draw.rounded_rectangle((x, y + 2, x + bw, y + 2 + bh), bh // 2, fill=col)
            draw.text((x + bw / 2, y + 2 + bh / 2), badge, font=f_badge, fill="white", anchor="mm")
        text_color = (90, 98, 108) if kind == "gray" else ink
        draw.text((x + left, y + bh / 2 + 2), name, font=f_main, fill=text_color, anchor="lm")
        if sub:
            draw.text((x + left, y + int(size * 1.94)), sub, font=f_sub, fill=(90, 98, 108), anchor="lm")

    def marker(badge, p, kind="print"):
        q = scr(p)
        f_b = _font(22)
        bw = max(38, int(draw.textlength(badge, f_b)) + 16)
        bh = 36
        draw.rounded_rectangle((q[0] - bw / 2, q[1] - bh / 2, q[0] + bw / 2, q[1] + bh / 2),
                               bh // 2, fill=col_map[kind], outline="white", width=2)
        draw.text(q, badge, font=f_b, fill="white", anchor="mm")

    # 제목과 범례
    draw.text((44, 24), "실물 스캔 셀: 3D 출력 부품과 합판·기성품 위치", font=_font(54), fill=ink)
    ly = 108
    legend = [
        (col_map["print"], "주황색 = 3D 출력 부품 (39종 65개, 발주 번호 표시)"),
        (col_map["wood"], "나무색 = 12 mm 합판 직접 제작 (바닥판 · 팔 받침 2개)"),
        (col_map["gray"], "회색 = 보유·구매품 (벨트, 팔, 카메라, 모터 등)"),
    ]
    lx = 46
    for swatch, text in legend:
        draw.rounded_rectangle((lx, ly + 4, lx + 26, ly + 30), 6, fill=swatch)
        draw.text((lx + 36, ly), text, font=_font(27, False), fill=(68, 76, 86))
        lx += int(draw.textlength(text, _font(27, False))) + 76

    dash(scr((0, 60, 618)), scr((0, 0, 76)))
    dash(scr((-125, -330, 335)), scr((-125, -330, -12)))

    main_labels = [
        ("합판", "흰 팔 받침", "12 mm 합판 제작 · 발주 제외", (-178, 110, 70), (44, 625), "wood"),
        ("합판", "검은 팔 받침", "12 mm 합판 제작 · 발주 제외", (183, 120, 100), (1325, 530), "wood"),
        ("16", "뒤집기 경사받침", "1개 · 45° 창으로 경량화 (256 g)", (78, -172, 68), (680, 1525), "print"),
        ("13", "턴테이블 상판", "2개 · 무광 검정·민트 교체", (-8, 185, 95), (295, 455), "print"),
        ("12a", "턴테이블 카메라 기둥", "기둥 1 · 높이판 4 · 힌지받침 1", (12, 314, 210), (1110, 385), "print"),
        ("11", "검사 카메라 하우징", "1개", (300, -10, 30), (1415, 1245), "print"),
        ("17", "격리 트레이", "3개 · 높이 5 mm 낮은 턱", (325, 191, 4), (1440, 885), "print"),
        ("20", "벨트 크래들", "2개 · 보정 심 8개 별도", (-218, -62, 12), (115, 1300), "print"),
        ("18", "벨트 가장자리 가이드", "2개", (-60, -53, 68), (245, 1418), "print"),
        ("12", "Astra S 직각 어댑터", "1개 · 매달 기둥 미정", (70, 60, 652), (1090, 215), "print"),
        ("10", "보조 카메라 브래킷", "1개", (-140, -340, 345), (44, 875), "print"),
        ("04", "손가락 쐐기 패드", "4개 · TPU 95A · 검은 팔 집게 끝", arm2_tip, (1375, 700), "print"),
        ("합판", "바닥판", "900 × 600 × 12 mm 합판 1장", (375, -185, -4), (1330, 1465), "wood"),
    ]
    for badge, name, sub, pt, box_pos, kind in main_labels:
        label(badge, name, sub, scr(pt), box_pos, 31, kind)

    for badge, pt in (("17", (-289, 115, 5)), ("17", (275, 115, 5)), ("14", (27, 122, 34))):
        marker(badge, pt)

    # 오른쪽 분해도
    draw.text((1895, 218), "턴테이블 속 (위아래로 벌린 그림)", font=_font(36), fill=ink)
    z = 330

    def ex_label(badge, name, sub, pt, pos, kind="print"):
        label(badge, name, sub, esc(pt), pos, 25, kind)

    def ex_right(badge, name, sub, pt, kind="print", dy=-22, x=2375):
        q = esc(pt)
        ex_label(badge, name, sub, pt, (x, int(q[1]) + dy), kind)

    ex_right("", "M8×50 볼트", "", (4, 0, z + 60), "gray", dy=-18, x=2415)
    ex_right("13", "상판", "검정·민트", (48, -20, z + 20), "print", dy=-112, x=2435)
    ex_right("14", "베어링 링", "3종 × 2개", (15, 0, z - 59), "print", dy=-16, x=2380)
    ex_right("14", "내륜 스페이서", "3종 × 2개", (6, 0, z - 86), "print", dy=22, x=2355)
    ex_right("14", "모터·베어링 하우징", "1개", (58, -20, z - 186), "print", dy=56, x=2275)
    ex_right("14", "D컷 커플러", "3종 × 2개", (11, 0, z - 256), "print", dy=48, x=2370)
    ex_right("", "28BYJ-48 모터", "", (14, 0, z - 292), "gray", dy=76, x=2385)

    ex_label("", "608ZZ 베어링", "", (-9, -3, z - 37), (1890, int(esc((0, 0, z - 37))[1]) - 62), "gray")
    ex_label("15", "감지편 · 블록", "각 1개 · 접시머리 홈", (-6, -76, z - 27),
             (1885, int(esc((0, -76, z - 27))[1]) + 56), "print")
    ex_label("15", "홈 센서 브래킷", "1개", (-10, -138, z - 133),
             (1885, int(esc((0, -138, z - 190))[1]) + 92), "print")

    footer = ("그림에 없는 출력품: 01 치수 확인 게이지 4개, 06a 케이블 클립 8개(팔 받침 뒤), "
              "20 벨트 보정 심 8개(크래들 아래).  설계 도면으로 그린 배치이며 실물 사진이 아닙니다.")
    draw.text((46, 1726), footer, font=_font(24, False), fill=(90, 98, 108))

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)
    size_kb = output.stat().st_size / 1024
    if size_kb > 1500:
        canvas.quantize(colors=256).save(output, optimize=True)
        size_kb = output.stat().st_size / 1024
    print(f"저장 완료: {output} ({size_kb:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="저장할 PNG 경로")
    parser.add_argument("--so101-dir", default=os.environ.get("SO101_DIR"),
                        help="SO-101 URDF·메시 폴더 (생략하면 팔 고스트 없이 그림)")
    args = parser.parse_args()
    render_map(args.output, args.so101_dir)


if __name__ == "__main__":
    main()
