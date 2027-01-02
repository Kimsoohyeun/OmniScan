"""모의 셀의 RGB, 카메라 면까지의 깊이, 상자 분할을 그린다."""

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np

from box_model import FACES, box_mesh, make_atlas
from incline import belt_center, desk_z, flip_edge_y, geometry, side_guides, side_rails, table_z, tray_walls, tray_z
from so101 import rpy_matrix

_IDENTITY = np.eye(3)
_UV = dict.fromkeys(FACES, (0, 0, 1, 1))


@dataclass(frozen=True)
class Solid:
    center: np.ndarray | tuple
    size: tuple
    color: tuple = (174, 174, 171)
    rot: np.ndarray | None = None
    instance: int = 0
    textures: tuple = ()


@lru_cache(maxsize=32)
def textures(product, size, barcode, damage=None, damage_face=None):
    atlas, uv = make_atlas(product, size, barcode, damage, damage_face)
    rgb = np.asarray(atlas)
    h, w = rgb.shape[:2]
    return tuple(np.ascontiguousarray(rgb[round((1 - v1) * h):round((1 - v0) * h),
                                         round(u0 * w):round(u1 * w)])
                 for u0, v0, u1, v1 in uv.values())


@lru_cache(maxsize=128)
def _corners(size):
    return np.asarray(box_mesh(size, _UV)[0]).reshape(-1, 4, 3) * 1000


def _clip_near(points, near):
    out = []
    for a, b in zip(np.roll(points, 1, axis=0), points):
        if (a[2] < near) != (b[2] < near):
            out.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
        if b[2] >= near:
            out.append(b)
    return np.asarray(out)


class Frame:
    """각 화소에서 카메라 광선과 면이 만나는 깊이를 비교한다."""

    def __init__(self, camera, background=None):
        w, h = camera["res"]
        look = camera["look"]
        right = np.cross(look, camera["up"])
        right /= np.linalg.norm(right)
        self.basis = np.stack((right, np.cross(look, right), look))
        self.eye = camera["eye"]
        self.focal = w / (2 * math.tan(math.radians(camera["hfov"] / 2)))
        self.mid = np.array([w / 2, h / 2])
        self.near = camera.get("near", 10.0)
        if background is None:
            self.rgb = np.full((h, w, 3), (208, 214, 222), dtype=np.uint8)
            self.depth = np.full((h, w), np.inf, dtype=np.float32)
        else:
            self.rgb, self.depth = background.rgb.copy(), background.depth.copy()
        self.ids = np.zeros((h, w), dtype=np.uint32)

    def draw(self, solid):
        rot = solid.rot if solid.rot is not None else _IDENTITY
        faces = _corners(tuple(solid.size)) @ (self.basis @ rot).T
        faces += self.basis @ (solid.center - self.eye)
        for i, face in enumerate(faces):
            normal = np.cross(face[1] - face[0], face[3] - face[0])
            plane = float(normal @ face[0])
            if plane >= -1e-8 or face[:, 2].max() < self.near:
                continue
            clipped = _clip_near(face, self.near) if face[:, 2].min() < self.near else face
            px = self.mid + self.focal * clipped[:, :2] / clipped[:, 2:]
            lo = np.maximum(np.floor(px.min(axis=0)).astype(int), 0)
            hi = np.minimum(np.ceil(px.max(axis=0)).astype(int) + 1, self.rgb.shape[1::-1])
            x, y = lo
            w, h = hi - lo
            if w <= 0 or h <= 0:
                continue
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.rint((px - lo) * 256).astype(np.int32), 1, shift=8)
            denominator = (normal[0] * (np.arange(x, x + w) - self.mid[0]) / self.focal
                           + normal[1] * (np.arange(y, y + h)[:, None] - self.mid[1]) / self.focal + normal[2])
            with np.errstate(divide="ignore", invalid="ignore"):
                depth = (plane / 1000 / denominator).astype(np.float32)
            dst = np.s_[y:y + h, x:x + w]
            visible = (mask != 0) & (depth >= self.near / 1000) & (depth < self.depth[dst])
            if not visible.any():
                continue
            self.depth[dst][visible] = depth[visible]
            self.ids[dst][visible] = solid.instance
            color = (self._warp(solid.textures[i], face, lo, (w, h)) if solid.textures
                     else np.full((h, w, 3), solid.color, dtype=np.uint8))
            cv2.copyTo(color, visible.astype(np.uint8), self.rgb[dst])  # 불리언 색인보다 훨씬 빠르다

    def _warp(self, texture, face, lo, res):
        if face[:, 2].min() >= self.near:
            px = self.focal * face[:, :2] / face[:, 2:]
            extent = np.linalg.norm(np.roll(px, -1, axis=0) - px, axis=1)
            h, w = texture.shape[:2]
            tw = min(w, max(2, math.ceil(1.5 * max(extent[0], extent[2]))))
            th = min(h, max(2, math.ceil(1.5 * max(extent[1], extent[3]))))
            if (tw, th) != (w, h):
                texture = cv2.resize(texture, (tw, th), interpolation=cv2.INTER_AREA)
        h, w = texture.shape[:2]
        top = face[3]
        du, dv = (face[2] - top) / w, (face[0] - top) / h
        mx, my = self.mid - lo
        intrinsic = np.array(((self.focal, 0, mx), (0, self.focal, my), (0, 0, 1)))
        homography = intrinsic @ np.column_stack((du, dv, top + (du + dv) / 2))
        return cv2.warpPerspective(texture, homography, res, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def result(self, depth, segment, labels):
        result = {"rgb": self.rgb}
        if depth:
            result["depth"] = self.depth
        if segment:
            result["seg"] = self.ids, labels
        return result


def fixtures(cfg):
    """작업 셀의 고정물. 검사 카메라의 투명 보호판은 빛을 가리지 않는다."""
    z = cfg["plane_height"]
    belt = cfg["belt"]
    center, length, width = belt_center(belt), belt["length"], belt["width"]
    slope = geometry(belt, z)
    desk_rot = rpy_matrix(0, -math.radians(slope["downhill_deg"]), 0)
    desk = np.array([120, 0, desk_z(cfg, 120)]) + 10 * np.array(slope["gravity"])
    thick = slope["thickness_mm"]
    solids = [Solid(desk, (1200, 900, 20), (191, 191, 186), desk_rot),
              Solid((center, 0, z - thick / 2), (length, width, thick), (39, 40, 43))]
    if feed := cfg.get("feed_stage_mm"):
        solids.append(Solid((center - (length + feed) / 2, 0, z - 10), (feed, width, 20)))
    solids += [Solid(center, size, (150, 152, 155)) for center, size in side_rails(belt, z)]
    if guides := side_guides(belt, z):
        solids += [Solid(center, size, (110, 130, 150)) for center, size in guides]
    elif guide := belt.get("guide_mm"):
        ledge, h = guide
        t = 4
        for side in (-1, 1):
            solids.append(Solid((center, side * (width / 2 + ledge + t / 2), z + h / 2),
                                (length, t, h), (110, 130, 150)))
    if plate := cfg.get("flip_plate"):
        solids.append(Solid((*plate["center_xy"], z / 2), (*plate["size"], z), (140, 145, 153)))
        beta = math.radians(plate.get("incline", 0))
        if beta:
            x, y = plate["center_xy"]
            far, edge = y - plate["size"][1] / 2, flip_edge_y(cfg)
            run = edge - far
            rot = rpy_matrix(-beta, 0, 0)
            mid = np.array([x, (edge + far) / 2, z + run * math.tan(beta) / 2])
            solids.append(Solid(mid - 5 * rot[:, 2], (plate["size"][0], run / math.cos(beta), 10),
                                (140, 145, 153), rot))
    if table := cfg.get("turntable"):
        d, h = table["diameter"], table["height"]
        x, y = table["center_xy"]
        top = table_z(cfg)
        solids.extend((Solid((x, y, (top - h) / 2), (d + 10, d + 10, top - h)),
                       Solid((x, y, top - h / 2), (d, d, h),
                             tuple(round(c * 255) for c in table.get("color", (0.95,) * 3)))))
    isolation = cfg.get("isolation", {})
    for tray in isolation.get("trays", ()):
        floor = tray_z(cfg)
        solids.append(Solid((*tray["xy"], floor / 2), (*isolation["size"], floor), (204, 140, 128)))
        solids += [Solid(center, size, (204, 140, 128)) for center, size in tray_walls(cfg, tray["xy"])]
    return solids
