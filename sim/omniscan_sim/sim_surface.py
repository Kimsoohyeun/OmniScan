"""영상으로 하는 겉면 파손 검사의 시뮬레이션 구현.

카메라 영상에서 박스의 면을 반듯하게 펴고, 같은 상품의 등록 사진에서 편 면과 자리별로 견준다(`surface_check`).
바뀐 자리가 면의 `threshold`(기본 1%)를 넘으면 파손으로 본다. 정상 박스를 파손으로 잘못 보는 일도 그대로 일어난다.

- 면을 펴려면 박스의 자세가 필요하다. 정답 자세에 `pose_sigma`, `angle_sigma`만큼의 오차를 씌워 쓴다(가정).
- 박스 자리는 장면의 정답 분할에서 박스 몸체만 쓴다. 바코드 라벨 자리는 빼고 견준다(실제로는 디코더가 라벨의 자리를 안다).
  손가락이나 다른 박스가 가린 자리도 뺀다(실제로는 팔의 모형과 인지가 안다).
- 영상에 `noise`만큼의 잡음을 씌운다. 흐림, 반사, 초점은 없다.
- 조명은 그림자가 지지 않는 확산 조명으로 가정한다(`lighting.shadows: false`). 그림자를 켜면 벨트 위에서는 박스가 스캔 터널의
  그늘을 다 벗어난 뒤에만 본다. 반쯤 그늘진 면은 정상인데도 다르게 보이기 때문이다. 팔이 들고 지나가거나 다른 박스 위에 얹힌 박스는
  벨트 위에서 보지 않는다.
- 어느 상품인지는 바코드로 안다. 읽기 전에 본 면은 모아 두었다가 읽은 뒤에 견준다. 바코드를 끝내 못 읽거나 DB에 없는 상품은
  견줄 사진이 없어 검사하지 못한다.
  돌아가는 동안 등록한 신상품은 등록하려고 찍은 박스의 사진을 그 뒤의 기준으로 쓴다(그 박스가 파손돼 있었다면 그것까지 기준이 된다).
"""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np

from .config import Config
from .product_db import barcode_of
from .scene import BARCODE_AXES, BoxSpec, conveyor_tunnel_x, flip_plate, product_catalog, scan_camera_name
from .sim_backend import HIDDEN_GROUP, SimWorld
from .surface_check import damage_score, face_grid, flatten, project

Faces = list[tuple[np.ndarray, np.ndarray]]  # (편 영상, 믿을 수 있는 자리)들
_references: dict[str, dict[tuple[int, str], Faces]] = {}  # 설정별로 만들어 둔 등록 사진의 면: (상품, 카메라) → 면들


def _axis_turn(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * k @ k


def camera_pose(world: SimWorld, camera: str) -> tuple[np.ndarray, np.ndarray, float]:
    cam = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    return world.data.cam_xpos[cam].copy(), world.data.cam_xmat[cam].reshape(3, 3).copy(), float(world.model.cam_fovy[cam])


def face_views(
    world: SimWorld, body: int, camera: str, image: np.ndarray, geom_ids: np.ndarray, rot: np.ndarray, pos: np.ndarray,
    min_cos: float, min_seen: float,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """그 영상에서 카메라를 마주 보는 면마다 (면 이름, 편 영상, 믿을 수 있는 자리). `rot`, `pos`는 면을 펴는 데 쓰는 박스 자세다."""
    keep = [world.box_geom[body]] + ([world.damage_geom[body]] if body in world.damage_geom else [])
    mask = np.isin(geom_ids, keep)
    if not mask.any():
        return []
    cam_pos, cam_rot, fovy = camera_pose(world, camera)
    size = np.array(world.specs[body].size)
    out = []
    for face, axis in BARCODE_AXES.items():
        normal_axis = int(np.argmax(np.abs(axis)))
        sign = float(np.sign(axis[normal_axis]))
        normal = rot @ np.array(axis, dtype=float)
        center = pos + normal * size[normal_axis] / 2.0
        toward = cam_pos - center
        if float(normal @ toward / np.linalg.norm(toward)) < min_cos:
            continue
        points, _, _ = face_grid(size, normal_axis, sign)
        uv = project(points @ rot.T + pos, cam_pos, cam_rot, fovy, image.shape[:2])
        flat, good = flatten(image, mask, uv)
        if good.mean() >= min_seen:
            out.append((face, flat, good))
    return out


def _view_groups(cfg: Config) -> list[tuple[list[str], str]]:
    """(카메라들, 박스를 두는 곳) 묶음. 두는 곳: belt(벨트 위), station(판독 자리에 든 채), plate(뒤집기 받침 위)."""
    groups = [([str(cfg.camera.get("name") or "top")], "belt")]
    scan = cfg.conveyor.get("scan") or {}
    if scan.get("enabled"):
        if flip_plate(cfg) is not None:
            groups.append(([scan_camera_name(n) for n in scan.flip.cameras], "plate"))
        elif scan.get("station"):
            groups.append(([scan_camera_name(n) for n in scan.station.cameras], "station"))
    return groups


def _mat_to_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    """회전 행렬의 사원수 (w, x, y, z)."""
    m = rot
    trace = float(np.trace(m))
    if trace > 0:
        k = math.sqrt(trace + 1.0) * 2.0
        q = (0.25 * k, (m[2, 1] - m[1, 2]) / k, (m[0, 2] - m[2, 0]) / k, (m[1, 0] - m[0, 1]) / k)
    else:
        i = int(np.argmax(np.diag(m)))
        j, l = (i + 1) % 3, (i + 2) % 3
        k = math.sqrt(1.0 + m[i, i] - m[j, j] - m[l, l]) * 2.0
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[l] = 0.25 * k, (m[j, i] + m[i, j]) / k, (m[l, i] + m[i, l]) / k
        q = ((m[l, j] - m[j, l]) / k, *v)
    norm = math.sqrt(sum(c * c for c in q))
    return tuple(float(c) / norm for c in q)


def _facing(axis, direction, spin: float) -> np.ndarray:
    """박스 좌표계의 `axis`(면의 법선)가 작업면 좌표의 `direction`을 향하게 하고, 그 축으로 `spin`만큼 돌린 자세."""
    a = np.asarray(axis, dtype=float)
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    cross = np.cross(a, d)
    if np.linalg.norm(cross) < 1e-9:
        base = np.eye(3) if a @ d > 0 else _axis_turn(np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0], math.pi)
    else:
        base = _axis_turn(cross, math.atan2(np.linalg.norm(cross), float(a @ d)))
    return _axis_turn(d, spin) @ base


def _reference_poses(world: SimWorld, cfg: Config, size, cameras: list[str], where: str):
    """등록 사진을 찍을 박스의 (자리, 자세)들: 면마다 각 카메라를 똑바로 보게 하고, 그 면 안에서 0°와 90°로 돌린다."""
    size = np.array(size, dtype=float)
    for camera in cameras:
        cam_pos, cam_rot, _ = camera_pose(world, camera)
        toward = cam_rot[:, 2]  # 카메라는 -z를 본다. 박스의 면은 카메라 쪽(+z)을 봐야 한다
        for face, axis in BARCODE_AXES.items():
            for spin in (0.0, math.pi / 2):
                rot = _facing(axis, toward, spin)
                height = float(np.abs(rot[2]) @ size)
                if where == "station":
                    station = cfg.conveyor.scan.station
                    pos = (float(station.center[0]), float(station.center[1]), float(cfg.motion.approach_height))
                elif where == "plate":
                    (x0, x1), (y0, y1), incline = flip_plate(cfg)
                    cy = (y0 + y1) / 2.0
                    pos = ((x0 + x1) / 2.0, cy, (cy - y0) * math.tan(incline) + height / 2.0 + 0.002)
                else:
                    pos = (float(cam_pos[0]), 0.0, height / 2.0 + 0.0005)
                yield camera, face, pos, _mat_to_quat(rot)


def reference_faces(cfg: Config, settings: "ImageCheck") -> dict[tuple[int, str, str], Faces]:
    """처음부터 DB에 있는 상품의 등록 사진에서 편 면들. (상품, 카메라, 면)마다 둔다.

    상품마다 바코드 라벨을 붙이지 않은 깨끗한 박스를 놓고, 검사에 쓰는 카메라마다 여섯 면을 차례로 똑바로 보게 해서 찍는다.
    조명은 카메라마다 다르다(벨트 위는 천장 조명을 받아 밝고, 판독 자리의 아랫면은 어둡다). 그래서 같은 카메라로 찍은 것끼리만 견준다.
    면은 박스 좌표계에 맞춰 펴므로, 박스의 자세를 알면 어느 면인지와 그 면의 방향을 안다. 같은 면의 사진과만 견준다.
    """
    known = [item for item in product_catalog(cfg).values() if item.db]
    groups = _view_groups(cfg)
    key = json.dumps([known, groups, dict(cfg.camera), cfg.conveyor.box_types, settings.noise, settings.min_seen], sort_keys=True, default=str)
    if key in _references:
        return _references[key]
    rng = np.random.default_rng(9014)
    specs = [
        BoxSpec(id=i, size=tuple(float(v) for v in cfg.conveyor.box_types[item.type].size), mass=0.05, pos=(0.0, 0.0, 0.05), quat=(1.0, 0.0, 0.0, 0.0), product=int(item["id"]))
        for i, item in enumerate(known)
    ]
    faces: dict[tuple[int, str, str], Faces] = {}
    with SimWorld(cfg, specs) as world:
        for spec in specs:
            world.remove_box(spec.id)
        for spec in specs:
            world.model.geom_group[world.barcode_geom[spec.id]] = HIDDEN_GROUP  # 라벨 없이 찍는다(라벨의 자리는 박스마다 다르다)
            for cameras, where in groups:
                for camera, face, pos, quat in _reference_poses(world, cfg, spec.size, cameras, where):
                    world.put_box(spec.id, pos, quat)
                    image = settings.noisy(world.render(camera), rng)
                    ids = world.render_geom_ids(camera)
                    views = face_views(world, spec.id, camera, image, ids, world.box_rot(spec.id), world.box_pos(spec.id), settings.min_cos, settings.min_seen)
                    faces.setdefault((spec.product, camera, face), []).extend((flat, good) for seen, flat, good in views if seen == face)  # 똑바로 본 면만 쓴다
            world.remove_box(spec.id)
    _references[key] = faces
    return faces


class ImageCheck:
    """검사의 설정(`conveyor.defect.image`)."""

    def __init__(self, cfg: Config):
        image = (cfg.conveyor.get("defect") or {}).get("image") or {}
        self.threshold = float(image.get("threshold") or 0.01)
        self.limit = float(image.get("color_limit") or 18.0)
        self.search = int(image.get("search") if image.get("search") is not None else 3)
        self.pose_sigma = float(image.get("pose_sigma") or 0.0)
        self.angle_sigma = math.radians(float(image.get("angle_sigma") or 0.0))
        self.noise = float(image.get("noise") or 0.0)
        self.min_seen = float(image.get("min_seen") or 0.4)
        self.min_seen_hand = float(image.get("min_seen_hand") or 0.55)
        self.min_cos = math.cos(math.radians(float((cfg.conveyor.get("defect") or {}).get("max_angle") or 40.0)))

    def noisy(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.noise <= 0:
            return image
        return np.clip(image.astype(float) + rng.normal(0.0, self.noise, image.shape), 0, 255).astype(np.uint8)


class ImageDamageSpotter:
    """`DamageSpotter`와 같은 자리에서 쓰는, 영상을 등록 사진과 견주는 파손 검사."""

    RECHECK = 0.1  # 같은 면을 다시 견주는 것은 전보다 이만큼 넘게 더 보일 때다
    ENOUGH = 0.85  # 이만큼 넘게 보인 채로 견준 면은 그 카메라로 다시 보지 않는다
    MAX_CHECKS = 3  # 한 카메라로 같은 면을 견주는 횟수의 상한

    def __init__(self, world: SimWorld, conveyor, seed: int = 0):
        self.world, self.conveyor = world, conveyor
        self.settings = ImageCheck(world.cfg)
        self.refs = {key: list(v) for key, v in reference_faces(world.cfg, self.settings).items()}
        self._rng = np.random.default_rng([9013, int(seed)])
        shadows = bool((world.cfg.get("lighting") or {}).get("shadows", True))
        # 그림자가 지면 벨트 위에서는 박스가 스캔 터널의 그늘을 다 벗어난 뒤에 본다. 터널 지붕에 가린 자리는 어느 쪽이든 빼고 견준다
        self._lit_from = conveyor_tunnel_x(world.cfg)[1] + 0.01 if shadows else -math.inf
        self._frames: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
        self._checked: dict[tuple[int, str, str], tuple[float, int]] = {}  # (박스, 카메라, 면) → (견줄 때 보인 비율의 최대, 견준 횟수)
        self._pending: dict[int, list[tuple[str, str, np.ndarray, np.ndarray, str]]] = {}  # 상품을 아직 모르는 박스 → (카메라, 면, 편 영상, 믿는 자리, 찍은 곳)들
        self.checks: list[dict] = []  # 견준 기록(평가용)

    def _frame(self, camera: str) -> tuple[np.ndarray, np.ndarray]:
        """그 카메라의 지금 영상과 픽셀별 geom id. 같은 시각에는 한 번만 그린다."""
        now = float(self.world.data.time)
        cached = self._frames.get(camera)
        if cached is None or cached[0] != now:
            cached = (now, self.world.render(camera), self.world.render_geom_ids(camera))
            self._frames[camera] = cached
        return cached[1], cached[2]

    def _on_belt_lit(self, body: int) -> bool:
        """벨트 위 상단 카메라로 볼 만한가: 스캔 터널의 그늘을 다 벗어났고(그림자가 질 때), 벨트에 바로 놓여 있다.

        팔이 들고 지나가거나 다른 박스 위에 얹힌 박스는 보지 않는다. 팔과 위 박스의 그림자가 져서 정상을 파손으로 보기 때문이다.
        """
        world = self.world
        pos, rot, size = world.box_pos(body), world.box_rot(body), np.array(world.specs[body].size)
        if pos[0] - max(size) / 2.0 < self._lit_from:
            return False
        lowest = pos[2] - float(np.abs(rot[2]) @ size) / 2.0
        return abs(lowest) < 0.004

    def _wanted(self, box_id: int, body: int, camera: str) -> bool:
        """카메라를 마주 보는 면 가운데 아직 견줘 볼 것이 있는가(그리기 전에 자세만으로 따진다)."""
        world = self.world
        cam_pos = camera_pose(world, camera)[0]
        rot, pos, size = world.box_rot(body), world.box_pos(body), np.array(world.specs[body].size)
        for face, axis in BARCODE_AXES.items():
            normal = rot @ np.array(axis, dtype=float)
            toward = cam_pos - (pos + normal * float(size @ np.abs(axis)) / 2.0)
            if float(normal @ toward / np.linalg.norm(toward)) < self.settings.min_cos:
                continue
            seen, count = self._checked.get((box_id, camera, face), (0.0, 0))
            if count == 0 or (count < self.MAX_CHECKS and seen < self.ENOUGH):
                return True
        return False

    def _product(self, box_id: int) -> tuple[int | None, bool]:
        """바코드로 아는 상품과, 그 상품이 DB에 있는가."""
        conveyor = self.conveyor
        product = conveyor.products.get(box_id)
        if product is None or box_id not in conveyor.read_at or conveyor.database is None:
            return None, False
        return product, conveyor.database.knows(barcode_of(product))

    def _refs(self, product: int, camera: str, face: str) -> Faces:
        return self.refs.get((product, camera, face), [])

    def _judge(self, box_id: int, product: int, camera: str, face: str, flat: np.ndarray, good: np.ndarray, where: str, taken: str | None = None) -> bool:
        """한 면을 등록 사진과 견준다. 파손이면 `where`에서 찾았다고 적고 참. `taken`은 찍은 곳이다(없으면 `where`)."""
        settings, world = self.settings, self.world
        body = self.conveyor.body_of[box_id]
        truth = world.specs[body].damage_face if self.conveyor.defects.get(box_id) == "item" else None
        taken = taken or where
        min_seen = settings.min_seen_hand if taken.startswith("hand") else settings.min_seen
        score = damage_score(flat, good, self._refs(product, camera, face), settings.limit, min_seen, settings.search, turn=False)
        self.checks.append({
            "box": box_id, "camera": camera, "face": face, "seen": round(float(good.mean()), 3), "score": None if score is None else round(score, 4),
            "damaged_face": face == truth, "where": where, "taken": taken,
        })
        if score is not None and score > settings.threshold:
            self.conveyor.mark_defect(box_id, where, found_by_image=True)
            return True
        return False

    def look(self, box_id: int, camera: str, camera_pos, where: str) -> bool:
        """그 카메라로 박스를 본다. 파손을 찾았으면(전에 찾은 것 포함) 참.

        바코드를 읽기 전에 본 면은 모아 두었다가, 읽어서 상품을 알게 되면 그때 견준다(영상은 이미 찍혀 있다).
        """
        conveyor, world, settings = self.conveyor, self.world, self.settings
        if box_id in conveyor.defect_found:
            return True
        body = conveyor.body_of.get(box_id)
        if body is None or body in world.removed or box_id not in conveyor.destinations:
            return False
        product, known = self._product(box_id)
        if known and box_id in self._pending:
            waiting = self._pending.pop(box_id)
            if not any(key[0] == product for key in self.refs):
                # 돌아가는 동안 등록한 상품이고 이 박스가 등록하려고 찍은 박스다. 그 면들을 이 상품의 기준 사진으로 삼는다.
                # 손가락에 많이 가린 면은 빼고 쓴다(가린 자리가 겹치면 방향을 잘못 맞춰 정상을 파손으로 본다)
                for cam, face, flat, good, _ in waiting:
                    if good.mean() >= self.ENOUGH:
                        self.refs.setdefault((product, cam, face), []).append((flat, good))
                waiting = []
            for cam, face, flat, good, taken in waiting:
                if self._judge(box_id, product, cam, face, flat, good, where, taken):
                    return True
        if where == "belt" and not self._on_belt_lit(body):
            return False
        if not self._wanted(box_id, body, camera):
            return False
        image, ids = self._frame(camera)
        ids = ids.copy()
        ids[ids == world.barcode_geom[body]] = -1
        if settings.noise > 0:  # 박스가 찍힌 자리에만 잡음을 씌운다(나머지는 쓰지 않는다)
            rows, cols = np.nonzero(np.isin(ids, [world.box_geom[body]] + ([world.damage_geom[body]] if body in world.damage_geom else [])))
            if len(rows):
                image = image.copy()
                r0, r1, c0, c1 = rows.min(), rows.max() + 2, cols.min(), cols.max() + 2
                image[r0:r1, c0:c1] = settings.noisy(image[r0:r1, c0:c1], self._rng)
        turn = _axis_turn(self._rng.normal(size=3), float(self._rng.normal(0.0, settings.angle_sigma))) if settings.angle_sigma > 0 else np.eye(3)
        pos = world.box_pos(body) + (self._rng.normal(0.0, settings.pose_sigma, 3) if settings.pose_sigma > 0 else 0.0)
        views = face_views(world, body, camera, image, ids, turn @ world.box_rot(body), pos, settings.min_cos, settings.min_seen)
        for face, flat, good in views:
            key, seen = (box_id, camera, face), float(good.mean())
            best, count = self._checked.get(key, (0.0, 0))
            if count and (count >= self.MAX_CHECKS or best >= self.ENOUGH or seen < best + self.RECHECK):
                continue
            self._checked[key] = (max(best, seen), count + 1)
            if not known:  # 아직 어느 상품인지 모르거나 DB에 없다. 모아 둔다(등록되면 그 상품의 기준 사진도 된다)
                self._pending.setdefault(box_id, []).append((camera, face, flat, good, where))
            elif self._judge(box_id, product, camera, face, flat, good, where):
                return True
        return False
