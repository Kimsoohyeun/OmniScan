"""상품 DB의 시뮬레이션 구현: 판독 자리나 뒤집기 받침에서 신상품을 찍어 등록하고, 바코드를 못 읽은 박스를 외관으로 알아본다.

영상은 MuJoCo가 그린 것을 그대로 쓴다. 잡음, 흐림, 반사는 없다.
박스 자리는 자동 라벨로 찾는다: 팔이 같은 자세로 빈손일 때의 영상과 견줘 색이 달라진 자리다. 실제 장비에서는 박스를 놓은 뒤
같은 자세로 다시 가서 빈손을 찍어야 한다. 여기서는 박스를 잠깐 숨기고 그린다(자세가 정확히 되풀이된다고 본 것이다).
벨트 위의 박스는 배경이 움직이므로 인지가 준 박스 자리(정답 분할)를 쓴다.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np

from .config import Config
from .line_interfaces import ProductDesk
from .product_db import ProductDatabase, appearance, auto_label, barcode_of, iou
from .scene import BoxSpec, product_catalog, scan_camera_name
from .sim_backend import HIDDEN_GROUP, SimWorld

PLATE_COLOR = (0.93, 0.93, 0.93)  # 사진에 찍히는 바코드 판의 색. 화면 표시용으로 칠한 목적지 색은 찍을 때 되돌린다
MIN_LABEL = 400  # 박스 자리가 이보다 작게(픽셀) 찍힌 사진은 쓰지 않는다
_references: dict[str, dict[int, list[np.ndarray]]] = {}  # 설정별로 만들어 둔 등록 사진의 외관


@contextmanager
def _changed(world: SimWorld, body: int, hidden: bool):
    """사진을 찍는 동안만: 바코드 판을 원래 색으로 되돌리거나(`hidden`이 거짓), 박스를 숨긴다."""
    model, plate = world.model, world.barcode_geom[body]
    geoms = [world.box_geom[body], plate] + ([world.damage_geom[body]] if body in world.damage_geom else [])
    groups, color = model.geom_group[geoms].copy(), model.geom_rgba[plate].copy()
    if hidden:
        model.geom_group[geoms] = HIDDEN_GROUP
    model.geom_rgba[plate, :3] = PLATE_COLOR
    try:
        yield
    finally:
        model.geom_group[geoms], model.geom_rgba[plate] = groups, color


def photo(world: SimWorld, body: int, camera: str) -> tuple[np.ndarray, np.ndarray, float]:
    """그 카메라로 찍은 (영상, 자동 라벨, 자동 라벨과 정답 분할의 IoU)."""
    with _changed(world, body, False):
        image = world.render(camera)
        truth = world.render_box_ids(camera) == body
    with _changed(world, body, True):
        empty = world.render(camera)
    label = auto_label(image, empty)
    return image, label, iou(label, truth)


def reference_looks(cfg: Config) -> dict[int, list[np.ndarray]]:
    """처음부터 DB에 있는 상품의 외관. 상품마다 기준 박스를 판독 자리와 벨트 위에 놓고 같은 카메라로 찍는다."""
    known = [item for item in product_catalog(cfg).values() if item.db]
    station = cfg.conveyor.scan.get("station") if cfg.conveyor.scan.get("enabled") and cfg.conveyor.scan.get("hidden") != "flip" else None
    key = json.dumps([known, station, dict(cfg.camera), cfg.conveyor.box_types], sort_keys=True, default=str)
    if key in _references:
        return _references[key]
    half = 0.5 ** 0.5
    poses = ((1.0, 0.0, 0.0, 0.0), (half, 0.0, 0.0, half), (half, half, 0.0, 0.0), (half, 0.0, half, 0.0))  # 바로, 90° 돌려, 옆으로 눕혀, 세워
    specs = [
        BoxSpec(id=i, size=tuple(float(v) for v in cfg.conveyor.box_types[item.type].size), mass=0.05, pos=(0.0, 0.0, 0.05), quat=poses[0], product=int(item["id"]))
        for i, item in enumerate(known)
    ]
    looks: dict[int, list[np.ndarray]] = {int(item["id"]): [] for item in known}
    with SimWorld(cfg, specs) as world:
        for spec in specs:
            world.remove_box(spec.id)
        for spec in specs:
            empty: dict[str, np.ndarray] = {}  # 카메라마다 빈 영상. 장면이 멈춰 있어 상품마다 한 번만 그린다(치워 둔 박스가 배경에 조금 보여 상품끼리는 다르다)
            for quat in poses:
                views = [(world.camera.name, (0.0, 0.0, 0.03))]
                if station:
                    views += [(scan_camera_name(name), (float(station.center[0]), float(station.center[1]), float(cfg.motion.approach_height))) for name in station.cameras]
                for camera, pos in views:
                    world.put_box(spec.id, pos, quat)
                    if camera not in empty:
                        with _changed(world, spec.id, True):
                            empty[camera] = world.render(camera)
                    with _changed(world, spec.id, False):
                        image = world.render(camera)
                    look = appearance(image, auto_label(image, empty[camera]))
                    if look is not None:
                        looks[spec.product].append(look)
            world.remove_box(spec.id)
    _references[key] = looks
    return looks


class SimProductDesk(ProductDesk):
    """상품 DB와 판독 자리의 카메라를 묶은 것. `conveyor`는 박스 번호와 몸체, 상품(정답)을 안다."""

    def __init__(self, world: SimWorld, conveyor, database: ProductDatabase, cameras: tuple[str, ...], min_photos: int):
        self.world, self.conveyor, self.database = world, conveyor, database
        self.cameras, self.min_photos = cameras, min_photos
        self._photos: dict[int, list[np.ndarray]] = {}  # 박스 번호 → 판독 자리에서 찍은 외관. 바코드가 읽히기 전에 찍은 것도 등록에 쓴다(같은 박스를 계속 들고 있다)
        self._seen: dict[int, list[np.ndarray]] = {}  # 박스 번호 → 벨트 위에서 본 외관
        self.label_ious: list[float] = []  # 자동 라벨과 정답 분할의 IoU(평가에만 쓴다)

    def _shoot(self, box_id: int) -> list[np.ndarray]:
        """지금 자세에서 카메라마다 한 장씩 찍어 보탠다. 지금까지 모은 것을 돌려준다."""
        body, looks = self.conveyor.body_of[box_id], self._photos.setdefault(box_id, [])
        for camera in self.cameras:
            image, label, overlap = photo(self.world, body, scan_camera_name(camera))
            look = appearance(image, label) if int(label.sum()) >= MIN_LABEL else None
            if look is not None:
                looks.append(look)
                self.label_ious.append(overlap)
        return looks

    def _size(self, box_id: int) -> tuple[float, ...]:
        return self.world.specs[self.conveyor.body_of[box_id]].size

    def photograph(self, box_id: int) -> bool:
        product = self.conveyor.products[box_id]
        code = barcode_of(product)
        if not self.database.knows(code):
            photos = self._shoot(box_id)
            if len(photos) >= self.min_photos:
                self.database.register(code, product, self._size(box_id), photos, new=True)
        return self.database.knows(code)

    def look(self, box_id: int, in_hand: bool) -> None:
        if box_id not in self.conveyor.products:
            return  # 잘못 찾은 박스다
        if in_hand:
            self._shoot(box_id)
            return
        body, world = self.conveyor.body_of[box_id], self.world
        with _changed(world, body, False):
            found = appearance(world.render(world.camera.name), world.render_box_ids(world.camera.name) == body)
        if found is not None:
            self._seen.setdefault(box_id, []).append(found)

    def identify(self, box_id: int) -> tuple[int | None, float]:
        looks = self._photos.get(box_id, []) + self._seen.get(box_id, [])
        return self.database.identify(looks, self._size(box_id)) if looks else (None, 0.0)


def make_database(cfg: Config) -> ProductDatabase:
    """처음부터 등록돼 있는 상품만 든 DB."""
    catalog = product_catalog(cfg)
    database = ProductDatabase(threshold=float(cfg.conveyor.products.match))
    for product, looks in reference_looks(cfg).items():
        database.register(barcode_of(product), product, cfg.conveyor.box_types[catalog[product].type].size, looks)
    return database
