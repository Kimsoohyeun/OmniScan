"""창에서 바코드가 읽히는 순간과 파손을 찾은 순간을 보이게 하는 표시(보기 전용).

벨트 라인(`SimConveyor`)의 기록(`read_at`, `defect_found`)이 늘어나면 그 순간을 이렇게 보여 준다.
- 읽은 카메라의 몸체에 붙은 상태등이 잠깐 초록(파손은 빨강)으로 켜진다.
- 카메라에서 바코드 판(파손 자국)까지 빛줄기를 그린다.
- 그 카메라가 본 영상을 창 오른쪽 아래에 띄우고, 바코드 판(파손 자국) 둘레를 칠한다.
- 창 왼쪽 위에 무엇을 어디서 읽었는지와 지금까지의 수를 적는다.

작업 논리와 판정에는 끼어들지 않는다. 영상은 판독에 쓰는 렌더와 같은 렌더러로 그리지만 장면을 바꾸지 않는다.
창의 글꼴이 한글을 그리지 못해 창 안의 글은 영어로 적는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image

from .scene import camera_rig_names, flip_config, scan_camera_name
from .sim_backend import SimWorld

HOLD = 1.6  # 표시를 남겨 두는 시간(시뮬레이션 초)
INSET = (360, 270)  # 창에 띄우는 카메라 영상의 크기(픽셀)
READ_RGBA = (0.15, 0.95, 0.35)
DEFECT_RGBA = (0.95, 0.2, 0.2)
IDLE_LED = (0.35, 0.35, 0.35)
PLACES = {"belt": "belt (top camera)", "hand": "scan station", "plate": "flip plate"}


@dataclass
class _Flash:
    t: float
    camera: str  # 장면 카메라 이름
    body: int
    geom: int  # 둘레를 칠할 geom(바코드 판 또는 파손 자국)
    color: tuple
    title: str
    detail: str
    box: int = -1
    place: str = ""  # belt, hand, plate
    lens: str = ""  # 설정에 적힌 카메라 이름(top, bottom, side_y ...)
    found: str = "read"  # read 또는 defect
    image: np.ndarray | None = None


class ScanDisplay:
    """창 하나에 붙이는 표시. `update(viewer)`를 화면을 고칠 때마다 부른다."""

    def __init__(self, world: SimWorld, conveyor):
        self.world, self.conveyor = world, conveyor
        cfg = world.cfg
        self.positions: dict[str, np.ndarray] = {str(cfg.camera.name): np.array([float(v) for v in cfg.camera.position])}
        scan = cfg.conveyor.get("scan") or {}
        flip = flip_config(cfg)
        station = (scan.get("station") if flip is None else flip) or {}
        for name, cam in (station.get("cameras") or {}).items():
            self.positions[scan_camera_name(name)] = np.array([float(v) for v in cam.position])
        self.leds = {}
        for camera in self.positions:
            led = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, camera_rig_names(camera)[1])
            if led >= 0:
                self.leds[camera] = led
        self._seen_reads: set[int] = set()
        self._seen_defects: set[int] = set()
        self.flashes: list[_Flash] = []
        self.inset: _Flash | None = None
        self.counts = {"belt": 0, "hand": 0, "plate": 0, "defect": 0}

    # ---- 기록에서 새 일을 찾는다 ----
    def _camera_of(self, where: str) -> str:
        if ":" in where:
            return scan_camera_name(where.split(":", 1)[1])
        return str(self.world.cfg.camera.name)

    def _poll(self) -> None:
        conveyor, world = self.conveyor, self.world
        for box_id, (_, where) in list(conveyor.read_at.items()):
            if box_id in self._seen_reads:
                continue
            self._seen_reads.add(box_id)
            body = conveyor.body_of.get(box_id)
            if body is None:
                continue
            place = where.split(":", 1)[0]
            self.counts[place] = self.counts.get(place, 0) + 1
            camera = self._camera_of(where)
            label = PLACES.get(place, place)
            cam_name = where.split(":", 1)[1] if ":" in where else "top"
            self._add(_Flash(float(world.data.time), camera, body, int(world.barcode_geom[body]), READ_RGBA, "BARCODE READ", f"box {box_id}  at {label}, camera '{cam_name}'", box_id, place, cam_name, "read"))
        for box_id, (_, where) in list(conveyor.defect_found.items()):
            if box_id in self._seen_defects:
                continue
            self._seen_defects.add(box_id)
            body = conveyor.body_of.get(box_id)
            geom = world.damage_geom.get(body) if body is not None else None
            if body is None or geom is None:
                continue
            self.counts["defect"] += 1
            place = where.split(":", 1)[0]
            cam_name = where.split(":", 1)[1] if ":" in where else "top"
            self._add(_Flash(float(world.data.time), self._camera_of(where), body, int(geom), DEFECT_RGBA, "DAMAGE FOUND", f"box {box_id}  at {PLACES.get(place, place)}, camera '{cam_name}' -> defect tray", box_id, place, cam_name, "defect"))

    def _add(self, flash: _Flash) -> None:
        if flash.camera not in self.positions:
            return
        flash.image = self._snapshot(flash)
        self.flashes.append(flash)
        self.inset = flash

    # ---- 그 카메라가 본 영상 ----
    def _snapshot(self, flash: _Flash) -> np.ndarray | None:
        world = self.world
        try:
            rgb = world.render(flash.camera, "rgb")
            ids = world.render_geom_ids(flash.camera)
        except Exception:  # 렌더가 안 되는 환경에서는 영상 없이 표시만 한다
            return None
        mask = ids == flash.geom
        if not mask.any():
            return _fit(rgb)
        edge = _outline(mask)
        out = rgb.copy()
        out[edge] = (255 * np.array(flash.color)).astype(np.uint8)
        rows, cols = np.nonzero(mask)
        height, width = mask.shape
        span = max(float(np.ptp(rows)) * 4 / 3, float(np.ptp(cols))) * 2.4
        span_w = int(min(width, max(160, span)))
        span_h = int(min(height, span_w * 3 / 4))
        cx = int(np.clip(cols.mean(), span_w / 2, width - span_w / 2))
        cy = int(np.clip(rows.mean(), span_h / 2, height - span_h / 2))
        crop = out[cy - span_h // 2 : cy - span_h // 2 + span_h, cx - span_w // 2 : cx - span_w // 2 + span_w]
        return _fit(crop)

    # ---- 그린다 ----
    def step(self) -> None:
        """기록에서 새 일을 찾고, 오래된 표시를 지우고, 상태등 색을 맞춘다."""
        self._poll()
        now = float(self.world.data.time)
        self.flashes = [f for f in self.flashes if now - f.t < HOLD]
        lit = {flash.camera: flash.color for flash in self.flashes}
        for camera, led in self.leds.items():
            self.world.model.geom_rgba[led, :3] = lit.get(camera, IDLE_LED)

    def draw_beams(self, scn: mujoco.MjvScene) -> None:
        """카메라에서 바코드 판(파손 자국)까지의 빛줄기를 장면에 더한다(창의 user_scn이나 녹화용 렌더러의 scene)."""
        now = float(self.world.data.time)
        for flash in self.flashes:
            if scn.ngeom >= scn.maxgeom:
                break
            fade = 1.0 - (now - flash.t) / HOLD
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array([*flash.color, 0.25 + 0.5 * fade], dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0025, self.positions[flash.camera], self.world.data.geom_xpos[flash.geom])
            scn.ngeom += 1

    def caption(self) -> tuple[str, str]:
        """(제목, 내용). 마지막 일과 지금까지의 수."""
        counts = self.counts
        status = f"read on belt {counts['belt']}   at station {counts['hand'] + counts['plate']}   damage {counts['defect']}"
        if self.current() is not None:
            return self.inset.title, f"{self.inset.detail}\n{status}"
        return "SCANNING", status

    def current(self) -> _Flash | None:
        """창에 띄워 둘 마지막 일(4초 동안)."""
        if self.inset is not None and float(self.world.data.time) - self.inset.t < 4.0:
            return self.inset
        return None

    def update(self, viewer) -> None:
        """창(mujoco.viewer의 passive 창)에 그린다. viewer.lock() 안에서 부른다."""
        self.step()
        viewer.user_scn.ngeom = 0
        self.draw_beams(viewer.user_scn)
        title, body = self.caption()
        viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, body)])
        flash = self.current()
        port = viewer.viewport
        if flash is not None and flash.image is not None and port is not None:
            rect = mujoco.MjrRect(max(0, port.width - INSET[0] - 12), 12, INSET[0], INSET[1])
            viewer.set_images([(rect, flash.image)])
        else:
            viewer.clear_images()


def _outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """마스크 둘레(바깥으로 `width` 픽셀)."""
    grown = mask.copy()
    for _ in range(width):
        grown = grown | np.roll(grown, 1, 0) | np.roll(grown, -1, 0) | np.roll(grown, 1, 1) | np.roll(grown, -1, 1)
    return grown & ~mask


def _fit(rgb: np.ndarray) -> np.ndarray:
    """창에 띄울 크기로 맞추고 테두리를 두른다(위아래는 창이 맞춘다)."""
    image = np.asarray(Image.fromarray(rgb).resize(INSET, Image.BILINEAR)).copy()
    image[:3], image[-3:], image[:, :3], image[:, -3:] = 230, 230, 230, 230
    return np.ascontiguousarray(image)
