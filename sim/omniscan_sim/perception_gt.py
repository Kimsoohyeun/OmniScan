"""시뮬레이션 정답으로 만드는 인지 결과.

`interfaces.BoxObservation`의 고정 형식으로 박스별 결과를 낸다. 박스의 자세·치수와 박스 구분은
시뮬레이션 정답을 쓰고, 가려짐 비율과 손가락이 들어갈 틈은 상단 카메라 렌더링(세그멘테이션·뎁스)으로
계산한다. 나중에 실제 세그멘테이션 모델이 같은 형식을 내면 이 파일만 바꿔 끼운다.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .grasp_model import FingerSlots
from .interfaces import BarcodeFace, BoxObservation, CameraFrame, HeightMap, Observation, Perception
from .scene import BARCODE_AXES
from .sim_backend import SimWorld

TIMING_NOTE = "compute_ms는 시뮬레이션을 돌린 PC에서 잰 값이다. Jetson의 추론 지연이 아니다."


class GroundTruthPerception(Perception):
    def __init__(self, world: SimWorld):
        self.world = world
        self.cfg = world.cfg
        self.slots = FingerSlots.from_config(world.cfg)
        self.last_frame: CameraFrame | None = None

    # ------------------------------------------------------------ 관측
    def observe(self) -> Observation:
        started = time.perf_counter()
        world = self.world
        frame, geom_ids = world.camera.capture_with_geoms()
        self.last_frame = frame
        seg = frame.segmentation
        # 작업면 밖으로 떨어진 박스는 처리 대상이 아니므로 결과에서 뺀다.
        active = [i for i in world.active_boxes() if world.on_surface(i)]

        visible = {i: int((seg == i).sum()) for i in active}
        barcode_visible = {i: int((geom_ids == world.barcode_geom[i]).sum()) for i in active}
        contacts = self._boxes_on_top()

        points = frame.to_points().reshape(-1, 3)
        owner = seg.reshape(-1)
        x_lo, x_hi, y_lo, y_hi = world.view_bounds()
        near = (
            (points[:, 0] > x_lo) & (points[:, 0] < x_hi)
            & (points[:, 1] > y_lo) & (points[:, 1] < y_hi)
            & (points[:, 2] > -0.01)
        )
        heightmap = HeightMap(points=points[near], owner=owner[near])

        boxes = []
        for box_id in active:
            solo_ids = world.render_solo_geom_ids(world.camera.name, box_id)
            solo = int((solo_ids >= 0).sum())
            solo_barcode = int((solo_ids == world.barcode_geom[box_id]).sum())
            occlusion = 1.0 - visible[box_id] / solo if solo > 0 else 1.0
            barcode_ratio = barcode_visible[box_id] / solo_barcode if solo_barcode > 0 else 0.0
            boxes.append(
                self._describe(box_id, max(0.0, occlusion), barcode_ratio, box_id in contacts, heightmap)
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return Observation(tuple(boxes), heightmap, world.clock.now(), elapsed_ms)

    def _boxes_on_top(self) -> set[int]:
        """위에 다른 박스가 얹힌 박스의 id."""
        world = self.world
        threshold = float(self.cfg.perception.on_top_normal)
        covered = set()
        for contact in world.data.contact[: world.data.ncon]:
            a, b = world.geom_to_box[contact.geom1], world.geom_to_box[contact.geom2]
            if a < 0 or b < 0 or a == b or abs(contact.frame[2]) < threshold:
                continue
            lower = a if world.box_pos(a)[2] < world.box_pos(b)[2] else b
            covered.add(int(lower))
        return covered

    def _describe(self, box_id: int, occlusion: float, barcode_ratio: float, covered: bool, heightmap: HeightMap) -> BoxObservation:
        world, cfg = self.world, self.cfg
        spec = world.specs[box_id]
        pos, rot = world.box_pos(box_id), world.box_rot(box_id)

        # 어느 면이 위를 향하는지에 따라 길이·폭·높이와 회전각을 정한다.
        up_axis = int(np.argmax(np.abs(rot[2, :])))
        tilt = math.acos(float(np.clip(abs(rot[2, up_axis]), 0.0, 1.0)))
        length_axis, width_axis = [a for a in range(3) if a != up_axis]
        yaw = math.atan2(rot[1, length_axis], rot[0, length_axis])
        size = (spec.size[length_axis], spec.size[width_axis], spec.size[up_axis])

        normal = rot @ np.array(BARCODE_AXES[spec.barcode_face])
        face_up = math.cos(math.radians(float(cfg.perception.face_up_angle)))
        if normal[2] >= face_up:
            visible_enough = barcode_ratio >= float(cfg.perception.barcode_visible_threshold)
            barcode = BarcodeFace.TOP if visible_enough else BarcodeFace.OCCLUDED
        elif normal[2] <= -face_up:
            barcode = BarcodeFace.BOTTOM
        else:
            barcode = BarcodeFace.SIDE

        grasp_yaw, grasp_width, reason, reversible = None, None, "", True
        if occlusion > float(cfg.perception.occlusion_threshold):
            reason = "occluded"
        elif covered:
            reason = "covered"
        elif tilt > math.radians(float(cfg.perception.max_grasp_tilt)):
            reason = "tilted"
        else:
            grasp_yaw, grasp_width, reason, reversible = self._find_grasp(box_id, pos, yaw, size, heightmap)

        return BoxObservation(
            id=box_id,
            position=tuple(float(v) for v in pos),
            yaw=float(yaw),
            occlusion_ratio=float(occlusion),
            graspable=reason == "",
            barcode_face=barcode,
            size=tuple(float(v) for v in size),
            tilt=float(tilt),
            has_box_on_top=covered,
            grasp_yaw=grasp_yaw,
            grasp_width=grasp_width,
            grasp_reversible=reversible,
            reason=reason,
        )

    def _find_grasp(self, box_id, pos, yaw, size, heightmap: HeightMap):
        """집는 방향을 고른다. 폭이 그리퍼에 맞고 양옆에 손가락이 들어갈 틈이 있어야 한다.

        돌려주는 방향은 고정 손가락에서 움직이는 손가락을 향한다. 두 손가락의 자리가 다르면(납작 푸셔)
        어느 쪽에 고정 손가락을 둘지도 함께 정하고, 뒤집어 잡아도 되는지를 마지막 값으로 알린다.
        """
        grasp, slots = self.cfg.grasp, self.slots
        top = pos[2] + size[2] / 2.0
        depth = min(float(grasp.max_depth), size[2] - float(grasp.floor_clearance))
        finger_z = top - depth  # 손가락 끝이 내려가는 높이

        def free(rect, direction) -> bool:
            center, half = rect
            return heightmap.max_height_in_rect(center, half, direction, exclude_id=box_id) <= finger_z - 0.002

        candidates = [(size[1], yaw + math.pi / 2.0), (size[0], yaw)]  # (집는 폭, 집는 방향)
        too_wide = True
        for width, direction in sorted(candidates):
            if not float(grasp.min_width) <= width <= float(grasp.max_width):
                continue
            too_wide = False
            axis = np.array([math.cos(direction), math.sin(direction)])
            if slots.symmetric:
                if all(free(rect, direction) for rect in slots.rects(pos[:2], axis, width, 1.0)):
                    return float(direction), float(width), "", True
                continue
            ok = [all(free(rect, direction) for rect in slots.rects(pos[:2], axis, width, flip)) for flip in (1.0, -1.0)]
            if ok[0]:
                return float(direction), float(width), "", ok[1]
            if ok[1]:
                return float(direction + math.pi), float(width), "", False
        return None, None, "too_wide" if too_wide else "blocked", True

    # ------------------------------------------------------------ 저장
    def save(self, folder: str | Path, observation: Observation, tag: str = "frame") -> Path:
        """상단 컬러·뎁스·세그멘테이션 이미지와 인지 결과를 함께 저장한다.

        나중에 실제 세그멘테이션 모델의 학습·검증 자료로 쓴다.
        뎁스는 mm 단위 16비트 PNG, 세그멘테이션은 (박스 id + 1)의 8비트 PNG다(0은 박스 아님).
        """
        frame = self.last_frame
        if frame is None:
            raise RuntimeError("observe()를 먼저 부른다.")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame.rgb).save(folder / f"{tag}_rgb.png")
        Image.fromarray(np.clip(frame.depth * 1000.0, 0, 65535).astype(np.uint16)).save(folder / f"{tag}_depth.png")
        Image.fromarray((frame.segmentation + 1).astype(np.uint8)).save(folder / f"{tag}_seg.png")
        record = {
            "note": TIMING_NOTE,
            "stamp": observation.stamp,
            "compute_ms": round(observation.compute_ms, 2),
            "camera": {
                "width": int(frame.rgb.shape[1]),
                "height": int(frame.rgb.shape[0]),
                "fx": frame.fx,
                "fy": frame.fy,
                "cx": frame.cx,
                "cy": frame.cy,
                "position": list(frame.position),
                "direction": "아래(-z)를 본다. 영상의 오른쪽이 +x, 위쪽이 +y",
            },
            "boxes": [observation_to_dict(box) for box in observation.boxes],
        }
        path = folder / f"{tag}_observation.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def observation_to_dict(box: BoxObservation) -> dict:
    return {
        "id": box.id,
        "position": [round(v, 5) for v in box.position],
        "yaw": round(box.yaw, 5),
        "occlusion_ratio": round(box.occlusion_ratio, 4),
        "graspable": box.graspable,
        "barcode_face": box.barcode_face.value,
        "size": [round(v, 5) for v in box.size],
        "tilt": round(box.tilt, 5),
        "has_box_on_top": box.has_box_on_top,
        "grasp_yaw": None if box.grasp_yaw is None else round(box.grasp_yaw, 5),
        "grasp_width": None if box.grasp_width is None else round(box.grasp_width, 5),
        "grasp_reversible": box.grasp_reversible,
        "reason": box.reason,
    }
