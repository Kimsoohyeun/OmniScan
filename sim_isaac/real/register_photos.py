"""실물 스캔 셀의 상품 등록 사진 파일(PKL)을 만드는 명령.

  python -m real.register_photos --dry-run   장치를 열지 않고 필요한 상자·자세·장수만 본다
  python -m real.register_photos --slow      팔을 천천히 움직이며 등록 사진을 찍는다
  python -m real.register_photos             평소 속도로 등록 사진을 찍는다

sim_isaac 폴더에서 실행한다. 사람이 상자를 스캔 지점에 놓고 손을 뺀 뒤 확인하면
위 카메라로 실제 자리를 재고, 손목 카메라와 아래 검사 카메라(Arm 2가 판정 때와 같은 높이로
들어 보여 줌)로 찍어 setup_db가 읽는 등록 사진 파일을 만든다.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pickle
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from arm_motion import Unreachable
from box_model import ean13, face_size_mm
from cell_logic import Box, Gallery, MAX_TILT, face_frame, face_toward, project, show_pose
from config import OUT, known_products, product_size
from inspect_view import BLOCKED_AREA, inspect_blockage
from place_path import arc_points
from real import run_check, run_line
from real.device import DeviceStopped, RealDevice
from real.person import Keyboard, Person
from real.run_config import ConfigError, DEPTH_CAMERAS, load_run_config, load_workcell, merge_cameras, resolve
from so101 import finger_spec
from surface_check import is_unusable_image

PARTIAL_VERSION = 1
MIN_SHARPNESS = 35.0  # 편 면 영상(8px/mm)의 Laplacian 분산 기준. 모의 셀 정상 최소 209, 심한 흐림 5 이하
SCAN_TOL_MM = 20.0  # flow_line.check_placed와 같은 스캔 지점 허용 반경
YAW_TOL_DEG = 15.0  # 긴 변이 벨트 방향(좌우)과 이루는 허용 각도
SIZE_TOL_MM = 5.0  # cell_logic.SIZE_TOL과 같은 크기 허용 오차
FRAME_MARGIN_PX = 2.0  # 투영된 면 꼭짓점이 카메라 화면 안쪽에 있어야 하는 여유(px)
HIDDEN_GRID = 5  # 손가락 가림 마스크 겹침을 검사할 면 위 격자 수


@dataclass(frozen=True)
class RequiredBox:
    """등록 사진 촬영에 준비해야 할 실물 상자 한 종류."""

    product: int
    box_key: str
    box_type: str
    size: tuple[float, float, float]
    barcode_face: str
    code: str
    label_ko: str


def _fmt_size(size: tuple[float, float, float]) -> str:
    return "×".join(f"{v:g}" for v in size)


def _fmt_face_size(face: str, size: tuple[float, float, float]) -> str:
    w, h = face_size_mm(face, list(size))
    return f"{w:g}×{h:g}mm"


def _box_type_name(cfg: dict, product: int) -> str:
    table = cfg.get("products") or {}
    if product in table and "type" in table[product]:
        return str(table[product]["type"])
    return "box"


def describe_box(cfg: dict, product: int, box_key: str, barcode_face: str, size: tuple[float, float, float]) -> str:
    """상자 키(ref{p}, ref{p}s, ref{p}e)를 사람이 바로 집을 수 있는 한국어 설명으로 바꾼다."""
    l, w, h = size
    is_cube = max(size) - min(size) < 1e-6
    if barcode_face == "top":
        if is_cube:
            where = "바코드가 있는 상자"
        elif abs(w - h) < 1e-6:
            where = f"바코드가 긴 면({_fmt_face_size('top', size)})에 있는 상자"
        else:
            where = f"바코드가 넓은 면({_fmt_face_size('top', size)})에 있는 상자"
    elif barcode_face == "side":
        where = f"바코드가 좁은 긴 옆면({_fmt_face_size('side', size)})에 있는 상자"
    elif barcode_face == "front":
        where = f"바코드가 짧은 끝면({_fmt_face_size('front', size)})에 있는 상자"
    else:
        where = f"바코드가 {barcode_face} 면에 있는 상자"
    code = ean13(product)[0]
    btype = _box_type_name(cfg, product)
    return f"상품 {product} ({btype}, {_fmt_size(size)}mm) — {where} [바코드 {code}]"


def required_boxes(cfg: dict) -> list[RequiredBox]:
    """설정의 DB 등록 상품에 필요한 물리적 상자 목록을 중복 없이 돌려준다."""
    import flow_line

    wrist_poses, inspect_poses = flow_line.reference_photo_plan(cfg)
    seen: dict[tuple[int, str], RequiredBox] = {}
    for pose in (*wrist_poses, *inspect_poses):
        key = (pose.product, pose.box_key)
        if key in seen:
            continue
        seen[key] = RequiredBox(
            product=pose.product,
            box_key=pose.box_key,
            box_type=_box_type_name(cfg, pose.product),
            size=pose.size,
            barcode_face=pose.barcode_face,
            code=ean13(pose.product)[0],
            label_ko=describe_box(cfg, pose.product, pose.box_key, pose.barcode_face, pose.size),
        )
    order = {"top": 0, "side": 1, "front": 2}
    return sorted(seen.values(), key=lambda b: (b.product, order.get(b.barcode_face, 3)))


def describe_wrist_pose(pose, cfg: dict) -> str:
    """손목 카메라 촬영 자세를 쉬운 한국어로 설명한다."""
    l, w, h = pose.size
    is_cube = max(pose.size) - min(pose.size) < 1e-6
    same_wh = abs(w - h) < 1e-6
    align = "모서리가 벨트 방향(좌우)과 나란하게" if is_cube else f"긴 변({l:g}mm)이 벨트 방향(좌우)이 되게"
    wide_word = "면" if is_cube else ("긴 면" if same_wh else "넓은 면")
    side_word = "옆면" if is_cube else ("긴 옆면" if same_wh else "좁은 긴 옆면")

    if pose.box_key.endswith("s"):
        if pose.up_has_barcode:
            orient = f"바코드가 있는 {side_word}이 위, 바코드가 없는 {wide_word}이 앞쪽(사람 쪽)을 보게 세워 놓으세요."
        else:
            orient = f"바코드가 없는 {wide_word}이 위, 바코드가 있는 {side_word}이 앞쪽(사람 쪽)을 보게 놓으세요."
    elif pose.up_has_barcode:
        orient = f"바코드가 있는 {wide_word}이 위, 바코드가 없는 {side_word}이 앞쪽(사람 쪽)을 보게 놓으세요."
    elif pose.far_has_barcode:
        orient = f"바코드가 없는 {side_word}이 위, 바코드가 있는 {wide_word}이 앞쪽(사람 쪽)을 보게 옆으로 세워 놓으세요."
    elif abs(abs(pose.roll) - math.pi) < 0.2:
        orient = f"바코드가 있는 {wide_word}이 바닥(아래), 바코드가 없는 {side_word}이 앞쪽(사람 쪽)을 보게 뒤집어 놓으세요."
    else:
        orient = f"바코드가 없는 {side_word}이 위, 바코드가 있는 {wide_word}이 뒤쪽(팔 쪽)을 보게 옆으로 세워 놓으세요."
    return f"스캔 지점(Arm 2 앞 벨트 가운데)에 {align} 두고, {orient}"


def describe_inspect_pose(pose, cfg: dict) -> str:
    """아래 검사 카메라 촬영 자세(스캔 지점에 놓으면 Arm 2가 들어 검사 카메라에 보임)를 쉬운 한국어로 설명한다."""
    l, w, h = pose.size
    is_cube = max(pose.size) - min(pose.size) < 1e-6
    same_wh = abs(w - h) < 1e-6
    align = "모서리가 벨트 방향(좌우)과 나란하게" if is_cube else f"긴 변({l:g}mm)이 벨트 방향(좌우)이 되게"
    wide_word = "면" if is_cube else ("긴 면" if same_wh else "넓은 면")
    side_word = "좁은 긴 옆면"

    if pose.face == "top":
        orient = f"바코드가 있는 {wide_word}이 바닥(아래)을 보게 뒤집어 놓으세요."
    elif pose.face == "bottom":
        orient = f"바코드가 있는 {wide_word}이 위(바코드가 없는 {wide_word}이 바닥)를 보게 놓으세요."
    elif pose.face == "front":
        if pose.has_barcode:
            orient = f"바코드가 있는 짧은 끝면({_fmt_face_size('front', pose.size)})이 오른쪽(검사 카메라 쪽)을 보게 눕혀 놓으세요."
        else:
            orient = f"바코드가 있는 {wide_word}이 위를 보게 눕히고, 바코드가 없는 짧은 끝면이 오른쪽(검사 카메라 쪽)을 보게 놓으세요."
    elif pose.face == "side":
        if pose.has_barcode:
            orient = f"바코드가 있는 {side_word}이 바닥(아래)을 보게 옆으로 세워 놓으세요."
        else:
            orient = f"바코드가 없는 {side_word}이 바닥(아래)을 보게 옆으로 세워 놓으세요."
    else:
        orient = f"{pose.face} 면이 바닥을 보게 놓으세요."
    return (f"스캔 지점(Arm 2 앞 벨트 가운데)에 {align} 두고, {orient}\n"
            "  (확인하면 Arm 2가 상자를 집어 아래 검사 카메라 위 판정 높이로 보여 준 뒤 다시 내려놓습니다.)")


def inspect_expected_dims(pose) -> tuple[float, float, float]:
    """검사 카메라 촬영을 위해 스캔 지점에 놓았을 때 위 카메라로 잰 예상 (긴 수평, 짧은 수평, 높이)."""
    l, w, h = pose.size
    if pose.face == "side":
        a, b = sorted((l, h), reverse=True)
        return (float(a), float(b), float(w))
    a, b = sorted((l, w), reverse=True)
    return (float(a), float(b), float(h))


# ---- 사진·자리 품질 검사 ----
def sharpness_score(img: np.ndarray) -> float:
    """편 면 영상의 선명도(Laplacian 분산). 값이 작을수록 흐리다."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def face_corners_px(cam: dict, box: Box, face: str, margin_mm: float = 0.0) -> np.ndarray:
    """면의 네 꼭짓점(margin_mm만큼 넓힌 사각형)을 카메라 픽셀 좌표로 투영한다."""
    c, n, u, size_uv = face_frame(face, box.size)
    v = np.cross(n, u)
    center = box.rot @ c + box.center
    uu, vv = box.rot @ u, box.rot @ v
    hw, hh = size_uv[0] / 2.0 + margin_mm, size_uv[1] / 2.0 + margin_mm
    pts = np.array([
        center - uu * hw - vv * hh,
        center + uu * hw - vv * hh,
        center + uu * hw + vv * hh,
        center - uu * hw + vv * hh,
    ])
    return project(cam["eye"], cam["look"], cam["up"], pts, cam["hfov"], cam["res"])


def face_hits_hidden(cam: dict, box: Box, face: str, hidden_mask: np.ndarray) -> bool:
    """면 위의 점들이 손가락 가림 마스크(hidden_mask)에 겹치는지 확인한다."""
    c, n, u, size_uv = face_frame(face, box.size)
    v = np.cross(n, u)
    center = box.rot @ c + box.center
    uu, vv = box.rot @ u, box.rot @ v
    grid = np.linspace(-1.0, 1.0, HIDDEN_GRID)
    pts = np.array([center + uu * a * size_uv[0] / 2.0 + vv * k * size_uv[1] / 2.0 for a in grid for k in grid])
    px = project(cam["eye"], cam["look"], cam["up"], pts, cam["hfov"], cam["res"])
    w, h = cam["res"]
    mh, mw = hidden_mask.shape[:2]
    xs = np.clip((px[:, 0] / w * mw).astype(int), 0, mw - 1)
    ys = np.clip((px[:, 1] / h * mh).astype(int), 0, mh - 1)
    return bool(hidden_mask[ys, xs].any())


def validate_placed_box(
    boxes: list[Box],
    scan_xy: np.ndarray,
    scan_yaw: float,
    expected_dims: tuple[float, float, float],
    product: int,
) -> tuple[Box | None, str | None]:
    """위 카메라가 찾은 벨트 위 상자 목록에서 스캔 지점의 등록 상자 하나를 검증한다."""
    if not boxes:
        return None, "위 카메라가 벨트 위에서 상자를 찾지 못했습니다. 상자를 스캔 지점 가운데에 놓고 다시 해 보세요."
    if len(boxes) > 1:
        return None, f"벨트 위에 상자가 {len(boxes)}개 보입니다. 지금 찍을 상자 하나만 남기고 나머지를 치우세요."
    b = boxes[0]
    off = float(np.linalg.norm(b.center[:2] - np.asarray(scan_xy, float)))
    if off > SCAN_TOL_MM:
        return None, f"상자가 스캔 지점 가운데에서 {off:.0f}mm 벗어나 있습니다. 벨트 가운데(Arm 2 앞)로 옮겨 놓으세요."
    if b.tilt > MAX_TILT:
        return None, f"상자가 {math.degrees(b.tilt):.0f}도 기울어 있습니다. 반듯하게 놓으세요."
    if b.dims[0] - b.dims[1] >= 3.0:
        yaw_err = abs(math.degrees(math.remainder(b.yaw - scan_yaw, math.pi)))
        if yaw_err > YAW_TOL_DEG:
            return None, f"상자의 긴 방향이 벨트 방향(좌우)에서 {yaw_err:.0f}도 돌아가 있습니다. 벨트와 나란하게 놓으세요."
    if any(abs(a - e) > SIZE_TOL_MM for a, e in zip(b.dims, expected_dims)):
        same_size = all(abs(a - e) <= SIZE_TOL_MM for a, e in zip(sorted(b.dims), sorted(expected_dims)))
        if same_size:
            return None, (f"상자 크기는 맞지만 눕힌 방향이 다릅니다 "
                          f"(지금 높이 {b.dims[2]:.0f}mm, 필요한 높이 {expected_dims[2]:.0f}mm). 안내한 면이 위로 오게 다시 놓으세요.")
        return None, (f"다른 크기의 상자입니다 (잰 크기 {_fmt_size(b.dims)}mm, "
                      f"필요한 크기 {_fmt_size(expected_dims)}mm). 상품 {product} 상자가 맞는지 확인하세요.")
    return b, None


def validate_face_photo(
    rgb: np.ndarray | None,
    flat: np.ndarray | None,
    cropped: np.ndarray | None,
    cam: dict | None,
    box: Box | None,
    face: str | None,
    *,
    expected_product: int,
    expect_barcode: bool,
    db: dict[str, int],
    hidden_mask: np.ndarray | None = None,
    min_sharpness: float = MIN_SHARPNESS,
    decode_fn=None,
) -> tuple[str | None, str | None, float]:
    """찍은 면 사진 하나가 등록용으로 쓸 만한지 검사한다. 반환: (오류 문구 또는 None, 읽은 바코드, 선명도)."""
    if rgb is None or flat is None or cropped is None or cam is None or box is None or face is None:
        return "사진을 찍지 못했습니다. 상자 위치와 카메라를 확인하고 다시 시도하세요.", None, 0.0
    if is_unusable_image(rgb) or is_unusable_image(cropped):
        return "사진이 까맣거나 한 가지 색입니다. 조명, 렌즈 덮개, 케이블을 확인하세요.", None, 0.0
    w, h = cam["res"]
    px = face_corners_px(cam, box, face, margin_mm=0.0)
    if (px[:, 0].min() < FRAME_MARGIN_PX or px[:, 0].max() > w - FRAME_MARGIN_PX
            or px[:, 1].min() < FRAME_MARGIN_PX or px[:, 1].max() > h - FRAME_MARGIN_PX):
        return "상자 면이 카메라 화면 밖으로 잘렸습니다. 상자를 스캔 지점 가운데에 다시 놓으세요.", None, 0.0
    if hidden_mask is not None and face_hits_hidden(cam, box, face, hidden_mask):
        return "손가락이 상자 면을 가렸습니다. 상자를 스캔 지점 가운데에 조금 옮겨 다시 찍으세요.", None, 0.0
    sharp = sharpness_score(cropped)
    if sharp < min_sharpness:
        return f"사진이 흐립니다(선명도 {sharp:.1f}, 기준 {min_sharpness:.0f} 이상). 초점과 조명을 확인하고 다시 찍으세요.", None, sharp
    if decode_fn is None:
        import flow

        decode_fn = flow.decode
    code = decode_fn([flat, cropped])
    expected_code = ean13(expected_product)[0]
    if expect_barcode:
        if code is None:
            return "바코드가 있어야 하는 면인데 바코드를 읽지 못했습니다. 바코드 방향과 초점·조명을 확인하고 다시 놓으세요.", None, sharp
        if code != expected_code:
            other = db.get(code)
            if other is not None:
                return (f"다른 상품(상품 {other}, 바코드 {code})의 상자입니다. "
                        f"상품 {expected_product}(바코드 {expected_code}) 상자로 바꿔 놓으세요."), code, sharp
            return (f"상품 {expected_product}의 바코드({expected_code})가 아니라 다른 바코드({code})가 읽혔습니다. "
                    "올바른 상품 상자인지 확인하세요."), code, sharp
    elif code is not None:
        if code == expected_code:
            return "바코드가 없는 면을 찍을 차례인데 바코드가 읽혔습니다. 상자를 돌리거나 뒤집어 바코드 없는 면이 안내한 방향을 보게 놓으세요.", code, sharp
        other = db.get(code)
        who = f"다른 상품(상품 {other}, 바코드 {code})" if other is not None else f"다른 바코드({code})"
        return f"바코드가 없는 면을 찍을 차례인데 {who}가 읽혔습니다. 상품 {expected_product} 상자를 확인하세요.", code, sharp
    return None, code, sharp


# ---- 중간 저장과 설정 변경 감지 ----
def build_signature(got: run_check.Prepared, cache_path: Path, wrist_poses: list, inspect_poses: list) -> dict[str, Any]:
    """중간 저장 파일을 이어 써도 되는지 가르는 설정 지문."""
    files = dict(run=got.run.path, workcell=resolve(got.run.workcell), **got.run.files)
    return {
        "version": PARTIAL_VERSION,
        "cache_key": cache_path.stem,
        "settings": {k: run_check.fingerprint(p) for k, p in files.items()},
        "wrist_mask": run_check.fingerprint(got.mask) if got.mask is not None else "",
        "steps": [p.step_id for p in wrist_poses] + [p.step_id for p in inspect_poses],
    }


class PartialStore:
    """상자/자세를 끝낼 때마다 중간 저장하고, 다 모였을 때만 정식 PKL을 바꿔 넣는다."""

    def __init__(self, cache_path: Path, signature: dict[str, Any]) -> None:
        self.cache_path = Path(cache_path)
        self.path = self.cache_path.with_suffix(".partial.pkl")
        self.signature = signature
        self.steps: dict[str, dict[str, Any]] = {}
        self.manifest: list[dict[str, Any]] = []

    def load(self, *, fresh: bool = False) -> tuple[str, str]:
        """중간 저장을 읽는다. 반환: (상태, 사람에게 알릴 문구).
        상태: 'fresh' | 'empty' | 'resumed' | 'invalidated' | 'other_changed'
        """
        if fresh:
            return "fresh", "처음부터 새로 찍습니다(--fresh)."
        if self.path.is_file():
            try:
                data = pickle.loads(self.path.read_bytes())
            except Exception:  # noqa: BLE001 - 깨진 중간 파일은 버리고 새로 찍는다
                return "invalidated", f"이전 중간 저장 파일({run_check.shown(self.path)})을 읽지 못해 처음부터 다시 찍습니다."
            if data.get("signature") != self.signature:
                return "invalidated", "카메라 보정이나 설정이 바뀌어 이전 중간 저장을 이어 쓰지 않고 처음부터 다시 찍습니다."
            self.steps = dict(data.get("steps") or {})
            self.manifest = list(data.get("manifest") or [])
            if self.steps:
                return "resumed", f"이전 중간 저장을 이어서 합니다 ({len(self.steps)}/{len(self.signature['steps'])}단계 완료)."
            return "empty", ""
        others = sorted(p for p in self.cache_path.parent.glob("*.partial.pkl") if p != self.path)
        if others:
            names = ", ".join(p.name for p in others[-2:])
            return "other_changed", f"카메라 보정이나 설정이 바뀌어 이전 중간 저장({names})을 이어 쓰지 않고 처음부터 다시 찍습니다."
        return "empty", ""

    def save_step(self, step_id: str, payload: dict[str, Any], manifest_items: list[dict[str, Any]]) -> None:
        self.steps[step_id] = payload
        self.manifest.extend(manifest_items)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps({"signature": self.signature, "steps": self.steps, "manifest": self.manifest}))
        os.replace(tmp, self.path)

    def commit_final(self, entries: list, ref_flats: dict) -> Path:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps({"gallery": entries, "refs": ref_flats}))
        os.replace(tmp, self.cache_path)
        with contextlib.suppress(OSError):
            self.path.unlink()
        return self.cache_path


# ---- 실물 촬영 Placer ----
class RealReferencePlacer:
    """LineFlow.capture_reference_photos에 끼워 넣는 실물 촬영기.

    상자를 놓는 일은 사람 안내+위 카메라 실측(+검사 카메라는 Arm 2 들어 보이기)으로 바꾸고,
    찍기·펴기·등록은 LineFlow와 함께 쓴다.
    """

    def __init__(
        self,
        line,
        person: Person,
        store: PartialStore,
        out_dir: Path,
        *,
        total_steps: int,
        say=print,
        min_sharpness: float = MIN_SHARPNESS,
    ) -> None:
        self.line = line
        self.person = person
        self.store = store
        self.out_dir = Path(out_dir)
        self.total_steps = total_steps
        self.say = say
        self.min_sharpness = min_sharpness
        self.step_no = 0
        self.empty_inspect: np.ndarray | None = None
        self.rejected: list[dict[str, Any]] = []

    def _next_step_no(self) -> int:
        self.step_no += 1
        return self.step_no

    def _reset_belt_tracks(self) -> None:
        """사람이 상자를 바꾸기 전 장부의 옛 상자를 지워 새 측정과 섞이지 않게 한다."""
        cell = self.line.cell
        for b in list(cell.pile()):
            cell._forget_removed(b.id)

    def _park_all_arms(self) -> None:
        for arm in self.line.cell.arms.values():
            arm.park()

    def _ask_place(self, step_no: int, phase_word: str, box_word: str, guide: str) -> None:
        self._park_all_arms()
        self.person._make_safe()
        self.say("")
        self.say("=" * 60)
        self.say(f"  [{step_no}/{self.total_steps}] {phase_word}")
        self.say(f"  상자: {box_word}")
        for line in guide.splitlines():
            self.say(f"  놓기: {line}")
        self.say("=" * 60)
        self.person.ask("상자를 놓고 손을 완전히 뺀 다음 Enter를 누르세요. 그만하려면 q를 넣고 Enter를 누르세요.")

    def _find_placed_box(self, expected_dims: tuple[float, float, float], product: int) -> tuple[Box | None, str | None]:
        self._reset_belt_tracks()
        self.line.cell.look_from_view()
        if self.line.cell._device.camera_failing("top"):
            return None, "위 카메라(top)가 사진을 주지 않습니다. 케이블을 확인하고 다시 시도하세요."
        return validate_placed_box(
            self.line.cell.pile(), self.line.scan_xy, self.line.scan_yaw, expected_dims, product
        )

    def _save_image(self, rel: str, rgb: np.ndarray) -> str:
        path = self.out_dir / "raw" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return f"raw/{rel}"

    def _write_manifest(self) -> None:
        path = self.out_dir / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.store.manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    def _cleanup_wrist_debug(self, before_shots: int) -> None:
        """거절된 촬영에서 wrist_read가 flow.OUT/wrist에 남긴 임시 파일을 지운다."""
        import flow

        wrist_dir = flow.OUT / "wrist"
        if not wrist_dir.is_dir():
            return
        for k in range(before_shots + 1, self.line.stats["wrist_shots"] + 1):
            for p in wrist_dir.glob(f"{k:02d}_*"):
                with contextlib.suppress(OSError):
                    p.unlink()

    def _reject(self, step_id: str, reason: str) -> None:
        self.rejected.append({"step": step_id, "reason": reason})
        self.say(f"[다시 찍기] {reason} 이 사진은 저장하지 않았습니다.")

    def capture_wrist(self, pose, shoot_fn) -> dict | None:
        step_no = self._next_step_no()
        if pose.step_id in self.store.steps:
            self.say(f"[{step_no}/{self.total_steps}] 건너뜀 (이미 저장됨): {pose.step_id}")
            return self.store.steps[pose.step_id]

        box_word = describe_box(self.line.cfg, pose.product, pose.box_key, pose.barcode_face, pose.size)
        guide = describe_wrist_pose(pose, self.line.cfg)
        hidden = self.line.hidden()
        while True:
            self._ask_place(step_no, "손목 카메라 (윗면 + 앞쪽 옆면 2장)", box_word, guide)
            box, err = self._find_placed_box(pose.expected_dims, pose.product)
            if err is not None:
                self._reject(pose.step_id, err)
                continue
            before_shots = self.line.stats["wrist_shots"]
            try:
                shot = shoot_fn(box.id)
            except RuntimeError as exc:
                self._cleanup_wrist_debug(before_shots)
                self._park_all_arms()
                self._reject(pose.step_id, f"손목 카메라로 볼 자세를 찾지 못했습니다 ({exc}). 상자를 스캔 지점 가운데에 다시 놓으세요.")
                continue
            self._park_all_arms()

            up_cap, far_cap = shot.get("up"), shot.get("far")
            flats_by_view = {view: flat for _, view, flat, _ in shot["flats"]}
            checks = [
                ("윗면", "up", up_cap, flats_by_view.get("up"), pose.up_has_barcode),
                ("앞쪽 옆면", "side", far_cap, flats_by_view.get("side"), pose.far_has_barcode),
            ]
            bad_reason = None
            verified: list[tuple[str, str, tuple, np.ndarray, str | None, float, bool]] = []
            for label, view, cap, cropped, want_bar in checks:
                if cap is None or cropped is None:
                    bad_reason = f"{label} 사진을 찍지 못했습니다. 상자를 스캔 지점 가운데에 다시 놓으세요."
                    break
                rgb, cam, b_used, face, flat = cap
                reason, code, sharp = validate_face_photo(
                    rgb, flat, cropped, cam, b_used, face,
                    expected_product=pose.product, expect_barcode=want_bar,
                    db=self.line.db, hidden_mask=hidden, min_sharpness=self.min_sharpness,
                )
                if reason is not None:
                    bad_reason = f"{label}: {reason}"
                    break
                verified.append((label, view, cap, cropped, code, sharp, want_bar))
            if bad_reason is not None:
                self._cleanup_wrist_debug(before_shots)
                self._reject(pose.step_id, bad_reason)
                continue

            ref_items = []
            manifest_items = []
            tag = f"p{pose.product}_{pose.box_key}_pose{pose.pose_index}"
            for _, view, cap, cropped, code, sharp, want_bar in verified:
                rgb, _, b_used, face, flat = cap
                raw_rel = self._save_image(f"wrist/{tag}_{view}_raw.png", rgb)
                flat_rel = self._save_image(f"wrist/{tag}_{view}_flat.png", flat)
                crop_rel = self._save_image(f"wrist/{tag}_{view}_crop.png", cropped)
                ref_items.append((view, cropped, want_bar))
                manifest_items.append({
                    "step_id": pose.step_id,
                    "stage": "wrist",
                    "product": pose.product,
                    "box_key": pose.box_key,
                    "view": view,
                    "face": face,
                    "has_barcode": want_bar,
                    "code": code,
                    "sharpness": round(sharp, 1),
                    "center_mm": [round(float(v), 1) for v in b_used.center],
                    "dims_mm": [round(float(v), 1) for v in b_used.dims],
                    "raw": raw_rel,
                    "flat": flat_rel,
                    "crop": crop_rel,
                })
            payload = {"feature": shot["feature"], "ref_items": ref_items}
            self.store.save_step(pose.step_id, payload, manifest_items)
            self._write_manifest()
            self.say(f"  [저장] {pose.step_id} (2장, 선명도 {', '.join(str(m['sharpness']) for m in manifest_items)})")
            return payload

    def _ensure_empty_inspect(self) -> None:
        if self.empty_inspect is not None:
            return
        self._park_all_arms()
        self.empty_inspect = self.line._shoot_empty_inspect()
        if not is_unusable_image(self.empty_inspect):
            self._save_image("inspect_empty.png", self.empty_inspect)

    def _pick_and_show_inspect(self, box: Box, pose, shoot_fn) -> tuple[dict | None, str | None]:
        """판정 때(show_at_inspect / show_faces)와 같은 조건으로 Arm 2가 상자를 들어 검사 카메라에 보여 준다."""
        line = self.line
        cell = line.cell
        arm = cell.arms["arm2"]
        cam = cell.camera_model("inspect")

        target_dir = (1, 0, 0) if pose.face == "front" else (0, 0, -1)
        target_face = face_toward(box, target_dir)
        target_normal_xy = (box.rot @ face_frame(target_face, box.size)[1])[:2]

        yaw0 = box.yaw
        turns = tuple(k * math.pi / 2 for k in range(4)) if box.dims[0] - box.dims[1] < 1 else (0.0, math.pi)
        tcp = line.grip_offset(box.dims[1])
        options = [
            g for g in line.reachable("arm2", box, cell.pile())
            if any(arm.kin.solve_down([*line.scan_xy, line.z0 + line.held_dims(box.id)[1] + 1], g.finger_yaw + t, tcp) is not None
                   for t in turns)
        ]
        if pose.face == "front":
            # 끝면을 찍을 때는 손가락이 그 끝면을 가리지 않는 잡기(앞뒤 옆면 잡기)만 쓴다.
            options = [
                g for g in options
                if abs(math.cos(g.finger_yaw) * target_normal_xy[0] + math.sin(g.finger_yaw) * target_normal_xy[1]) < 0.5
            ]
        if not options:
            return None, "Arm 2가 이 자세의 상자를 집을 수 없습니다. 상자를 스캔 지점 가운데에 다시 놓으세요."

        box_in_grip = line.grasp_box(arm, box.id, options, record=False)
        if box_in_grip is None:
            self._park_all_arms()
            return None, "Arm 2가 상자를 집지 못했습니다. 상자를 스캔 지점 가운데에 반듯하게 다시 놓으세요."

        shot = None
        err = None
        returned = False
        try:
            line.lift_to_carry(arm, line.z0 + 40, box.id, box_in_grip)
            now = arm.kin.grip(arm.target[:-1], tcp)
            yaw = math.atan2(now[1, 0], now[0, 0])
            hub = np.array([*line.show_hub, now[2, 3]])
            with contextlib.suppress(Unreachable):
                arm.through(lambda p: arm.kin.solve_down(p, yaw, tcp), arc_points(arm.kin, now[:3, 3], hub), 100)
            hub_q = arm.target[:-1].copy()

            key = (target_face, box.size, tuple(np.round(box_in_grip[:3, :3], 1).ravel()), tuple(np.round(box_in_grip[:3, 3] / 5)))
            pose_clear = line.inspect_stand_check(arm, hub_q, box.size, box_in_grip, tcp)
            if pose_clear is not None:
                key += (tuple(hub_q), tuple(box_in_grip.ravel()), tuple(np.asarray(tcp).ravel()))
            if key not in line.show_cache:
                line.show_cache[key] = show_pose(
                    arm.kin, tcp, box_in_grip, box.size, target_face, cam,
                    keep_above=line.show_keep_above, keep_out=line.show_keep_out(box.id),
                    grid=line.show_grid, pose_clear=pose_clear, **line.show_pose_kw,
                )
            sp = line.show_cache[key]
            if sp is None:
                err = "검사 카메라에 이 면을 보여 줄 팔 자세가 없습니다. 상자를 스캔 지점 가운데에 다시 놓으세요."
            else:
                rolled = hub_q.copy()
                rolled[-1] = sp.q[-1]
                arm.move(rolled, 0.5)
                arm.move(sp.q, 0.4)
                arm.wait(0.5)
                if line.check_hold(arm, box.id, box_in_grip, f"등록 사진 검사 카메라 {pose.face}면") > 40:
                    line.let_go(box.id)
                    returned = True
                    err = "검사 카메라 위로 옮기는 중 상자를 놓쳤습니다. 상자를 주워 스캔 지점에 다시 놓으세요."
                else:
                    try:
                        shot = shoot_fn(box.id, target_face)
                    except RuntimeError as exc:  # 사진이 실패해도 판정 때처럼 든 채로 먼저 물러난 뒤 내려놓는다
                        err = f"검사 카메라 사진을 쓸 수 없습니다 ({exc}). 케이블과 조명을 확인하세요."
                    arm.move(rolled, 0.4)
                    arm.move(hub_q, 0.5)
                    if line.check_hold(arm, box.id, box_in_grip, "등록 사진 촬영 끝") > 40:
                        line.let_go(box.id)
                        returned, shot = True, None
                        err = "검사 카메라에서 돌아오는 중 상자를 놓쳤습니다. 상자를 주워 스캔 지점에 다시 놓으세요."
                    else:
                        box_in_grip = line.measure_grip(arm, box.id, box_in_grip)
        except (Unreachable, RuntimeError) as exc:
            err = f"검사 카메라 촬영 중 팔 동작에 실패했습니다 ({exc})."
        finally:
            if not returned and line.is_holding("arm2"):
                try:
                    line._place_held_at_scan(box.id, box_in_grip, yaw0, turns, phase="등록 사진 촬영 후")
                    returned = True
                except (Unreachable, RuntimeError) as place_exc:
                    if not line.rescue_held("arm2", place_exc, "등록 사진 촬영 뒤 내려놓기 실패"):
                        raise
                    returned = True
                    err = err or f"상자를 스캔 지점에 내려놓지 못해 건네드렸습니다 ({place_exc})."
            if returned or not line.is_holding("arm2"):
                arm.park()
        return shot, err

    def capture_inspect(self, pose, shoot_fn) -> dict | None:
        step_no = self._next_step_no()
        if pose.step_id in self.store.steps:
            self.say(f"[{step_no}/{self.total_steps}] 건너뜀 (이미 저장됨): {pose.step_id}")
            return self.store.steps[pose.step_id]

        self._ensure_empty_inspect()
        box_word = describe_box(self.line.cfg, pose.product, pose.box_key, pose.barcode_face, pose.size)
        guide = describe_inspect_pose(pose, self.line.cfg)
        exp_dims = inspect_expected_dims(pose)

        while True:
            self._ask_place(step_no, f"아래 검사 카메라 ({pose.face} 면 1장)", box_word, guide)
            box, err = self._find_placed_box(exp_dims, pose.product)
            if err is not None:
                self._reject(pose.step_id, err)
                continue
            if self.empty_inspect is not None and not is_unusable_image(self.empty_inspect):
                cur_empty = self.line._shoot_empty_inspect()
                if is_unusable_image(cur_empty):
                    self._reject(pose.step_id, "검사 카메라 사진이 까맣거나 한 가지 색입니다. 케이블과 조명을 확인하고 다시 시도하세요.")
                    continue
                blocked = inspect_blockage(self.empty_inspect, cur_empty)
                if blocked >= BLOCKED_AREA:
                    self._reject(pose.step_id, f"검사 카메라 아크릴 위가 가려져 있습니다({blocked:.1%}). 아크릴 위를 치우고 다시 시도하세요.")
                    continue

            shot, arm_err = self._pick_and_show_inspect(box, pose, shoot_fn)
            if arm_err is not None or shot is None:
                self._reject(pose.step_id, arm_err or "검사 카메라 사진을 찍지 못했습니다.")
                continue

            reason, code, sharp = validate_face_photo(
                shot["rgb"], shot["flat"], shot["cropped"], shot["cam"], shot["box"], shot["face"],
                expected_product=pose.product, expect_barcode=pose.has_barcode,
                db=self.line.db, hidden_mask=None, min_sharpness=self.min_sharpness,
            )
            if reason is not None:
                self._reject(pose.step_id, reason)
                continue

            tag = f"p{pose.product}_{pose.box_key}_{pose.face}"
            raw_rel = self._save_image(f"inspect/{tag}_raw.png", shot["rgb"])
            flat_rel = self._save_image(f"inspect/{tag}_flat.png", shot["flat"])
            crop_rel = self._save_image(f"inspect/{tag}_crop.png", shot["cropped"])
            # capture_reference_photos가 gallery에 한 번만 넣도록 임시 Gallery로 특징 목록만 뽑는다.
            saved_gallery = self.line.gallery
            self.line.gallery = Gallery()
            try:
                gallery_entries = self.line.add_inspect_appearance(pose.product, shot["cropped"], pose.size)
            finally:
                self.line.gallery = saved_gallery
            if self.line.wrist_color_mode == "mono" and self.line.features is not None and not gallery_entries:
                self.say("[살펴보기] 검사 카메라 사진에서 컬러 외관 특징을 뽑지 못했습니다. 검사 카메라가 컬러 모드인지 확인하세요.")
            manifest_item = {
                "step_id": pose.step_id,
                "stage": "inspect",
                "product": pose.product,
                "box_key": pose.box_key,
                "view": "inspect",
                "face": pose.face,
                "has_barcode": pose.has_barcode,
                "code": code,
                "sharpness": round(sharp, 1),
                "center_mm": [round(float(v), 1) for v in shot["box"].center],
                "dims_mm": [round(float(v), 1) for v in shot["box"].dims],
                "raw": raw_rel,
                "flat": flat_rel,
                "crop": crop_rel,
            }
            payload = {"cropped": shot["cropped"], "gallery_entries": gallery_entries}
            self.store.save_step(pose.step_id, payload, [manifest_item])
            self._write_manifest()
            self.say(f"  [저장] {pose.step_id} (1장, 선명도 {sharp:.1f})")
            return payload


# ---- --dry-run ----
def _dry_run_cfg(config_path: Path) -> tuple[dict, Path | None, str | None]:
    """장치를 열지 않고 설정 파일만으로 계획을 세울 cfg와 예상 PKL 경로를 읽는다."""
    run = load_run_config(config_path)
    workcell = load_workcell(run.workcell)
    cam_path = run.files["cameras"]
    cache_path = None
    note = None
    if cam_path.is_file():
        from real.cameras import load_camera_config
        import flow_line

        try:
            cameras = load_camera_config(cam_path)
            merged = merge_cameras(workcell, cameras)
            merged["pile"] = []
            if "wrist" in merged["cameras"]:
                trim, thick = finger_spec(merged)
                view = SimpleNamespace(cfg=merged, wrist=merged["cameras"]["wrist"], finger_trim=trim, finger_thickness=thick)
                cache_path = Path(flow_line.LineFlow.db_cache_path(view))
                return merged, cache_path, None
        except Exception as exc:  # noqa: BLE001
            note = f"카메라 설정({run_check.shown(cam_path)})이 아직 덜 채워져 작업 셀 설계값 기준으로 목록만 보여 줍니다. ({exc})"
    if note is None:
        note = "카메라 보정이 끝나면 저장될 등록 사진 파일 이름(PKL)이 확정됩니다."
    return workcell, cache_path, note


def format_dry_run(cfg: dict, cache_path: Path | None = None, note: str | None = None) -> str:
    """필요한 상자 목록, 자세 순서, 촬영 장수를 사람이 읽기 쉽게 정리한다."""
    import flow_line

    wrist_poses, inspect_poses = flow_line.reference_photo_plan(cfg)
    boxes = required_boxes(cfg)
    wrist_shots = len(wrist_poses) * 2
    inspect_shots = len(inspect_poses)
    total_shots = wrist_shots + inspect_shots
    total_placements = len(wrist_poses) + len(inspect_poses)

    lines = [
        "=" * 64,
        "  실물 상품 등록 사진 촬영 계획 (--dry-run, 장치는 열지 않음)",
        "=" * 64,
        f"등록 상품: {list(known_products(cfg))} ({len(known_products(cfg))}종)",
        f"준비할 상자: 총 {len(boxes)}개",
        f"찍을 사진: 총 {total_shots}장 (손목 카메라 {len(wrist_poses)}자세 × 2장 = {wrist_shots}장"
        + (f", 아래 검사 카메라 {inspect_shots}자세 × 1장 = {inspect_shots}장)" if inspect_shots else ")"),
        f"상자 놓기 횟수: 총 {total_placements}번",
    ]
    if cache_path is not None:
        lines.append(f"저장될 파일: {run_check.shown(cache_path)}")
        partial = cache_path.with_suffix(".partial.pkl")
        if partial.is_file():
            lines.append(f"중간 저장 파일 있음: {run_check.shown(partial)} (설정이 같으면 이어서 찍습니다)")
    if note:
        lines.append(f"참고: {note}")

    lines.append("")
    lines.append("[1] 준비할 상자 목록")
    for i, box in enumerate(boxes, 1):
        lines.append(f"  {i:2d}. {box.label_ko}")

    lines.append("")
    lines.append(f"[2] 손목 카메라 촬영 순서 ({len(wrist_poses)}자세, {wrist_shots}장)")
    for i, pose in enumerate(wrist_poses, 1):
        lines.append(f"  {i:2d}. {describe_box(cfg, pose.product, pose.box_key, pose.barcode_face, pose.size)}")
        lines.append(f"      -> {describe_wrist_pose(pose, cfg)}")

    if inspect_poses:
        lines.append("")
        lines.append(f"[3] 아래 검사 카메라 촬영 순서 ({len(inspect_poses)}자세, {inspect_shots}장)")
        lines.append("    (아크릴 위 35mm는 시야·초점이 맞지 않아, 스캔 지점에 놓으면 Arm 2가 판정 높이로 들어 보여 줍니다.)")
        for i, pose in enumerate(inspect_poses, len(wrist_poses) + 1):
            lines.append(f"  {i:2d}. {describe_box(cfg, pose.product, pose.box_key, pose.barcode_face, pose.size)}")
            lines.append(f"      -> {describe_inspect_pose(pose, cfg).splitlines()[0]}")
    return "\n".join(lines)


def command_dry_run(args) -> int:
    try:
        cfg, cache_path, note = _dry_run_cfg(args.config)
    except FileNotFoundError:
        print(f"실행 설정 {run_check.shown(args.config)} 파일이 없습니다. cp real/run.example.yaml real/run.yaml 로 먼저 만드세요.")
        return run_line.NOT_READY
    except (ConfigError, OSError) as exc:
        print(f"설정을 읽지 못했습니다. {exc}")
        return run_line.NOT_READY
    print(format_dry_run(cfg, cache_path, note))
    return run_line.DONE


# ---- 실제 등록 세션 ----
class RegisterSession:
    """등록 사진 촬영 한 번. run_line.Session과 같은 안전 확인·멈춤·정리를 쓴다."""

    def __init__(self, args, hw: run_line.Hardware, keyboard: Keyboard, report: run_check.Report,
                 got: run_check.Prepared, shown_items: int, out_dir: Path, *, min_sharpness: float = MIN_SHARPNESS) -> None:
        import flow_line

        self.flow_line, self.flow = flow_line, flow_line.flow
        self.args, self.hw, self.keyboard = args, hw, keyboard
        self.report, self.got, self._shown = report, got, shown_items
        self.out_dir = Path(out_dir)
        self.min_sharpness = min_sharpness
        self.pace = got.run.slow if args.slow else 1.0
        self.device: RealDevice | None = None
        self.line = self.cell = self.person = self.store = self.placer = None
        self.finished_path: Path | None = None

    def go(self) -> int:
        stop: DeviceStopped | None = None
        with run_line.Signals() as signals, contextlib.ExitStack() as stack:
            try:
                try:
                    if not self._prepare(stack, signals):
                        self._try(lambda: stack.pop_all().close(), "연결 닫기")
                        return run_line.NOT_READY
                    self._work()
                except self.flow.CameraDown as exc:
                    stop = DeviceStopped("camera", str(exc))
                except Exception as exc:  # noqa: BLE001
                    stop = DeviceStopped("error", f"프로그램 오류로 멈췄습니다. {exc}" if str(exc) else f"프로그램 오류({type(exc).__name__})로 멈췄습니다.")
                    self._keep_trace()
            except DeviceStopped as exc:
                stop = stop or exc
            except BaseException as exc:  # noqa: BLE001
                stop = DeviceStopped("error", f"프로그램이 끝나려 해서 멈췄습니다. ({type(exc).__name__})")
            signals.stopping = True
            problems = []
            if stop is not None and self.device is not None:
                problems = self._try(lambda: self.device.stop(stop.kind, stop.message), "멈춤 확인") or []
            self._goodbye(stop, problems)
            if self.device is not None:
                self._try(self.device.close, "연결 닫기")
            self._try(lambda: stack.pop_all().close(), "연결 닫기")
        if stop is None:
            return run_line.DONE
        return signals.exit_code or run_line.STOPPED

    def _keep_trace(self) -> None:
        with contextlib.suppress(OSError):
            (self.out_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    def _try(self, fn, what: str):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001
            print(f"[알림] {what} 중 문제가 생겼습니다. {exc}")
            return None

    def _prepare(self, stack, signals) -> bool:
        got, report = self.got, self.report
        print("\n상자 찾기 모델을 불러옵니다. 1분쯤 걸릴 수 있습니다.")
        segment = self.hw.segmenter(got)
        print("장치에 연결합니다. 아직 움직이지 않습니다.")
        poses = {}
        try:
            cameras, motion = stack.enter_context(self.hw.cameras_and_motion(got))
            run_check.check_motion(report, motion, got.cfg["belt"]["speed"], got.run.connection)
            run_check.check_cameras(report, cameras, got.cfg, list(got.cfg["cameras"]), got.run.connection)
        except Exception as exc:  # noqa: BLE001
            run_line.connect_failed(report, "카메라나 벨트", exc, run_check.CONNECT_TODO[got.run.connection])
        clock = self.hw.clock()
        try:
            pair = stack.enter_context(self.hw.arms(got, clock))
            poses = run_check.check_arms(report, pair)
        except Exception as exc:  # noqa: BLE001
            run_line.connect_failed(report, "팔", exc, run_line.ARMS_TODO)
        run_line.show(report, self._shown)
        if not report.ready:
            print("\n위의 '할 일'을 먼저 하세요. 팔과 벨트는 움직이지 않았습니다.")
            return False

        self.device = signals.device = RealDevice(
            got.cfg, cameras=cameras, pair=pair, motion=motion, belt=got.belt,
            depth_cameras=DEPTH_CAMERAS, clock=clock, threads=self.hw.threads,
        )
        from tracked_cell import TrackedCell

        self.person = Person(self.device, got.cfg, self.keyboard, lambda: self.out_dir,
                             boxes=lambda: self.cell.pile() if self.cell is not None else [])
        self.cell = TrackedCell(self.device, got.cfg, segment, person=self.person)
        self.line = self.flow_line.LineFlow(got.cfg, cell=self.cell, defer_load=True)

        wrist_poses, inspect_poses = self.flow_line.reference_photo_plan(got.cfg, self.line.known)
        cache_path = Path(self.line.db_cache_path())
        signature = build_signature(got, cache_path, wrist_poses, inspect_poses)
        self.store = PartialStore(cache_path, signature)
        status, note = self.store.load(fresh=self.args.fresh)
        if note:
            print(f"\n[진행 상태] {note}")
        total_steps = len(wrist_poses) + len(inspect_poses)
        self.placer = RealReferencePlacer(
            self.line, self.person, self.store, self.out_dir,
            total_steps=total_steps, min_sharpness=self.min_sharpness,
        )

        speed = f"평소의 {self.pace:.0%} 속도로" if self.pace < 1 else "평소 속도로"
        print("\n" + "=" * 60 + "\n  이제 상품 등록 사진을 찍습니다.\n"
              f"  먼저 두 팔이 한 대씩 천천히 접히고, 그다음 Arm 2가 {speed} 움직입니다.\n"
              f"  총 {total_steps}자세 ({len(wrist_poses) * 2 + len(inspect_poses)}장), "
              f"저장 파일: {run_check.shown(cache_path)}\n\n"
              "  시작하기 전에 확인하세요.\n"
              "   1. 팔과 벨트가 닿는 곳에 사람과 공구가 없다.\n"
              "   2. 두 집게가 비어 있다. 시작할 때 쥐던 힘이 풀려 들고 있던 상자는 떨어진다.\n"
              "   3. 벨트 위와 아래 검사 카메라 아크릴 위가 비어 있다.\n"
              "   4. 팔과 벨트의 전원을 바로 끌 수 있는 곳에 서 있다.\n\n"
              "  멈추고 싶으면 언제든 Ctrl-C를 누르세요. 이미 끝난 상자는 중간 저장됩니다.\n" + "=" * 60)
        self.person.ask("다 확인했으면 '확인'이라고 쓰고 Enter를 누르세요. 그만두려면 q를 넣고 Enter를 누르세요.",
                        lambda answer: answer == "확인")
        self._poses = poses
        return True

    def _work(self) -> None:
        device = self.device
        print("두 팔에 힘을 주고 천천히 접습니다.")
        device.start(self._poses)
        device.park_slowly()
        device.set_pace(self.pace)
        shots, entries = self.line.capture_reference_photos(placer=self.placer)
        self.finished_path = self.store.commit_final(entries, self.line.ref_flats)
        print(f"\n등록 사진 {shots}장을 모두 모아 정식 파일을 저장했습니다: {self.finished_path}")
        for arm in device.arms.values():
            arm.park()
        device.finish()

    def _goodbye(self, stop: DeviceStopped | None, problems: list[str]) -> None:
        print()
        if stop is None:
            print("끝났습니다. 두 팔은 접혀 있습니다.")
            if self.finished_path is not None:
                print(f"등록 사진 파일: {self.finished_path}")
            print("다음: python -m real.run_line check")
        else:
            print(f"멈췄습니다. 까닭: {stop.message}")
            if self.device is None or not self.device.powered:
                print("팔에 힘을 주기 전이라 팔은 움직이지 않았습니다.")
            if self.store is not None and self.store.path.is_file():
                print(f"중간 저장이 남아 있습니다 ({len(self.store.steps)}/{len(self.store.signature['steps'])}단계). "
                      "같은 명령을 다시 실행하면 이어서 찍습니다.")
        for problem in problems:
            print(f"[꼭 확인] {problem}")
        if self.device is not None and self.device.powered:
            print(run_line.RELEASE.format(arms=run_check.shown(self.got.run.files["arms"])))
        print(f"원본 사진과 기록: {self.out_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m real.register_photos",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default=None, help="실행 설정 (기본 real/run.yaml)")
    parser.add_argument("--dry-run", action="store_true", help="장치를 열지 않고 필요한 상자와 자세 순서, 찍을 장수만 본다")
    parser.add_argument("--slow", action="store_true", help="팔을 천천히 움직인다. 처음에는 꼭 붙인다")
    parser.add_argument("--out", default="", help="원본 사진과 기록 폴더 (비우면 out/real_register 아래 새 폴더)")
    parser.add_argument("--fresh", action="store_true", help="이전 중간 저장을 이어 쓰지 않고 처음부터 다시 찍는다")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    hardware: run_line.Hardware | None = None,
    keyboard: Keyboard | None = None,
    min_sharpness: float = MIN_SHARPNESS,
) -> int:
    args = build_parser().parse_args(argv)
    args.config = Path(args.config) if args.config else resolve("real/run.yaml")
    if args.dry_run:
        return command_dry_run(args)
    keys = keyboard or Keyboard()
    if not keys.is_terminal:
        print("키보드 입력을 받을 수 없는 곳에서 실행했습니다. 이 프로그램은 자세마다 확인을 받고 사진을 찍습니다.\n"
              "터미널을 열어 직접 실행하세요. 다른 프로그램에 이어 붙이거나 뒤에서 돌리지 마세요.")
        return run_line.NOT_READY

    report, got = run_check.check_files(args.config, need_photos=False)
    done = run_line.show(report)
    if not report.ready:
        print("\n위의 '할 일'을 먼저 하세요. 팔과 벨트는 움직이지 않았습니다.")
        return run_line.NOT_READY

    import flow_line

    flow = flow_line.flow
    out_dir = Path(args.out) if args.out else OUT / "real_register" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    flow._logger = None
    flow_line.configure_cli(["--config", got.run.workcell, "--out", str(out_dir / "session"), "--no-movie", "--human-remove"])
    with open(out_dir / "console.log", "a", encoding="utf-8") as file:
        with contextlib.redirect_stdout(run_line.Tee(sys.stdout, file)), contextlib.redirect_stderr(run_line.Tee(sys.stderr, file)):
            try:
                return RegisterSession(
                    args, hardware or run_line.Hardware(), keys, report, got, done, out_dir,
                    min_sharpness=min_sharpness,
                ).go()
            finally:
                flow.open_log().file.close()
                flow._logger = None


if __name__ == "__main__":
    sys.exit(main())
