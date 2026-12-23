"""실제 카메라(UVC, Orbbec Astra S) 캡처 및 점검 도구.

시뮬레이션 흐름 코드(`flow_line.py`)가 기대하는 형식과 같은 모양으로 실제 카메라 영상을 넘긴다.
- `shoot(name, depth=False, res=None)` -> `{"rgb": (H, W, 3) uint8 RGB, "depth": (H, W) float32 미터, ...}`
  깊이 값이 없는 화소는 NaN이다.
- `camera_model(name)` -> `{"eye", "look", "up", "hfov", "res"}`

실행 예시 (`sim_isaac` 디렉터리에서):
    python -m real.cameras list --config real/cameras.example.yaml
    python -m real.cameras snap top --config real/cameras.yaml --depth --out out/snap
    python -m real.cameras stress --config real/cameras.yaml --cameras top wrist --duration 600 --out out/stress.json
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import resource
import sys
import threading
import time
from typing import Any, Callable, Protocol
import warnings

# 멈춘 UVC 카메라의 읽기가 스스로 끝나는 시간(초). OpenCV 기본값은 10초라 다시 열기까지 오래 걸린다.
# OpenCV를 불러오기 전에 정해야 한다.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "1")

import cv2
import numpy as np
from PIL import Image
import yaml

logger = logging.getLogger(__name__)

_READ_MARGIN_S = 0.5  # 백엔드가 스스로 시간 초과를 알릴 여유
_RELEASE_WAIT_S = 3.0  # 멈췄던 호출이 끝나 장치가 풀릴 때까지 다시 열기를 미루는 시간

# V4L2 OpenCV 자동 노출 표준 메뉴 값 (CAP_V4L2 기준: 1=수동, 3=자동)
_V4L2_AE_MANUAL = 1.0
_V4L2_AE_AUTO = 3.0
_VIDEO_DEV_RE = re.compile(r"^/dev/video\d+$")
_ORBBEC_VID = "2bc5"

_OPENNI_LOCK = threading.Lock()
_OPENNI_USERS = 0


# ---- 예외 ----


class CameraError(RuntimeError):
    """카메라 열기·읽기·설정 오류."""


class CameraTimeoutError(CameraError):
    """제한 시간 안에 카메라 응답이 없을 때 발생하는 오류."""


class _AbandonedCallError(CameraTimeoutError):
    """제한 시간이 지났지만 장치 호출이 아직 끝나지 않은 상태. 호출이 끝난 뒤에야 장치를 닫을 수 있다."""


class CameraConfigError(CameraError):
    """카메라 설정 파일 누락·형식 오류."""


# ---- 백엔드 약속 (테스트에서 가짜 백엔드 주입 가능) ----


@dataclass
class RawFrame:
    """백엔드가 한 장 읽었을 때 돌려주는 원시 프레임."""

    rgb: np.ndarray
    depth: np.ndarray | None = None
    timestamp: float = field(default_factory=time.time)
    color_order: str = "RGB"  # "RGB" | "BGR" | "GRAY"
    depth_timestamp: float | None = None
    sync_diff_ms: float | None = None


class CameraBackend(Protocol):
    """실제 장치와 가짜 백엔드가 공통으로 지키는 최소 약속."""

    def open(self) -> dict[str, Any]:
        """장치를 열고 실제로 적용된 설정(resolution, controls 등)을 돌려준다."""

    def read(self, depth: bool = False, timeout_s: float = 2.0) -> RawFrame:
        """한 장 읽는다. depth=True면 깊이(float32 미터, 값 없음은 0이나 NaN)를 함께 읽는다."""

    def close(self) -> None:
        """장치를 닫는다."""


# ---- 설정 로드 및 누락 확인 ----


def load_camera_config(path: str | Path) -> dict[str, Any]:
    """카메라 설정 YAML을 읽어 기본 구조를 검증한다."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise CameraConfigError(f"카메라 설정 파일을 찾을 수 없습니다: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("cameras"), dict):
        raise CameraConfigError("설정에 'cameras' 항목(매핑)이 있어야 합니다.")
    return data


def is_stable_device_path(device: Any) -> bool:
    """UVC 장치 경로가 번호(/dev/videoN)가 아닌 고정 경로(by-path / by-id)인지 확인한다."""
    if not isinstance(device, str) or not device.strip():
        return False
    if _VIDEO_DEV_RE.match(device.strip()):
        return False
    return "/by-path/" in device or "/by-id/" in device


def missing_fields(cfg: dict[str, Any], cam_name: str | None = None) -> dict[str, list[str]]:
    """카메라 설정에서 아직 비어 있는(null) 항목을 찾아 카메라별로 알려 준다."""
    cameras = cfg.get("cameras", {})
    names = [cam_name] if cam_name is not None else list(cameras.keys())
    result: dict[str, list[str]] = {}
    for name in names:
        if name not in cameras:
            raise CameraConfigError(f"설정에 없는 카메라 이름입니다: {name}")
        c = cameras[name] or {}
        kind = c.get("kind")
        missing: list[str] = []
        if not kind:
            missing.append("kind(종류: uvc 또는 astra)")
        if kind == "uvc" and not c.get("device"):
            missing.append("device(고정 경로: /dev/v4l/by-path 또는 by-id)")
        elif kind == "astra" and not c.get("device"):
            missing.append("device(OpenNI2 URI; 비우면 첫 연결 장치 사용)")
        res = c.get("resolution")
        if not res or not isinstance(res, (list, tuple)) or len(res) != 2 or any(v is None for v in res):
            missing.append("resolution(해상도 [가로, 세로])")
        controls = c.get("controls") or {}
        if controls.get("auto_exposure") is False and controls.get("exposure") is None:
            missing.append("controls.exposure(수동 노출값)")
        if controls.get("auto_wb") is False and controls.get("white_balance") is None:
            missing.append("controls.white_balance(수동 화이트밸런스)")
        if controls.get("auto_focus") is False and controls.get("focus") is None:
            missing.append("controls.focus(수동 초점값)")
        intr = c.get("intrinsics") or {}
        for key in ("fx", "fy", "cx", "cy", "dist"):
            if intr.get(key) is None:
                missing.append(f"intrinsics.{key}")
        result[name] = missing
    return result


# ---- 왜곡 보정 및 이상적 카메라 투영 ----


@dataclass(frozen=True)
class RectificationPlan:
    """이상적인 핀홀 카메라(왜곡 없음, 광축 중앙, fx==fy)로 펴기 위한 매핑."""

    src_res: tuple[int, int]
    out_res: tuple[int, int]
    focal: float
    hfov: float
    map1: np.ndarray
    map2: np.ndarray


def has_complete_intrinsics(intr: dict[str, Any] | None) -> bool:
    """내부 보정값(fx, fy, cx, cy, dist)이 모두 채워졌는지 확인한다."""
    if not isinstance(intr, dict):
        return False
    for key in ("fx", "fy", "cx", "cy"):
        val = intr.get(key)
        if val is None:
            return False
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fval):
            return False
        if key in ("fx", "fy") and fval <= 0:
            return False
    dist = intr.get("dist")
    if dist is None or not isinstance(dist, (list, tuple, np.ndarray)) or len(dist) < 4:
        return False
    return all(math.isfinite(float(v)) for v in dist)


def compute_ideal_camera(
    intr: dict[str, Any],
    src_res: tuple[int, int],
    out_res: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """원본 내부 행렬과 이상적 카메라 행렬(광축 중앙, fx==fy)을 계산한다.

    OpenCV 픽셀 중심 좌표계에서 화면 정중앙은 ((w-1)/2, (h-1)/2)이며,
    `perception.py`의 `cx = w/2, u + 0.5 - cx` 규약과 정확히 일치한다.
    """
    w_src, h_src = int(src_res[0]), int(src_res[1])
    w_out, h_out = (w_src, h_src) if out_res is None else (int(out_res[0]), int(out_res[1]))
    if min(w_src, h_src, w_out, h_out) <= 0:
        raise ValueError("해상도는 양의 정수여야 합니다.")
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    dist = np.asarray([float(v) for v in intr["dist"]], dtype=np.float64)
    k_raw = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 가로·세로 초점거리가 같은 이상적인 카메라: 가로 비율로 스케일해 hfov를 보존
    f_out = 0.5 * (fx + fy) * (w_out / float(w_src))
    k_ideal = np.array(
        [[f_out, 0.0, (w_out - 1) / 2.0], [0.0, f_out, (h_out - 1) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    hfov = math.degrees(2.0 * math.atan((w_out / 2.0) / f_out))
    return k_raw, dist, k_ideal, f_out, hfov


def build_rectification_plan(
    intr: dict[str, Any],
    src_res: tuple[int, int],
    out_res: tuple[int, int] | None = None,
) -> RectificationPlan:
    """RGB와 깊이가 함께 쓸 왜곡 보정 remap 표를 만든다."""
    w_src, h_src = int(src_res[0]), int(src_res[1])
    w_out, h_out = (w_src, h_src) if out_res is None else (int(out_res[0]), int(out_res[1]))
    k_raw, dist, k_ideal, f_out, hfov = compute_ideal_camera(intr, (w_src, h_src), (w_out, h_out))
    map1, map2 = cv2.initUndistortRectifyMap(
        k_raw, dist, None, k_ideal, (w_out, h_out), cv2.CV_32FC1
    )
    return RectificationPlan(
        src_res=(w_src, h_src),
        out_res=(w_out, h_out),
        focal=f_out,
        hfov=hfov,
        map1=map1,
        map2=map2,
    )


def rectify_rgb(rgb: np.ndarray, plan: RectificationPlan) -> np.ndarray:
    """RGB 영상을 이상적인 카메라 투영으로 편다."""
    return cv2.remap(
        rgb,
        plan.map1,
        plan.map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def rectify_depth(depth: np.ndarray, plan: RectificationPlan) -> np.ndarray:
    """깊이 영상을 최근접 보간으로 편다. 빈 값(NaN)과 유효 깊이가 섞이지 않는다."""
    out = cv2.remap(
        depth,
        plan.map1,
        plan.map2,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )
    return np.asarray(out, dtype=np.float32)


# ---- 프레임 정규화 및 설정 되읽기 확인 ----


def _normalize_rgb(image: np.ndarray, color_order: str, mono: bool) -> np.ndarray:
    """입력을 (H, W, 3) uint8 RGB 순서로 맞춘다. 흑백 카메라는 3채널로 복제한다."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    order = (color_order or "RGB").upper()
    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        rgb = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr3 = arr[:, :, :3]
        if order == "BGR":
            rgb = cv2.cvtColor(arr3, cv2.COLOR_BGR2RGB)
        elif order == "GRAY":
            gray = cv2.cvtColor(arr3, cv2.COLOR_RGB2GRAY)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            rgb = arr3.copy()
    else:
        raise CameraError(f"지원하지 않는 영상 모양입니다: {arr.shape}")

    if mono:
        # 3채널이 들어온 흑백 카메라도 R=G=B가 되도록 통일한다
        if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 0], rgb[:, :, 2])):
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _normalize_depth(depth: np.ndarray) -> np.ndarray:
    """깊이 배열을 (H, W) float32 미터로 정리하고 값 없음(0·음수·Inf)을 NaN으로 맞춘다.

    흐름 코드는 `np.isfinite`로 빈 화소를 거른다. 0으로 두면 카메라에 붙은 물체로 읽힌다.
    """
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim != 2:
        raise CameraError(f"깊이 배열은 2차원이어야 합니다: {arr.shape}")
    out = arr.copy()
    invalid = ~np.isfinite(out) | (out <= 0.0)
    out[invalid] = np.nan
    return np.ascontiguousarray(out, dtype=np.float32)


def _resize_rgb(rgb: np.ndarray, res: tuple[int, int]) -> np.ndarray:
    w_out, h_out = int(res[0]), int(res[1])
    h_src, w_src = rgb.shape[:2]
    if (w_src, h_src) == (w_out, h_out):
        return rgb
    interp = cv2.INTER_AREA if (w_out < w_src or h_out < h_src) else cv2.INTER_LINEAR
    return cv2.resize(rgb, (w_out, h_out), interpolation=interp)


def _resize_depth(depth: np.ndarray, res: tuple[int, int]) -> np.ndarray:
    w_out, h_out = int(res[0]), int(res[1])
    h_src, w_src = depth.shape[:2]
    if (w_src, h_src) == (w_out, h_out):
        return depth
    return np.asarray(
        cv2.resize(depth, (w_out, h_out), interpolation=cv2.INTER_NEAREST),
        dtype=np.float32,
    )


def verify_applied_settings(
    name: str, cam_cfg: dict[str, Any], applied: dict[str, Any]
) -> list[str]:
    """요청한 해상도·노출·초점·화이트밸런스·정합이 실제로 적용됐는지 되읽어 불일치 경고를 만든다."""
    issues: list[str] = []
    req_res = cam_cfg.get("resolution")
    act_res = applied.get("resolution")
    if req_res and act_res is not None:
        req_pair = (int(req_res[0]), int(req_res[1]))
        act_pair = (int(act_res[0]), int(act_res[1]))
        if req_pair != act_pair:
            issues.append(
                f"[{name}] 해상도 불일치: 요청 {req_pair[0]}x{req_pair[1]}, 실제 {act_pair[0]}x{act_pair[1]}"
            )

    req_ctrl = cam_cfg.get("controls") or {}
    act_ctrl = applied.get("controls") or {}

    bool_labels = {
        "auto_exposure": "자동 노출",
        "auto_wb": "자동 화이트밸런스",
        "auto_focus": "자동 초점",
    }
    for key, label in bool_labels.items():
        req_val = req_ctrl.get(key)
        if req_val is None:
            continue
        act_val = act_ctrl.get(key)
        if act_val is None:
            extra = " 밝기가 바뀔 수 있어 파손 비교에 영향을 줍니다." if key == "auto_exposure" and req_val is False else ""
            issues.append(f"[{name}] {label} 되읽기 불가: 요청 {req_val}, 실제 확인 안 됨.{extra}")
        elif bool(act_val) != bool(req_val):
            extra = " (자동 노출이 켜져 있어 밝기가 변할 수 있습니다)" if key == "auto_exposure" and req_val is False else ""
            issues.append(f"[{name}] {label} 불일치: 요청 {req_val}, 실제 {bool(act_val)}{extra}")

    num_labels = {
        "exposure": "노출",
        "gain": "게인",
        "white_balance": "화이트밸런스",
        "focus": "초점",
    }
    for key, label in num_labels.items():
        req_val = req_ctrl.get(key)
        if req_val is None:
            continue
        req_f = float(req_val)
        act_val = act_ctrl.get(key)
        if act_val is None:
            issues.append(f"[{name}] {label} 되읽기 불가: 요청 {req_f}, 실제 확인 안 됨")
            continue
        act_f = float(act_val)
        tol = max(0.5, abs(req_f) * 0.02)
        if not math.isfinite(act_f) or abs(act_f - req_f) > tol:
            issues.append(f"[{name}] {label} 불일치: 요청 {req_f}, 실제 {act_f}")

    # Astra 전용 항목 되읽기
    req_astra = cam_cfg.get("astra") or {}
    act_astra = applied.get("astra") or {}
    astra_labels = {
        "registration": "깊이-컬러 정합",
        "mirror": "좌우 반전",
        "sync": "깊이-컬러 동기화",
    }
    for key, label in astra_labels.items():
        if key in req_astra and req_astra[key] is not None and key in act_astra:
            if act_astra[key] is None or bool(act_astra[key]) != bool(req_astra[key]):
                issues.append(
                    f"[{name}] Astra {label} 불일치: 요청 {req_astra[key]}, 실제 {act_astra[key]}"
                )
    return issues


def _call_with_timeout(
    fn: Callable[[], Any], timeout_s: float, label: str, *, on_late: Callable[[], None] | None = None
) -> Any:
    """블로킹 호출을 별도 daemon 스레드에서 실행해 제한 시간이 지나면 즉시 오류를 낸다.

    on_late: 제한 시간을 넘긴 호출이 나중에 끝났을 때 그 스레드에서 부른다.
    """
    done = threading.Event()
    lock = threading.Lock()
    abandoned = False
    box: dict[str, Any] = {}

    def _worker() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        with lock:
            done.set()
            late = abandoned
        if late and on_late is not None:
            on_late()

    thread = threading.Thread(target=_worker, name=f"cam-{label}", daemon=True)
    thread.start()
    if not done.wait(timeout=max(0.01, float(timeout_s))):
        with lock:
            abandoned = not done.is_set()
        if abandoned:
            raise _AbandonedCallError(f"[{label}] 카메라에서 {timeout_s:.2f}초 안에 응답이 없습니다.")
    if "error" in box:
        raise box["error"]
    return box["value"]


# ---- 실제 UVC 백엔드 ----


class UVCBackend:
    """Linux V4L2 기반 USB UVC 카메라 백엔드 (OpenCV VideoCapture)."""

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        self.name = name
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> dict[str, Any]:
        device = self.cfg.get("device")
        if not device:
            raise CameraConfigError(
                f"[{self.name}] UVC 장치 경로(device)가 비어 있습니다. /dev/v4l/by-path 경로를 채워 주세요."
            )
        if not Path(device).exists():
            raise CameraError(f"[{self.name}] 장치 경로를 찾을 수 없습니다: {device}")

        cap = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"[{self.name}] UVC 카메라를 열 수 없습니다: {device}")

        # 오래된 버퍼 누적을 줄이기 위해 버퍼 크기 1 요청 (드라이버에 따라 무시될 수 있음)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        fmt = self.cfg.get("format")
        if fmt:
            fmt_str = str(fmt).upper()
            if len(fmt_str) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt_str))

        res = self.cfg.get("resolution")
        if res and len(res) == 2 and res[0] and res[1]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(res[0]))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(res[1]))

        fps = self.cfg.get("fps")
        if fps is not None:
            cap.set(cv2.CAP_PROP_FPS, float(fps))

        controls = self.cfg.get("controls") or {}
        applied_controls = self._apply_and_readback_controls(cap, controls)

        act_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        act_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._cap = cap
        return {
            "resolution": (act_w, act_h) if act_w > 0 and act_h > 0 else None,
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "controls": applied_controls,
        }

    @staticmethod
    def _apply_and_readback_controls(cap: cv2.VideoCapture, controls: dict[str, Any]) -> dict[str, Any]:
        applied: dict[str, Any] = {}
        # 자동 모드를 먼저 끈 뒤 수동 값을 적용해야 드라이버가 값을 받아들인다
        if controls.get("auto_exposure") is not None:
            target = _V4L2_AE_AUTO if controls["auto_exposure"] else _V4L2_AE_MANUAL
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, target)
            raw = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
            if raw < 0:
                applied["auto_exposure"] = None
            else:
                applied["auto_exposure"] = abs(raw - _V4L2_AE_MANUAL) > 0.5

        if controls.get("exposure") is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, float(controls["exposure"]))
            val = cap.get(cv2.CAP_PROP_EXPOSURE)
            applied["exposure"] = None if val == -1.0 else float(val)

        if controls.get("gain") is not None:
            cap.set(cv2.CAP_PROP_GAIN, float(controls["gain"]))
            val = cap.get(cv2.CAP_PROP_GAIN)
            applied["gain"] = None if val == -1.0 else float(val)

        if controls.get("auto_wb") is not None:
            cap.set(cv2.CAP_PROP_AUTO_WB, 1.0 if controls["auto_wb"] else 0.0)
            raw = cap.get(cv2.CAP_PROP_AUTO_WB)
            applied["auto_wb"] = None if raw < 0 else bool(round(raw))

        if controls.get("white_balance") is not None:
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(controls["white_balance"]))
            val = cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
            applied["white_balance"] = None if val < 0 else float(val)

        if controls.get("auto_focus") is not None:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if controls["auto_focus"] else 0.0)
            raw = cap.get(cv2.CAP_PROP_AUTOFOCUS)
            applied["auto_focus"] = None if raw < 0 else bool(round(raw))

        if controls.get("focus") is not None:
            cap.set(cv2.CAP_PROP_FOCUS, float(controls["focus"]))
            val = cap.get(cv2.CAP_PROP_FOCUS)
            applied["focus"] = None if val < 0 else float(val)

        return applied

    def read(self, depth: bool = False, timeout_s: float = 2.0) -> RawFrame:
        if depth:
            raise CameraError(f"[{self.name}] UVC 카메라는 깊이(depth)를 지원하지 않습니다.")
        if self._cap is None:
            raise CameraError(f"[{self.name}] 카메라가 열려 있지 않습니다.")
        ok, frame = self._cap.read()
        ts = time.time()
        if not ok or frame is None:
            raise CameraError(f"[{self.name}] UVC 프레임을 읽지 못했습니다.")
        order = "GRAY" if frame.ndim == 2 else "BGR"
        return RawFrame(rgb=frame, depth=None, timestamp=ts, color_order=order)

    def close(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()


# ---- 실제 Orbbec Astra S 백엔드 (OpenNI2 지연 import) ----


class AstraBackend:
    """Orbbec Astra S OpenNI2 백엔드.

    `openni` 파이썬 패키지는 실제로 장치를 열 때만 import한다.
    Astra S는 Astra Pro와 달리 컬러·깊이 스트림을 모두 OpenNI2로 제공한다.
    """

    def __init__(self, name: str, cfg: dict[str, Any]) -> None:
        self.name = name
        self.cfg = cfg
        self._openni2: Any = None
        self._c_api: Any = None
        self._dev: Any = None
        self._color_stream: Any = None
        self._depth_stream: Any = None
        self._registered_user = False

    def open(self) -> dict[str, Any]:
        global _OPENNI_USERS
        try:
            from openni import openni2, _openni2 as c_api  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CameraError(
                f"[{self.name}] 'openni' 파이썬 패키지가 설치되어 있지 않습니다. "
                "문서(sim_isaac/docs/실물/카메라_연결.md)를 보고 OpenNI2 Redist와 `pip install openni`를 설치하세요."
            ) from exc

        astra_cfg = self.cfg.get("astra") or {}
        redist = astra_cfg.get("redist_path") or os.environ.get("OPENNI2_REDIST")

        with _OPENNI_LOCK:
            if _OPENNI_USERS == 0:
                try:
                    if redist:
                        openni2.initialize(str(redist))
                    else:
                        openni2.initialize()
                except Exception as exc:  # noqa: BLE001
                    raise CameraError(
                        f"[{self.name}] OpenNI2 초기화에 실패했습니다(redist={redist or '기본 경로'}): {exc}"
                    ) from exc
            _OPENNI_USERS += 1
            self._registered_user = True

        self._openni2 = openni2
        self._c_api = c_api
        try:
            uri = self.cfg.get("device")
            if uri:
                dev = openni2.Device.open_uri(uri.encode("utf-8") if isinstance(uri, str) else uri)
            else:
                dev = openni2.Device.open_any()
            self._dev = dev

            color_stream = dev.create_color_stream()
            depth_stream = dev.create_depth_stream()
            self._color_stream = color_stream
            self._depth_stream = depth_stream

            res = self.cfg.get("resolution") or [640, 480]
            w, h = int(res[0]), int(res[1])
            fps = int(self.cfg.get("fps") or 30)
            depth_unit_mm = float(astra_cfg.get("depth_unit_mm", 1.0))
            depth_fmt = (
                c_api.OniPixelFormat.ONI_PIXEL_FORMAT_DEPTH_100_UM
                if abs(depth_unit_mm - 0.1) < 1e-6
                else c_api.OniPixelFormat.ONI_PIXEL_FORMAT_DEPTH_1_MM
            )
            color_stream.set_video_mode(
                c_api.OniVideoMode(
                    pixelFormat=c_api.OniPixelFormat.ONI_PIXEL_FORMAT_RGB888,
                    resolutionX=w,
                    resolutionY=h,
                    fps=fps,
                )
            )
            depth_stream.set_video_mode(
                c_api.OniVideoMode(
                    pixelFormat=depth_fmt,
                    resolutionX=w,
                    resolutionY=h,
                    fps=fps,
                )
            )

            # 정합·동기화는 스트림 시작 전에 설정한다
            applied_astra: dict[str, Any] = {}
            want_reg = bool(astra_cfg.get("registration", True))
            reg_mode = (
                c_api.OniImageRegistrationMode.ONI_IMAGE_REGISTRATION_DEPTH_TO_COLOR
                if want_reg
                else c_api.OniImageRegistrationMode.ONI_IMAGE_REGISTRATION_OFF
            )
            try:
                if not want_reg or dev.is_image_registration_mode_supported(reg_mode):
                    dev.set_image_registration_mode(reg_mode)
                    applied_astra["registration"] = want_reg
                else:
                    applied_astra["registration"] = False
            except Exception:  # noqa: BLE001
                applied_astra["registration"] = None

            want_sync = bool(astra_cfg.get("sync", True))
            try:
                dev.set_depth_color_sync_enabled(want_sync)
                applied_astra["sync"] = want_sync
            except Exception:  # noqa: BLE001
                applied_astra["sync"] = None

            want_mirror = bool(astra_cfg.get("mirror", False))
            try:
                color_stream.set_mirroring_enabled(want_mirror)
                depth_stream.set_mirroring_enabled(want_mirror)
                c_m = bool(color_stream.get_mirroring_enabled())
                d_m = bool(depth_stream.get_mirroring_enabled())
                applied_astra["mirror"] = c_m if c_m == d_m else None
            except Exception:  # noqa: BLE001
                applied_astra["mirror"] = None

            color_stream.start()
            depth_stream.start()

            cmode = color_stream.get_video_mode()
            act_res = (int(cmode.resolutionX), int(cmode.resolutionY))
            return {"resolution": act_res, "controls": {}, "astra": applied_astra}
        except Exception as exc:
            self.close()
            if isinstance(exc, CameraError):
                raise
            raise CameraError(f"[{self.name}] Astra S 장치를 열지 못했습니다: {exc}") from exc

    def read(self, depth: bool = False, timeout_s: float = 2.0) -> RawFrame:
        if self._color_stream is None or self._openni2 is None:
            raise CameraError(f"[{self.name}] Astra S가 열려 있지 않습니다.")
        astra_cfg = self.cfg.get("astra") or {}
        depth_unit_mm = float(astra_cfg.get("depth_unit_mm", 1.0))
        max_sync_ms = float(astra_cfg.get("max_sync_diff_ms", 50.0))
        deadline = time.monotonic() + max(0.05, float(timeout_s))

        if not depth:
            self._wait_stream(self._color_stream, deadline)
            c_frame = self._color_stream.read_frame()
            ts = time.time()
            rgb = self._color_to_array(c_frame)
            return RawFrame(rgb=rgb, depth=None, timestamp=ts, color_order="RGB")

        if self._depth_stream is None:
            raise CameraError(f"[{self.name}] Astra S 깊이 스트림이 열려 있지 않습니다.")

        self._wait_stream(self._color_stream, deadline)
        c_frame = self._color_stream.read_frame()
        self._wait_stream(self._depth_stream, deadline)
        d_frame = self._depth_stream.read_frame()

        # 두 스트림 시각(마이크로초) 차이가 허용치보다 크면 오래된 쪽을 추가로 읽어 맞춘다
        diff_ms = abs(int(c_frame.timestamp) - int(d_frame.timestamp)) / 1000.0
        for _ in range(5):
            if diff_ms <= max_sync_ms or time.monotonic() >= deadline:
                break
            if int(c_frame.timestamp) < int(d_frame.timestamp):
                self._wait_stream(self._color_stream, deadline)
                c_frame = self._color_stream.read_frame()
            else:
                self._wait_stream(self._depth_stream, deadline)
                d_frame = self._depth_stream.read_frame()
            diff_ms = abs(int(c_frame.timestamp) - int(d_frame.timestamp)) / 1000.0

        ts = time.time()
        rgb = self._color_to_array(c_frame)
        depth_m = self._depth_to_meters(d_frame, depth_unit_mm)
        return RawFrame(
            rgb=rgb,
            depth=depth_m,
            timestamp=ts,
            color_order="RGB",
            depth_timestamp=float(d_frame.timestamp) / 1e6,
            sync_diff_ms=diff_ms,
        )

    def _wait_stream(self, stream: Any, deadline: float) -> None:
        remain = deadline - time.monotonic()
        if remain <= 0:
            raise CameraTimeoutError(f"[{self.name}] Astra S 프레임 대기 시간이 초과되었습니다.")
        ready = self._openni2.wait_for_any_stream([stream], timeout=remain)
        if ready is None:
            raise CameraTimeoutError(f"[{self.name}] Astra S 프레임 대기 시간이 초과되었습니다.")

    @staticmethod
    def _color_to_array(frame: Any) -> np.ndarray:
        buf = frame.get_buffer_as_uint8()
        return np.frombuffer(buf, dtype=np.uint8).reshape((int(frame.height), int(frame.width), 3)).copy()

    @staticmethod
    def _depth_to_meters(frame: Any, depth_unit_mm: float) -> np.ndarray:
        buf = frame.get_buffer_as_uint16()
        raw = np.frombuffer(buf, dtype=np.uint16).reshape((int(frame.height), int(frame.width)))
        return (raw.astype(np.float32) * float(depth_unit_mm / 1000.0)).copy()

    def close(self) -> None:
        global _OPENNI_USERS
        for attr in ("_color_stream", "_depth_stream"):
            stream = getattr(self, attr)
            setattr(self, attr, None)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        dev, self._dev = self._dev, None
        if dev is not None:
            try:
                dev.close()
            except Exception:  # noqa: BLE001
                pass
        if self._registered_user and self._openni2 is not None:
            self._registered_user = False
            with _OPENNI_LOCK:
                _OPENNI_USERS = max(0, _OPENNI_USERS - 1)
                if _OPENNI_USERS == 0:
                    try:
                        self._openni2.unload()
                    except Exception:  # noqa: BLE001
                        pass


def default_backend_factory(name: str, cam_cfg: dict[str, Any]) -> CameraBackend:
    """설정 종류(uvc / astra)에 맞는 실제 백엔드를 만든다."""
    kind = str(cam_cfg.get("kind", "")).lower()
    if kind == "uvc":
        return UVCBackend(name, cam_cfg)
    if kind == "astra":
        return AstraBackend(name, cam_cfg)
    raise CameraConfigError(f"[{name}] 지원하지 않는 카메라 종류입니다: {kind!r} (uvc 또는 astra)")


# ---- 카메라 관리자 ----


@dataclass
class _OpenHandle:
    backend: CameraBackend
    applied: dict[str, Any]
    open_warnings: list[str]
    lock: threading.Lock = field(default_factory=threading.Lock)


class CameraManager:
    """이름으로 카메라를 불러 바로 쓸 수 있는 RGB/깊이 영상을 돌려준다.

    - 상시 유지(`keep_open: true`)와 찍을 때만 열기(`keep_open: false`)를 구분한다.
    - `max_open`으로 동시에 열어 둘 카메라 수를 제한한다(LRU 교체).
    - 오래 켜 둔 카메라에서 버퍼에 쌓인 예전 화면을 버린다.
    - 제한 시간 안에 응답이 없으면 1회 다시 열어 본 뒤, 그래도 안 되면 한국어 오류를 낸다.
    """

    def __init__(
        self,
        cfg: dict[str, Any] | str | Path,
        *,
        backends: dict[str, CameraBackend] | None = None,
        backend_factory: Callable[[str, dict[str, Any]], CameraBackend] | None = None,
    ) -> None:
        self.cfg = load_camera_config(cfg) if isinstance(cfg, (str, Path)) else cfg
        if not isinstance(self.cfg.get("cameras"), dict):
            raise CameraConfigError("설정에 'cameras' 항목이 없습니다.")
        self.max_open: int | None = self.cfg.get("max_open")
        if self.max_open is not None and int(self.max_open) < 1:
            raise CameraConfigError("max_open은 1 이상의 정수이거나 null이어야 합니다.")
        self.default_timeout_s = float(self.cfg.get("default_timeout_s", 2.0))
        self.default_open_timeout_s = float(self.cfg.get("default_open_timeout_s", 10.0))
        self.default_retry_open = max(0, int(self.cfg.get("default_retry_open", 1)))
        self._injected_backends = dict(backends or {})
        self._backend_factory = backend_factory or default_backend_factory

        self._mgr_lock = threading.Lock()
        self._open: OrderedDict[str, _OpenHandle] = OrderedDict()
        self._stuck: dict[str, threading.Event] = {}  # 제한 시간을 넘긴 호출이 끝나 장치가 닫히면 set
        self._rect_cache: dict[tuple[str, tuple[int, int], tuple[int, int]], RectificationPlan] = {}
        self.warnings_log: list[str] = []

    def __enter__(self) -> CameraManager:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close_all()

    @property
    def camera_names(self) -> list[str]:
        return list(self.cfg["cameras"].keys())

    @property
    def open_cameras(self) -> list[str]:
        with self._mgr_lock:
            return list(self._open.keys())

    def _cam_cfg(self, name: str) -> dict[str, Any]:
        cameras = self.cfg["cameras"]
        if name not in cameras:
            raise CameraConfigError(
                f"등록되지 않은 카메라 이름입니다: {name!r} (가능: {', '.join(cameras.keys())})"
            )
        return cameras[name] or {}

    def _record_warning(self, msg: str) -> None:
        with self._mgr_lock:
            self.warnings_log.append(msg)
        logger.warning("%s", msg)
        warnings.warn(msg, UserWarning, stacklevel=3)

    def _get_backend(self, name: str, cam_cfg: dict[str, Any]) -> CameraBackend:
        if name in self._injected_backends:
            return self._injected_backends[name]
        return self._backend_factory(name, cam_cfg)

    def open_camera(self, name: str, *, enforce_max_open: bool = True) -> list[str]:
        """지정한 카메라를 연다. 이미 열려 있으면 사용 순서만 갱신한다."""
        handle, _ = self._ensure_open(name, enforce_max_open=enforce_max_open)
        return list(handle.open_warnings)

    def _device_call(
        self, name: str, backend: CameraBackend, fn: Callable[[], Any], timeout_s: float, label: str
    ) -> Any:
        """장치 호출을 제한 시간 안에서 한다. 넘기면 손을 떼고, 그 호출이 끝난 뒤에 장치를 닫는다.

        읽는 중인 장치를 다른 스레드에서 닫으면 프로세스가 죽을 수 있다.
        """
        released = threading.Event()

        def close_late() -> None:
            try:
                backend.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("[%s] 늦은 닫기 중 무시된 예외: %s", name, exc)
            finally:
                released.set()

        with self._mgr_lock:
            self._stuck[name] = released
        try:
            result = _call_with_timeout(fn, timeout_s, label, on_late=close_late)
        except _AbandonedCallError:
            with self._mgr_lock:
                self._open.pop(name, None)
            raise
        except BaseException:
            released.set()
            raise
        released.set()
        return result

    def _ensure_open(self, name: str, *, enforce_max_open: bool = True) -> tuple[_OpenHandle, bool]:
        cam_cfg = self._cam_cfg(name)
        timeout_s = float(cam_cfg.get("timeout_s", self.default_timeout_s))
        evicted: list[tuple[str, _OpenHandle]] = []

        with self._mgr_lock:
            if name in self._open:
                self._open.move_to_end(name)
                return self._open[name], False
            if enforce_max_open and self.max_open is not None:
                while len(self._open) >= int(self.max_open):
                    old_name, old_handle = self._open.popitem(last=False)
                    evicted.append((old_name, old_handle))

        for old_name, old_handle in evicted:
            self._safe_close_handle(old_name, old_handle)

        stuck = self._stuck.get(name)
        if stuck is not None and not stuck.wait(_RELEASE_WAIT_S):
            raise CameraTimeoutError(
                f"[{name}] 앞서 멈춘 카메라 호출이 아직 끝나지 않아 다시 열 수 없습니다. USB 케이블을 뽑았다 꽂아 주세요."
            )

        open_warnings: list[str] = []
        if str(cam_cfg.get("kind", "")).lower() == "uvc":
            dev = cam_cfg.get("device")
            if dev and not is_stable_device_path(dev):
                msg = (
                    f"[{name}] 장치 경로({dev})가 /dev/v4l/by-path 또는 by-id가 아닙니다. "
                    "재부팅 시 번호가 바뀔 수 있습니다."
                )
                open_warnings.append(msg)
                self._record_warning(msg)

        backend = self._get_backend(name, cam_cfg)
        open_timeout_s = float(cam_cfg.get("open_timeout_s", self.default_open_timeout_s))
        try:
            applied = self._device_call(name, backend, backend.open, open_timeout_s, f"{name}-open") or {}
            for msg in verify_applied_settings(name, cam_cfg, applied):
                open_warnings.append(msg)
                self._record_warning(msg)

            # 연 직후 첫 장 몇 장은 노출 안정화·깨진 프레임 제거를 위해 버린다 (Astra는 깊이 버퍼도 함께 비움)
            warmup = max(0, int(cam_cfg.get("warmup_frames", 0)))
            warm_depth = str(cam_cfg.get("kind", "")).lower() == "astra"
            for _ in range(warmup):
                self._device_call(
                    name,
                    backend,
                    lambda: backend.read(depth=warm_depth, timeout_s=timeout_s),
                    timeout_s + _READ_MARGIN_S,
                    f"{name}-warmup",
                )
        except _AbandonedCallError:
            raise  # 멈춘 호출이 끝나면 그쪽에서 닫는다
        except BaseException:
            # 아직 목록에 없는 장치라 여기서 닫지 않으면 다시 열 때 "사용 중"으로 막힌다
            self._safe_close(name, backend)
            raise

        handle = _OpenHandle(backend=backend, applied=applied, open_warnings=open_warnings)
        with self._mgr_lock:
            self._open[name] = handle
        return handle, True

    def close_camera(self, name: str) -> None:
        """열려 있는 카메라 하나를 닫는다."""
        with self._mgr_lock:
            handle = self._open.pop(name, None)
        if handle is not None:
            self._safe_close_handle(name, handle)

    def close_all(self) -> None:
        """열려 있는 모든 카메라를 닫는다."""
        with self._mgr_lock:
            items = list(self._open.items())
            self._open.clear()
        for name, handle in items:
            self._safe_close_handle(name, handle)

    def _safe_close_handle(self, name: str, handle: _OpenHandle) -> None:
        self._safe_close(name, handle.backend)

    @staticmethod
    def _safe_close(name: str, backend: CameraBackend) -> None:
        try:
            _call_with_timeout(backend.close, 1.0, f"{name}-close")
        except Exception as exc:  # noqa: BLE001
            logger.debug("[%s] 닫기 중 무시된 예외: %s", name, exc)

    def _get_rect_plan(
        self, name: str, cam_cfg: dict[str, Any], src_res: tuple[int, int], out_res: tuple[int, int]
    ) -> RectificationPlan | None:
        intr = cam_cfg.get("intrinsics")
        if not has_complete_intrinsics(intr):
            return None
        calibrated = tuple(int(v) for v in cam_cfg.get("resolution") or ())
        if calibrated != src_res:
            raise CameraError(
                f"[{name}] 내부 보정값은 {calibrated} 해상도 기준인데 카메라가 {src_res}로 보냈습니다. "
                "그대로 펴면 위치가 틀어지므로 멈춥니다."
            )
        key = (name, src_res, out_res)
        with self._mgr_lock:
            plan = self._rect_cache.get(key)
        if plan is None:
            plan = build_rectification_plan(intr, src_res, out_res)
            with self._mgr_lock:
                self._rect_cache[key] = plan
        return plan

    def shoot(
        self,
        name: str,
        depth: bool = False,
        res: tuple[int, int] | None = None,
        *,
        flush: bool = True,
        enforce_max_open: bool = True,
        rectify: bool = True,
    ) -> dict[str, Any]:
        """이름으로 지정한 카메라에서 한 장 찍어 흐름 코드 형식으로 돌려준다.

        rectify=False면 기존 내부 보정값이 있더라도 왜곡 보정 없이 원본 영상을 돌려준다(재보정용).
        """
        cam_cfg = self._cam_cfg(name)
        keep_open = bool(cam_cfg.get("keep_open", False))
        timeout_s = float(cam_cfg.get("timeout_s", self.default_timeout_s))
        retry_open = max(0, int(cam_cfg.get("retry_open", self.default_retry_open)))
        flush_frames = max(0, int(cam_cfg.get("flush_frames", 0))) if flush else 0

        last_exc: Exception | None = None
        raw: RawFrame | None = None
        shot_warnings: list[str] = []

        try:
            for attempt in range(retry_open + 1):
                try:
                    handle, freshly_opened = self._ensure_open(name, enforce_max_open=enforce_max_open)
                    shot_warnings = list(handle.open_warnings)
                    with handle.lock:
                        # 이미 오래 켜 두었던 카메라는 버퍼에 쌓인 예전 화면을 버린다
                        if not freshly_opened and flush_frames > 0:
                            flush_depth = depth or (str(cam_cfg.get("kind", "")).lower() == "astra")
                            for _ in range(flush_frames):
                                self._device_call(
                                    name,
                                    handle.backend,
                                    lambda: handle.backend.read(depth=flush_depth, timeout_s=timeout_s),
                                    timeout_s + _READ_MARGIN_S,
                                    f"{name}-flush",
                                )
                        raw = self._device_call(
                            name,
                            handle.backend,
                            lambda: handle.backend.read(depth=depth, timeout_s=timeout_s),
                            timeout_s + _READ_MARGIN_S,
                            name,
                        )
                    break
                except (CameraError, OSError, RuntimeError) as exc:
                    last_exc = exc
                    self.close_camera(name)
                    if attempt < retry_open:
                        msg = f"[{name}] 카메라 읽기 실패({exc}). 1회 다시 열어 시도합니다."
                        self._record_warning(msg)
                        continue
                    if isinstance(exc, CameraTimeoutError):
                        raise CameraTimeoutError(f"[{name}] 카메라가 응답하지 않습니다. {exc}") from exc
                    if isinstance(exc, CameraError):
                        raise
                    raise CameraError(f"[{name}] 카메라 읽기 실패: {exc}") from exc
        finally:
            if not keep_open:
                self.close_camera(name)

        if raw is None:
            raise CameraError(f"[{name}] 영상을 받지 못했습니다: {last_exc}")

        mono = bool(cam_cfg.get("mono", False))
        rgb = _normalize_rgb(raw.rgb, raw.color_order, mono=mono)
        h_src, w_src = rgb.shape[:2]
        out_res = (w_src, h_src) if res is None else (int(res[0]), int(res[1]))

        depth_arr: np.ndarray | None = None
        if depth:
            if raw.depth is None:
                raise CameraError(f"[{name}] depth=True를 요청했으나 깊이 데이터가 비어 있습니다.")
            depth_arr = _normalize_depth(raw.depth)
            if depth_arr.shape[:2] != (h_src, w_src):
                # RGB와 깊이 크기가 다르면 최근접으로 RGB 크기에 맞춘다 (빈 값 섞임 방지)
                depth_arr = _resize_depth(depth_arr, (w_src, h_src))

        # Astra 두 스트림 시각 차 경고
        if depth and raw.sync_diff_ms is not None:
            max_sync = float((cam_cfg.get("astra") or {}).get("max_sync_diff_ms", 50.0))
            if raw.sync_diff_ms > max_sync:
                msg = (
                    f"[{name}] 컬러-깊이 시각 차가 허용치({max_sync:.1f}ms)를 넘었습니다: "
                    f"{raw.sync_diff_ms:.1f}ms"
                )
                shot_warnings.append(msg)
                self._record_warning(msg)

        # 왜곡 보정 (내부 보정값이 모두 채워져 있고 rectify=True이면 이상적 카메라로 펴기)
        plan = self._get_rect_plan(name, cam_cfg, (w_src, h_src), out_res) if rectify else None
        if plan is not None:
            rgb = rectify_rgb(rgb, plan)
            if depth_arr is not None:
                depth_arr = rectify_depth(depth_arr, plan)
            rectified = True
            hfov: float | None = plan.hfov
        else:
            rgb = _resize_rgb(rgb, out_res)
            if depth_arr is not None:
                depth_arr = _resize_depth(depth_arr, out_res)
            rectified = False
            hfov = float(cam_cfg["hfov"]) if cam_cfg.get("hfov") is not None else None
            if rectify:
                missing_intr = [m for m in missing_fields(self.cfg, name)[name] if m.startswith("intrinsics.")]
                if missing_intr:
                    msg = f"[{name}] 내부 보정값이 비어 왜곡 보정을 건너뜁니다: {', '.join(missing_intr)}"
                    shot_warnings.append(msg)

        out: dict[str, Any] = {
            "rgb": rgb,
            "timestamp": float(raw.timestamp),
            "res": (int(rgb.shape[1]), int(rgb.shape[0])),
            "hfov": hfov,
            "rectified": rectified,
            "warnings": shot_warnings,
        }
        if depth:
            out["depth"] = depth_arr
            if raw.sync_diff_ms is not None:
                out["sync_diff_ms"] = float(raw.sync_diff_ms)
        return out

    def camera_model(self, name: str, res: tuple[int, int] | None = None) -> dict[str, Any]:
        """흐름 코드가 쓰는 이상적 카메라 모델(`eye`, `look`, `up`, `hfov`, `res`)을 돌려준다."""
        cam_cfg = self._cam_cfg(name)
        cfg_res = cam_cfg.get("resolution")
        src_res: tuple[int, int] | None = None
        if cfg_res and len(cfg_res) == 2 and cfg_res[0] and cfg_res[1]:
            src_res = (int(cfg_res[0]), int(cfg_res[1]))
        out_res = (int(res[0]), int(res[1])) if res is not None else src_res

        hfov: float | None = float(cam_cfg["hfov"]) if cam_cfg.get("hfov") is not None else None
        rectified = False
        intr = cam_cfg.get("intrinsics")
        if src_res is not None and has_complete_intrinsics(intr):
            _, _, _, _, hfov = compute_ideal_camera(intr, src_res, out_res)
            rectified = True

        pose = cam_cfg.get("pose") or {}
        eye_raw, target_raw, up_raw = pose.get("eye"), pose.get("target"), pose.get("up")
        eye: np.ndarray | None = None
        look: np.ndarray | None = None
        up: np.ndarray | None = None
        if eye_raw is not None and target_raw is not None:
            eye = np.asarray(eye_raw, dtype=float)
            target = np.asarray(target_raw, dtype=float)
            vec = target - eye
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                look = vec / norm
            up = np.asarray(up_raw if up_raw is not None else (0.0, 0.0, 1.0), dtype=float)

        return {
            "eye": eye,
            "look": look,
            "up": up,
            "hfov": hfov,
            "res": list(out_res) if out_res is not None else None,
            "rectified": rectified,
        }


# ---- 장치 탐색 (장치를 열지 않고 sysfs / dev 링크만 읽기) ----


def discover_cameras(
    dev_root: Path = Path("/dev"),
    sys_root: Path = Path("/sys"),
) -> dict[str, list[dict[str, Any]]]:
    """연결된 V4L2 카메라의 고정 경로와 Orbbec USB 장치 연결 여부를 읽기 전용으로 조회한다."""
    by_dev: dict[str, dict[str, Any]] = {}
    v4l_dir = dev_root / "v4l"
    for kind in ("by-path", "by-id"):
        folder = v4l_dir / kind
        if not folder.is_dir():
            continue
        for entry in sorted(folder.iterdir()):
            if not entry.is_symlink():
                continue
            target = os.path.realpath(entry)
            node = Path(target).name
            rec = by_dev.setdefault(
                node,
                {"video": f"/dev/{node}", "name": "", "by_path": [], "by_id": []},
            )
            key = "by_path" if kind == "by-path" else "by_id"
            rec[key].append(str(entry))

    # sysfs에서 기기 이름 읽기
    v4l_sys = sys_root / "class" / "video4linux"
    if v4l_sys.is_dir():
        for node_dir in sorted(v4l_sys.iterdir()):
            node = node_dir.name
            name_file = node_dir / "name"
            dev_name = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.is_file() else ""
            rec = by_dev.setdefault(
                node,
                {"video": f"/dev/{node}", "name": dev_name, "by_path": [], "by_id": []},
            )
            if dev_name:
                rec["name"] = dev_name

    # Orbbec USB 장치(VID 2bc5) 확인 (열지 않고 sysfs만 조회)
    orbbec_devices: list[dict[str, Any]] = []
    usb_dir = sys_root / "bus" / "usb" / "devices"
    if usb_dir.is_dir():
        for usb_node in sorted(usb_dir.iterdir()):
            vid_file = usb_node / "idVendor"
            if not vid_file.is_file():
                continue
            vid = vid_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
            if vid != _ORBBEC_VID:
                continue
            pid_file = usb_node / "idProduct"
            prod_file = usb_node / "product"
            orbbec_devices.append(
                {
                    "bus_path": usb_node.name,
                    "vid": vid,
                    "pid": pid_file.read_text(encoding="utf-8", errors="ignore").strip().lower() if pid_file.is_file() else "",
                    "product": prod_file.read_text(encoding="utf-8", errors="ignore").strip() if prod_file.is_file() else "Orbbec USB",
                }
            )

    uvc_list = sorted(by_dev.values(), key=lambda r: r["video"])
    return {"uvc": uvc_list, "orbbec": orbbec_devices}


# ---- 저장 및 스트레스 측정 ----


def save_snapshot(
    shot: dict[str, Any],
    name: str,
    out_dir: str | Path,
) -> dict[str, Path]:
    """한 장 찍은 결과를 파일로 저장한다. 깊이는 16비트 PNG(mm)와 보기용 그림을 함께 저장한다."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    rgb_path = out_path / f"{name}_rgb.png"
    Image.fromarray(shot["rgb"]).save(rgb_path)
    saved["rgb"] = rgb_path

    if "depth" in shot and shot["depth"] is not None:
        depth_m = np.asarray(shot["depth"], dtype=np.float32)
        depth_mm = np.clip(np.rint(np.nan_to_num(depth_m, nan=0.0) * 1000.0), 0, 65535).astype(np.uint16)
        raw_path = out_path / f"{name}_depth_mm.png"
        cv2.imwrite(str(raw_path), depth_mm)
        saved["depth_raw"] = raw_path

        vis = colorize_depth(depth_m)
        vis_path = out_path / f"{name}_depth_vis.png"
        Image.fromarray(vis).save(vis_path)
        saved["depth_vis"] = vis_path

    meta = {
        "camera": name,
        "resolution": list(shot["res"]),
        "hfov": shot.get("hfov"),
        "rectified": bool(shot.get("rectified", False)),
        "timestamp": shot.get("timestamp"),
        "sync_diff_ms": shot.get("sync_diff_ms"),
        "warnings": list(shot.get("warnings") or []),
    }
    meta_path = out_path / f"{name}_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    saved["meta"] = meta_path
    return saved


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    """깊이(미터)를 사람이 보기 쉬운 RGB 컬러맵으로 바꾼다. 값 없음은 검정으로 둔다."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.0)
    vis_u8 = np.zeros(d.shape, dtype=np.uint8)
    if np.any(valid):
        lo = float(np.percentile(d[valid], 2))
        hi = float(np.percentile(d[valid], 98))
        span = max(hi - lo, 1e-4)
        scaled = np.clip((d[valid] - lo) / span, 0.0, 1.0)
        vis_u8[valid] = np.clip(np.rint((1.0 - scaled) * 255.0), 1, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _process_rss_mb() -> tuple[float, float]:
    """현재 프로세스의 RSS(MB)와 최대 RSS(MB)를 읽는다."""
    rss_kb = 0.0
    hwm_kb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    if hwm_kb <= 0:
        hwm_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if rss_kb <= 0:
        rss_kb = hwm_kb
    return rss_kb / 1024.0, hwm_kb / 1024.0


def _device_label(name: str, cam_cfg: dict[str, Any]) -> str:
    """결과 보고에 쓸 기기 이름(사용자 이름·호스트명 없음)."""
    model = cam_cfg.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    dev = cam_cfg.get("device")
    if isinstance(dev, str) and dev:
        node = Path(os.path.realpath(dev)).name
        name_file = Path("/sys/class/video4linux") / node / "name"
        if name_file.is_file():
            txt = name_file.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return txt
    return str(cam_cfg.get("kind") or name)


def run_stress(
    manager: CameraManager,
    names: list[str],
    duration_s: float,
    *,
    depth: bool = False,
) -> dict[str, Any]:
    """고른 카메라들을 동시에 켜고 정한 시간 동안 연속 수신해 성능과 안정성을 잰다."""
    if not names:
        raise CameraConfigError("스트레스 시험할 카메라 이름을 하나 이상 지정하세요.")
    if duration_s <= 0:
        raise ValueError("duration_s는 0보다 커야 합니다.")

    # 스트레스 시험 동안 모든 선택 카메라를 동시에 유지하기 위해 일시적으로 keep_open 적용
    orig_keep: dict[str, Any] = {}
    for name in names:
        cam_cfg = manager._cam_cfg(name)  # noqa: SLF001
        orig_keep[name] = cam_cfg.get("keep_open")
        cam_cfg["keep_open"] = True

    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, list[str]] = {n: [] for n in names}
    stop_at = time.monotonic() + float(duration_s)
    rss_start, _ = _process_rss_mb()
    cpu_start = time.process_time()
    wall_start = time.monotonic()

    def _worker(cam_name: str) -> None:
        cam_cfg = manager._cam_cfg(cam_name)  # noqa: SLF001
        use_depth = depth and str(cam_cfg.get("kind", "")).lower() == "astra"
        frames = 0
        dropped = 0
        max_gap_ms = 0.0
        max_sync_ms: float | None = None
        last_ok: float | None = None
        res_seen: list[int] | None = None
        t_begin = time.monotonic()

        try:
            manager.open_camera(cam_name, enforce_max_open=False)
        except Exception as exc:  # noqa: BLE001
            errors[cam_name].append(str(exc))
            dropped += 1
            results[cam_name] = {
                "name": cam_name,
                "device_label": _device_label(cam_name, cam_cfg),
                "resolution": list(cam_cfg["resolution"]) if cam_cfg.get("resolution") else None,
                "frames": 0,
                "dropped": dropped,
                "fps": 0.0,
                "max_gap_ms": 0.0,
                "max_sync_diff_ms": None,
                "errors": errors[cam_name][:5],
            }
            return

        while time.monotonic() < stop_at:
            try:
                shot = manager.shoot(
                    cam_name, depth=use_depth, flush=False, enforce_max_open=False
                )
                now = time.monotonic()
                if last_ok is not None:
                    gap = (now - last_ok) * 1000.0
                    if gap > max_gap_ms:
                        max_gap_ms = gap
                last_ok = now
                frames += 1
                res_seen = list(shot["res"])
                if "sync_diff_ms" in shot:
                    sd = float(shot["sync_diff_ms"])
                    max_sync_ms = sd if max_sync_ms is None else max(max_sync_ms, sd)
            except Exception as exc:  # noqa: BLE001
                dropped += 1
                if len(errors[cam_name]) < 5:
                    errors[cam_name].append(str(exc))

        elapsed = max(time.monotonic() - t_begin, 1e-6)
        results[cam_name] = {
            "name": cam_name,
            "device_label": _device_label(cam_name, cam_cfg),
            "resolution": res_seen or (list(cam_cfg["resolution"]) if cam_cfg.get("resolution") else None),
            "frames": frames,
            "dropped": dropped,
            "fps": round(frames / elapsed, 2),
            "max_gap_ms": round(max_gap_ms, 2),
            "max_sync_diff_ms": round(max_sync_ms, 2) if max_sync_ms is not None else None,
            "errors": errors[cam_name],
        }

    threads = [threading.Thread(target=_worker, args=(n,), daemon=True) for n in names]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        manager.close_all()
        for name, old_val in orig_keep.items():
            cam_cfg = manager._cam_cfg(name)  # noqa: SLF001
            if old_val is None:
                cam_cfg.pop("keep_open", None)
            else:
                cam_cfg["keep_open"] = old_val

    wall_elapsed = max(time.monotonic() - wall_start, 1e-6)
    cpu_elapsed = max(time.process_time() - cpu_start, 0.0)
    rss_end, rss_peak = _process_rss_mb()

    return {
        "duration_s": round(wall_elapsed, 2),
        "depth_requested": bool(depth),
        "cameras": [results[n] for n in names],
        "process": {
            "cpu_pct": round((cpu_elapsed / wall_elapsed) * 100.0, 1),
            "rss_start_mb": round(rss_start, 2),
            "rss_end_mb": round(rss_end, 2),
            "rss_peak_mb": round(rss_peak, 2),
        },
    }


def format_stress_table(report: dict[str, Any]) -> str:
    """스트레스 시험 결과를 사람이 읽기 쉬운 한국어 표로 만든다."""
    lines = [
        f"연속 수신 시험 결과 (실제 경과 {report['duration_s']:.2f}초)",
        "-" * 92,
        f"{'카메라':<10} {'기기 이름':<28} {'해상도':<12} {'FPS':>6} {'수신':>7} {'누락':>5} {'최대멈춤(ms)':>12}",
        "-" * 92,
    ]
    for c in report["cameras"]:
        res = c.get("resolution")
        res_txt = f"{res[0]}x{res[1]}" if res else "미확인"
        label = str(c.get("device_label") or "")[:28]
        lines.append(
            f"{c['name']:<10} {label:<28} {res_txt:<12} "
            f"{c['fps']:>6.2f} {c['frames']:>7d} {c['dropped']:>5d} {c['max_gap_ms']:>12.2f}"
        )
    proc = report["process"]
    lines.append("-" * 92)
    lines.append(
        f"프로세스 자원: CPU {proc['cpu_pct']:.1f}% | "
        f"메모리(RSS) 시작 {proc['rss_start_mb']:.1f}MB → 끝 {proc['rss_end_mb']:.1f}MB "
        f"(최대 {proc['rss_peak_mb']:.1f}MB)"
    )
    return "\n".join(lines)


# ---- CLI ----


def _parse_res(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("해상도는 가로x세로 형식(예: 640x480)으로 적으세요.")
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m real.cameras",
        description="OmniScan 실제 카메라 연결 확인·촬영·연속 수신 점검 도구",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="연결된 카메라와 고정 경로, 설정 누락 항목 보기")
    p_list.add_argument("--config", default=None, help="카메라 설정 YAML 경로 (선택)")

    p_snap = sub.add_parser("snap", help="지정한 카메라로 한 장 찍어 저장")
    p_snap.add_argument("name", help="카메라 이름 (예: top, wrist, assist, inspect, table)")
    p_snap.add_argument("--config", required=True, help="카메라 설정 YAML 경로")
    p_snap.add_argument("--out", default="out/camera_snap", help="저장할 폴더")
    p_snap.add_argument("--depth", action="store_true", help="깊이 영상도 함께 저장 (Astra S)")
    p_snap.add_argument("--res", default=None, help="출력 해상도 강제 지정 (예: 640x480)")

    p_stress = sub.add_parser("stress", help="고른 카메라들을 동시에 켜고 연속 수신 안정성 측정")
    p_stress.add_argument("--config", required=True, help="카메라 설정 YAML 경로")
    p_stress.add_argument(
        "--cameras", nargs="+", required=True, help="동시에 켤 카메라 이름 목록 (예: top wrist)"
    )
    p_stress.add_argument("--duration", type=float, default=60.0, help="측정 시간(초, 10분=600)")
    p_stress.add_argument("--depth", action="store_true", help="RGB-D 카메라에서 깊이도 함께 수신")
    p_stress.add_argument("--out", default=None, help="결과 JSON 저장 경로 (선택)")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    backends: dict[str, CameraBackend] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        found = discover_cameras()
        print("== 연결된 V4L2 카메라 (고정 경로) ==")
        if not found["uvc"]:
            print("  (감지된 V4L2 카메라 없음)")
        for item in found["uvc"]:
            paths = ", ".join(item["by_path"] or item["by_id"] or ["(고정 경로 없음)"])
            print(f"  {item['video']} | {item['name'] or '이름 없음'} | {paths}")

        print("\n== 감지된 Orbbec USB 장치 (VID 2bc5) ==")
        if not found["orbbec"]:
            print("  (감지된 Orbbec 장치 없음)")
        for item in found["orbbec"]:
            print(f"  USB {item['bus_path']} | {item['vid']}:{item['pid']} | {item['product']}")

        if args.config:
            cfg = load_camera_config(args.config)
            print(f"\n== 설정 누락 항목 ({args.config}) ==")
            for cam_name, miss in missing_fields(cfg).items():
                if miss:
                    print(f"  [{cam_name}] 비어 있음: {', '.join(miss)}")
                else:
                    print(f"  [{cam_name}] 모두 채워짐")
        return 0

    if args.command == "snap":
        res = _parse_res(args.res)
        with CameraManager(args.config, backends=backends) as mgr:
            shot = mgr.shoot(args.name, depth=args.depth, res=res)
        saved = save_snapshot(shot, args.name, args.out)
        print(
            f"[{args.name}] 저장 완료: 해상도 {shot['res'][0]}x{shot['res'][1]}, "
            f"왜곡보정={'적용' if shot['rectified'] else '미적용'}, "
            f"hfov={shot['hfov'] if shot['hfov'] is not None else '미확인'}"
        )
        for kind, path in saved.items():
            print(f"  - {kind}: {path}")
        for warn_msg in shot["warnings"]:
            print(f"  경고: {warn_msg}", file=sys.stderr)
        return 0

    if args.command == "stress":
        with CameraManager(args.config, backends=backends) as mgr:
            report = run_stress(mgr, args.cameras, args.duration, depth=args.depth)
        print(format_stress_table(report))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"JSON 저장 완료: {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
