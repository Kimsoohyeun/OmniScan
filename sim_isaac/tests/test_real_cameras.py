"""실제 카메라 캡처 모듈(sim_isaac/real/cameras.py) 단위 테스트.

실제 USB 카메라나 OpenNI2 장치 없이 가짜 백엔드로만 검증한다.
"""

from __future__ import annotations

from contextlib import redirect_stdout
import getpass
import io
import json
import math
from pathlib import Path
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import cv2
import numpy as np
from PIL import Image
import yaml

SIM_ISAAC = Path(__file__).resolve().parents[1]
if str(SIM_ISAAC) not in sys.path:
    sys.path.insert(0, str(SIM_ISAAC))

from real import cameras as rc


class FakeBackend:
    """테스트용 가짜 카메라 백엔드."""

    def __init__(
        self,
        *,
        res: tuple[int, int] = (160, 120),
        color_order: str = "RGB",
        mono_2d: bool = False,
        with_depth: bool = False,
        applied: dict | None = None,
        frame_fn=None,
        hang_opens: set[int] | None = None,
        hang_s: float = 1.0,
        sync_diff_ms: float | None = None,
    ) -> None:
        self.res = res
        self.color_order = color_order
        self.mono_2d = mono_2d
        self.with_depth = with_depth
        self.applied = applied if applied is not None else {"resolution": res, "controls": {}}
        self.frame_fn = frame_fn
        self.hang_opens = set(hang_opens or set())
        self.hang_s = hang_s
        self.sync_diff_ms = sync_diff_ms

        self.is_open = False
        self.open_count = 0
        self.close_count = 0
        self.read_count = 0
        self.seq = 0
        self.reading = False
        self.closed_while_reading = False
        self.unhang = threading.Event()

    def open(self) -> dict:
        self.open_count += 1
        if self.is_open:
            raise rc.CameraError("장치 사용 중")
        self.is_open = True
        return self.applied

    def read(self, depth: bool = False, timeout_s: float = 2.0) -> rc.RawFrame:
        if self.open_count in self.hang_opens:
            self.reading = True
            self.unhang.wait(timeout=self.hang_s)
            self.reading = False
            raise rc.CameraError("테스트 중단")
        self.read_count += 1
        idx = self.seq
        self.seq += 1
        if self.frame_fn is not None:
            return self.frame_fn(idx, depth)

        w, h = self.res
        if self.mono_2d:
            rgb = np.full((h, w), idx % 256, dtype=np.uint8)
        else:
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[:, :, 0] = 10
            rgb[:, :, 1] = 20
            rgb[:, :, 2] = 200
            rgb[0, 0, 0] = idx % 256
        depth_arr = None
        if depth:
            if not self.with_depth:
                raise rc.CameraError("깊이 미지원")
            depth_arr = np.full((h, w), 0.65, dtype=np.float32)
        return rc.RawFrame(
            rgb=rgb,
            depth=depth_arr,
            timestamp=1000.0 + idx * 0.03,
            color_order=self.color_order,
            sync_diff_ms=self.sync_diff_ms,
        )

    def close(self) -> None:
        self.close_count += 1
        self.closed_while_reading |= self.reading
        self.is_open = False


class RealCamerasTest(unittest.TestCase):
    def setUp(self) -> None:
        warnings.simplefilter("ignore", UserWarning)

    def test_color_order_depth_units_and_timestamp(self) -> None:
        # BGR [B=10, G=20, R=200] -> RGB [R=200, G=20, B=10], 깊이는 미터·무효값 NaN
        def make_frame(idx: int, depth: bool) -> rc.RawFrame:
            bgr = np.zeros((40, 60, 3), dtype=np.uint8)
            bgr[:, :] = (10, 20, 200)
            d = None
            if depth:
                d = np.full((40, 60), 0.72, dtype=np.float32)
                d[0, 0] = -0.5
                d[0, 1] = float("nan")
                d[0, 2] = float("inf")
                d[0, 3] = 0.0
            return rc.RawFrame(rgb=bgr, depth=d, timestamp=1700000123.5, color_order="BGR")

        cfg = {
            "cameras": {
                "top": {
                    "kind": "astra",
                    "resolution": [60, 40],
                    "mono": False,
                    "keep_open": False,
                }
            }
        }
        fb = FakeBackend(res=(60, 40), with_depth=True, frame_fn=make_frame)
        with rc.CameraManager(cfg, backends={"top": fb}) as mgr:
            shot = mgr.shoot("top", depth=True)
        self.assertEqual(shot["rgb"].shape, (40, 60, 3))
        self.assertEqual(shot["rgb"].dtype, np.uint8)
        self.assertEqual(tuple(shot["rgb"][10, 10]), (200, 20, 10))
        self.assertEqual(shot["depth"].shape, (40, 60))
        self.assertEqual(shot["depth"].dtype, np.float32)
        self.assertAlmostEqual(float(shot["depth"][10, 10]), 0.72, places=5)
        for col in range(4):
            self.assertTrue(np.isnan(shot["depth"][0, col]))
        self.assertAlmostEqual(shot["timestamp"], 1700000123.5)

    def test_mono_camera_expands_to_3ch_rgb(self) -> None:
        cfg = {
            "cameras": {
                "wrist": {
                    "kind": "uvc",
                    "device": "/dev/v4l/by-path/pci-0-video-index0",
                    "resolution": [80, 60],
                    "mono": True,
                    "keep_open": False,
                }
            }
        }
        fb = FakeBackend(res=(80, 60), color_order="GRAY", mono_2d=True)
        fb.seq = 123
        with rc.CameraManager(cfg, backends={"wrist": fb}) as mgr:
            shot = mgr.shoot("wrist")
        self.assertEqual(shot["rgb"].shape, (60, 80, 3))
        self.assertEqual(shot["rgb"].dtype, np.uint8)
        self.assertTrue(np.all(shot["rgb"] == 123))
        self.assertEqual(fb.close_count, 1)  # keep_open=False이므로 촬영 후 즉시 닫힘

    def test_undistort_matches_ideal_projection_within_one_pixel_and_aligns_depth(self) -> None:
        w, h = 640, 480
        intr = {
            "fx": 520.0,
            "fy": 565.0,
            "cx": 302.0,
            "cy": 255.0,
            "dist": [-0.28, 0.11, 0.002, -0.001, -0.02],
        }
        k_raw = np.array(
            [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.array(intr["dist"], dtype=np.float64)

        # 카메라 앞 Z=1.0m 평면의 3D 격자점 생성
        pts_3d = np.array(
            [[x, y, 1.0] for y in (-0.25, -0.12, 0.0, 0.12, 0.25) for x in (-0.30, -0.15, 0.0, 0.15, 0.30)],
            dtype=np.float64,
        )
        raw_px, _ = cv2.projectPoints(pts_3d, np.zeros(3), np.zeros(3), k_raw, dist)
        raw_px = raw_px.reshape(-1, 2)

        raw_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        raw_depth = np.zeros((h, w), dtype=np.float32)
        for i, (u, v) in enumerate(raw_px):
            ui, vi = int(round(u)), int(round(v))
            # 왜곡된 영상에 작은 흰 점(RGB)과 고유 깊이(0.50 + i*0.02m)를 같은 위치에 찍는다
            cv2.circle(raw_rgb, (ui, vi), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(raw_depth, (ui, vi), 4, float(0.50 + i * 0.02), -1)

        cfg = {
            "cameras": {
                "top": {
                    "kind": "astra",
                    "resolution": [w, h],
                    "mono": False,
                    "keep_open": False,
                    "intrinsics": intr,
                    "pose": {"eye": [0, 60, 600], "target": [0, 60, 0], "up": [0, 1, 0]},
                }
            }
        }
        fb = FakeBackend(
            res=(w, h),
            with_depth=True,
            frame_fn=lambda idx, depth: rc.RawFrame(
                rgb=raw_rgb.copy(), depth=raw_depth.copy() if depth else None, color_order="RGB"
            ),
        )
        with rc.CameraManager(cfg, backends={"top": fb}) as mgr:
            shot = mgr.shoot("top", depth=True)
            model = mgr.camera_model("top")

        self.assertTrue(shot["rectified"])
        self.assertEqual(shot["res"], (w, h))
        self.assertEqual(model["res"], [w, h])
        self.assertAlmostEqual(shot["hfov"], model["hfov"], places=6)

        # 반환된 hfov·res로 이상적 카메라(광축 중앙, fx==fy) 투영 계산
        f_ideal = (w / 2.0) / math.tan(math.radians(shot["hfov"] / 2.0))
        cx_ideal, cy_ideal = (w - 1) / 2.0, (h - 1) / 2.0

        gray = shot["rgb"][:, :, 0].astype(np.float64)
        max_err = 0.0
        for i, (x, y, z) in enumerate(pts_3d):
            u_exp = f_ideal * (x / z) + cx_ideal
            v_exp = f_ideal * (y / z) + cy_ideal
            u0, v0 = int(round(u_exp)), int(round(v_exp))
            patch_img = gray[v0 - 6 : v0 + 7, u0 - 6 : u0 + 7]
            self.assertGreater(patch_img.sum(), 0.0, f"격자점 {i}이 보정 영상에 없습니다")
            yy, xx = np.mgrid[v0 - 6 : v0 + 7, u0 - 6 : u0 + 7]
            u_obs = float((xx * patch_img).sum() / patch_img.sum())
            v_obs = float((yy * patch_img).sum() / patch_img.sum())
            err = math.hypot(u_obs - u_exp, v_obs - v_exp)
            max_err = max(max_err, err)

            # 같은 화소에서 깊이도 해당 격자점 값과 정합되는지 확인
            expected_d = 0.50 + i * 0.02
            self.assertAlmostEqual(float(shot["depth"][v0, u0]), expected_d, places=4)

        self.assertLess(max_err, 1.0, f"왜곡 보정 오차가 1화소를 넘었습니다: {max_err:.3f}px")

    def test_depth_undistort_and_resize_never_blends_empty_values(self) -> None:
        w, h = 320, 240
        intr = {
            "fx": 280.0,
            "fy": 295.0,
            "cx": 155.0,
            "cy": 124.0,
            "dist": [-0.25, 0.08, 0.001, -0.002, 0.0],
        }
        raw_rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        raw_depth = np.zeros((h, w), dtype=np.float32)
        # 유효 깊이(0.60, 0.85)와 빈 값(0.0)이 날카롭게 맞닿은 체커 패턴
        for r in range(0, h, 20):
            for c in range(0, w, 20):
                if ((r // 20) + (c // 20)) % 2 == 0:
                    raw_depth[r : r + 20, c : c + 20] = 0.60 if r < h // 2 else 0.85

        cfg = {
            "cameras": {
                "top": {
                    "kind": "astra",
                    "resolution": [w, h],
                    "keep_open": False,
                    "intrinsics": intr,
                }
            }
        }
        fb = FakeBackend(
            res=(w, h),
            with_depth=True,
            frame_fn=lambda idx, depth: rc.RawFrame(
                rgb=raw_rgb, depth=raw_depth if depth else None, color_order="RGB"
            ),
        )
        allowed = {0.60, 0.85}
        with rc.CameraManager(cfg, backends={"top": fb}) as mgr:
            for req_res in (None, (160, 120)):
                shot = mgr.shoot("top", depth=True, res=req_res)
                valid = np.isfinite(shot["depth"])
                uniq = {round(float(v), 4) for v in np.unique(shot["depth"][valid])}
                self.assertTrue(
                    uniq.issubset(allowed),
                    f"깊이 빈 값과 유효 값이 보간으로 섞였습니다: {uniq - allowed}",
                )
                self.assertIn(0.60, uniq)
                self.assertIn(0.85, uniq)
                self.assertFalse(valid.all())

    def test_warmup_and_flush_drop_stale_frames(self) -> None:
        cfg = {
            "cameras": {
                "top": {
                    "kind": "uvc",
                    "device": "/dev/v4l/by-path/pci-0-video-index0",
                    "resolution": [64, 48],
                    "keep_open": True,
                    "warmup_frames": 3,
                    "flush_frames": 4,
                }
            }
        }
        fb = FakeBackend(res=(64, 48))
        with rc.CameraManager(cfg, backends={"top": fb}) as mgr:
            # 최초 열기: 0,1,2 버리고 3 반환
            s1 = mgr.shoot("top")
            self.assertEqual(int(s1["rgb"][0, 0, 0]), 3)
            # 상시 유지 재촬영: 4,5,6,7 버리고 8 반환
            s2 = mgr.shoot("top")
            self.assertEqual(int(s2["rgb"][0, 0, 0]), 8)
            # 연속 수신(flush=False): 바로 9 반환
            s3 = mgr.shoot("top", flush=False)
            self.assertEqual(int(s3["rgb"][0, 0, 0]), 9)

    def test_stuck_camera_times_out_and_retries_open_once(self) -> None:
        # 1) 첫 열기에서만 멈추고, 1회 다시 열면 정상 회복되는 경우
        cfg = {
            "default_timeout_s": 0.12,
            "default_retry_open": 1,
            "cameras": {
                "wrist": {
                    "kind": "uvc",
                    "device": "/dev/v4l/by-path/pci-1-video-index0",
                    "resolution": [64, 48],
                    "keep_open": True,
                    "warmup_frames": 0,
                    "flush_frames": 0,
                }
            },
        }
        recovering = FakeBackend(res=(64, 48), hang_opens={1})
        with rc.CameraManager(cfg, backends={"wrist": recovering}) as mgr:
            shot = mgr.shoot("wrist")
        self.assertEqual(recovering.open_count, 2)
        self.assertGreaterEqual(recovering.close_count, 1)
        self.assertEqual(shot["res"], (64, 48))

        # 2) 다시 연 뒤에도 계속 멈추면 제한 시간 안에 한국어 오류(카메라 이름 포함) 발생
        always_stuck = FakeBackend(res=(64, 48), hang_opens={1, 2})
        with rc.CameraManager(cfg, backends={"wrist": always_stuck}) as mgr:
            with self.assertRaises(rc.CameraTimeoutError) as ctx:
                mgr.shoot("wrist")
        self.assertIn("wrist", str(ctx.exception))
        self.assertEqual(always_stuck.open_count, 2)
        self.assertFalse(recovering.closed_while_reading or always_stuck.closed_while_reading)

        # 3) 멈춘 읽기가 끝나지 않으면 읽는 중에 닫거나 다시 열지 않고 케이블을 확인하라고 알린다
        frozen = FakeBackend(res=(64, 48), hang_opens={1}, hang_s=30.0)
        with patch.object(rc, "_RELEASE_WAIT_S", 0.05):
            with rc.CameraManager(cfg, backends={"wrist": frozen}) as mgr:
                with self.assertRaisesRegex(rc.CameraTimeoutError, "USB 케이블"):
                    mgr.shoot("wrist")
                self.assertEqual((frozen.open_count, frozen.close_count), (1, 0))
                frozen.unhang.set()

    def test_failure_while_opening_closes_device_so_retry_can_open(self) -> None:
        cfg = {
            "cameras": {
                "wrist": {
                    "kind": "uvc",
                    "device": "/dev/v4l/by-path/pci-1-video-index0",
                    "resolution": [64, 48],
                    "warmup_frames": 2,
                }
            }
        }
        failed = []

        def first_warmup_fails(idx: int, depth: bool) -> rc.RawFrame:
            if not failed:
                failed.append(idx)
                raise rc.CameraError("첫 장 읽기 실패")
            return rc.RawFrame(rgb=np.zeros((48, 64, 3), np.uint8))

        fb = FakeBackend(res=(64, 48), frame_fn=first_warmup_fails)
        with rc.CameraManager(cfg, backends={"wrist": fb}) as mgr:
            self.assertEqual(mgr.shoot("wrist")["res"], (64, 48))
        self.assertEqual(fb.open_count, 2)

    def test_intrinsics_from_other_resolution_stop_instead_of_warping(self) -> None:
        cfg = {
            "cameras": {
                "top": {
                    "kind": "astra",
                    "resolution": [320, 240],
                    "intrinsics": {"fx": 280.0, "fy": 280.0, "cx": 160.0, "cy": 120.0, "dist": [0, 0, 0, 0, 0]},
                }
            }
        }
        fb = FakeBackend(res=(160, 120))
        with rc.CameraManager(cfg, backends={"top": fb}) as mgr:
            with self.assertRaisesRegex(rc.CameraError, "해상도 기준"):
                mgr.shoot("top")

    def test_control_and_resolution_readback_mismatch_warns(self) -> None:
        cfg = {
            "cameras": {
                "inspect": {
                    "kind": "uvc",
                    "device": "/dev/v4l/by-path/pci-2-video-index0",
                    "resolution": [1280, 720],
                    "keep_open": False,
                    "controls": {
                        "auto_exposure": False,
                        "exposure": 150,
                        "auto_focus": False,
                        "focus": 40,
                    },
                }
            }
        }
        # 백엔드가 요청과 다른 값(특히 자동 노출 True!)을 되읽은 상황
        bad_applied = {
            "resolution": (640, 480),
            "controls": {
                "auto_exposure": True,
                "exposure": 320.0,
                "auto_focus": False,
                "focus": 12.0,
            },
        }
        fb = FakeBackend(res=(640, 480), applied=bad_applied)
        with rc.CameraManager(cfg, backends={"inspect": fb}) as mgr:
            shot = mgr.shoot("inspect")
        joined = "\n".join(shot["warnings"])
        self.assertIn("해상도 불일치", joined)
        self.assertIn("자동 노출 불일치", joined)
        self.assertIn("밝기", joined)
        self.assertIn("노출 불일치", joined)
        self.assertIn("초점 불일치", joined)

    def test_max_open_limit_evicts_least_recently_used(self) -> None:
        active: list[int] = []
        opened_now = set()

        class CountingBackend(FakeBackend):
            def __init__(self, tag: str) -> None:
                super().__init__(res=(64, 48))
                self.tag = tag

            def open(self) -> dict:
                res = super().open()
                opened_now.add(self.tag)
                active.append(len(opened_now))
                return res

            def close(self) -> None:
                super().close()
                opened_now.discard(self.tag)

        cfg = {
            "max_open": 2,
            "cameras": {
                "c1": {"kind": "uvc", "device": "/dev/v4l/by-path/p1", "resolution": [64, 48], "keep_open": True},
                "c2": {"kind": "uvc", "device": "/dev/v4l/by-path/p2", "resolution": [64, 48], "keep_open": True},
                "c3": {"kind": "uvc", "device": "/dev/v4l/by-path/p3", "resolution": [64, 48], "keep_open": True},
                "c4": {"kind": "uvc", "device": "/dev/v4l/by-path/p4", "resolution": [64, 48], "keep_open": False},
            },
        }
        bks = {k: CountingBackend(k) for k in ("c1", "c2", "c3", "c4")}
        with rc.CameraManager(cfg, backends=bks) as mgr:
            mgr.shoot("c1")
            mgr.shoot("c2")
            self.assertEqual(mgr.open_cameras, ["c1", "c2"])
            # c3을 열면 가장 오래 안 쓴 c1이 먼저 닫힌다
            mgr.shoot("c3")
            self.assertEqual(mgr.open_cameras, ["c2", "c3"])
            self.assertFalse(bks["c1"].is_open)
            # c2를 다시 쓰고 c1을 열면 c3이 닫힌다
            mgr.shoot("c2")
            mgr.shoot("c1")
            self.assertEqual(mgr.open_cameras, ["c2", "c1"])
            self.assertFalse(bks["c3"].is_open)
            # keep_open=False 카메라는 찍고 바로 닫힌다
            mgr.shoot("c4")
            self.assertFalse(bks["c4"].is_open)
            self.assertNotIn("c4", mgr.open_cameras)

        self.assertLessEqual(max(active), 2)
        self.assertEqual(len(opened_now), 0)

    def test_missing_intrinsics_and_example_yaml_reporting(self) -> None:
        example_path = SIM_ISAAC / "real" / "cameras.example.yaml"
        cfg = rc.load_camera_config(example_path)
        miss = rc.missing_fields(cfg)
        self.assertEqual(set(miss.keys()), {"top", "wrist", "assist", "inspect", "table"})
        self.assertTrue(any("intrinsics.fx" in m for m in miss["top"]))
        self.assertTrue(any("resolution" in m for m in miss["wrist"]))
        self.assertTrue(any("controls.exposure" in m for m in miss["inspect"]))
        self.assertTrue(any("controls.focus" in m for m in miss["table"]))

        # 보정값이 비어 있을 때 shoot()은 원본을 돌려주고 rectified=False와 누락 경고를 남긴다
        fb = FakeBackend(res=(640, 480), with_depth=True)
        with rc.CameraManager(cfg, backends={"top": fb}) as mgr:
            shot = mgr.shoot("top")
            model = mgr.camera_model("top")
        self.assertFalse(shot["rectified"])
        self.assertIsNone(shot["hfov"])
        self.assertTrue(any("내부 보정값" in w for w in shot["warnings"]))
        self.assertFalse(model["rectified"])
        self.assertIsNone(model["eye"])
        self.assertEqual(model["res"], [640, 480])

        # /dev/video0 같은 번호 경로는 경고를 낸다
        self.assertFalse(rc.is_stable_device_path("/dev/video0"))
        self.assertTrue(rc.is_stable_device_path("/dev/v4l/by-path/pci-0-video-index0"))
        self.assertTrue(rc.is_stable_device_path("/dev/v4l/by-id/usb-cam-video-index0"))
        unstable_cfg = {
            "cameras": {
                "wrist": {"kind": "uvc", "device": "/dev/video0", "resolution": [64, 48], "keep_open": False}
            }
        }
        with rc.CameraManager(unstable_cfg, backends={"wrist": FakeBackend(res=(64, 48))}) as mgr:
            shot_u = mgr.shoot("wrist")
        self.assertTrue(any("by-path" in w for w in shot_u["warnings"]))

    def test_astra_backend_lazy_import_registration_mirror_and_sync(self) -> None:
        # 모듈 로드 시점에는 openni가 import되어 있지 않아야 한다
        self.assertNotIn("openni", sys.modules)

        calls: dict[str, object] = {}

        class FakeFrame:
            def __init__(self, arr: np.ndarray, ts_us: int) -> None:
                self._arr = arr
                self.height, self.width = arr.shape[:2]
                self.timestamp = ts_us

            def get_buffer_as_uint8(self):
                return self._arr.tobytes()

            def get_buffer_as_uint16(self):
                return self._arr.tobytes()

        class FakeStream:
            def __init__(self, frames: list[FakeFrame]) -> None:
                self._frames = list(frames)
                self._mirror = True  # OpenNI2 기본 거울 모드 시뮬레이션
                self._mode = SimpleNamespace(resolutionX=40, resolutionY=30, fps=30)

            def set_video_mode(self, mode) -> None:
                self._mode = mode

            def get_video_mode(self):
                return self._mode

            def set_mirroring_enabled(self, flag: bool) -> None:
                self._mirror = bool(flag)

            def get_mirroring_enabled(self) -> bool:
                return self._mirror

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def close(self) -> None:
                pass

            def read_frame(self) -> FakeFrame:
                return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]

        rgb_arr = np.full((30, 40, 3), 77, dtype=np.uint8)
        depth_mm = np.full((30, 40), 620, dtype=np.uint16)
        depth_mm[0, 0] = 0
        # 처음 컬러 시각이 깊이보다 120ms(120_000us) 뒤처져 있어 1장 더 읽어 10ms로 맞춰지는 시나리오
        c_stream = FakeStream([FakeFrame(rgb_arr, 100_000), FakeFrame(rgb_arr, 210_000)])
        d_stream = FakeStream([FakeFrame(depth_mm, 220_000)])

        class FakeDevice:
            def create_color_stream(self):
                return c_stream

            def create_depth_stream(self):
                return d_stream

            def is_image_registration_mode_supported(self, mode) -> bool:
                return True

            def set_image_registration_mode(self, mode) -> None:
                calls["registration_mode"] = mode

            def set_depth_color_sync_enabled(self, flag: bool) -> None:
                calls["sync_enabled"] = flag

            def close(self) -> None:
                calls["dev_closed"] = True

        fake_c_api = SimpleNamespace(
            OniPixelFormat=SimpleNamespace(
                ONI_PIXEL_FORMAT_RGB888=1,
                ONI_PIXEL_FORMAT_DEPTH_1_MM=2,
                ONI_PIXEL_FORMAT_DEPTH_100_UM=3,
            ),
            OniImageRegistrationMode=SimpleNamespace(
                ONI_IMAGE_REGISTRATION_OFF=0,
                ONI_IMAGE_REGISTRATION_DEPTH_TO_COLOR=1,
            ),
            OniVideoMode=lambda **kw: SimpleNamespace(**kw),
        )
        fake_openni2 = SimpleNamespace(
            initialize=lambda *a: calls.setdefault("init", a),
            unload=lambda: calls.setdefault("unloaded", True),
            Device=SimpleNamespace(open_any=lambda: FakeDevice(), open_uri=lambda u: FakeDevice()),
            wait_for_any_stream=lambda streams, timeout=1.0: streams[0],
        )
        fake_pkg = SimpleNamespace(openni2=fake_openni2, _openni2=fake_c_api)

        cfg = {
            "cameras": {
                "top": {
                    "kind": "astra",
                    "resolution": [40, 30],
                    "fps": 30,
                    "keep_open": False,
                    "warmup_frames": 0,
                    "astra": {
                        "registration": True,
                        "mirror": False,
                        "sync": True,
                        "depth_unit_mm": 1.0,
                        "max_sync_diff_ms": 50.0,
                    },
                }
            }
        }
        with patch.dict(sys.modules, {"openni": fake_pkg}):
            with rc.CameraManager(cfg) as mgr:
                shot = mgr.shoot("top", depth=True)

        self.assertEqual(calls.get("registration_mode"), 1)
        self.assertTrue(calls.get("sync_enabled"))
        self.assertFalse(c_stream.get_mirroring_enabled())
        self.assertFalse(d_stream.get_mirroring_enabled())
        self.assertAlmostEqual(float(shot["depth"][5, 5]), 0.62, places=5)
        self.assertTrue(np.isnan(shot["depth"][0, 0]))
        self.assertAlmostEqual(shot["sync_diff_ms"], 10.0, places=3)
        self.assertTrue(calls.get("unloaded"))

    def test_cli_discover_snap_and_stress_without_user_or_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 가짜 dev/sys 트리로 list 탐색 검증
            dev_root = root / "dev"
            sys_root = root / "sys"
            (dev_root / "v4l" / "by-path").mkdir(parents=True)
            (dev_root / "video2").write_text("", encoding="utf-8")
            (dev_root / "v4l" / "by-path" / "pci-0000:00:14.0-usb-0:2-video-index0").symlink_to(
                dev_root / "video2"
            )
            (sys_root / "class" / "video4linux" / "video2").mkdir(parents=True)
            (sys_root / "class" / "video4linux" / "video2" / "name").write_text(
                "OV5640 USB Camera\n", encoding="utf-8"
            )
            (sys_root / "bus" / "usb" / "devices" / "1-3").mkdir(parents=True)
            (sys_root / "bus" / "usb" / "devices" / "1-3" / "idVendor").write_text("2bc5\n")
            (sys_root / "bus" / "usb" / "devices" / "1-3" / "idProduct").write_text("0403\n")
            (sys_root / "bus" / "usb" / "devices" / "1-3" / "product").write_text("Orbbec Astra S\n")

            found = rc.discover_cameras(dev_root=dev_root, sys_root=sys_root)
            self.assertEqual(len(found["uvc"]), 1)
            self.assertEqual(found["uvc"][0]["name"], "OV5640 USB Camera")
            self.assertEqual(len(found["orbbec"]), 1)
            self.assertEqual(found["orbbec"][0]["product"], "Orbbec Astra S")

            # 가짜 설정 YAML + snap / stress CLI 실행 검증
            cfg = {
                "max_open": 2,
                "cameras": {
                    "top": {
                        "kind": "astra",
                        "model": "Orbbec Astra S",
                        "resolution": [64, 48],
                        "keep_open": True,
                    },
                    "wrist": {
                        "kind": "uvc",
                        "model": "32x32mm mono UVC",
                        "device": "/dev/v4l/by-path/pci-0-video-index0",
                        "resolution": [80, 60],
                        "mono": True,
                        "keep_open": False,
                    },
                },
            }
            cfg_path = root / "cameras.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            bks = {
                "top": FakeBackend(res=(64, 48), with_depth=True),
                "wrist": FakeBackend(res=(80, 60), color_order="GRAY", mono_2d=True),
            }
            snap_dir = root / "snap_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = rc.main(
                    ["snap", "top", "--config", str(cfg_path), "--depth", "--out", str(snap_dir)],
                    backends=bks,
                )
            self.assertEqual(code, 0)
            self.assertTrue((snap_dir / "top_rgb.png").is_file())
            self.assertTrue((snap_dir / "top_depth_mm.png").is_file())
            self.assertTrue((snap_dir / "top_depth_vis.png").is_file())
            self.assertTrue((snap_dir / "top_meta.json").is_file())
            raw_16 = cv2.imread(str(snap_dir / "top_depth_mm.png"), cv2.IMREAD_UNCHANGED)
            self.assertEqual(raw_16.dtype, np.uint16)
            self.assertEqual(int(raw_16[10, 10]), 650)  # 0.65m -> 650mm
            vis_img = np.array(Image.open(snap_dir / "top_depth_vis.png"))
            self.assertEqual(vis_img.shape, (48, 64, 3))

            stress_json = root / "stress.json"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code2 = rc.main(
                    [
                        "stress",
                        "--config",
                        str(cfg_path),
                        "--cameras",
                        "top",
                        "wrist",
                        "--duration",
                        "0.15",
                        "--depth",
                        "--out",
                        str(stress_json),
                    ],
                    backends=bks,
                )
            self.assertEqual(code2, 0)
            raw_text = stress_json.read_text(encoding="utf-8")
            report = json.loads(raw_text)
            self.assertEqual(len(report["cameras"]), 2)
            for item in report["cameras"]:
                self.assertGreater(item["frames"], 0)
                self.assertEqual(item["dropped"], 0)
                self.assertIsNotNone(item["resolution"])
                self.assertTrue(item["device_label"])
            self.assertIn("cpu_pct", report["process"])
            self.assertIn("rss_peak_mb", report["process"])
            # 사용자 이름과 호스트 이름이 결과 JSON과 출력 표에 들어가지 않아야 한다
            user = getpass.getuser()
            host = socket.gethostname()
            if len(user) >= 3:
                self.assertNotIn(user, raw_text)
                self.assertNotIn(user, buf2.getvalue())
            if len(host) >= 3:
                self.assertNotIn(host, raw_text)
                self.assertNotIn(host, buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
