"""쓸 수 없는 사진(까만 영상 등) 판별, 1회 재촬영, 보류 흐름과 color_mode 파손 검사를 시험한다."""

from __future__ import annotations

import json
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from sim_isaac import flow_line
from sim_isaac.box_model import _draw_face
from sim_isaac.surface_check import (
    EDGE_PX,
    MIN_AREA,
    MIN_AREA_MONO,
    area_limit,
    changed_mask,
    damage_score,
    is_damaged,
    is_unusable_image,
    summarize_faces_damage,
)
from test_reference_photos import load_flow_line

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _textured_rgb(h: int = 120, w: int = 160) -> np.ndarray:
    grad = np.linspace(40, 210, w, dtype=np.uint8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = grad[None, :]
    img[..., 1] = grad[None, ::-1]
    img[..., 2] = 120
    return img


class UnusableImageMetricTests(unittest.TestCase):
    def test_detects_blank_and_near_constant_images(self) -> None:
        rng = np.random.default_rng(0)
        self.assertTrue(is_unusable_image(None))
        self.assertTrue(is_unusable_image(np.empty((0, 0, 3), dtype=np.uint8)))
        self.assertTrue(is_unusable_image(np.zeros((240, 320, 3), dtype=np.uint8)))
        self.assertTrue(is_unusable_image(np.full((240, 320, 3), 255, dtype=np.uint8)))
        self.assertTrue(is_unusable_image(np.full((240, 320, 3), [140, 20, 65], dtype=np.uint8)))
        noisy = np.clip(128 + rng.normal(0, 0.5, (240, 320, 3)), 0, 255).astype(np.uint8)
        self.assertTrue(is_unusable_image(noisy))
        dead_px = np.zeros((240, 320, 3), dtype=np.uint8)
        dead_px[10, 10] = 255
        dead_px[100, 200] = 255
        self.assertTrue(is_unusable_image(dead_px))

    def test_accepts_white_black_and_barcode_closeup_normal_images(self) -> None:
        white_grad = np.tile(np.linspace(235, 252, 320, dtype=np.uint8)[None, :, None], (240, 1, 3))
        black_grad = np.tile(np.linspace(12, 28, 320, dtype=np.uint8)[None, :, None], (240, 1, 3))
        white_edge = np.full((240, 320, 3), 245, dtype=np.uint8)
        white_edge[:5, :] = 120
        black_edge = np.full((240, 320, 3), 18, dtype=np.uint8)
        black_edge[:5, :] = 120
        for img in (white_grad, black_grad, white_edge, black_edge):
            self.assertFalse(is_unusable_image(img))
        for pid in range(10):
            closeup = np.asarray(_draw_face(pid, 40, 30, with_barcode=True).convert("RGB"))
            self.assertFalse(is_unusable_image(closeup), f"product {pid} 바코드 근접 사진 오판")


class SurfaceCheckColorModeTests(unittest.TestCase):
    def test_explicit_color_mode_allows_achromatic_color_frame(self) -> None:
        col_ref = np.full((64, 64, 3), (120, 125, 130), dtype=np.uint8)
        achromatic = np.full((64, 64, 3), 125, dtype=np.uint8)  # R=G=B인 컬러 카메라 영상
        with self.assertRaises(ValueError):
            changed_mask(achromatic, col_ref, edge=EDGE_PX)
        mask = changed_mask(achromatic, col_ref, edge=EDGE_PX, mono=False)
        self.assertEqual(mask.shape, (64, 64))
        self.assertEqual(area_limit(achromatic, mono=False), MIN_AREA)
        self.assertEqual(area_limit(col_ref, mono=True), MIN_AREA_MONO)
        self.assertFalse(is_damaged(0.008, achromatic, mono=False))
        self.assertTrue(is_damaged(0.008, col_ref, mono=True))

    def test_summarize_faces_damage_supports_explicit_mono(self) -> None:
        achromatic = np.full((32, 32, 3), 125, dtype=np.uint8)
        dmg, face, damaged = summarize_faces_damage([("front", 0.008, achromatic, False)])
        self.assertFalse(damaged)
        self.assertEqual((dmg, face), (0.008, "front"))
        dmg2, face2, damaged2 = summarize_faces_damage([("top", 0.008, achromatic, True)])
        self.assertTrue(damaged2)
        self.assertEqual((dmg2, face2), (0.008, "top"))


class UnusablePhotoFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = module = load_flow_line()
        self.line = line = module.LineFlow.__new__(module.LineFlow)
        self.good = _textured_rgb()
        self.blank = np.zeros_like(self.good)
        self.code = module.ean13(2)[0]
        self.box = module.Box("pile0", 2, np.array([125.0, 0.0, 20.0]), np.eye(3), (50, 40, 40))
        arm = SimpleNamespace(
            gripper=Mock(), move=Mock(), wait=Mock(), park=Mock(),
            park_q=np.zeros(5), target=np.zeros(6),
            kin=SimpleNamespace(solve_down=Mock(return_value=True)),
        )
        line.cell = SimpleNamespace(
            arms={"arm2": arm, "arm1": arm},
            ticks=0,
            meta={"pile0": {"product": 2, "size": (50, 40, 40), "barcode": "top"}},
            box=lambda _n: self.box,
            camera_model=Mock(return_value={
                "eye": np.array([125.0, 0.0, 180.0]),
                "look": np.array([0.0, 0.0, -1.0]),
                "up": np.array([0.0, 1.0, 0.0]),
                "hfov": 66.0,
                "res": (160, 120),
            }),
            shoot=Mock(),
            put_away=Mock(),
            wait=Mock(),
            jobs=[],
        )
        line.cell.ask_person = lambda name, why: line.cell.put_away(name)
        line.cfg = {"cameras": {"wrist": {"color_mode": "mono"}, "inspect": {"color_mode": "color"}, "top": {}}}
        line.wrist_color_mode = "mono"
        line.stats = dict.fromkeys(
            ("wrist_shots", "scanned", "damage_checked", "damage_faces",
             "inspect_checks", "inspect_blocked", "inspect_cleared", "inspect_check_s",
             "picks", "table_wait_s", "register_inspect_boxes", "register_inspect_shots", "register_inspect_s"),
            0,
        )
        line.db = {self.code: 2}
        line.ref_flats = {}
        line.registered = {}
        line.registered_inspect = {}
        line.seen_flats = ("pile0", [])
        line._unusable_faces = ("pile0", set())
        line._last_wrist_unusable = False
        line._inspect_dirty = False
        line._inspect_blocked = False
        line._inspect_view_unusable = False
        line._inspect_empty = self.good
        line.human_remove = True
        line.tray_box = {}
        line.reinducted = {}
        line.first_pass_reads = {}
        line.final_barcode_reads = {}
        line.handling_cards_enabled = False
        line.harvester = None
        line.top_guesser = None
        line._box_top_feature = None
        line.gallery = SimpleNamespace(features=[], nearest=Mock(return_value=(2, 0.99)))
        line.features = lambda img, mask: np.array([1.0, 0.0, 0.0], dtype=np.float32)
        line.tracked = {}
        line.isolate = Mock()
        line.outcome = Mock()
        line.reinduct = Mock()

    def test_shoot_usable_retries_once_then_gives_up_and_raises_camera_down_on_three(self) -> None:
        self.line.cell.shoot.side_effect = [{"rgb": self.blank}, {"rgb": self.good}]
        with patch.object(self.module.flow, "log"):
            shot, usable = self.line._shoot_usable("wrist", subframes=24)
            self.assertTrue(usable)
            self.assertIs(shot["rgb"], self.good)
            self.assertEqual(self.line.cell.shoot.call_count, 2)

            # 재촬영까지 실패 1회·2회는 보지 못함으로 넘기고, 정상 1회가 나오면 0으로 되돌린다
            self.line.cell.shoot.reset_mock()
            self.line.cell.shoot.side_effect = [
                {"rgb": self.blank}, {"rgb": self.blank},  # 실패 1
                {"rgb": self.blank}, {"rgb": self.blank},  # 실패 2
                {"rgb": self.good},                         # 회복 → 0
                {"rgb": self.blank}, {"rgb": self.blank},  # 다시 실패 1
                {"rgb": self.blank}, {"rgb": self.blank},  # 다시 실패 2
                {"rgb": self.blank}, {"rgb": self.blank},  # 다시 실패 3 → CameraDown
            ]
            self.assertFalse(self.line._shoot_usable("wrist", subframes=24)[1])
            self.assertFalse(self.line._shoot_usable("wrist", subframes=24)[1])
            self.assertTrue(self.line._shoot_usable("wrist", subframes=24)[1])
            self.assertFalse(self.line._shoot_usable("wrist", subframes=24)[1])
            self.assertFalse(self.line._shoot_usable("wrist", subframes=24)[1])
            with self.assertRaises(self.module.CameraDown) as ctx:
                self.line._shoot_usable("wrist", subframes=24)
            self.assertEqual(ctx.exception.camera, "wrist")
            self.assertEqual(ctx.exception.failures, 3)
            self.assertNotIsInstance(ctx.exception, RuntimeError)

    def test_blank_photo_never_becomes_a_turntable_background(self) -> None:
        good, blank = {"rgb": _textured_rgb()}, {"rgb": np.zeros((120, 160, 3), np.uint8)}
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        line.backgrounds, line.table_cam = [], "table"
        line.rotate_turntable = Mock()
        shots = [good, blank, blank, good] + [good] * 10  # 두 번째 각도에서 다시 찍은 것까지 비어 있다
        line.cell = SimpleNamespace(shoot=Mock(side_effect=shots), turn_angle=330.0)
        with patch.object(flow_line.flow, "log"), patch.object(flow_line, "log"), patch.object(flow_line.flow, "save"):
            line.empty_turntable()
            self.assertEqual(len(line.backgrounds), 12)
            self.assertTrue(all(shot is good for shot in line.backgrounds))
            line.backgrounds = []
            line.cell.shoot = Mock(return_value=blank)
            with self.assertRaises(flow_line.CameraDown):
                line.empty_turntable()

    def test_camera_down_stops_belt_parks_only_free_arm_and_keeps_pending_exit(self) -> None:
        arm1 = SimpleNamespace(name="arm1", park=Mock())
        arm2 = SimpleNamespace(name="arm2", park=Mock())
        line = self.module.LineFlow.__new__(self.module.LineFlow)
        line.cfg = {"belt": {}, "cameras": {}}
        line.baseline = False
        line.stage1_only = False
        line.push_lookahead = 0
        line.input_boxes = ["pile0", "pile1"]
        line.stage1_lined = {"pile0"}
        line._stage1_ticks = 0
        line.first_pass_reads = {}
        line.final_barcode_reads = {}
        line.outcomes = [{"box": "pile0", "result": "배출 대기", "note": "벨트 끝으로 내보냄"}]
        line._pending_exits = {"pile0": 0}
        line.holds = []
        line.stats = dict.fromkeys(
            ("scanned", "picks", "line_picks", "pick_retries", "attached", "pushes", "belt_moves",
             "rolls", "roll_fails", "straightened", "misplaced", "replaced", "handed_off", "dropped",
             "failed", "pick_successes", "pick_attempts", "stage1_pick_successes", "stage1_pick_attempts",
             "double_picks", "human_removed"),
            0,
        )
        line._arm_holding = {"arm2": "pile1"}
        line.cell = SimpleNamespace(
            arms={"arm1": arm1, "arm2": arm2},
            ticks=120,
            jobs=[object()],
            movies=[object()],
            pile=Mock(return_value=[]),
            belt_stop=Mock(),
            has_camera=Mock(return_value=False),
            shoot=Mock(return_value={"rgb": self.good}),
        )
        line._remember_boxes = Mock()
        line.setup_db = Mock()
        line.empty_turntable = Mock()
        line.film = lambda *a, **kw: nullcontext()
        line.belt_boxes = Mock(return_value=[])
        line.run_line = Mock(side_effect=self.module.CameraDown("inspect", 3))

        with TemporaryDirectory() as tmp, \
                patch.object(self.module.flow, "OUT", Path(tmp), create=True), \
                patch.object(self.module, "save"), \
                patch.object(self.module, "log"), \
                patch.object(self.module.extra, "only", None):
            with self.assertRaises(self.module.CameraDown):
                line.run()
            summary = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))

        line.cell.belt_stop.assert_called_once()
        arm1.park.assert_called_once()
        arm2.park.assert_not_called()
        self.assertEqual(line.cell.jobs, [])
        self.assertEqual(line.cell.movies, [])
        self.assertEqual(summary["stopped"]["reason"], "camera_down")
        self.assertEqual(summary["stopped"]["camera"], "inspect")
        self.assertEqual(summary["stopped"]["failures"], 3)
        self.assertEqual(summary["stopped"]["holding_arms"], ["arm2"])
        self.assertEqual(summary["outcomes"][0]["result"], "배출 대기")

    def test_free_arm_clears_the_view_before_asking_where_the_box_is(self) -> None:
        for turn in ("turn_around", "turn_quarter"):
            for holding, expected in (({}, ["park", "ask"]), ({"arm2": "pile0"}, ["ask"])):
                with self.subTest(turn=turn, holding=holding):
                    calls = []
                    line = self.module.LineFlow.__new__(self.module.LineFlow)
                    line._arm_holding = holding
                    line.scan_xy = np.zeros(2)
                    line.cell = SimpleNamespace(
                        box=lambda name: SimpleNamespace(yaw=0.0),
                        arms={"arm2": SimpleNamespace(park=lambda: calls.append("park"))},
                    )
                    line.turn_feasible = Mock(return_value=True)
                    line.recenter = Mock(side_effect=RuntimeError("막힘"))

                    def ask(*args, **kwargs):
                        calls.append("ask")
                        raise LookupError  # 묻기 직전까지의 차례만 본다

                    line.confirmed_pose = ask
                    with self.assertRaises(LookupError):
                        getattr(line, turn)("pile0")
                    self.assertEqual(calls, expected)

    def test_missing_decision_camera_refuses_to_start(self) -> None:
        line = self.module.LineFlow.__new__(self.module.LineFlow)
        line.cfg = {"cameras": {"top": {}, "wrist": {}, "inspect": {}}, "belt": {}}
        line.cell = SimpleNamespace(has_camera=lambda name: name != "inspect")
        with self.assertRaisesRegex(RuntimeError, "inspect"):
            line.run()

    def test_wrist_read_unusable_skips_seen_flats_and_holds_box(self) -> None:
        pose = SimpleNamespace(q=np.zeros(5), angle=0.0, dist=140.0, px_per_bar=4.5)
        self.line.wrist_look = Mock(return_value=("top", pose))
        self.line.cell.shoot.side_effect = [{"rgb": self.blank}, {"rgb": self.blank}]
        with patch.object(self.module.flow, "log"), patch.object(self.module, "log"):
            code, flat = self.line.scan("pile0")
            self.assertIsNone(code)
            self.assertIsNone(flat)
            self.assertEqual(self.line.cell.shoot.call_count, 2)
            self.assertEqual(self.line.seen_flats[1], [])
            self.assertIn("top", self.line._unusable_faces[1])

            # 다른 컬러 사진으로 외관이 맞아도, 보지 못한 면(top)이 있으면 normal이 아니라 hold가 된다
            self.line.seen_flats = ("pile0", [("bottom", "inspect", self.good, False)])
            self.line.gallery.features = [np.array([1.0, 0.0, 0.0], dtype=np.float32)]
            verdict, _ = self.line._evaluate_and_record(
                "pile0", self.code, (None, None),
                [{"face": "top", "rolls": 0, "result": "보지 못함", "reason": "unusable_photo"}], "",
            )
            self.assertEqual(verdict, {"result": "hold", "product": 2, "reason": "unusable_photo"})

    def test_inspect_view_clear_does_not_remove_box_on_blank_frame(self) -> None:
        self.line._inspect_dirty = True
        self.line.cell.shoot.side_effect = [{"rgb": self.blank}, {"rgb": self.blank}]
        with patch.object(self.module.flow, "log"), patch.object(self.module, "log"):
            ok = self.line._inspect_view_clear()
        self.assertFalse(ok)
        self.assertTrue(self.line._inspect_view_unusable)
        self.assertTrue(self.line._inspect_dirty)
        self.line.cell.put_away.assert_not_called()

    def test_show_faces_retries_once_and_skips_unusable_face(self) -> None:
        from sim_isaac.flow import Flow

        f = Flow.__new__(Flow)
        arm = SimpleNamespace(
            target=np.zeros(6),
            move=Mock(),
            wait=Mock(),
            through=Mock(),
            kin=SimpleNamespace(axis=np.zeros(3), facing=0.0, grip=Mock(return_value=np.eye(4)), solve_down=Mock(return_value=np.zeros(5))),
        )
        f.cell = SimpleNamespace(
            arms={"arm2": arm},
            box=Mock(return_value=self.box),
            camera_model=Mock(return_value={
                "eye": np.array([280.0, 30.0, -45.0]),
                "look": np.array([0.0, 0.0, 1.0]),
                "up": np.array([0.0, 1.0, 0.0]),
                "hfov": 66.0,
                "res": (160, 120),
            }),
            shoot=Mock(side_effect=[{"rgb": self.blank}, {"rgb": self.blank}]),
        )
        f.z0 = 0.0
        f.show_hub = (280.0, 30.0)
        f.show_cache = {
            ("bottom", (50, 40, 40), (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)):
            SimpleNamespace(q=np.zeros(5), angle=0.0, px_per_bar=4.0),
        }
        f.show_keep_above = 0.0
        f.show_grid = None
        f.show_pose_kw = {}
        f.tcp_of = Mock(return_value=np.zeros(3))
        f.lift_to_carry = Mock()
        f.check_hold = Mock(return_value=0.0)
        f.measure_grip = Mock(return_value=np.eye(4))
        f.on_inspect_flat = Mock()
        should_stop = Mock(return_value=False)

        with patch("sim_isaac.flow.save"), patch("sim_isaac.flow.log"):
            code, shown, lost, _ = f.show_faces("pile0", np.eye(4), only_faces=["bottom"], should_stop=should_stop)
        self.assertIsNone(code)
        self.assertFalse(lost)
        self.assertEqual(f.cell.shoot.call_count, 2)
        self.assertEqual(shown, [{"face": "bottom", "result": "보지 못함", "reason": "unusable_photo"}])
        f.on_inspect_flat.assert_not_called()
        should_stop.assert_not_called()

    def test_finish_table_does_not_reinduct_unusable_photo_hold(self) -> None:
        view = {
            "angle": 0, "code": self.code, "bbox": [0, 0, 2, 2], "iou": 0.98, "iou_depth": 0.99,
            "rgb": self.good, "mask": np.ones(self.good.shape[:2], bool),
        }
        job = SimpleNamespace(
            name="pile0",
            verdict={"result": "hold", "product": 2, "reason": "unusable_photo"},
            views=[view], movie=None, seconds=1.0, waited=0,
            picks0=0, scanned0=1, feature=None, flats=[], inspect_s=None,
        )
        self.line.cell.jobs.append(job)
        self.line.table_job = job
        with TemporaryDirectory() as root, patch.object(self.module.flow, "OUT", Path(root), create=True):
            (Path(root) / "stage3" / "pile0").mkdir(parents=True)
            self.line.finish_table()
        self.line.reinduct.assert_not_called()
        self.line.isolate.assert_called_once_with("pile0", "hold")
        self.assertEqual(self.line.outcome.call_args.args[1], "hold")


class ContinuousBlankMockCellTests(unittest.TestCase):
    """모의 셀 감싸기로 카메라가 계속 까만 경우(중단)와 한두 장만 까만 경우(이어 진행)를 확인한다."""

    def test_continuous_blank_stops_with_camera_down_and_transient_blanks_continue(self) -> None:
        if not (FIXTURES / "so101_new_calib.urdf").exists():
            self.skipTest("SO101 테스트 픽스처가 없습니다")
        from sim_isaac.mock_cell import MockCell
        from sim_isaac.config import load_config

        class BlankFaultMockCell(MockCell):
            """특정 카메라의 RGB 촬영을 계속 또는 지정한 횟수만 빈 영상으로 돌려주는 시험용 감싸기."""

            def __init__(self, cell_cfg: dict, blank_cam: str, max_blanks: int | None = None) -> None:
                super().__init__(cell_cfg)
                self._blank_cam = blank_cam
                self._max_blanks = max_blanks
                self._blanks_sent = 0
                self.armed = False

            def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
                shot = super().shoot(cam, depth=depth, segment=segment, subframes=subframes, res=res)
                if self.armed and cam == self._blank_cam and not segment:
                    if self._max_blanks is None or self._blanks_sent < self._max_blanks:
                        self._blanks_sent += 1
                        return {**shot, "rgb": np.zeros_like(shot["rgb"])}
                return shot

        class ColorFeatures:
            def __call__(self, rgb, mask):
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                hist = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8), [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
                return np.sqrt(hist / max(1.0, hist.sum()))

        cfg_one = load_config("workcell_stage2_fast.yaml")
        cfg_one["products"] = {2: cfg_one["products"][2]}
        cfg_one["pile"] = [dict(type="small", product=2, xy=[117, 0], layer=0, yaw=0, barcode="top")]

        cfg_three = load_config("workcell_stage2_fast.yaml")
        cfg_three["products"] = {2: cfg_three["products"][2]}
        cfg_three["pile"] = [
            dict(type="small", product=2, xy=[-38, 0], layer=0, yaw=0, barcode="top"),
            dict(type="small", product=2, xy=[35, 0], layer=0, yaw=0, barcode="top"),
            dict(type="small", product=2, xy=[117, 0], layer=0, yaw=0, barcode="top"),
        ]

        flow = flow_line.flow
        saved = (flow.args, flow.OUT, flow_line.args, flow_line.extra)
        try:
            with TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}), \
                    patch.object(flow, "Features", ColorFeatures):
                shared_cache = Path(tmp) / "shared_reference_photos.pkl"
                shared_mask = Path(tmp) / "shared_wrist_mask.png"

                def run_case(tag: str, cfg: dict, blank_cam: str, since: str, max_blanks: int | None):
                    out = Path(tmp) / tag
                    flow_line.configure_cli(["--out", str(out), "--no-movie", "--human-remove"])
                    flow.open_log()
                    cell = BlankFaultMockCell(cfg, blank_cam, max_blanks=max_blanks)

                    class _TestLineFlow(flow_line.LineFlow):
                        def db_cache_path(self):
                            return shared_cache

                        def wrist_mask_path(self):
                            return shared_mask

                    runner = _TestLineFlow(cfg, cell=cell)
                    setup_db, run_line = runner.setup_db, runner.run_line

                    def setup_then_arm():
                        setup_db()
                        cell.armed = since == "setup_db"

                    def arm_then_run():
                        cell.armed = True
                        run_line()

                    runner.setup_db, runner.run_line = setup_then_arm, arm_then_run
                    raised = None
                    try:
                        runner.run()
                    except BaseException as exc:
                        raised = exc
                    finally:
                        flow.open_log().file.close()
                        flow._logger = None
                        cell.close()
                    summary = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").exists() else None
                    return raised, summary

                # 1) 빈 화면 기준 사진부터 까만 경우: 기존처럼 시작하지 않고 알림
                with self.subTest(case="inspect_setup_db"), patch.object(flow, "_logger", None):
                    exc, _ = run_case("blank_inspect_setup", cfg_one, "inspect", "setup_db", None)
                    self.assertIsInstance(exc, RuntimeError)
                    self.assertIn("기준 사진", str(exc))

                # 2) 도중부터 계속 까만 손목·검사·위 카메라: CameraDown으로 멈추고 stopped 기록
                for blank_cam, cfg in (("wrist", cfg_one), ("inspect", cfg_one), ("top", cfg_three)):
                    with self.subTest(case=f"continuous_{blank_cam}"), patch.object(flow, "_logger", None):
                        exc, summary = run_case(f"continuous_{blank_cam}", cfg, blank_cam, "run_line", None)
                        self.assertIsInstance(exc, flow_line.CameraDown)
                        self.assertEqual(exc.camera, blank_cam)
                        self.assertIsNotNone(summary)
                        self.assertEqual(summary["stopped"]["reason"], "camera_down")
                        self.assertEqual(summary["stopped"]["camera"], blank_cam)
                        self.assertEqual(summary["stopped"]["failures"], 3)
                        if blank_cam == "inspect":
                            self.assertEqual(summary["stopped"]["holding_arms"], ["arm2"])
                        if blank_cam in ("wrist", "inspect"):
                            for o in summary["outcomes"]:
                                self.assertNotIn(o["result"], ("normal", "item_damage"))

                # 3) 한 장 또는 연속 두 장만 까만 경우: 멈추지 않고 끝까지 진행
                for n_blank in (1, 2):
                    with self.subTest(case=f"transient_wrist_{n_blank}"), patch.object(flow, "_logger", None):
                        exc, summary = run_case(f"transient_wrist_{n_blank}", cfg_one, "wrist", "run_line", n_blank)
                        self.assertIsNone(exc)
                        self.assertNotIn("stopped", summary)
                        self.assertEqual(summary["stats"]["failed"], 0)
        finally:
            flow.args, flow.OUT, flow_line.args, flow_line.extra = saved


if __name__ == "__main__":
    unittest.main()
