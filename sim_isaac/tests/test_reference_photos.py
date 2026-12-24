"""등록 사진 촬영 전후의 더미 자세를 Isaac Sim 없이 확인한다."""

import importlib.util
import sys
import unittest
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np


@cache
def load_flow_line():
    sim_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("sim_isaac._reference_photo_flow_line", sim_dir / "flow_line.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.log = lambda *args, **kwargs: None
    return module


@cache
def load_isaac_line_cell():
    # 더미 복원은 Isaac 셀의 메서드다. 장면·물리 라이브러리는 불러오지 않는다.
    sim_dir = Path(__file__).resolve().parents[1]
    modules = {name: ModuleType(name) for name in (
        "workcell_scene", "omni", "omni.replicator", "omni.replicator.core", "arms",
        "isaacsim", "isaacsim.core", "isaacsim.core.experimental",
        "isaacsim.core.experimental.prims", "pxr",
    )}
    modules["arms"].ArmDriver = object
    modules["isaacsim.core.experimental.prims"].RigidPrim = object
    modules["pxr"].Gf = modules["pxr"].PhysxSchema = modules["pxr"].UsdPhysics = object
    spec = importlib.util.spec_from_file_location("_reference_photo_isaac_cell", sim_dir / "isaac_cell.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["test"]):
        spec.loader.exec_module(module)
    return module.LineCell


class FakeBody:
    def __init__(self, center, rot):
        self.center = np.array(center)
        self.rot = np.array(rot)
        self.gravity = True

    def get_enabled_gravities(self):
        return SimpleNamespace(numpy=lambda: np.array([[self.gravity]]))

    def set_enabled_gravities(self, enabled):
        self.gravity = enabled


class ReferencePhotoTests(unittest.TestCase):
    def test_inspect_gallery_scores_best_cropped_face(self):
        module = load_flow_line()
        line = module.LineFlow.__new__(module.LineFlow)
        line.cfg = {"cameras": {"inspect": {}}}
        line.wrist_color_mode = "mono"
        from sim_isaac.cell_logic import Gallery

        line.gallery = Gallery()
        size = (80, 40, 30)
        flat = np.full((120, 120, 3), [0, 255, 0], np.uint8)
        face = flat[48:-48, 48:-48]
        face[:] = (80, 0, 20)
        line.features = Mock(side_effect=lambda img, mask: img[mask].mean(axis=0))
        entries = line.add_inspect_appearance(1, face, size)
        self.assertEqual(len(entries), 5)
        for call in line.features.call_args_list:
            self.assertEqual(call.args[0].shape, face.shape)
        result = module.resolve_color_appearance(
            [("inspect", flat, None, "color"), ("inspect", face, None, "color")],
            line.gallery, size, feature_fn=line.features, wrist_color_mode="mono",
        )
        self.assertEqual(result.source, "inspect")
        self.assertEqual(result.appearance[0], 1)
        self.assertGreaterEqual(result.appearance[1], 0.99)

    def test_appearance_source_controls_verdict_threshold(self):
        module = load_flow_line()
        for source, score, nearest, threshold, expected in (
            ("inspect", 0.75, 1, 0.8, "item_damage"),
            ("inspect", 0.8, 1, 0.8, "normal"),
            ("inspect", 0.99, 2, 0.8, "item_damage"),
            ("top", 0.75, 1, 0.7, "normal"),
            ("wrist", 0.75, 1, 0.7, "normal"),
        ):
            with self.subTest(source=source, score=score, nearest=nearest):
                line = SimpleNamespace(
                    cell=SimpleNamespace(
                        meta={"box": {"product": 1, "barcode": "top", "size": (80, 40, 30)}},
                        box=lambda name: SimpleNamespace(size=(80, 40, 30)),
                    ),
                    cfg={"cameras": {}}, seen_flats=None, db={"read": 1},
                    wrist_color_mode="color" if source == "wrist" else "mono",
                    gallery=None, features=None, top_guesser=None, _box_top_feature=None,
                    final_barcode_reads={}, first_pass_reads={}, reinducted={}, registered_inspect={},
                    handling_cards_enabled=False, harvester=None,
                )
                with patch.object(module, "resolve_color_appearance", return_value=SimpleNamespace(
                    appearance=(nearest, score), source=source, unavailable=False,
                )) as resolve, patch.object(module, "log") as log:
                    appearance = (nearest, score) if source == "wrist" else (None, None)
                    verdict, _ = module.LineFlow._evaluate_and_record(line, "box", "read", appearance, [], "")
                self.assertEqual(verdict["result"], expected)
                self.assertEqual(log.call_args.kwargs["appearance_source"], source)
                self.assertEqual(log.call_args.kwargs["appearance_threshold"], threshold)
                if source == "wrist":
                    resolve.assert_not_called()

    def test_cold_capture_restores_stacked_boxes_and_warm_cache_does_not_move_them(self):
        module = load_flow_line()

        class FakeCell(load_isaac_line_cell()):
            def box(self, name):
                body = self.bodies[name]
                return SimpleNamespace(center=body.center.copy(), rot=body.rot.copy())

            def teleport_pose(self, name, xyz, rot):
                self.bodies[name].center = xyz.copy()
                self.bodies[name].rot = rot.copy()
                events.append(name)

            def wait(self, seconds):
                self.assert_restored()
                events.append("wait")

        events = []
        cell = FakeCell.__new__(FakeCell)
        cell.bodies = {
            "pile0": FakeBody([120.0, 1.0, 80.0], np.eye(3)),
            "pile1": FakeBody([120.0, 1.0, 120.0], [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            "ref0": FakeBody([350.0, -320.0, 20.0], np.eye(3)),
        }
        cell.meta = dict.fromkeys(cell.bodies)
        initial = {name: cell.box(name) for name in cell.meta}

        def assert_restored():
            for name, pose in initial.items():
                np.testing.assert_array_equal(cell.bodies[name].center, pose.center)
                np.testing.assert_array_equal(cell.bodies[name].rot, pose.rot)
                self.assertTrue(cell.bodies[name].gravity)

        def capture():
            events.append("capture")
            for name in ("pile0", "pile1"):
                self.assertGreater(np.linalg.norm(cell.bodies[name].center - initial[name].center), 500)
                self.assertFalse(cell.bodies[name].gravity)
            np.testing.assert_array_equal(cell.bodies["ref0"].center, initial["ref0"].center)
            return 0, []

        cell.assert_restored = assert_restored
        with TemporaryDirectory() as tmp:
            line = SimpleNamespace(
                cell=cell, db_cache_path=lambda: Path(tmp) / "db.pkl",
                capture_reference_photos=capture, gallery=[], known=(), ref_flats={},
            )
            module.LineFlow.setup_db(line)
            self.assertEqual(events, ["pile0", "pile1", "capture", "pile0", "pile1", "wait"])
            events.clear()
            module.LineFlow.setup_db(line)
            self.assertEqual(events, [])
            assert_restored()
