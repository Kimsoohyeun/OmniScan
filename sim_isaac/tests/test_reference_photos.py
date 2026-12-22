"""등록 사진 촬영 전후의 더미 자세를 Isaac Sim 없이 확인한다."""

import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np


def load_flow_line():
    sim_dir = Path(__file__).resolve().parents[1]
    flow = ModuleType("flow")
    for name in ("CLEAR_ABOVE", "CLOSED", "FIXED_GAP", "MATCH_THRESHOLD", "OPEN_GAP", "decode", "flatten_face", "save"):
        setattr(flow, name, None)
    flow.Cell = flow.Flow = object
    flow.args = SimpleNamespace()
    flow.log = lambda *args, **kwargs: None
    arms = ModuleType("arms")
    arms.Unreachable, arms.park_q = RuntimeError, None
    spec = importlib.util.spec_from_file_location("_reference_photo_flow_line", sim_dir / "flow_line.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"flow": flow, "arms": arms}), patch.object(sys, "argv", ["test"]):
        with patch.object(sys, "path", [str(sim_dir), *sys.path]):
            spec.loader.exec_module(module)
    return module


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
    def test_cold_capture_restores_stacked_boxes_and_warm_cache_does_not_move_them(self):
        module = load_flow_line()

        class FakeCell(module.LineCell):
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
        cell = FakeCell()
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
