"""집기 기록(--record-picks / --no-record) 기본 꺼짐 동작을 Isaac Sim 없이 확인한다."""

import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


def load_flow(cli_args: list[str], out_dir: Path):
    sim_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_test_pick_recording_flow", sim_dir / "flow.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(sim_dir), *sys.path]):
        spec.loader.exec_module(module)
    module.configure_cli(["--out", str(out_dir), *cli_args])
    return module


class _FakeKin:
    def solve_down(self, point, yaw, tcp):
        return np.array([point[0], point[1], point[2], yaw, 0.0], float)

    def grip(self, joints, tcp):
        t = np.eye(4)
        t[:3, 3] = joints[:3]
        return t


class _FakeArm:
    def __init__(self, cell) -> None:
        self.name = "arm2"
        self.cell = cell
        self.kin = _FakeKin()
        self.target = np.zeros(6, float)

    def joints(self) -> np.ndarray:
        return self.target.copy()

    def gripper(self, angle: float, duration: float) -> None:
        self.target[5] = angle
        for _ in range(2):
            self.cell.tick()

    def move(self, q) -> None:
        self.target[:5] = q
        for _ in range(4):
            self.cell.tick()

    def line(self, solve, start, end, speed: float) -> None:
        self.target[:5] = solve(end)
        if end[2] > start[2]:
            self.cell.box_z += float(end[2] - start[2])
        for _ in range(12):
            self.cell.tick()

    def wait(self, seconds: float) -> None:
        for _ in range(2):
            self.cell.tick()


def _run_pick(module, *, record: bool):
    class FakeCell:
        def __init__(self) -> None:
            self.recorder = None
            self.box_z = 15.0
            self.shoot_calls: list[tuple[str, bool, int]] = []

        def box(self, name: str):
            return module.Box(name, 0, np.array([0.0, 0.0, self.box_z]), np.eye(3), (80.0, 40.0, 30.0), "top")

        def confirm(self, ask, name, *, arm=None):
            return module.Verdict(module.Check.YES, "시험 자세", pose=self.box(name))

        def gripping(self, arm, name):
            pass

        def gripped(self, arm, name, box_in_grip):
            pass

        def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
            self.shoot_calls.append((cam, segment, subframes))
            rgb = np.full((8, 8, 3), 120, np.uint8)
            if not segment:
                return {"rgb": rgb}
            ids = np.ones((8, 8), np.int32)
            return {"rgb": rgb, "seg": (ids, {1: "/World/Boxes/pile0/Mesh"})}

        def tick(self) -> None:
            if self.recorder is not None:
                self.recorder.on_tick()

        def wait(self, seconds: float) -> None:
            for _ in range(2):
                self.tick()

    cell = FakeCell()
    arm = _FakeArm(cell)
    flow_obj = module.Flow.__new__(module.Flow)
    flow_obj.cell = cell
    flow_obj.finger_trim = 0.0
    flow_obj.depth = 15.0
    flow_obj.held = {}
    flow_obj._plan_box = {}
    flow_obj.episodes = 0
    flow_obj.stats = {"picks": 0, "pick_retries": 0, "pushes": 0, "attached": 0, "dropped": 0, "failed": 0}
    option = SimpleNamespace(point=np.array([0.0, 0.0, 20.0]), finger_yaw=0.0, shift=0.0, end_width=None)
    result = flow_obj.grasp_box(arm, "pile0", [option], record=record)
    return flow_obj, cell, result


class PickRecordingTests(unittest.TestCase):
    def _load(self, cli_args: list[str]):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        module = load_flow(cli_args, out_dir)
        self.addCleanup(module.open_log().file.close)
        return module, out_dir

    def test_default_does_not_record_picks(self):
        module, out_dir = self._load([])
        self.assertFalse(module.args.record_picks)
        self.assertFalse(module.args.no_record)
        with patch.object(module, "Recorder") as recorder_cls:
            flow_obj, cell, result = _run_pick(module, record=True)
        self.assertIsNotNone(result)
        recorder_cls.assert_not_called()
        self.assertIsNone(cell.recorder)
        self.assertEqual(cell.shoot_calls, [])
        self.assertEqual(flow_obj.episodes, 0)
        self.assertFalse((out_dir / "dataset").exists())
        self.assertTrue((out_dir / "log.jsonl").is_file())

    def test_record_picks_saves_episode_and_target_image(self):
        module, out_dir = self._load(["--record-picks"])
        self.assertTrue(module.args.record_picks)
        flow_obj, cell, result = _run_pick(module, record=True)
        self.assertIsNotNone(result)
        self.assertIsNone(cell.recorder)
        self.assertEqual(flow_obj.episodes, 1)
        self.assertIn(("top", True, 16), cell.shoot_calls)
        self.assertIn(("top", False, 4), cell.shoot_calls)
        target_png = out_dir / "dataset" / "episode_000_target.png"
        episode_npz = out_dir / "dataset" / "episode_000.npz"
        self.assertTrue(target_png.is_file())
        self.assertTrue(episode_npz.is_file())
        with np.load(episode_npz) as data:
            self.assertGreater(len(data["joints"]), 0)
            self.assertGreater(len(data["frames"]), 0)
            self.assertTrue(bool(data["success"]))
            self.assertEqual(str(data["box"]), "pile0")

    def test_record_picks_skips_when_record_arg_is_false(self):
        module, out_dir = self._load(["--record-picks"])
        with patch.object(module, "Recorder") as recorder_cls:
            flow_obj, cell, result = _run_pick(module, record=False)
        self.assertIsNotNone(result)
        recorder_cls.assert_not_called()
        self.assertEqual(cell.shoot_calls, [])
        self.assertEqual(flow_obj.episodes, 0)
        self.assertFalse((out_dir / "dataset").exists())

    def test_no_record_is_accepted_as_noop(self):
        module, out_dir = self._load(["--no-record"])
        self.assertFalse(module.args.record_picks)
        self.assertTrue(module.args.no_record)
        self.assertIn("기본값이라 필요 없음", module.parser.format_help())
        with patch.object(module, "Recorder") as recorder_cls:
            flow_obj, cell, result = _run_pick(module, record=True)
        self.assertIsNotNone(result)
        recorder_cls.assert_not_called()
        self.assertEqual(cell.shoot_calls, [])
        self.assertEqual(flow_obj.episodes, 0)
        self.assertFalse((out_dir / "dataset").exists())

        module_both, out_both = self._load(["--record-picks", "--no-record"])
        self.assertTrue(module_both.args.record_picks)
        self.assertTrue(module_both.args.no_record)
        flow_both, cell_both, result_both = _run_pick(module_both, record=True)
        self.assertIsNotNone(result_both)
        self.assertEqual(flow_both.episodes, 1)
        self.assertTrue((out_both / "dataset" / "episode_000.npz").is_file())
        self.assertTrue((out_both / "dataset" / "episode_000_target.png").is_file())


if __name__ == "__main__":
    unittest.main()
