"""집기 기록(--record-picks / --no-record) 기본 꺼짐 동작을 Isaac Sim 없이 확인한다."""

import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


def _stub_modules(sim_dir: Path, out_dir: Path) -> dict[str, ModuleType]:
    ws = ModuleType("workcell_scene")
    ws.OUT = out_dir
    ws.HERE = sim_dir
    ws.step = lambda n=1: None

    omni = ModuleType("omni")
    omni_rep = ModuleType("omni.replicator")
    omni_rep_core = ModuleType("omni.replicator.core")
    omni.replicator = omni_rep
    omni_rep.core = omni_rep_core

    arms = ModuleType("arms")
    arms.ArmDriver = object
    arms.Unreachable = RuntimeError

    isaacsim = ModuleType("isaacsim")
    isaacsim_core = ModuleType("isaacsim.core")
    isaacsim_exp = ModuleType("isaacsim.core.experimental")
    isaacsim_prims = ModuleType("isaacsim.core.experimental.prims")
    isaacsim_prims.RigidPrim = object
    isaacsim.core = isaacsim_core
    isaacsim_core.experimental = isaacsim_exp
    isaacsim_exp.prims = isaacsim_prims

    pxr = ModuleType("pxr")
    pxr.Gf = pxr.PhysxSchema = pxr.UsdPhysics = object

    scan_test = ModuleType("scan_test")
    scan_test.flatten_top = lambda *args, **kwargs: None

    return {
        "workcell_scene": ws,
        "omni": omni,
        "omni.replicator": omni_rep,
        "omni.replicator.core": omni_rep_core,
        "arms": arms,
        "isaacsim": isaacsim,
        "isaacsim.core": isaacsim_core,
        "isaacsim.core.experimental": isaacsim_exp,
        "isaacsim.core.experimental.prims": isaacsim_prims,
        "pxr": pxr,
        "scan_test": scan_test,
    }


def load_flow(cli_args: list[str], out_dir: Path):
    sim_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_test_pick_recording_flow", sim_dir / "flow.py")
    module = importlib.util.module_from_spec(spec)
    argv = ["flow.py", "--out", str(out_dir), *cli_args]
    with patch.dict(sys.modules, _stub_modules(sim_dir, out_dir)), patch.object(sys, "argv", argv):
        with patch.object(sys, "path", [str(sim_dir), *sys.path]):
            spec.loader.exec_module(module)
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
    class FakeCell(module.Cell):
        def __init__(self) -> None:
            self.recorder = None
            self.box_z = 15.0
            self.shoot_calls: list[tuple[str, bool, int]] = []

        def box(self, name: str):
            return module.Box(name, 0, np.array([0.0, 0.0, self.box_z]), np.eye(3), (80.0, 40.0, 30.0), "top")

        def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
            self.shoot_calls.append((cam, segment, subframes))
            rgb = np.full((8, 8, 3), 120, np.uint8)
            if not segment:
                return {"rgb": rgb}
            ids = np.ones((8, 8), np.int32)
            return {"rgb": rgb, "seg": (ids, {1: "/World/Boxes/pile0/Mesh"})}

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
        self.addCleanup(module.log.file.close)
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
