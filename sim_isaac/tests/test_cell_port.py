"""Isaac 없는 흐름 생성과 벨트 제어를 확인한다."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sim_isaac import flow_line
from ground_truth_cell import GroundTruthConfirmation


class ImportTests(unittest.TestCase):
    def test_import_and_construct_without_isaac_or_heavy_models(self):
        script = textwrap.dedent("""
            import importlib.abc
            from pathlib import Path
            import sys
            from types import SimpleNamespace
            from unittest.mock import patch

            blocked = {"isaacsim", "omni", "pxr", "workcell_scene", "isaac_cell", "scipy", "torch", "torchvision"}

            class BlockImports(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, *args):
                    if blocked.intersection(fullname.split(".")):
                        raise AssertionError(f"금지한 모듈을 불러옴: {fullname}")

            sys.meta_path.insert(0, BlockImports())
            import numpy as np
            import flow_line
            from sim_isaac import flow_line as packaged
            from config import load_config

            assert sys.argv[1:] == ["--help"]
            for module in (flow_line, packaged):
                cfg = load_config("workcell_line.yaml")
                # Arm 1은 슬롯에 닿고 Arm 2는 굴림 자세에 닿지 않는 장비를 넣는다.
                kin1 = SimpleNamespace(solve_down=lambda *args: [0.0] * 5)
                kin2 = SimpleNamespace(base=np.eye(4), solve=lambda *args, **kwargs: None)
                cell = SimpleNamespace(arms={"arm1": SimpleNamespace(kin=kin1), "arm2": SimpleNamespace(kin=kin2)},
                                       loaded_boxes=lambda: [])
                with patch.object(module.flow, "OUT", Path.cwd() / module.__name__), \
                     patch.object(module.flow, "Features", return_value=object()):
                    assert not module.flow.OUT.exists()
                    line = module.LineFlow(cfg, cell=cell)
                    assert line.cell is cell
                    assert line.slot_xs and line.perception == "gt"
                    module.flow.open_log().file.close()
            assert not any(blocked.intersection(name.split(".")) for name in sys.modules)
        """)
        sim_dir = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (sim_dir, sim_dir.parent))))
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-c", script, "--help"], env=env, cwd=tmp,
                                    text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class FakeBeltCell(GroundTruthConfirmation):
    def __init__(self):
        self.events = []
        self.direction = 0
        self.x = 0.0

    def box(self, name):
        return SimpleNamespace(center=(self.x, 0.0, 0.0))

    def belt_run(self, direction):
        self.events.append(("run", direction))
        self.direction = direction

    def belt_stop(self):
        self.events.append(("stop",))
        self.direction = 0

    def tick(self):
        self.events.append(("tick",))
        self.x += self.direction  # 60mm/s에서 한 틱 이동

    def wait(self, seconds):
        self.events.append(("wait", seconds))


class BeltTests(unittest.TestCase):
    def setUp(self):
        self.line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        self.line.cell = FakeBeltCell()
        self.line.cfg = {"belt": {"speed": 60}}
        self.line.done = set()
        self.line.finished = set()
        self.line.stats = {"belt_moves": 0}
        self.line.belt_boxes = lambda: []
        logger = patch.object(flow_line, "log")
        logger.start()
        self.addCleanup(logger.stop)

    def test_forward_until_stop_condition(self):
        cell = self.line.cell
        moved = self.line.run_belt(lambda: cell.x == 2, "정방향", "box")
        self.assertEqual(moved, 2.0)
        self.assertEqual(cell.events, [("run", 1), ("tick",), ("tick",), ("stop",), ("wait", 0.4)])

    def test_reverse_respects_distance_limit(self):
        moved = self.line.run_belt(lambda: False, "역방향", distance_mm=-2.9)
        self.assertEqual(moved, -2.0)
        self.assertEqual(self.line.cell.events, [("run", -1), ("tick",), ("tick",), ("stop",), ("wait", 0.4)])

    def test_reverse_stops_before_upstream_edge(self):
        self.line.belt_start = 0
        self.line.belt_boxes = lambda: [object()]
        with patch.object(flow_line, "x_span", return_value=(flow_line.END_MARGIN + 1, 80)):
            moved = self.line.run_belt(lambda: False, "상류 끝", distance_mm=-5)
        self.assertEqual(moved, 0.0)
        self.assertEqual(self.line.cell.events, [("run", -1), ("stop",), ("wait", 0.4)])

    def test_stops_on_exception(self):
        def broken_sensor():
            raise RuntimeError("센서 오류")

        with self.assertRaisesRegex(RuntimeError, "센서 오류"):
            self.line.run_belt(broken_sensor, "정지 확인")
        self.assertEqual(self.line.cell.events, [("run", 1), ("tick",), ("stop",)])
