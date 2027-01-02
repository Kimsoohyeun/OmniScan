"""벨트 끝으로 나갔다고 보는 두 기준과, 끝을 넘은 상자가 떨어지는 모의 셀을 검증한다."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from sim_isaac import flow_line
from box_ledger import FOOTPRINT_MARGIN_MM
from cell_logic import Box
from cell_port import Ask, Check

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HAS_ARM_MODEL = (FIXTURES / "so101_new_calib.urdf").is_file() or bool(os.environ.get("SO101_DIR"))


def make_line(**belt):
    line = flow_line.LineFlow.__new__(flow_line.LineFlow)
    line.cfg = {"belt": {"center_x": 0, "length": 450, "width": 150, "speed": 70, **belt}}
    line.done, line.finished, line.leaving, line._exit_slack = {"pile0"}, set(), [], {}
    return line


def box(x):
    return Box("pile0", 0, np.array([x, 0.0, 80.0]), np.eye(3), (80.0, 40.0, 40.0), "top")


class ExitRuleTests(unittest.TestCase):
    def test_default_rule_is_the_center(self):
        line = make_line()
        self.assertEqual(line.exit_travel(box(125.0)), 60.0)
        self.assertFalse(line.exited(box(185.0)))
        self.assertTrue(line.exited(box(125.0), 60.5))
        self.assertFalse(line.off_the_end("pile0", box(230.0)))

    def test_whole_box_rule_covers_the_belt_error(self):
        for error_mm, ratio in ((0.0, 0.0), (5.0, 0.05), (8.0, 0.1)):
            with self.subTest(error_mm=error_mm, ratio=ratio):
                line = make_line(exit_by="whole", error_mm=error_mm, error_ratio=ratio)
                need = line.exit_travel(box(125.0))
                shortest = need - error_mm - ratio * need  # 명령보다 가장 덜 간 거리
                self.assertAlmostEqual(85.0 + shortest - FOOTPRINT_MARGIN_MM, 225.0)
                self.assertTrue(line.exited(box(125.0), need + 1e-6))
                self.assertFalse(line.exited(box(125.0), need - 0.01))
                self.assertTrue(line.exited(box(125.0 + need), moved=need - 1e-6))

    def test_errors_of_earlier_moves_add_up(self):
        line = make_line(exit_by="whole")
        first = line.exit_travel(box(150.0))
        line._exit_slack["pile0"] = line._belt_error(25.0)
        self.assertGreater(line.exit_travel(box(150.0)), first + 6.0)

    def test_box_past_the_edge_is_waiting_not_lost(self):
        line = make_line(exit_by="whole")
        self.assertTrue(line.off_the_end("pile0", box(226.0)))
        self.assertFalse(line.off_the_end("pile1", box(226.0)))  # 판정하지 않은 상자는 잃어버린 것이다
        self.assertFalse(line.off_the_end("pile0", box(150.0)))


@unittest.skipUnless(HAS_ARM_MODEL, "SO-101 팔 모델 URDF가 필요합니다.")
class FallingBoxTests(unittest.TestCase):
    PILE = [dict(type="standard", product=0, xy=[250, 0], layer=0, yaw=0, barcode="top"),
            dict(type="standard", product=1, xy=[100, 0], layer=0, yaw=0, barcode="top")]

    def setUp(self):
        from sim_isaac.tests.test_tracked_cell import TrackedCellTests

        TrackedCellTests.setUp(self)

    def cells(self, exit_by, faults=()):
        from config import load_config
        from mock_cell import MockCell
        from mock_device import BlindDevice, shuffled_box_masks
        from tracked_cell import TrackedCell

        cfg = load_config("workcell_line.yaml")
        cfg["pile"], cfg["belt"]["exit_by"] = self.PILE, exit_by
        raw = MockCell(cfg, faults, falls_off=True)
        rng = np.random.default_rng(5)
        return cfg, raw, TrackedCell(BlindDevice(raw), cfg, shuffled_box_masks(rng))

    def test_box_falls_when_its_center_passes_the_end(self):
        _, raw, _ = self.cells("whole")
        raw.belt_run(1)
        while not raw.fallen:
            self.assertLessEqual(raw.box("pile0").center[0], 225.0)
            raw.tick()
        raw.belt_stop()
        self.assertEqual(raw.fallen, ["pile0"])
        self.assertEqual([b.id for b in raw.pile()], ["pile1"])

    def run_exit(self, exit_by, faults=()):
        import flow_line as module

        cfg, raw, tracked = self.cells(exit_by, faults)
        line = module.LineFlow(cfg, cell=tracked)
        tracked._person = lambda name, pose, why: self.said.append(why)
        self.said = []
        tracked.look()
        name = max(tracked.pile(), key=lambda b: b.center[0]).id
        self.assertIs(tracked.confirm(Ask.ARRIVED, name).check, Check.YES)
        line.done.add(name)
        line._pending_exits[name] = 0
        line.outcomes.append({"box": name, "result": "배출 대기"})
        line.run_belt(line.all_exited, "내보냄")
        return raw, line

    def test_only_the_whole_box_rule_can_be_confirmed_without_answers(self):
        raw, line = self.run_exit("whole")
        self.assertEqual((raw.fallen, line.outcomes[0]["result"], self.said), (["pile0"], "normal", []))
        raw, line = self.run_exit("center")  # 185에서 멈추면 상자는 아직 벨트 위에 있다
        self.assertEqual((raw.fallen, line.outcomes[0]["result"], len(self.said)), ([], "실패", 1))

    def test_slow_belt_is_not_normal(self):
        from mock_cell import Fault

        raw, line = self.run_exit("whole", [Fault("벨트가 덜 감", "*", occurrence=1)])
        self.assertEqual((raw.fallen, line.outcomes[0]["result"], len(self.said)), ([], "판정 취소", 0))


if __name__ == "__main__":
    unittest.main()
