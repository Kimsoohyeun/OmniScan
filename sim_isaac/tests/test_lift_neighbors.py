"""함께 들린 이웃을 이웃마다 묻지 않고, 놓은 뒤 답에 붙은 이웃으로 이어 가는지 검증한다."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sim_isaac import flow_line
from cell_port import Ask, Check, Unconfirmed, Verdict
from sim_isaac.tests.test_ask_person import make_line


def at(z):
    return SimpleNamespace(center=np.array([0.0, 0.0, z]), bottom=z)


class NeighborTests(unittest.TestCase):
    def setUp(self):
        for module in (flow_line, flow_line.flow):
            patcher = patch.object(module, "log")
            patcher.start()
            self.addCleanup(patcher.stop)

    def line(self, answers):
        """answers: (질문, 이름) -> 응답. 적지 않은 질문은 시험 실패로 본다."""
        line = make_line(Check.NO)
        line.cfg, line.sensor_plan, line.z0 = {"belt": {"center_x": 0, "length": 450, "width": 150}}, False, 60.0
        line.stats["double_picks"] = 0
        line.asked = []

        def confirm(ask, name, *, arm=None):
            line.asked.append((ask, name))
            return answers[ask, name]

        line.cell.confirm = confirm
        return line

    def test_only_the_target_is_asked_when_lifted(self):
        line = self.line({(Ask.LIFTED, "pile0"): Verdict(Check.YES, "그리퍼에 닿음")})
        self.assertFalse(line._check_double_pick("arm1", "pile0", {"pile1": 80.0, "pile2": 80.0}))
        self.assertEqual(line.asked, [(Ask.LIFTED, "pile0")])

    def test_simulation_still_measures_every_neighbor(self):
        line = self.line({(Ask.LIFTED, "pile0"): Verdict(Check.YES, "정답", pose=at(110.0))})
        line.cell.box = {"pile1": at(80.0), "pile2": at(108.0)}.__getitem__
        self.assertTrue(line._check_double_pick("arm1", "pile0", {"pile1": 80.0, "pile2": 80.0}))
        self.assertEqual(line._last_double_lift_others, ["pile2"])
        self.assertEqual(line.asked, [(Ask.LIFTED, "pile0")])

    def test_carried_neighbor_is_looked_for_after_a_failed_place(self):
        gone = Verdict(Check.NO, "다른 상자가 놓임", ("pile1", "pile2", "pile3"))
        for how in ("놓기 판정", "예외"):
            with self.subTest(how=how):
                line = self.line({(Ask.ARRIVED, "pile1"): Verdict(Check.YES, "그대로 있음"),
                                  (Ask.ARRIVED, "pile2"): Verdict(Check.UNKNOWN, "보이지 않음")})
                line.finished = {"pile3"}  # 이미 끝난 상자는 다시 묻지 않는다
                if how == "예외":
                    line.fail("pile0", Unconfirmed(Ask.PLACED, "pile0", gone))
                else:
                    self.assertFalse(line._placed_on_belt("pile0", gone))
                self.assertEqual([e[1] for e in line.cell.events if e[0] == "사람"], ["pile0", "pile2"])
                self.assertEqual(line.finished, {"pile0", "pile2", "pile3"})
                self.assertNotIn("normal", [o["result"] for o in line.outcomes])


if __name__ == "__main__":
    unittest.main()
