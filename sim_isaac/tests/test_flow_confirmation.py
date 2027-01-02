"""자세를 돌려주지 않는 확인 응답을 팔 모델 없이 검증한다."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from sim_isaac import flow_line
from cell_port import Ask, Check, Unconfirmed, Verdict


class FlowConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        self.arm = SimpleNamespace(name="arm2")
        self.line.cell = SimpleNamespace(
            has_camera=lambda name: False,
            confirm=Mock(),
            box=Mock(side_effect=AssertionError("계획 자세를 확인에 사용함")),
            arms={"arm2": self.arm},
        )
        self.line.scan_xy = (0, 0)
        self.line.z0 = 0
        self.line.lift_to_carry = Mock()
        self.line.place = Mock()

    def answer(self, check):
        self.line.cell.confirm.return_value = Verdict(check, "시험 응답")

    def test_check_requires_explicit_comparison(self):
        for check in Check:
            with self.subTest(check=check), self.assertRaises(TypeError):
                bool(check)

    def test_lift_distinguishes_three_answers_without_pose(self):
        self.line._lift_probe = None
        self.line.sensor_plan = False
        for check in (Check.YES, Check.NO):
            self.answer(check)
            self.assertIs(self.line.test_lift_rise(self.arm, "pile0", 20), check)
        self.answer(Check.UNKNOWN)
        with self.assertRaises(Unconfirmed):
            self.line.test_lift_rise(self.arm, "pile0", 20)

    def test_hold_unknown_continues_and_logs(self):
        line = self.line
        self.answer(Check.UNKNOWN)
        with patch.object(flow_line.flow, "log") as log:
            self.assertEqual(line.check_hold(self.arm, "pile0", None, "운반"), 0)
            self.assertEqual(log.call_args.kwargs["check"], Check.UNKNOWN.value)
        self.answer(Check.NO)
        self.assertGreater(line.check_hold(self.arm, "pile0", None, "운반"), 40)

    def test_place_checks_after_arm_clears(self):
        line = self.line
        events = []
        line.place.side_effect = lambda *args, **kwargs: events.append("놓고 팔 비킴")

        def answer(ask, name, *, arm):
            self.assertIs(ask, Ask.PLACED)
            self.assertIs(arm, self.arm)
            events.append("확인")
            return Verdict(Check.YES, "시험 응답")

        line.cell.confirm.side_effect = answer
        line._place_held_at_scan("pile0", None, 0, (0,))
        self.assertEqual(events, ["놓고 팔 비킴", "확인"])

    def test_place_requires_yes_even_without_a_pose(self):
        for check in (Check.NO, Check.UNKNOWN):
            with self.subTest(check=check), self.assertRaises(Unconfirmed):
                self.answer(check)
                self.line._place_held_at_scan("pile0", None, 0, (0,))

    def test_exit_is_asked_after_belt_stops(self):
        line, events = self.line, []
        cell = line.cell
        cell.box = lambda name: SimpleNamespace(center=[flow_line.EXIT_X + 1, 0, 0])
        cell.belt_run = lambda direction: events.append("벨트 켬")
        cell.belt_stop = lambda: events.append("벨트 멈춤")
        cell.tick = cell.wait = lambda *args: None
        cell.put_away = lambda name: None
        line.cfg, line.stats = {"belt": {"speed": 60}}, {"belt_moves": 0}
        line.fail = Mock()
        for check in Check:
            with self.subTest(check=check), patch.object(flow_line, "log"):
                events.clear()
                line.fail.reset_mock()
                line.done, line.finished = {"pile0"}, set()
                line._pending_exits, line.outcomes = {"pile0": 0}, [{"result": "배출 대기"}]
                cell.confirm = lambda ask, name, *, arm=None: events.append(ask) or Verdict(check, "시험 응답")
                line.run_belt(lambda: line.done <= line.finished, "내보냄")
                self.assertEqual(events, ["벨트 켬", "벨트 멈춤", Ask.EXITED])
                self.assertEqual(line.fail.called, check is not Check.YES)
                self.assertEqual(line.outcomes[0]["result"], "normal" if check is Check.YES else "배출 대기")
                self.assertEqual(line.finished, {"pile0"} if check is Check.YES else set())

    def test_exit_waits_until_the_arm_is_out_of_the_way(self):
        line, events = self.line, []
        line.cell = SimpleNamespace(
            has_camera=lambda name: False,
            box=lambda name: SimpleNamespace(center=[flow_line.EXIT_X + 1, 0, 0]), put_away=lambda name: None,
            belt_run=lambda direction: None, belt_stop=lambda: None, tick=lambda: None, wait=lambda s: None,
            confirm=lambda ask, name, *, arm=None: events.append(ask) or Verdict(Check.YES, "시험 응답"))
        line.cfg, line.stats = {"belt": {"speed": 60}}, {"belt_moves": 0}
        line.done, line.finished, line._pending_exits = {"pile0"}, set(), {}
        with patch.object(flow_line, "log"):
            line.run_belt(line.all_exited, "손끝을 세우고 벨트 분리", confirm_exits=False)
            self.assertEqual((events, line.leaving, line.finished), ([], ["pile0"], set()))
            line.confirm_leaving()
        self.assertEqual((events, line.leaving, line.finished), ([Ask.EXITED], [], {"pile0"}))

    def test_exit_is_not_normal_until_confirmed(self):
        line = self.line
        line._pending_exits = {"pile0": 0}
        line.outcomes = [{"result": "배출 대기"}]
        for check in (Check.NO, Check.UNKNOWN):
            with self.subTest(check=check), self.assertRaises(Unconfirmed):
                self.answer(check)
                line.confirm_exit("pile0")
        self.assertEqual(line.outcomes[0]["result"], "배출 대기")
        self.answer(Check.YES)
        line.confirm_exit("pile0")
        self.assertEqual(line.outcomes[0]["result"], "normal")
