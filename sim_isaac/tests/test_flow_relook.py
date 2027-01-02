"""위 카메라가 모른다고 답하면 빈 팔을 비키고 한 번 더 묻는지 팔 모델 없이 검증한다."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sim_isaac import flow_line
from cell_port import Ask, Check, Unconfirmed, Verdict

PARK = np.zeros(5)
GOOD = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5
BLACK = np.zeros((4, 4, 3), np.uint8)
VIEW = {"arm1": [-1, -87, -31, -3, 97], "arm2": [1, -87, -31, -3, 97]}


class FakeArm:
    def __init__(self, name, events):
        self.name, self.events = name, events
        self.park_q, self.target = PARK.copy(), np.zeros(6)
        self.kin = SimpleNamespace(expand=lambda q: np.asarray(q, float))

    def move(self, q, speed=1.0):
        self.events.append((self.name, "비킴"))
        self.target[:-1] = q

    def park(self):
        self.events.append((self.name, "대기"))
        self.target[:-1] = self.park_q


def make_line(answers, views=VIEW):
    """answers: 묻는 순서대로 돌려줄 응답. 마지막 응답은 되풀이한다."""
    line = flow_line.LineFlow.__new__(flow_line.LineFlow)
    events, answers = [], list(answers)
    line.cfg = {name: {"view_pose": q} if q is not None else {} for name, q in views.items()}
    line._arm_holding = {}
    line.camera = False  # 켜면 다시 묻기 전에 위 카메라를 찍어 본다

    def confirm(ask, name, *, arm=None):
        events.append(ask)
        return answers.pop(0) if len(answers) > 1 else answers[0]

    line.photos = []

    def shoot(cam):
        events.append(cam)
        return {"rgb": line.photos.pop(0) if line.photos else GOOD}

    line.cell = SimpleNamespace(has_camera=lambda name: line.camera, shoot=shoot, arms={n: FakeArm(n, events) for n in VIEW}, confirm=confirm, wait=lambda s: None)
    line.events = events
    return line


def verdict(check, pose=None):
    return Verdict(check, "시험 응답", pose=pose)


class RelookTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(flow_line.flow, "log")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unknown_is_asked_once_more_with_both_arms_aside(self):
        for ask in (Ask.PLACED, Ask.ARRIVED, Ask.ROLLED, Ask.EXITED):
            for second in Check:
                with self.subTest(ask=ask, second=second):
                    line = make_line([verdict(Check.UNKNOWN), verdict(second)])
                    self.assertIs(line.confirm(ask, "pile0").check, second)
                    self.assertEqual(line.events, [ask, ("arm1", "비킴"), ("arm2", "비킴"), ask, ("arm1", "대기"), ("arm2", "대기")])

    def test_second_unknown_calls_a_person(self):
        line = make_line([verdict(Check.UNKNOWN)])
        with self.assertRaises(Unconfirmed):
            line.confirmed_pose(Ask.PLACED, "pile0")
        self.assertEqual(line.events.count(Ask.PLACED), 2)

    def test_clear_answers_and_jaw_questions_are_not_repeated(self):
        for ask, check in ((Ask.PLACED, Check.YES), (Ask.PLACED, Check.NO), (Ask.EXITED, Check.NO),
                           (Ask.HELD, Check.UNKNOWN), (Ask.LIFTED, Check.UNKNOWN)):
            with self.subTest(ask=ask, check=check):
                line = make_line([verdict(check)])
                line.confirm(ask, "pile0")
                self.assertEqual(line.events, [ask])

    def test_unknown_with_a_pose_was_seen(self):
        line = make_line([verdict(Check.UNKNOWN, pose=object())])
        line.confirm(Ask.ROLLED, "pile0")
        self.assertEqual(line.events, [Ask.ROLLED])

    def test_holding_arm_does_not_move(self):
        line = make_line([verdict(Check.UNKNOWN), verdict(Check.YES)])
        line._set_holding("arm2", "pile3")
        line.confirm(Ask.PLACED, "pile0")
        self.assertEqual(line.events, [Ask.PLACED, ("arm1", "비킴"), Ask.PLACED, ("arm1", "대기")])

    def test_nothing_moves_without_a_setting_or_while_an_arm_is_working(self):
        no_setting = make_line([verdict(Check.UNKNOWN)], views={"arm1": None, "arm2": None})
        working = make_line([verdict(Check.UNKNOWN)])
        working.cell.arms["arm1"].target[1] = 0.5  # 벨트에 손끝을 세워 둔 자세
        for line in (no_setting, working):
            line.confirm(Ask.EXITED, "pile0")
            self.assertEqual(line.events, [Ask.EXITED])

    def test_turntable_shoot_keeps_running_while_arms_step_aside(self):
        """촬영 일은 틱마다 이어진다. 다시 보려고 멈추거나 지우지 않고, 팔이 가리면 촬영 쪽이 기다린다."""
        line = make_line([verdict(Check.UNKNOWN), verdict(Check.YES)])
        job = SimpleNamespace(done=False, ticks=0)
        line.table_job, line.cell.jobs = job, [job]

        def wait(seconds):
            job.ticks += 1

        line.cell.wait = wait
        self.assertIs(line.confirm(Ask.PLACED, "pile0").check, Check.YES)
        self.assertEqual((line.table_job, line.cell.jobs, job.ticks), (job, [job], 1))
        self.assertEqual(line.events.count(Ask.PLACED), 2)

    def test_box_on_the_turntable_is_seen_again_before_it_is_picked(self):
        """도는 동안 자세가 바뀌었다. 돌기 전에 본 자세로 집으면 놓은 뒤 확인할 근거가 없다."""
        line = make_line([verdict(Check.YES)])
        line.table_job = SimpleNamespace(done=False)
        line.cell.ticks = 0

        def tick():
            line.cell.ticks += 1
            line.table_job.done = line.cell.ticks == 3

        line.cell.tick = tick
        line.cell.look = lambda: line.events.append(("새로 봄", line.table_job.done))
        line.finish_table = lambda: line.events.append("마무리")
        line.wait_table()
        self.assertEqual(line.events, [("새로 봄", True), "마무리"])

    def test_dead_camera_stops_before_arms_move_or_a_person_is_called(self):
        line = make_line([verdict(Check.UNKNOWN)])
        line.camera, line.photos = True, [BLACK] * 6
        with self.assertRaises(flow_line.flow.CameraDown) as caught:
            line.confirm(Ask.ARRIVED, "pile0")
        self.assertEqual(caught.exception.camera, "top")
        self.assertEqual(line.events, [Ask.ARRIVED] + ["top"] * 6)

    def test_one_missed_photo_is_not_a_dead_camera(self):
        line = make_line([verdict(Check.UNKNOWN), verdict(Check.YES)])
        line.camera, line.photos = True, [BLACK] * 3
        self.assertIs(line.confirm(Ask.ARRIVED, "pile0").check, Check.YES)
        self.assertEqual(line.events[:5], [Ask.ARRIVED] + ["top"] * 4)

    def test_arms_return_even_if_the_second_look_breaks(self):
        line = make_line([verdict(Check.UNKNOWN)])
        ask_once = line.cell.confirm

        def confirm(ask, name, *, arm=None):
            if ask in line.events:
                raise RuntimeError("카메라 끊김")
            return ask_once(ask, name, arm=arm)

        line.cell.confirm = confirm
        with self.assertRaises(RuntimeError):
            line.confirm(Ask.PLACED, "pile0")
        self.assertEqual(line.events[-2:], [("arm1", "대기"), ("arm2", "대기")])


if __name__ == "__main__":
    unittest.main()
