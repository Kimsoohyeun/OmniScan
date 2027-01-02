"""사람이 치워야 하는 상자를 벨트 끝으로 나간 상자와 가르고, 쥔 상자를 공중에서 놓지 않는지 검증한다."""

import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sim_isaac import flow_line
from arm_motion import Unreachable
from cell_port import Ask, Check, Unconfirmed, Verdict
from ground_truth_cell import GroundTruthConfirmation

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HAS_ARM_MODEL = (FIXTURES / "so101_new_calib.urdf").is_file() or bool(os.environ.get("SO101_DIR"))


class FakeCell:
    """사람이 받아 줄 수 있는 셀. 일어난 일을 순서대로 적는다."""

    def __init__(self, held, takes=True):
        self.events, self.held, self.takes = [], held, takes
        self.arms = {n: self._arm(n) for n in ("arm1", "arm2")}
        self.track_bodies = {}
        self.camera, self.photo = False, np.zeros((4, 4, 3), np.uint8)

    def _arm(self, name):
        arm = SimpleNamespace(name=name, gripper=lambda angle, s: self.events.append((name, "벌림")),
                              park=lambda: self.events.append((name, "대기")), park_q=np.zeros(5), target=np.zeros(6))
        return arm

    def confirm(self, ask, name, *, arm=None):
        assert ask is Ask.HELD
        return Verdict(self.held, "시험 응답")

    def hand_over(self, arm, name, why, open_angle):
        self.events.append((arm.name, "건넴", name))
        return self.takes

    def ask_person(self, name, why):
        self.events.append(("사람", name, why))

    def put_away(self, name):
        self.events.append(("벨트 끝", name))

    def look(self):
        self.events.append("새로 봄")

    def has_camera(self, name):
        return self.camera

    def shoot(self, name):
        return {"rgb": self.photo}

    def wait(self, seconds):
        pass

    def box(self, name):
        return SimpleNamespace(center=np.zeros(3), dims=(150.0, 40.0, 40.0))


def make_line(held=Check.YES, holding=None, takes=True):
    line = flow_line.LineFlow.__new__(flow_line.LineFlow)
    line.cell = FakeCell(held, takes)
    line._arm_holding = dict(holding or {})
    line.held, line.attached, line.finished, line.done = {}, set(), set(), set()
    line._pending_exits, line.outcomes, line.human_removed_boxes, line.tray_box = {}, [], [], {}
    line.stats = {"failed": 0, "dropped": 0, "human_removed": 0, "tray_emptied": 0, "tray_emptied_boxes": []}
    line.finger_trim = 0.0
    line.box_pick_fails = {}
    line.answer = lambda name: None
    return line


class PersonTests(unittest.TestCase):
    def setUp(self):
        for module in (flow_line, flow_line.flow):
            patcher = patch.object(module, "log")
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_box_in_hand_is_given_before_the_hand_opens(self):
        for held in (Check.YES, Check.UNKNOWN):
            with self.subTest(held=held):
                line = make_line(held, {"arm2": "pile0"})
                line.fail("pile0", Unreachable("닿지 않음"))
                self.assertEqual(line.cell.events, [("arm1", "벌림"), ("arm1", "대기"), ("arm2", "건넴", "pile0"),
                                                    ("arm2", "벌림"), ("arm2", "대기"), "새로 봄"])
                self.assertEqual((line.finished, line.outcomes[0]["result"], len(line.outcomes)), ({"pile0"}, "실패", 1))
                self.assertFalse(line.is_holding("arm2"))

    def test_empty_hand_opens_and_a_person_looks_for_the_box(self):
        line = make_line(Check.NO, {"arm2": "pile0"})
        line.fail("pile0", Unconfirmed(Ask.HELD, "pile0", Verdict(Check.NO, "빈손")))
        self.assertEqual([e[1] for e in line.cell.events], ["벌림", "대기", "벌림", "대기", "pile0"])
        self.assertIn("놓쳤습니다", line.cell.events[-1][2])

    def test_other_box_in_hand_is_recorded_too(self):
        line = make_line(Check.YES, {"arm1": "pile3"})
        line._pending_exits, line.outcomes = {"pile3": 0}, [{"box": "pile3", "result": "배출 대기"}]
        line.dropped("pile0", "벨트 밖")
        self.assertEqual(line.finished, {"pile0", "pile3"})
        self.assertEqual([(o["box"], o["result"]) for o in line.outcomes], [("pile3", "사람이 치움"), ("pile0", "떨어뜨림")])
        self.assertEqual(line.cell.events[-1][:2], ("사람", "pile0"))

    def test_simulation_keeps_its_old_commands(self):
        line = make_line(Check.YES, {"arm2": "pile0"}, takes=False)
        line.fail("pile0", RuntimeError("멈춤"))
        moves = [e for e in line.cell.events if e[1] in ("벌림", "대기")]
        self.assertEqual(moves, [("arm1", "벌림"), ("arm1", "대기"), ("arm2", "벌림"), ("arm2", "대기")])
        self.assertFalse(GroundTruthConfirmation().hand_over(None, "pile0", "", 0.0))
        line = make_line(Check.YES, {"arm2": "pile0"}, takes=False)
        self.assertFalse(line.rescue_held("arm2", Unreachable("닿지 않음"), "벨트 끝으로 옮기지 못함"))
        self.assertEqual(line.cell.events, [("arm2", "건넴", "pile0")])

    def test_only_boxes_that_left_by_belt_are_put_away(self):
        line = make_line()
        line.finish("pile0")
        self.assertEqual(line.cell.events, [("벨트 끝", "pile0")])
        for act in (lambda: line.fail("pile1", RuntimeError("멈춤")),
                    lambda: line.dropped("pile1", "Stage 2"),
                    lambda: line.human_remove_one([SimpleNamespace(id="pile1", center=np.zeros(3))], "이중 들림"),
                    lambda: line._empty_tray("item_damage")):
            line.cell.events.clear()
            line.tray_box = {"item_damage": "pile1"}
            act()
            self.assertEqual([e[1] for e in line.cell.events if e[0] in ("사람", "벨트 끝")], ["pile1"])
            self.assertTrue(line.cell.events[-1][0] == "사람" or "새로 봄" in line.cell.events)

    def test_nobody_is_called_while_the_top_camera_is_dead(self):
        """카메라가 죽어 모르는 것을 상자 탓으로 보고 사람을 부르지 않는다. 쥔 상자도 건네지 않고 쥔 채로 멈춘다."""
        for holding, ask in ((None, lambda line: line.person_takes("pile0", "시험")),
                             ({"arm2": "pile0"}, lambda line: line.free_arms("시험"))):
            with self.subTest(holding=holding):
                line = make_line(holding=holding)
                line.cell.camera = True
                with self.assertRaises(flow_line.flow.CameraDown):
                    ask(line)
                self.assertFalse([e for e in line.cell.events if e[0] == "사람" or "건넴" in e or e == ("arm2", "벌림")])
                line.cell.photo = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5
                ask(line)
                self.assertTrue([e for e in line.cell.events if e[0] == "사람" or "건넴" in e])

    def test_every_reason_reads_as_an_instruction(self):
        whys = [flow_line.person_why(Unconfirmed(ask, "pile0", Verdict(check, "")))
                for ask in Ask for check in (Check.NO, Check.UNKNOWN)]
        self.assertEqual(len(set(whys)), len(whys))
        source = Path(flow_line.__file__).read_text(encoding="utf-8")
        reasons = re.findall(r'human_remove_one\(\w+, f?"([^"]+)"\)', source)
        reasons += ["밀기만 4번 이어짐", "Arm 1 계획 시간 초과", "Arm 1 stuck"]
        self.assertGreaterEqual(len(reasons), 8)
        for reason in reasons:
            with self.subTest(reason=reason):
                self.assertTrue(any(key in reason for key in flow_line.REMOVE_WHY))
        for why in whys:
            self.assertRegex(why, r"[가-힣]+ 주세요\.$")


@unittest.skipUnless(HAS_ARM_MODEL, "SO-101 팔 모델 URDF가 필요합니다.")
class TrackedCellPersonTests(unittest.TestCase):
    def setUp(self):
        from sim_isaac.tests.test_tracked_cell import TrackedCellTests, _make_pair

        self.pair = _make_pair
        TrackedCellTests.setUp(self)
        self.pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top"),
                     dict(type="small", product=2, xy=[250, 0], layer=0, yaw=0, barcode="side")]

    def grab(self, line, tracked, name):
        arm = tracked.arms["arm1"]
        b = tracked.box(name)
        self.assertIsNotNone(line.grasp_box(arm, name, line.reachable("arm1", b, tracked.pile()), record=False))
        return arm

    def test_cell_is_still_before_a_hand_goes_in(self):
        cfg, raw, tracked = self.pair(self.pile, seed=41)
        tracked.look()
        name = min(tracked.pile(), key=lambda b: b.center[0]).id
        job = SimpleNamespace(done=False, left=30)

        def on_tick():
            job.left -= 1
            job.done = job.left <= 0

        job.on_tick = on_tick
        tracked.jobs.append(job)
        arm = tracked.arms["arm2"]
        arm.move(arm.park_q + [0.5, 0, 0, 0, 0])

        def person(box_id, pose, why):
            self.assertEqual(raw._belt, 0)
            self.assertTrue(job.done)
            np.testing.assert_allclose(arm.joints()[:-1], arm.park_q, atol=1e-6)
            raw.put_away("pile0")

        tracked._person = Mock(side_effect=person)
        tracked.belt_run(1)
        tracked.tick()
        tracked.ask_person(name, "시험")
        tracked._person.assert_called_once()

    def test_person_swaps_two_boxes_while_emptying_the_spot(self):
        pile = [dict(type=kind, product=i, xy=xy, layer=0, yaw=0, barcode="top")
                for i, (kind, xy) in enumerate((("flat", (110, 0)), ("flat", (-80, 0)), ("small", (10, 50))))]
        import flow_line as module

        cfg, raw, tracked = self.pair(pile, seed=13)
        line = module.LineFlow(cfg, cell=tracked)
        tracked.look_from_view()
        left, singleton, right = sorted(tracked.pile(), key=lambda b: b.center[0])
        line.done.add(right.id)
        line.finished.add(left.id)
        line.tracked.update({left.id: "왼쪽", right.id: "오른쪽", singleton.id: "한 개"})
        line._stage1_picks.update({left.id: 3, right.id: 3, singleton.id: 3})
        line._pending_exits[right.id] = 0
        line.outcomes = [{"box": right.id, "result": "배출 대기"}, {"box": "내보낸 상자", "result": "normal"}]
        line.table_job = SimpleNamespace(name=left.id, done=True)
        line.boxes_in_spot = lambda: {"내보낸 상자": None}
        line.stats.update(spot_emptied=0, spot_emptied_boxes=[])

        def person(*args):
            a, b = raw.box("pile0"), raw.box("pile1")
            raw.teleport_pose(a.id, b.center, b.rot)
            raw.teleport_pose(b.id, a.center, a.rot)

        tracked._person = person
        line.empty_spot()
        np.testing.assert_allclose(tracked.box(right.id).center, raw.box("pile1").center, atol=3)
        self.assertEqual(line.tracked, {singleton.id: "한 개"})
        self.assertEqual(line._stage1_picks, {singleton.id: 3})
        self.assertFalse(line.done | line.finished)
        self.assertFalse(line._pending_exits)
        self.assertTrue(line.table_job.identity_changed)
        self.assertEqual([o["result"] for o in line.outcomes], ["판정 취소", "normal"])

    def test_person_supports_the_box_before_the_gripper_opens(self):
        import flow_line as module

        cfg, raw, tracked = self.pair(self.pile, seed=41)
        line = module.LineFlow(cfg, cell=tracked)
        tracked.look()
        name = min(tracked.pile(), key=lambda b: b.center[0]).id
        arm = self.grab(line, tracked, name)
        jaws = []

        def person(box_id, pose, why, *, holding, opened=False):
            self.assertEqual((holding, opened), ("arm1", bool(jaws)))
            jaws.append(float(arm.joints()[-1]))
            if len(jaws) == 1:
                self.assertIn("받친", why)
                self.assertGreater(pose.center[2], raw.box("pile1").center[2])
            else:
                raw.put_away("pile0")

        tracked._person = person
        line.fail(name, Unreachable("닿지 않음"))
        self.assertEqual(len(jaws), 2)
        self.assertGreater(jaws[1], jaws[0] + 0.3)
        self.assertEqual(len(tracked.pile()), 1)
        self.assertIsNone(tracked._held)
        self.assertEqual([(o["box"], o["result"]) for o in line.outcomes], [(name, "실패")])

    def test_box_left_behind_comes_back_as_a_new_box(self):
        import flow_line as module

        cfg, raw, tracked = self.pair(self.pile, seed=41)
        line = module.LineFlow(cfg, cell=tracked)
        tracked.look()
        name = min(tracked.pile(), key=lambda b: b.center[0]).id
        tracked._person = Mock()  # 치우지 않고 치웠다고 한다
        line.fail(name, RuntimeError("멈춤"))
        left = {b.id for b in line.belt_boxes()}
        self.assertEqual(len(left), 2)
        self.assertNotIn(name, left)
        self.assertFalse(left & line.finished)
        self.assertTrue(left <= set(line.input_boxes))


if __name__ == "__main__":
    unittest.main()
