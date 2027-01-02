"""이중 들림 후 전체 공정 계속 진행, 반복 종료, 기존 중단 조건을 Isaac 없이 확인한다."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_reference_photos import load_flow_line
from ground_truth_cell import GroundTruthConfirmation


def make_box(module, name: str, x: float, y: float, z: float, size=(60.0, 40.0, 40.0)):
    return module.Box(name, 0, np.array([x, y, z], float), np.eye(3), size)


class FakeLineCell(GroundTruthConfirmation):
    def __init__(self, boxes: list):
        self._boxes = {b.id: b for b in boxes}
        self.meta = {b.id: {"product": 0, "size": b.size} for b in boxes}
        self.ticks = 0
        self.track_bodies = {}
        self.removed: list[str] = []
        self.arms = {"arm1": SimpleNamespace(name="arm1", park=Mock(), gripper=Mock())}

    def box(self, name: str):
        return self._boxes[name]

    def pile(self) -> list:
        return [b for name, b in self._boxes.items() if name not in self.removed]

    def put_away(self, name: str) -> None:
        self.removed.append(name)

    def ask_person(self, name: str, why: str) -> None:
        self.put_away(name)

    def wait(self, seconds: float) -> None:
        self.ticks += round(seconds * 60)

    def has_camera(self, name: str) -> bool:
        return False

    def shoot(self, cam: str, **kwargs):
        return {"rgb": np.zeros((8, 8, 3), dtype=np.uint8)}


def make_line(
    module,
    boxes: list,
    *,
    basic: bool = False,
    stage1_only: bool = False,
    human_remove: bool = True,
    perception: str = "gt",
):
    line = module.LineFlow.__new__(module.LineFlow)
    line.basic = basic
    line.stage1_only = stage1_only
    line.human_remove = human_remove
    line.perception = perception
    line.sensor_plan = basic and perception == "model"
    line.cfg = {
        "belt": {"center_x": 0.0, "length": 450.0, "width": 150.0, "speed": 70.0},
        "stage1": {"retry_after_ready": True},
        "guard_double_lift": True,
    }
    line.z0 = 0.0
    line.belt_start = -225.0
    line.scan_xy = np.array([200.0, 0.0], float)
    line.cell = FakeLineCell(boxes)
    line.input_boxes = [b.id for b in boxes]
    line.done = set()
    line.finished = set()
    line.buffered = []
    line.table_job = None
    line.box_pick_fails = {}
    line.human_removed_boxes = []
    line.stage1_lined = set()
    line.outcomes = []
    line._stage1_ticks = 0
    line._stage1_picks = {}
    line._perc_layer = {}
    line._perc_step = 0
    line._lift_probe = None
    line._lift_aborted = False
    line._lift_lowered = True
    line._last_double_lift_others = []
    line.depth_decision = None
    line.stats = {
        "double_picks": 0,
        "guarded_lifts": 0,
        "rgbd_lift_stops": 0,
        "human_removed": 0,
        "human_removed_boxes": [],
        "stage1_stopped": False,
        "scanned": 0,
        "failed": 0,
        "straightened": 0,
        "assumed_exits": 0,
    }
    line.film = lambda *args, **kwargs: nullcontext()
    line.check_lost = Mock()
    line.reinduct_buffered = Mock(return_value=False)
    line.run_belt = Mock()
    line.clear_scan = Mock(return_value=False)
    line.loose_front = Mock(return_value=None)
    line.arm2_direct = Mock(return_value=None)
    line.hand_off = Mock(return_value=False)
    line.set_aside = Mock(return_value=False)
    line.to_scan_point = Mock()
    line.recenter = Mock()
    line.outcome = lambda name, result, note="": line.outcomes.append((name, result, note))
    line.judged_ids = []

    def judge_at_scan(name: str):
        line.stats["scanned"] += 1
        line.judged_ids.append(name)
        line.done.add(name)
        line.finish(name)

    line.judge_at_scan = judge_at_scan
    return line


class DoubleLiftContinueTests(unittest.TestCase):
    def setUp(self):
        self.module = load_flow_line()

    def test_full_line_human_remove_continues_and_removes_lifted_upper_box(self):
        m = self.module
        # new-stack01 재현: pile0/pile1/pile4는 줄 섬, pile2 위에 미검출 pile3이 얹혀 있음.
        boxes = [
            make_box(m, "pile0", -170.0, 0.0, 20.0),
            make_box(m, "pile4", -70.0, 0.0, 20.0),
            make_box(m, "pile1", 105.0, 0.0, 20.0),
            make_box(m, "pile2", 20.0, 45.0, 20.0),
            make_box(m, "pile3", 20.0, 45.0, 55.0, size=(30.0, 25.0, 30.0)),
        ]
        line = make_line(m, boxes, basic=False, stage1_only=False, human_remove=True, perception="model")
        # 분할 모델은 pile3을 계속 미검출한다.
        line.perceive_belt = lambda: [b for b in line.belt_boxes() if b.id != "pile3"]

        step_calls = []

        def fake_stage1_step(obs_boxes, todo):
            step_calls.append([b.id for b in todo])
            self.assertFalse(line._lift_aborted)
            if "pile3" not in line.finished:
                # pile2를 들 때 pile3이 16.1mm 같이 들림 -> 제자리에 내려놓고 중단.
                other_z0 = {b.id: float(b.center[2]) for b in line.cell.pile() if b.id != "pile2"}
                line.cell._boxes["pile3"] = make_box(m, "pile3", 20.0, 45.0, 71.1, size=(30.0, 25.0, 30.0))
                self.assertTrue(line._check_double_pick("arm1", "pile2", other_z0))
                line.cell._boxes["pile3"] = make_box(m, "pile3", 20.0, 45.0, 55.0, size=(30.0, 25.0, 30.0))
                line._lift_aborted = True
                line._lift_lowered = True
                line.stats["guarded_lifts"] += 1
                return "double_lift_stop"
            # pile3이 치워진 뒤에는 pile2를 빈 자리(x=20, y=0)에 정상 정렬한다.
            line.cell._boxes["pile2"] = make_box(m, "pile2", 20.0, 0.0, 20.0)
            return "picked"

        line.stage1_step = fake_stage1_step
        logs = []
        with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                patch.object(m, "save", Mock()), \
                patch.object(m, "log", side_effect=lambda tag, msg, **kw: logs.append((tag, msg, kw))):
            line.run_line()

        self.assertFalse(line.stats["stage1_stopped"])
        self.assertFalse(line._lift_aborted)
        self.assertEqual(line.stats["double_picks"], 1)
        self.assertEqual(line.stats["guarded_lifts"], 1)
        self.assertEqual(line.stats["human_removed"], 1)
        self.assertEqual(line.stats["human_removed_boxes"], ["pile3"])
        self.assertEqual(step_calls, [["pile2"], ["pile2"]])
        self.assertEqual(set(line.judged_ids), {"pile0", "pile1", "pile2", "pile4"})
        self.assertEqual(line.outcomes, [("pile3", "사람이 치움", "이중 들림 (집기 실패 0회)")])
        self.assertTrue(any(tag == "사람 개입" and kw.get("box") == "pile3" and kw.get("reason") == "이중 들림"
                            for tag, _, kw in logs))

    def test_removes_highest_lifted_box_first_in_three_layer_stack(self):
        m = self.module
        boxes = [
            make_box(m, "pile0", 0.0, 45.0, 20.0),
            make_box(m, "pile1", 0.0, 45.0, 60.0),
            make_box(m, "pile2", 0.0, 45.0, 100.0),
        ]
        line = make_line(m, boxes, basic=False, stage1_only=False, human_remove=True, perception="gt")

        def fake_stage1_step(obs_boxes, todo):
            alive = {b.id for b in line.belt_boxes()}
            if "pile2" in alive:
                line._last_double_lift_others = ["pile1", "pile2"]
                line._lift_aborted = True
                line._lift_lowered = True
                return "double_lift_stop"
            if "pile1" in alive:
                line._last_double_lift_others = ["pile1"]
                line._lift_aborted = True
                line._lift_lowered = True
                return "double_lift_stop"
            line.cell._boxes["pile0"] = make_box(m, "pile0", 0.0, 0.0, 20.0)
            return "picked"

        line.stage1_step = fake_stage1_step
        with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                patch.object(m, "save", Mock()), \
                patch.object(m, "log", Mock()):
            line.run_line()

        self.assertFalse(line.stats["stage1_stopped"])
        self.assertEqual(line.human_removed_boxes, ["pile2", "pile1"])
        self.assertEqual(line.judged_ids, ["pile0"])

    def test_pushes_that_never_make_room_end_with_a_person(self):
        """자리를 내려는 밀기로 상자가 움직이지 않으면 같은 밀기를 끝없이 되풀이하지 않는다."""
        m = self.module
        line = make_line(m, [make_box(m, "pile0", 0.0, 45.0, 20.0)], basic=False, stage1_only=False, human_remove=True, perception="gt")
        line.no_push = False
        line.stage1_step = lambda boxes, todo: "no_room"
        line.make_room = lambda boxes, todo: False
        line.loose_front = line.arm2_direct = lambda boxes: None
        line.clear_scan = line.hand_off = lambda boxes: False
        line.set_aside = lambda boxes, todo: False
        line.push_options = lambda *a, **kw: [SimpleNamespace(box_id="pile0", gain=1)]
        line._log_planned = Mock()
        line.push = Mock(side_effect=[None] * 50)  # 한도가 없으면 StopIteration으로 끝난다
        with patch.object(m, "args", SimpleNamespace(boxes=10)), patch.object(m, "save", Mock()), patch.object(m, "log", Mock()):
            line.run_line()
        self.assertEqual(line.push.call_count, m.ROOM_PUSH_LIMIT)
        self.assertEqual(line.human_removed_boxes, ["pile0"])

    def test_repeated_double_lifts_always_terminate_with_fallback_rule(self):
        m = self.module
        boxes = [
            make_box(m, "pile0", -50.0, 45.0, 20.0),
            make_box(m, "pile1", 0.0, 45.0, 20.0),
            make_box(m, "pile2", 50.0, 45.0, 20.0),
        ]
        line = make_line(m, boxes, basic=False, stage1_only=False, human_remove=True, perception="gt")
        line.box_pick_fails = {"pile1": 1}  # lifted 정보가 비면 기존 human_remove_one 규칙(실패 많은 상자 우선)을 쓴다.
        calls = 0

        def always_double_lift(obs_boxes, todo):
            nonlocal calls
            calls += 1
            self.assertLessEqual(calls, 3)
            self.assertFalse(line._lift_aborted)
            line._lift_aborted = True
            line._lift_lowered = True
            line._last_double_lift_others = []
            return "double_lift_stop"

        line.stage1_step = always_double_lift
        with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                patch.object(m, "save", Mock()), \
                patch.object(m, "log", Mock()):
            line.run_line()

        self.assertEqual(calls, 3)
        self.assertFalse(line.stats["stage1_stopped"])
        self.assertEqual(line.human_removed_boxes, ["pile1", "pile0", "pile2"])
        self.assertEqual(line.belt_boxes(), [])
        self.assertEqual(line.judged_ids, [])

    def test_three_stop_modes_keep_stopping_on_double_lift(self):
        m = self.module
        cases = (
            ("basic", dict(basic=True, stage1_only=True, human_remove=True)),
            ("stage1_only", dict(basic=False, stage1_only=True, human_remove=True)),
            ("human_remove_off", dict(basic=False, stage1_only=False, human_remove=False)),
        )
        for label, opts in cases:
            with self.subTest(case=label):
                boxes = [
                    make_box(m, "pile0", -120.0, 0.0, 20.0),
                    make_box(m, "pile1", 20.0, 45.0, 20.0),
                    make_box(m, "pile2", 20.0, 45.0, 60.0),
                ]
                line = make_line(m, boxes, **opts)
                calls = 0

                def double_lift_once(obs_boxes, todo):
                    nonlocal calls
                    calls += 1
                    line._lift_aborted = True
                    line._lift_lowered = True
                    line._last_double_lift_others = ["pile2"]
                    return "double_lift_stop"

                line.stage1_step = double_lift_once
                with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                        patch.object(m, "save", Mock()), \
                        patch.object(m, "log", Mock()):
                    line.run_line()

                self.assertEqual(calls, 1)
                self.assertTrue(line.stats["stage1_stopped"])
                self.assertEqual(line.stats["human_removed"], 0)
                self.assertEqual(line.judged_ids, [])
                self.assertIn("pile0", line.stage1_lined)

    def test_unreachable_lower_stops_without_continuing(self):
        m = self.module
        boxes = [
            make_box(m, "pile0", -120.0, 0.0, 20.0),
            make_box(m, "pile1", 20.0, 45.0, 20.0),
            make_box(m, "pile2", 20.0, 45.0, 60.0),
        ]
        line = make_line(m, boxes, basic=False, stage1_only=False, human_remove=True)
        arm = SimpleNamespace(
            name="arm1",
            target=np.zeros(6),
            kin=SimpleNamespace(grip=lambda q, tcp: np.eye(4), solve_down=lambda *a: None),
            line=Mock(side_effect=m.Unreachable("경로 불가")),
            gripper=Mock(),
            park=Mock(),
        )
        line.tcp_of = lambda name: np.zeros(3)
        line.last_grasp_point = np.zeros(3)

        def double_lift_unreachable(obs_boxes, todo):
            line._last_double_lift_others = ["pile2"]
            line.abort_double_lift(arm, "pile1")
            return "double_lift_stop"

        line.stage1_step = double_lift_unreachable
        with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                patch.object(m, "save", Mock()), \
                patch.object(m, "log", Mock()):
            line.run_line()

        self.assertTrue(line.stats["stage1_stopped"])
        self.assertEqual(line.stats["human_removed"], 0)
        self.assertEqual(line.judged_ids, [])

    def test_rgbd_lift_guard_path_keeps_stop_and_stats(self):
        m = self.module
        boxes = [make_box(m, "pile0", 0.0, 45.0, 20.0)]
        line = make_line(m, boxes, basic=True, stage1_only=True, human_remove=False, perception="model")
        line.perceive_belt = lambda: list(line.belt_boxes())
        line._lift_probe = ("target", [], True)
        line._read_lift_probe = Mock(return_value={"result": "double", "rise_mm": 12.0})
        arm = SimpleNamespace(
            name="arm1",
            target=np.zeros(6),
            kin=SimpleNamespace(grip=lambda q, tcp: np.eye(4), solve_down=lambda *a: np.zeros(5)),
            line=Mock(),
            gripper=Mock(),
            park=Mock(),
        )
        line.tcp_of = lambda name: np.zeros(3)
        line.last_grasp_point = np.zeros(3)
        line.release_attach = Mock()
        line.jaw_angle = Mock(return_value=0.0)
        line.let_go = Mock()

        def rgbd_step(obs_boxes, todo):
            rise = line.test_lift_rise(arm, "pile0", 20.0)
            self.assertIsNone(rise)
            self.assertTrue(line._lift_aborted)
            return "double_lift_stop"

        line.stage1_step = rgbd_step
        with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                patch.object(m, "save", Mock()), \
                patch.object(m, "log", Mock()):
            line.run_line()

        self.assertTrue(line.stats["stage1_stopped"])
        self.assertEqual(line.stats["guarded_lifts"], 1)
        self.assertEqual(line.stats["rgbd_lift_stops"], 1)
        self.assertEqual(line.stats["human_removed"], 0)

    def test_lift_to_carry_double_lift_clears_state_and_processes_ready_when_no_room(self):
        m = self.module
        boxes = [
            make_box(m, "pile0", -120.0, 0.0, 20.0),
            make_box(m, "pile1", 105.0, 0.0, 20.0),
            make_box(m, "pile2", 0.0, 45.0, 20.0),
            make_box(m, "pile3", 0.0, 45.0, 60.0),
        ]
        line = make_line(m, boxes, basic=False, stage1_only=False, human_remove=True, perception="gt")
        arm = SimpleNamespace(
            name="arm1",
            target=np.zeros(6),
            kin=SimpleNamespace(grip=lambda q, tcp: np.eye(4), solve_down=lambda *a: np.zeros(5)),
            line=Mock(),
            gripper=Mock(),
            park=Mock(),
        )
        line.tcp_of = lambda name: np.zeros(3)
        line.last_grasp_point = np.zeros(3)
        line.release_attach = Mock()
        line.jaw_angle = Mock(return_value=0.0)
        line.let_go = Mock()
        line.make_room = Mock(return_value=False)
        line.no_push = True

        def fake_stage1_step(obs_boxes, todo):
            self.assertFalse(line._lift_aborted)
            if "pile3" not in line.finished:
                # lift_to_carry에서 같이 들림 감지 -> abort_double_lift로 내려놓음.
                other_z0 = {b.id: float(b.center[2]) for b in line.cell.pile() if b.id != "pile2"}
                line._last_grasp_other_z0 = ("arm1", "pile2", other_z0)
                line.cell._boxes["pile3"] = make_box(m, "pile3", 0.0, 45.0, 75.0)
                with patch.object(m.Stage1Planning, "lift_to_carry", Mock(), create=True):
                    line.lift_to_carry(arm, 40.0, "pile2", np.eye(4))
                line.cell._boxes["pile3"] = make_box(m, "pile3", 0.0, 45.0, 60.0)
                self.assertTrue(line._lift_aborted)
                self.assertIsNone(line._last_grasp_other_z0)
                return "double_lift_stop"
            if "pile1" not in line.finished:
                # pile3을 치운 뒤에도 놓을 자리가 없으면 줄 선 상자(pile1)부터 먼저 처리하게 no_room을 돌려준다.
                return "no_room"
            line.cell._boxes["pile2"] = make_box(m, "pile2", 0.0, 0.0, 20.0)
            return "picked"

        line.stage1_step = fake_stage1_step
        with patch.object(m, "args", SimpleNamespace(boxes=10)), \
                patch.object(m, "save", Mock()), \
                patch.object(m, "log", Mock()):
            line.run_line()

        self.assertFalse(line.stats["stage1_stopped"])
        self.assertFalse(line._lift_aborted)
        self.assertEqual(line.stats["double_picks"], 1)
        self.assertEqual(line.stats["guarded_lifts"], 1)
        self.assertEqual(line.human_removed_boxes, ["pile3"])
        self.assertEqual(line.judged_ids, ["pile1", "pile2", "pile0"])


if __name__ == "__main__":
    unittest.main()
