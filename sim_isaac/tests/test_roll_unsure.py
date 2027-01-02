"""넘어갔는지 확인하지 못한 굴림을 성공으로 적지 않고 바코드로 가리는지 팔 모델 없이 검증한다."""

import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sim_isaac import flow_line
from cell_logic import Box
from cell_port import Ask, Check, Unconfirmed, Verdict
from sim_isaac.stage2_logic import UNSURE_ROLL_LIMIT, run_find_barcode
from sim_isaac.tests.test_stage2_handling_flow import FakeHandlingStage2Ops, _rot_x


class UnsureOps(FakeHandlingStage2Ops):
    """굴릴 때마다 '모름'으로 답하고, 면 이름은 늘 처음과 같게 알려 주는 셀. rolls_over: 실제로 넘어갔는가."""

    def __init__(self, barcode_face, rolls_over, **kw):
        super().__init__(barcode_face=barcode_face, **kw)
        self.rolls_over = list(rolls_over)
        self.named = self._box

    def box(self, name):
        return self.named

    placed_pose = lambda self: self.named  # noqa: E731

    def turn_around(self, name):
        super().turn_around(name)
        self.named = self._box
        return True

    def roll_up(self, name, far):
        self.roll_calls += 1
        self.events.append(("roll_up", name, far))
        if self.rolls_over.pop(0) if self.rolls_over else False:
            b = self._box
            self._box = Box(b.id, b.product, b.center, _rot_x(-90.0) @ b.rot, b.size, b.barcode)
        return None


class ReadAfterUnsureRollTests(unittest.TestCase):
    def test_code_seen_on_top_after_the_roll_is_used(self):
        ops = UnsureOps("side2", [True])  # 먼 쪽 면의 바코드를 읽고 그 면을 올린다
        code, _, shown, on_top = run_find_barcode(ops, "pile0")
        self.assertEqual((code, on_top, ops.roll_calls), (ops.code, True, 1))
        self.assertEqual(shown[-1]["face"], "-")  # 어느 면인지 모른다고 남긴다

    def test_known_code_is_kept_but_not_called_on_top(self):
        ops = UnsureOps("side2", [False])
        code, _, _, on_top = run_find_barcode(ops, "pile0")
        self.assertEqual((code, on_top, ops.roll_calls), (ops.code, False, 1))

    def test_bottom_code_is_read_from_the_far_side_even_with_stale_face_names(self):
        ops = UnsureOps("bottom", [True, True])
        code, _, _, on_top = run_find_barcode(ops, "pile0")
        self.assertEqual((code, on_top, ops.roll_calls), (ops.code, True, 2))

    def test_unreadable_box_stops_after_the_limit(self):
        for rolls_over in ([], [True] * 9):
            with self.subTest(rolls_over=bool(rolls_over)):
                ops = UnsureOps("front", rolls_over)
                code, _, _, on_top = run_find_barcode(ops, "pile0")
                self.assertEqual((code, on_top, ops.roll_calls), (None, False, UNSURE_ROLL_LIMIT))


class RollUpTests(unittest.TestCase):
    def setUp(self):
        line = self.line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        self.lying = Box("pile0", 0, np.array([125.0, 0.0, 80.0]), np.eye(3), (80.0, 40.0, 40.0), "none")
        arm = SimpleNamespace(name="arm2", kin=SimpleNamespace(solve_down=lambda *a: np.zeros(5)))
        self.answers = {Ask.PLACED: Verdict(Check.YES, "놓임")}
        line.cell = SimpleNamespace(has_camera=lambda name: False, arms={"arm2": arm}, box=lambda n: self.lying, pile=lambda: [self.lying], wait=lambda s: None,
                                    confirm=lambda ask, name, *, arm=None: self.answers[ask])
        line.cfg, line.scan_xy, line.depth, line.z0 = {}, np.array([125.0, 0.0]), 18.0, 60.0
        line.stats = {"rolls": 0, "roll_fails": 0, "roll_unsure": 0}
        line.handling_cards_enabled, line._box_rolls = True, []
        line.film = lambda *a, **k: contextlib.nullcontext()
        for name, value in dict(grip_offset=np.eye(4), plate_y=-130.0, plate_z=60.0, reachable=[SimpleNamespace(finger_yaw=0.0)],
                                release_tcp=np.eye(4), grasp_box=np.eye(4), lift_to_carry=None, place=None, roll_depth=20.0,
                                roll_limit=60.0, roll=None, recenter=None).items():
            setattr(line, name, Mock(return_value=value))
        patcher = patch.object(flow_line, "log")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_seen_but_undecided_roll_is_counted_apart(self):
        self.answers[Ask.ROLLED] = Verdict(Check.UNKNOWN, "두 치수가 같음", pose=self.lying)
        self.assertIsNone(self.line.roll_up("pile0", "side2"))
        self.line.recenter.assert_called_once()
        self.assertEqual(self.line.stats, {"rolls": 1, "roll_fails": 0, "roll_unsure": 1})
        self.assertEqual(self.line._box_rolls, [])  # 취급 카드에 성공도 실패도 적지 않는다

    def test_unseen_box_calls_a_person(self):
        self.answers[Ask.ROLLED] = Verdict(Check.UNKNOWN, "보이지 않음")
        with self.assertRaises(Unconfirmed):
            self.line.roll_up("pile0", "side2")
        self.line.recenter.assert_not_called()

    def test_ambiguous_half_turn_does_not_interrupt_barcode_search(self):
        self.line.cell.observes_face_ids = False
        self.assertFalse(self.line.turn_around("pile0"))
        self.line.recenter.assert_not_called()

    def test_no_path_to_the_plate_leaves_the_box_for_other_cameras(self):
        self.line.cell.observes_face_ids = False
        self.line.reachable.return_value = []
        self.assertFalse(self.line.roll_up("pile0", "side2"))
        self.line.grasp_box.assert_not_called()
        self.assertIs(self.line._last_scan_placement, self.lying)

    def test_unnamed_faces_do_not_force_barcode_refs_on_earlier_top_shots(self):
        line = self.line
        line.cell.observes_face_ids = False
        line.cfg = {"cameras": {"wrist": {"color_mode": "mono"}}}
        plain = np.full((60, 60, 3), 180, np.uint8)
        barcode = plain.copy()
        barcode[15:45, 10:50] = 20
        line.ref_flats = {
            (0, "up", (60, 60), False): [plain],
            (0, "up", (60, 60), True): [barcode],
        }
        flats = [("top", "up", plain, False), ("top", "up", barcode, True)]
        _, _, _, damaged = line.check_flats_damage("pile0", 0, flats, save_imgs=False)
        self.assertFalse(damaged)

    def test_unnamed_faces_recheck_far_face_after_roll(self):
        line = self.line
        line.cell.observes_face_ids = False
        line.db = {"2000000000015": 1}
        line.ref_flats = {(1, "side", (40, 40), False): [np.zeros((40, 40, 3), np.uint8)]}
        line.seen_flats = ("pile0", [("side", "side", np.zeros((40, 40, 3), np.uint8), False)])
        line._pose_seen_faces = {"top"}  # 굴림 뒤 현재 자세에서는 아직 먼 쪽 면을 찍지 않았다.
        line.wrist_read = Mock(return_value=(None, None, "side"))
        line.inspect_far("pile0", "2000000000015")
        line.wrist_read.assert_called_once_with("pile0", "far")


if __name__ == "__main__":
    unittest.main()
