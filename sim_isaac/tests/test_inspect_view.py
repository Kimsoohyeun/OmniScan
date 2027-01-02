"""검사 카메라의 영상 비교와 격리 후 재확인 흐름을 Isaac 없이 시험한다."""

import math
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from sim_isaac.inspect_view import BLOCKED_AREA, inspect_blockage
from test_reference_photos import load_flow_line


def empty_view():
    light = np.linspace(145, 185, 320, dtype=np.uint8)
    return np.tile(light[None, :, None], (240, 1, 3))


def covered_view():
    rgb = empty_view()
    cv2.fillConvexPoly(rgb, np.array([[0, 0], [262, 0], [161, 145], [50, 62]]), (30, 119, 67))
    cv2.fillConvexPoly(rgb, np.array([[285, 0], [319, 0], [319, 239], [164, 153]]), (99, 68, 144))
    return rgb


class InspectViewTests(unittest.TestCase):
    def test_same_empty_frame(self):
        bg = empty_view()
        self.assertEqual(inspect_blockage(bg, bg.copy()), 0.0)

    def test_global_lighting_and_local_shadow(self):
        bg = empty_view()
        current = bg - 24
        current[40:165, 50:190] -= 29
        self.assertLess(inspect_blockage(bg, current), BLOCKED_AREA)

    def test_small_random_noise(self):
        bg = empty_view()
        rng = np.random.default_rng(20261223)
        current = np.clip(bg.astype(float) + rng.normal(0, 4, bg.shape), 0, 255).astype(np.uint8)
        self.assertLess(inspect_blockage(bg, current), BLOCKED_AREA)

    def test_boxes_cover_most_of_the_view(self):
        self.assertGreater(inspect_blockage(empty_view(), covered_view()), 0.25)

    def test_small_piece_at_the_edge(self):
        bg = empty_view()
        current = bg.copy()
        current[98:118, :12] = (34, 109, 95)
        self.assertLess(inspect_blockage(bg, current), BLOCKED_AREA)

    def test_achromatic_box_with_strong_contrast(self):
        bg = empty_view()
        current = bg.copy()
        current[60:150, 70:250] = 80
        self.assertGreater(inspect_blockage(bg, current), 0.15)


class InspectViewFlowTests(unittest.TestCase):
    def setUp(self):
        self.module = module = load_flow_line()
        self.line = line = module.LineFlow.__new__(module.LineFlow)
        self.code = module.ean13(3)[0]
        self.bg, self.covered = empty_view(), covered_view()
        self.scan_box = module.Box("scan", 3, np.array([125., 0., 15.]), np.eye(3), (80, 40, 30))
        self.victim = module.Box("quarantined", 3, np.array([280., 30., -14.]), np.eye(3), (80, 40, 30))
        self.other = module.Box("in_process", 3, np.array([280., 32., -15.]), np.eye(3), (80, 40, 30))
        self.boxes = {b.id: b for b in (self.scan_box, self.victim, self.other)}
        self.current = self.bg

        def driver():
            arm = SimpleNamespace(park_q=np.zeros(5), target=np.zeros(6),
                                  kin=SimpleNamespace(solve_down=Mock(return_value=True)))

            def park():
                arm.target[:-1] = arm.park_q
                line.cell.ticks += 60

            def gripper(angle, seconds):
                arm.target[-1] = angle
                line.cell.ticks += round(seconds * 60)

            arm.target[-1] = math.radians(module.PARK_GRIPPER_DEG)
            arm.park = Mock(side_effect=park)
            arm.gripper = Mock(side_effect=gripper)
            return arm

        self.arm = driver()
        line.cell = SimpleNamespace(
            arms={"arm2": self.arm, "arm1": driver()}, ticks=0,
            camera_model=Mock(return_value={"eye": np.array([280., 30., -45.]), "look": np.array([0., 0., 1.]),
                                            "up": [0, 1, 0], "hfov": 66, "res": (320, 240)}),
            meta={"scan": {"size": self.scan_box.size, "product": 3, "barcode": "top"}},
            box=self.boxes.__getitem__, pile=lambda: [self.scan_box],
            confirm=Mock(return_value=module.Verdict(module.Check.YES, "시험 확인")),
            shoot=Mock(side_effect=lambda *a, **kw: {"rgb": self.current}),
        )

        def wait(seconds):
            line.cell.ticks += round(seconds * 60)

        def put_away(name):
            self.boxes[name].center[1] = 330
            self.current = self.bg

        line.cell.wait, line.cell.put_away = Mock(side_effect=wait), Mock(side_effect=put_away)
        line.cell.ask_person = lambda name, why: line.cell.put_away(name)
        line.cfg = {"cameras": {"inspect": {}}, "isolation": {"trays": [{"name": "item_damage", "xy": (262, 115)}]},
                    "turntable": {"center_xy": [0, 0]}}
        line._inspect_empty, line._inspect_dirty, line._inspect_blocked = self.bg, False, False
        line.stats = dict.fromkeys(("inspect_checks", "inspect_blocked", "inspect_cleared", "inspect_check_s",
                                    "inspect_shots", "inspect_boxes", "inspect_s", "one_grip_to_tray", "dropped"), 0)
        line.db, line.registered_inspect = {self.code: 3}, {}
        line.finished, line._inspect_attempted, line.tray_box = set(), set(), {}
        line.box_pick_fails, line.human_removed_boxes, line.human_remove = {}, [], False
        line.seen_flats = None
        line.wrist_color_mode, line.depth = "mono", 20
        line.z0, line.scan_xy = 0, (125, 0)
        line._inspect_capture_s = None
        line.aside = lambda *_: nullcontext()
        line.grip_offset, line.held_dims = Mock(return_value=0), Mock(return_value=self.scan_box.size)
        line.reachable = Mock(return_value=[SimpleNamespace(finger_yaw=0)])
        line.grasp_box = Mock(return_value=np.eye(4))
        line.lift_to_carry, line.place, line.outcome = Mock(), Mock(), Mock()
        line._place_held_at_scan = Mock()
        line.check_hold = Mock(return_value=0)
        line.release_attach, line.jaw_angle = Mock(), Mock(return_value=0.0)
        line.reinducted, line.first_pass_reads, line.final_barcode_reads = {}, {}, {}
        line.handling_cards_enabled, line.harvester = False, None
        line.check_flats_damage = Mock(side_effect=AssertionError("가려진 카메라 영상으로 판정"))

        def capture_faces(*args, **kwargs):
            line.last_show_code_face = None
            return None, [{"face": "bottom", "result": "못 읽음"}], False, np.eye(4)

        line.show_faces = Mock(side_effect=capture_faces)

    def show(self, **kwargs):
        return self.line.show_at_inspect("scan", known_code=self.code, **kwargs)

    def isolate(self):
        self.line.isolate(self.victim.id, "item_damage")

    def test_checks_once_after_isolation_and_parks_first(self):
        self.show()
        self.line.cell.shoot.assert_not_called()
        self.isolate()
        self.line.cell.shoot.assert_not_called()
        self.arm.target[0] = 0.5
        before = self.line.cell.shoot.side_effect

        def assert_parked(*args, **kwargs):
            np.testing.assert_array_equal(self.arm.target[:-1], self.arm.park_q)
            return before(*args, **kwargs)

        self.line.cell.shoot.side_effect = assert_parked
        self.show()
        self.show()
        self.line.cell.shoot.assert_called_once_with("inspect", subframes=24)
        self.assertEqual(self.line.stats["inspect_checks"], 1)
        self.assertEqual(self.line.stats["inspect_check_s"], 1.2)

    def test_direct_tray_placement_triggers_a_check(self):
        self.line._place_held_to_tray(self.victim.id, np.eye(4), "item_damage", {"result": "item_damage"})
        self.show()
        self.assertEqual(self.line.stats["inspect_checks"], 1)

    def test_drop_triggers_a_check_after_existing_cleanup(self):
        self.line.dropped(self.victim.id, "이동")
        self.line.cell.put_away.assert_called_once_with(self.victim.id)
        self.show()
        self.assertEqual(self.line.stats["inspect_checks"], 1)
        self.assertEqual(self.line.stats["inspect_check_s"], 0.5)

    def test_no_camera_does_not_take_a_frame(self):
        self.line.cfg["cameras"] = {}
        self.isolate()
        self.assertEqual(self.show(), (None, None, [], False))
        self.line.cell.shoot.assert_not_called()

    def test_blocked_view_is_held_without_inspection_or_human_removal(self):
        self.isolate()
        self.current = self.covered
        self.line.seen_flats = ("scan", [("top", "up", self.bg, True)])
        with patch.object(self.module, "resolve_color_appearance") as resolve, patch.object(self.module, "log") as log:
            code, _, shown, dropped, held = self.show(keep_held=True)
            verdict, _ = self.line._evaluate_and_record("scan", self.code, (None, None), shown, "")
        self.assertEqual((code, dropped, held), (None, False, None))
        self.assertEqual(verdict, {"result": "hold", "product": 3, "reason": "inspect_blocked"})
        self.assertIn("검사 카메라 가려짐으로 보류", log.call_args.args[1])
        self.line.show_faces.assert_not_called()
        self.line.cell.put_away.assert_not_called()
        self.line.check_flats_damage.assert_not_called()
        resolve.assert_not_called()
        self.show()
        self.assertEqual(self.line.stats["inspect_blocked"], 1)
        self.assertEqual(self.line.stats["inspect_checks"], 2)
        self.current = self.bg  # 옵션과 관계없이 누가 치웠으면 다음 상자부터 다시 쓴다
        self.show()
        self.line.show_faces.assert_called_once()

    def test_human_removes_only_completed_box_then_inspection_resumes(self):
        self.isolate()
        self.current = self.covered
        self.line.human_remove = True
        self.show()
        self.line.cell.put_away.assert_called_once_with(self.victim.id)
        self.line.show_faces.assert_called_once()
        self.assertEqual(self.line.stats["inspect_checks"], 2)
        self.assertEqual(self.line.stats["inspect_blocked"], 1)
        self.assertEqual(self.line.stats["inspect_cleared"], 1)
        self.assertEqual(self.line.stats["inspect_cleared_boxes"], [self.victim.id])
        self.line.outcome.assert_not_called()  # 앞서 내린 item_damage 판정을 덮지 않는다
        self.assertEqual(self.line.human_removed_boxes, [])
        self.assertEqual(self.line.stats["inspect_check_s"], 0.3)

    def test_still_blocked_after_removal_skips_inspection(self):
        self.isolate()
        self.current = self.covered
        self.line.human_remove = True
        self.line.cell.put_away.side_effect = None
        _, _, shown, _ = self.show()
        self.assertEqual(shown[0].get("reason"), "inspect_blocked")
        self.line.show_faces.assert_not_called()
        self.line.cell.put_away.assert_called_once_with(self.victim.id)
        self.assertEqual(self.line.stats["inspect_cleared"], 0)

    def test_blockage_sends_both_stage2_paths_to_existing_hold_flow(self):
        line = self.line
        self.isolate()
        self.current = self.covered
        line.stats["scanned"] = 0
        line.ref_flats, line.tracked = {}, {}
        line.riser, line.code_on_top = [(125, 150)], True
        line.gallery = line.top_guesser = line.features = line._box_top_feature = None
        line.table_job, line._place_held_to_turntable = None, Mock()
        line.film = lambda *args: nullcontext()
        line.find_barcode = Mock(return_value=(self.code, None, []))
        line.check_flats_damage = Mock(return_value=(0.0, [], None, False))
        line._finish_normal_on_belt, line.stage3 = Mock(), Mock()

        for one_grip in (False, True):
            with self.subTest(one_grip=one_grip):
                line.one_grip = one_grip
                line.stage3.reset_mock()
                line.judge_at_scan(self.scan_box.id)
                line.stage3.assert_called_once_with(
                    self.scan_box.id, {"result": "hold", "product": 3, "reason": "inspect_blocked"}, None, [],
                )
        line._finish_normal_on_belt.assert_not_called()
        line.show_faces.assert_not_called()

    def test_startup_saves_reference_even_when_db_is_cached(self):
        self.line.cfg["belt"] = {}
        self.line.baseline = self.line.stage1_only = False
        self.line.push_lookahead = 0
        self.line.cell.has_camera = lambda name: name in ("inspect", "overview")
        calls = []
        self.line.setup_db = Mock(side_effect=lambda: calls.append("DB 캐시"))
        self.line.empty_turntable = Mock()
        self.line.film = lambda *args: nullcontext()
        self.line.run_line = Mock(side_effect=lambda: calls.append("공정"))
        self.line.finish_run = Mock()
        self.line.cell.shoot.side_effect = lambda cam, **_: (calls.append(cam) or {"rgb": self.bg})
        with patch.object(self.module, "save") as save, patch.object(self.module.extra, "only", None):
            self.line.run()
        self.assertEqual(calls, ["top", "overview", "DB 캐시", "inspect", "공정"])
        self.assertEqual(save.call_args.args[0], "inspect_empty.png")
        self.assertIs(self.line._inspect_empty, self.bg)
