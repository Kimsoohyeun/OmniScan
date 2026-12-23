"""검사 카메라로 신상품을 등록하고 다시 판정하는 흐름을 Isaac 없이 시험한다."""

import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from test_reference_photos import load_flow_line


class RegisterInspectPhotosTests(unittest.TestCase):
    def setUp(self):
        self.module = module = load_flow_line()
        from sim_isaac.cell_logic import Gallery

        self.size = (80, 40, 30)
        self.code = module.ean13(3)[0]
        self.flat = np.full((160, 160, 3), [140, 20, 65], dtype=np.uint8)
        self.taken = []
        self.box = module.Box("original", 3, np.zeros(3), np.eye(3), self.size)
        self.line = line = module.LineFlow.__new__(module.LineFlow)
        line._inspect_dirty = line._inspect_blocked = False
        arm = SimpleNamespace(kin=SimpleNamespace(solve_down=Mock(return_value=True)), park=Mock())
        line.cell = SimpleNamespace(
            meta={name: {"product": 3, "size": self.size, "barcode": "top"} for name in ("original", "later")},
            arms={"arm2": arm}, jobs=[], ticks=0, box=lambda name: self.box, pile=lambda: [self.box],
        )
        line.cfg = {"cameras": {"inspect": {}}, "turntable": {"center_xy": (200, 0)}}
        line.stats = dict.fromkeys(
            ("scanned", "inspect_shots", "inspect_boxes", "inspect_s", "end_reads", "picks", "table_wait_s",
             "register_inspect_boxes", "register_inspect_shots", "register_inspect_s", "damage_checked", "damage_faces"), 0,
        )
        line.db, line.registered, line.registered_inspect, line.ref_flats = {}, {}, {}, {}
        line.tracked, line.reinducted, line.first_pass_reads, line.final_barcode_reads = {}, {}, {}, {}
        line.gallery = Gallery()
        line.features = lambda img, mask: img[mask].mean(axis=0)
        line.top_guesser = line.harvester = line.table_job = None
        line.handling_cards_enabled = line.one_grip = line.code_on_top = False
        line.wrist_color_mode = "mono"
        line.scan_xy, line.z0, line.riser = (0, 0), 0, [(0, 0)]
        line.grip_offset, line.held_dims = Mock(return_value=0), Mock(return_value=self.size)
        line.reachable = Mock(return_value=[SimpleNamespace(finger_yaw=0)])
        line.grasp_box = Mock(return_value=np.eye(4))
        line.film = lambda *args: nullcontext()
        line._place_held_at_scan = Mock()
        line._place_held_to_turntable = Mock()
        line._finish_normal_on_belt = Mock()
        line.stage3, line.dropped, line.outcome, line.reinduct = Mock(), Mock(), Mock(), Mock()
        line.check_hold = Mock(return_value=0)
        line.check_flats_damage = Mock(return_value=(0.0, [], None, False))
        line.isolate, line._inspect_capture_s = Mock(), None

    def scan(self, name, *, inspection_code_face=None, fail_capture=False, drop=False):
        line = self.line
        self.taken.clear()

        def find_barcode(name, **kwargs):
            line.seen_flats = (name, [("top", "up", self.flat[48:-48, 48:-48], inspection_code_face is None)])
            return (self.code if inspection_code_face is None else None), None, []

        def show_faces(name, grip, *, only_faces, stop_on_code, should_stop, preferred_faces, allow_capture_failure):
            line.cell.ticks += 60
            shown = []
            found = line.last_show_code_face = None
            for face in sorted(only_faces, key=lambda face: face not in preferred_faces):
                if drop:
                    return None, [{"face": face, "result": "떨어뜨림"}], True, grip
                if fail_capture:
                    self.assertTrue(allow_capture_failure)
                    shown.append({"face": face, "result": "촬영 실패"})
                    continue
                self.taken.append(face)
                code = self.code if face == inspection_code_face else None
                if code and found is None:
                    found, line.last_show_code_face = code, face
                line.on_inspect_flat(name, face, self.flat)
                shown.append({"face": face, "result": code or "못 읽음"})
                if should_stop(face, code, self.flat):
                    break
            return found, shown, False, grip

        line.find_barcode, line.show_faces = find_barcode, show_faces
        line.judge_at_scan(name)

    def finish_table(self, verdict, flats, *, readable=True):
        line = self.line
        view = {"angle": 0, "code": self.code if readable else None, "bbox": [0, 0, 2, 2], "iou": 0.98, "iou_depth": 0.99,
                "rgb": self.flat, "mask": np.ones(self.flat.shape[:2], bool)}
        job = SimpleNamespace(
            name="original", verdict=verdict, views=[view], movie=None, seconds=1, waited=0,
            picks0=0, scanned0=1, feature=None, flats=flats, inspect_s=line._inspect_capture_s,
        )
        line.cell.jobs.append(job)
        line.table_job = job
        with TemporaryDirectory() as root, patch.object(self.module.flow, "OUT", Path(root), create=True):
            (Path(root) / "stage3" / job.name).mkdir(parents=True)
            with patch.object(self.module, "log") as log:
                line.finish_table()
                self.table_label = json.loads((Path(root) / "stage3" / job.name / "label.json").read_text(encoding="utf-8"))
        return log

    def test_unreadable_known_product_checks_damage_outside_label(self):
        from box_model import _draw_face

        line = self.line
        line.db[self.code] = 3
        line.check_flats_damage = self.module.LineFlow.check_flats_damage.__get__(line)
        ref, blank = (cv2.resize(np.asarray(_draw_face(3, 80, 40, with_bar)), (640, 320), interpolation=cv2.INTER_AREA)
                      for with_bar in (True, False))
        line.ref_flats[(3, "up", ref.shape[:2], True)] = [ref]
        covered = ref.copy()
        yy, xx = np.nonzero(np.any(ref != blank, axis=2))
        covered[yy.min():yy.max() + 1, xx.min():xx.max() + 1] = (135, 140, 150)
        damaged = covered.copy()
        damaged[24:80, 24:130] = (24, 35, 41)
        verdict = {"result": "barcode_damage", "product": 3}
        for flat, expected in ((blank, "barcode_damage"), (covered, "barcode_damage"),
                               (damaged[::-1, ::-1], "item_damage")):
            with self.subTest(expected=expected), patch.object(self.module, "save"):
                line.isolate.reset_mock()
                self.finish_table(verdict, [("top", "up", flat, False)], readable=False)
                line.isolate.assert_called_once_with("original", expected)
                self.assertEqual(line.outcome.call_args.args[1], expected)
                self.assertEqual(self.table_label["result"], expected)
        self.assertEqual(line.stats["damage_faces"], 3)
        self.assertEqual(verdict["result"], "barcode_damage")

        line.ref_flats.clear()
        line.isolate.reset_mock()
        self.finish_table(verdict, [("top", "up", damaged, False)], readable=False)
        line.isolate.assert_called_once_with("original", "barcode_damage")

    def test_table_damage_check_respects_barcode_reads_and_hold(self):
        line = self.line
        line.db[self.code] = 3
        verdict = {"result": "barcode_damage", "product": 3}
        self.finish_table(verdict, [], readable=True)
        line.check_flats_damage.assert_called_once_with("original", 3, [])
        line.reinduct.assert_called_once()
        line.isolate.assert_not_called()
        for kind, reason in (("hold", None), ("hold", "inspect_blocked"), ("barcode_damage", "inspect_blocked")):
            with self.subTest(kind=kind, reason=reason):
                line.check_flats_damage.reset_mock()
                line.isolate.reset_mock()
                self.finish_table({"result": kind, "product": 3, "reason": reason}, [], readable=False)
                line.check_flats_damage.assert_not_called()
                line.isolate.assert_called_once_with("original", kind)

    def test_known_new_barcode_takes_every_unseen_face_and_moves_held(self):
        self.line.one_grip = True
        self.scan("original")
        self.assert_held_registration()

    def test_first_barcode_on_end_takes_remaining_faces_and_moves_held(self):
        self.line.one_grip = True
        self.scan("original", inspection_code_face="front")
        self.assert_held_registration()

    def assert_held_registration(self):
        self.assertEqual(self.taken, ["bottom", "front", "back"])
        self.line._place_held_at_scan.assert_not_called()
        self.line.stage3.assert_not_called()
        name, _, verdict, _, flats = self.line._place_held_to_turntable.call_args.args
        self.assertEqual((name, verdict["result"]), ("original", "new_product"))
        self.assertEqual([face for face, view, _, _ in flats if view == "inspect"], self.taken)

    def test_end_barcode_registration_and_same_product_rechecks(self):
        line = self.line
        self.scan("original", inspection_code_face="front")
        self.assertEqual(self.taken, ["bottom", "front", "back"])
        _, verdict, _, flats = line.stage3.call_args.args
        self.assertEqual(verdict["result"], "new_product")
        self.finish_table(verdict, flats)
        product = line.db[self.code]
        self.assertEqual(line.registered_inspect[product], ("original", {"bottom", "front", "back"}))
        self.assertEqual(len(line.gallery.features), 16)
        self.assertEqual(len(line.ref_flats[(product, "inspect", (64, 64), True)]), 1)
        self.assertEqual(len(line.ref_flats[(product, "inspect", (64, 64), False)]), 2)
        self.assertEqual(line.stats["register_inspect_boxes"], 1)
        self.assertEqual(line.stats["register_inspect_shots"], 3)
        self.assertEqual(line.stats["register_inspect_s"], 1.0)
        line.stage3.reset_mock()
        line.reinducted["original"] = 1
        self.scan("original", inspection_code_face="front")
        self.assertEqual(len(self.taken), 1)
        line._finish_normal_on_belt.assert_called_once_with("original")
        line._finish_normal_on_belt.reset_mock()
        self.scan("later")
        self.assertEqual(self.taken, ["bottom", "front", "back"])
        line._finish_normal_on_belt.assert_called_once_with("later")
        line.stage3.assert_not_called()

    def test_hold_gains_inspect_appearance_when_turntable_reads_new_barcode(self):
        self.scan("original", inspection_code_face="side")
        _, verdict, _, flats = self.line.stage3.call_args.args
        self.assertEqual(verdict["result"], "hold")
        self.finish_table(verdict, flats)
        self.assertEqual(len(self.line.gallery.features), 16)
        self.assertEqual(self.line.ref_flats, {})
        self.scan("later")
        self.assertEqual(self.taken, ["bottom", "front", "back"])
        self.line._finish_normal_on_belt.assert_called_once_with("later")

    def test_capture_failure_registers_from_turntable_only(self):
        self.scan("original", fail_capture=True)
        self.assert_turntable_only_registration()
        self.line.stage3.reset_mock()
        self.scan("later")
        self.assertEqual(self.taken, ["bottom", "front", "back"])
        # 턴테이블 사진과 검사 카메라 사진은 비교할 수 없으니 파손이 아니라 보류로 남긴다
        verdict = self.line.stage3.call_args.args[1]
        self.assertEqual((verdict["result"], verdict["reason"]), ("hold", "appearance_unavailable"))

    def test_grasp_failure_registers_from_turntable_only(self):
        self.line.one_grip = True
        self.line.grasp_box.return_value = None
        self.scan("original")
        self.assert_turntable_only_registration()

    def assert_turntable_only_registration(self):
        _, verdict, _, flats = self.line.stage3.call_args.args
        self.assertEqual(verdict["result"], "new_product")
        log = self.finish_table(verdict, flats)
        self.assertEqual(len(self.line.gallery.features), 1)
        self.assertEqual(self.line.stats["register_inspect_boxes"], 1)
        self.assertEqual(self.line.stats["register_inspect_shots"], 0)
        self.assertTrue(any("턴테이블 사진만으로" in call.args[1] for call in log.call_args_list))

    def test_inspect_drop_uses_existing_drop_path(self):
        self.line.one_grip = True
        self.scan("original", drop=True)
        self.line.dropped.assert_called_once_with("original", "검사 카메라에 면 보여 주기")
        self.line._place_held_to_turntable.assert_not_called()
        self.line.stage3.assert_not_called()
        self.assertIsNone(self.line.seen_flats)

    def test_color_wrist_new_product_keeps_table_only_path(self):
        self.line.wrist_color_mode = "color"
        self.scan("original")
        self.line.grasp_box.assert_not_called()
        _, verdict, _, flats = self.line.stage3.call_args.args
        self.finish_table(verdict, flats)
        self.assertEqual(self.line.stats["register_inspect_boxes"], 0)
        self.assertEqual(self.line.registered_inspect, {})


if __name__ == "__main__":
    unittest.main()
