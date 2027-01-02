"""격리 트레이가 차 있을 때 사람이 비우는 동작과 집계를 Isaac 없이 시험한다."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import trial_batch  # noqa: E402
import trials  # noqa: E402
from test_inspect_view import covered_view, empty_view  # noqa: E402
from test_reference_photos import load_flow_line  # noqa: E402


class TrayEmptyFlowTests(unittest.TestCase):
    def setUp(self):
        self.module = module = load_flow_line()
        self.line = line = module.LineFlow.__new__(module.LineFlow)
        self.bg, self.covered = empty_view(), covered_view()
        self.current = self.bg
        self.events: list[tuple] = []
        self.boxes = {
            f"pile{i}": module.Box(f"pile{i}", i, np.array([0.0, 170.0, 20.0]), np.eye(3), (80, 40, 30))
            for i in range(4)
        }
        # 검사 카메라 앞 위치(inspect_cleared 테스트용)
        self.boxes["pile0"].center = np.array([280.0, 30.0, -14.0])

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

        def put_away(name):
            self.events.append(("put_away", name))
            self.boxes[name].center = np.array([300.0, 330.0, 20.0])
            self.current = self.bg

        def wait(seconds):
            self.events.append(("wait", seconds))
            line.cell.ticks += round(seconds * 60)

        line.cell = SimpleNamespace(
            has_camera=lambda name: False,
            arms={"arm1": driver(), "arm2": driver()},
            ticks=0,
            box=self.boxes.__getitem__,
            confirm=Mock(return_value=self.module.Verdict(self.module.Check.YES, "시험 확인")),
            pile=lambda: [],
            camera_model=Mock(return_value={
                "eye": np.array([280.0, 30.0, -45.0]), "look": np.array([0.0, 0.0, 1.0]),
                "up": [0, 1, 0], "hfov": 66, "res": (320, 240),
            }),
            shoot=Mock(side_effect=lambda *a, **kw: {"rgb": self.current}),
            put_away=Mock(side_effect=put_away),
            wait=Mock(side_effect=wait),
        )
        line.cell.ask_person = lambda name, why: line.cell.put_away(name)
        line.cfg = {
            "cameras": {"inspect": {}},
            "isolation": {
                "trays": [
                    {"name": "new_product", "xy": (-262, 115)},
                    {"name": "item_damage", "xy": (262, 115)},
                    {"name": "barcode_damage", "xy": (262, 182)},
                ],
            },
            "turntable": {"center_xy": [0, 170]},
        }
        line.finished = set()
        line.buffered = []
        line.tray_box = {}
        line.human_remove = False
        line.human_removed_boxes = []
        line.outcomes = []
        line._inspect_empty = self.bg
        line._inspect_dirty = False
        line._inspect_blocked = False
        line.stats = {
            "dropped": 0,
            "human_removed": 0,
            "human_removed_boxes": [],
            "tray_emptied": 0,
            "tray_emptied_boxes": [],
            "one_grip_to_tray": 0,
            "inspect_checks": 0,
            "inspect_blocked": 0,
            "inspect_cleared": 0,
            "inspect_check_s": 0.0,
        }
        line.depth = 20
        line.z0 = 0
        line.aside = lambda *_: nullcontext()
        line.grasp_box = Mock(side_effect=lambda arm, name, *a, **kw: (self.events.append(("grasp", name)) or np.eye(4)))
        line.lift_to_carry = Mock(side_effect=lambda arm, z, name, *a: self.events.append(("lift", name)))
        line.place = Mock(side_effect=lambda arm, name, *a, **kw: self.events.append(("place", name)))
        line.move_box = Mock(side_effect=lambda arm_name, name, xy, **kw: self.events.append(("move_box", name, tuple(xy))))
        line.check_hold = Mock(return_value=0)
        line.release_attach = Mock()
        line.jaw_angle = Mock(return_value=0.0)
        line.outcome = Mock(side_effect=lambda name, res, note="": line.outcomes.append({"box": name, "result": res, "note": note}))
        line.pile_left = Mock(return_value=True)
        line.belt_boxes = Mock(return_value=[])
        line.free_slot = Mock(return_value=None)

    def test_second_box_empties_first_only_before_grasp_without_human_remove_flag(self):
        with patch.object(self.module, "log") as mock_log:
            self.line.isolate("pile0", "item_damage")
            self.line.outcome("pile0", "item_damage", "item_damage 트레이로 격리")
            self.line.cell.put_away.assert_not_called()
            self.assertEqual(self.line.stats["tray_emptied"], 0)
            self.assertEqual(self.line.tray_box["item_damage"], "pile0")

            # 다른 트레이(barcode_damage)로 갈 때는 item_damage 트레이를 비우지 않는다
            self.line.isolate("pile1", "barcode_damage")
            self.line.cell.put_away.assert_not_called()
            self.assertEqual(self.line.stats["tray_emptied"], 0)

            # 두 번째 상자가 item_damage에 올 때 첫 상자(pile0)만 집기 전에 비운다 (--human-remove=False)
            self.events.clear()
            self.line.isolate("pile2", "item_damage")

        self.line.cell.put_away.assert_called_once_with("pile0")
        self.assertEqual(self.events[:4], [("put_away", "pile0"), ("wait", 0.3), ("grasp", "pile2"), ("lift", "pile2")])
        self.assertEqual(self.line.tray_box["item_damage"], "pile2")
        self.assertEqual(self.line.tray_box["barcode_damage"], "pile1")
        self.assertEqual(self.line.stats["tray_emptied"], 1)
        self.assertEqual(self.line.stats["tray_emptied_boxes"], ["pile0"])
        self.assertEqual(self.line.stats["human_removed"], 0)
        self.assertEqual(self.line.human_removed_boxes, [])
        self.assertEqual(self.line.outcomes, [{"box": "pile0", "result": "item_damage", "note": "item_damage 트레이로 격리"}])
        # 로그는 "사람 개입"이 아닌 "격리"로 남긴다
        tags = [c.args[0] for c in mock_log.call_args_list]
        self.assertNotIn("사람 개입", tags)
        self.assertTrue(any(c.args[0] == "격리" and c.kwargs.get("box") == "pile0" and c.kwargs.get("reason") == "tray_empty"
                            for c in mock_log.call_args_list))
        # Arm 2 격리 뒤 검사 카메라 가림 확인 플래그는 그대로 켜져 있어야 한다
        self.assertTrue(self.line._inspect_dirty)

    def test_hold_shares_barcode_damage_tray_and_empties_previous(self):
        self.line.isolate("pile0", "barcode_damage")
        self.line.isolate("pile1", "hold")
        self.line.cell.put_away.assert_called_once_with("pile0")
        self.assertEqual(self.line.stats["tray_emptied"], 1)
        self.assertEqual(self.line.stats["tray_emptied_boxes"], ["pile0"])
        self.assertEqual(self.line.tray_box["barcode_damage"], "pile1")

    def test_buffered_box_is_never_emptied_and_buffering_empties_finished_box(self):
        # 1) 신상품 트레이에 이미 격리가 끝난 상자(pile0)가 있을 때 잠시 둘 상자(pile1)가 오면 pile0을 비운다
        self.line.isolate("pile0", "new_product")
        self.line.reinduct("pile1", "등록한 신상품")
        self.line.cell.put_away.assert_called_once_with("pile0")
        self.assertEqual(self.line.stats["tray_emptied"], 1)
        self.assertEqual(self.line.stats["tray_emptied_boxes"], ["pile0"])
        self.assertEqual(self.line.buffered, [("pile1", "등록한 신상품")])
        self.assertNotIn("new_product", self.line.tray_box)

        # 2) 잠시 둔 상자(pile1)가 있는 상태에서 격리할 상자(pile2)가 와도 pile1은 절대 치우지 않는다
        self.line.cell.put_away.reset_mock()
        self.line.isolate("pile2", "new_product")
        self.line.cell.put_away.assert_not_called()
        self.assertEqual(self.line.buffered, [("pile1", "등록한 신상품")])
        self.assertEqual(self.line.stats["tray_emptied"], 1)
        self.assertEqual(self.line.tray_box["new_product"], "pile2")

        # 3) 다음 격리 상자(pile3)가 오면 격리한 pile2만 비우고 잠시 둔 pile1은 남긴다
        self.line.isolate("pile3", "new_product")
        self.line.cell.put_away.assert_called_once_with("pile2")
        self.assertEqual(self.line.stats["tray_emptied_boxes"], ["pile0", "pile2"])
        self.assertEqual(self.line.buffered, [("pile1", "등록한 신상품")])

    def test_box_already_cleared_from_inspect_camera_is_not_counted_again(self):
        self.line.human_remove = True
        self.line.isolate("pile0", "item_damage")
        self.current = self.covered
        self.assertTrue(self.line._inspect_view_clear())
        self.assertEqual(self.line.stats["inspect_cleared_boxes"], ["pile0"])
        self.assertNotIn("item_damage", self.line.tray_box)

        self.line.cell.put_away.reset_mock()
        self.line.isolate("pile1", "item_damage")
        self.line.cell.put_away.assert_not_called()
        self.assertEqual(self.line.stats["tray_emptied"], 0)
        self.assertEqual(self.line.stats["tray_emptied_boxes"], [])
        self.assertEqual(self.line.tray_box["item_damage"], "pile1")
        # 두 번째 격리 뒤에도 검사 카메라 가림 확인 플래그가 다시 켜져 확인을 건너뛰지 않는다
        self.assertTrue(self.line._inspect_dirty)
        checks_before = self.line.stats["inspect_checks"]
        self.assertTrue(self.line._inspect_view_clear())
        self.assertEqual(self.line.stats["inspect_checks"], checks_before + 1)

    def test_box_dropped_while_placing_is_not_recorded(self):
        self.line.place = Mock(side_effect=lambda arm, name, *a, **kw: self.line.dropped(name, "격리 트레이에 놓기"))
        self.line.isolate("pile0", "item_damage")
        self.assertNotIn("item_damage", self.line.tray_box)
        self.line.cell.put_away.reset_mock()
        self.line._empty_tray("item_damage")
        self.line.cell.put_away.assert_not_called()
        self.assertEqual(self.line.stats["tray_emptied"], 0)

    def test_one_grip_direct_to_tray_empties_existing_box(self):
        self.line.isolate("pile0", "item_damage")
        self.line._place_held_to_tray("pile1", np.eye(4), "item_damage", {"result": "item_damage"})
        self.line.cell.put_away.assert_called_once_with("pile0")
        self.assertEqual(self.line.stats["tray_emptied"], 1)
        self.assertEqual(self.line.stats["tray_emptied_boxes"], ["pile0"])
        self.assertEqual(self.line.tray_box["item_damage"], "pile1")


class TrayEmptyReportAndBatchTests(unittest.TestCase):
    def _run_report(self, stats, outcomes, events):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trials, "KPI_OUT", Path(tmp)), patch("builtins.print"):
            target = Path(tmp) / "mid_push"
            folder = target / "flow_10"
            folder.mkdir(parents=True)
            cfg = {"base": "workcell_line.yaml", "pile": [dict(type="standard", product=0, barcode="top")] * 2}
            (target / "workcell_trial_10.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            data = {"stats": {"failed": 0, "dropped": 0, "lined_up_boxes": 2} | stats, "outcomes": outcomes}
            (folder / "summary.json").write_text(json.dumps(data), encoding="utf-8")
            (folder / "log.jsonl").write_text(
                "\n".join(map(json.dumps, [*events, {"kind": "끝", **data["stats"]}])), encoding="utf-8"
            )
            ok = trials.report([10], density="mid", condition="push")
            self.assertTrue(ok)
            return (
                json.loads((target / "report.json").read_text(encoding="utf-8")),
                (target / "report.md").read_text(encoding="utf-8"),
            )

    def test_tray_empty_does_not_count_as_human_intervention_and_adds_report_line(self):
        report, md = self._run_report(
            {"tray_emptied": 2, "tray_emptied_boxes": ["pile0", "pile1"]},
            [dict(box="pile0", result="normal"), dict(box="pile1", result="normal")],
            [dict(kind="격리", box="pile0", tray="item_damage", reason="tray_empty", text="사람이 item_damage 트레이의 격리 상자 pile0을 비움")],
        )
        self.assertEqual(report["work"]["tray_emptied"], 2)
        self.assertEqual(report["kpi"]["stage1"]["human_removed_boxes"], 0)
        self.assertEqual(report["kpi"]["stage1"]["human_touched_piles"], [0, 1])
        self.assertEqual(report["kpi"]["stage1"]["unassisted_lined_piles"], [1, 1])
        self.assertIn("- 격리 트레이 비움 2번 (사람 개입 집계에서 제외)", md)

    def test_legacy_result_without_tray_empty_fields_still_loads(self):
        report, md = self._run_report(
            {},
            [dict(box="pile0", result="normal"), dict(box="pile1", result="normal")],
            [],
        )
        self.assertEqual(report["work"]["tray_emptied"], 0)
        self.assertEqual(report["kpi"]["stage1"]["human_touched_piles"], [0, 1])
        self.assertIn("- 격리 트레이 비움 0번 (사람 개입 집계에서 제외)", md)

    def test_trial_batch_validates_tray_emptied_when_present_and_allows_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "workcell_trial_00.yaml"
            folder = root / "flow_00"
            folder.mkdir()
            cfg_path.write_text(
                yaml.safe_dump({"base": "workcell_line.yaml", "pile": [dict(type="standard", product=0, barcode="top")] * 2}),
                encoding="utf-8",
            )

            def write_run(extra_stats):
                stats = dict(failed=0, dropped=0, input_boxes=2, baseline=False, stage1_only=False, **extra_stats)
                data = {"stats": stats, "outcomes": [], "lined_up_ids": []}
                (folder / "summary.json").write_text(json.dumps(data), encoding="utf-8")
                (folder / "log.jsonl").write_text(json.dumps({"kind": "끝", **stats}) + "\n", encoding="utf-8")

            # 옛 결과 파일 (항목 없음)
            write_run({})
            trial_batch.load_trial(cfg_path, folder, expected=None, stage1_only=False, baseline=False)

            # 새 결과 파일 (일치)
            write_run({"tray_emptied": 1, "tray_emptied_boxes": ["pile0"]})
            trial_batch.load_trial(cfg_path, folder, expected=None, stage1_only=False, baseline=False)

            # 불일치·오류 사례
            for bad in (
                {"tray_emptied": -1, "tray_emptied_boxes": []},
                {"tray_emptied": 3, "tray_emptied_boxes": ["pile0", "pile1"]},
                {"tray_emptied": 1, "tray_emptied_boxes": []},
                {"tray_emptied": 1, "tray_emptied_boxes": ["pile9"]},
                {"tray_emptied": 2, "tray_emptied_boxes": ["pile0", "pile0"]},
            ):
                with self.subTest(bad=bad):
                    write_run(bad)
                    with self.assertRaises(ValueError):
                        trial_batch.load_trial(cfg_path, folder, expected=None, stage1_only=False, baseline=False)


if __name__ == "__main__":
    unittest.main()
