"""Isaac 없이 기존 집계 오류를 작은 더미로 재현한다."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trials


class ReportTest(unittest.TestCase):
    def test_end_barcode_needs_inspection_but_not_table(self):
        for face in ("front", "back"):
            box = dict(type="long", product=1, barcode=face)
            self.assertEqual(trials.expected(box, {1}, inspect=True), "normal")
            self.assertEqual(trials.expected(box, {1}, inspect=False), "사람 호출")
            self.assertEqual(trials.expected(box | {"damage": "torn"}, {1}), "사람 호출")
            self.assertEqual(trials.expected(box, set()), "사람 호출")

    def test_last_outcome_expects_item_damage_for_known_products_without_readable_barcode(self):
        box = dict(type="standard", product=0, barcode="none", damage_face="top")
        self.assertEqual(trials.expected(box, {0}), "barcode_damage")
        for damage in ("wet", "torn", "crushed"):
            with self.subTest(damage=damage):
                self.assertEqual(trials.expected(box | {"damage": damage}, {0}), "item_damage")
                self.assertEqual(trials.expected(box | {"damage": damage}, set()), "hold")
        self.assertEqual(trials.expected(box | {"barcode": "top", "damage": "wet"}, {0}), "item_damage")

    def report(self, stats, outcomes, events, *, pile=None):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trials, "KPI_OUT", Path(tmp)), patch("builtins.print"):
            target = Path(tmp) / "mid_push"
            folder = target / "flow_10"
            folder.mkdir(parents=True)
            if pile is None:
                pile = [dict(type="standard", product=0, barcode="top")] * 2
            cfg = {"base": "workcell_line.yaml", "pile": pile}
            (target / "workcell_trial_10.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            data = {"stats": {"failed": 0, "dropped": 0} | stats, "outcomes": outcomes}
            (folder / "summary.json").write_text(json.dumps(data), encoding="utf-8")
            (folder / "log.jsonl").write_text("\n".join(map(json.dumps, [*events, {"kind": "끝", **data["stats"]}])), encoding="utf-8")
            trials.report([10], density="mid", condition="push", stage1_only=stats.get("stage1_only", False))
            return json.loads((target / "report.json").read_text(encoding="utf-8"))

    def test_damage_report_uses_final_outcome_and_includes_unreadable_boxes(self):
        wet = dict(type="standard", product=0, barcode="top", damage="wet", damage_face="top")
        torn = wet | {"barcode": "none", "damage": "torn", "damage_face": "bottom"}
        report = self.report({}, [dict(box="pile0", result="item_damage"), dict(box="pile1", result="barcode_damage")], [
            dict(kind="판정", box="pile0", verdict={"result": "barcode_damage"}),
            dict(kind="판정", box="pile0", faces_checked=["top/up 2.0%"]),
            dict(kind="판정", box="pile1", verdict={"result": "barcode_damage"}),
        ], pile=[wet, torn])
        self.assertEqual(report["damage_seen"], {"barcode_face": [1, 1], "other_face": [0, 1], "seen_face": [1, 1]})
        self.assertEqual(report["verdict_hits"], {"barcode_damage": [1, 1]})

    def test_missing_verdict_is_in_denominator(self):
        report = self.report({}, [dict(box="pile0", result="normal")], [
            dict(kind="판정", box="pile0", verdict={"result": "normal"}),
            dict(kind="Stage 1", text="놓을 자리가 없다. 사람 호출"),
        ])
        self.assertEqual(report["totals"]["unprocessed"], 1)
        self.assertEqual(report["verdict_hits"]["normal"], [1, 2])
        self.assertEqual(report["kpi"]["stage1"]["human_touched_piles"], [1, 1])

    def test_drop_counts_as_intervention_and_lift_is_separate(self):
        stats = dict(stage1_only=True, dropped=1, stage1_pick_attempts=2, stage1_pick_successes=2,
                     line_picks=1, lined_up_boxes=1)
        report = self.report(stats, [dict(box="pile0", result="lined_up", note="자리 확보 배출"),
                                     dict(box="pile1", result="떨어뜨림")], [])
        stage1 = report["kpi"]["stage1"]
        self.assertEqual(stage1["human_touched_piles"], [1, 1])
        self.assertEqual(stage1["unassisted_lined_piles"], [0, 1])
        self.assertEqual(stage1["stage1_pick_success"], [2, 2])
        self.assertEqual((stage1["line_picks"], stage1["assumed_exits"]), (1, 1))
        self.assertEqual(report["verdict_hits"], {})

    def test_stopping_and_virtual_exit_are_not_autonomous_completion(self):
        for events, outcomes in [
            ([dict(kind="Stage 1", text="Stage 1 종료: 놓을 자리가 없다")], []),
            ([], [dict(box="pile0", result="lined_up", note="자리 확보 배출")]),
        ]:
            result = self.report(dict(stage1_only=True, lined_up_boxes=2), outcomes, events)
            stage = result["kpi"]["stage1"]
            self.assertEqual(stage["unassisted_lined_piles"], [0, 1])
            self.assertEqual(stage["stopped_piles"], [int(bool(events)), 1])
            self.assertEqual(stage["human_touched_piles"], [0, 1])
