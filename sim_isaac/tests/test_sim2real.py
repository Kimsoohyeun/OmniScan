"""Isaac을 띄우지 않고 장비 구성, 실행 경로와 실측 비교표를 확인한다."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim2real as sim
from config import load_config


class ProfilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_full_preserves_line_config(self):
        original = load_config("workcell_line.yaml")
        self.assertEqual(sim.build_config("full", "line"), original)
        for name in sim.cases(original):
            with self.subTest(case=name):
                a, b = (sim.build_config(p, name) for p in ("basic", "full"))
                self.assertEqual(a["pile"], b["pile"])
                self.assertEqual(b | {"pile": original["pile"]}, original)
        with self.assertRaises(ValueError):
            sim.build_config("full", "line", with_pusher=True)

    def test_basic_excludes_optional_equipment(self):
        basic = sim.build_config("basic", "single")
        self.assertEqual(set(basic["cameras"]), {"top"})
        self.assertFalse({"turntable", "flip_plate", "table_box", "slot_box"} & basic.keys())
        self.assertFalse({"jaw_wedge", "finger_trim", "finger_thickness"} & basic["grasp"].keys())
        self.assertEqual(basic["isolation"]["trays"], [])
        self.assertNotIn("pusher", basic["arm1"])
        with_tool = sim.build_config("basic", "single", with_pusher=True)
        self.assertEqual(with_tool["arm1"].pop("pusher"), [60, 6, 24])
        self.assertEqual(basic, with_tool)

    def test_measured_workcell_keeps_only_requested_camera_calibrations(self):
        stock = load_config("workcell_line.yaml")
        top = stock["cameras"]["top"] | {"intrinsics": {"fx": 525, "fy": 525, "cx": 320, "cy": 240}}
        side = {"eye": [10, -600, 180], "target": [0, 0, 30], "hfov": 60, "resolution": [832, 480]}
        path = self.root / "measured.yaml"
        path.write_text(yaml.safe_dump({"base": "workcell_line.yaml", "arm_riser": 42,
                                       "cameras": {"top": top, "support": side}}))
        basic = sim.build_config("basic", "single", workcell=path)
        self.assertEqual(basic["arm_riser"], 42)
        self.assertEqual(basic["cameras"], {"top": top})
        bench = sim.build_config("basic", "single", workcell=path, with_side_camera=True)
        sim.configure_stage1_guard(bench, "both")
        self.assertEqual(bench["cameras"], {"top": top, "support": side})

    def test_replay_imports_only_pile(self):
        src = self.root / "source.yaml"
        pile = sim.build_config("full", "stack")["pile"]
        src.write_text(yaml.safe_dump({"pile": pile, "cameras": {}, "arm1": {}}))
        self.assertEqual(sim.build_config("basic", "line", pile_from=src), sim.build_config("basic", "stack"))
        for bad in ("", "pile: []", "pile: [{}]"):
            src.write_text(bad)
            with self.assertRaises(ValueError):
                sim.build_config("basic", "line", pile_from=src)

    def test_fixed_stack_cases_cover_three_distinct_inputs(self):
        cfg = load_config("workcell_line.yaml")
        fixed = sim.cases(cfg)
        three = fixed["stack-three"]
        self.assertEqual([(b["layer"], b["z"]) for b in three], [(0, 0), (1, 40), (2, 80)])
        flat, tilted = fixed["stack-leaning"]
        self.assertEqual((flat["type"], tilted["pitch_deg"], tilted["z"]), ("flat", 25.0, 0))
        lower, upper = fixed["stack-overhang"]
        self.assertEqual((lower["type"], upper["type"], upper["z"]), ("tiny", "standard", 25))

    def test_fresh_output_paths_and_shared_scene(self):
        meta = []
        runs = set()
        for profile in ("basic", "basic", "full"):
            cfg = sim.build_config(profile, "single")
            run = sim.prepare(self.root, cfg, "single", "mask", None)
            runs.add(run)
            self.assertEqual(load_config(run / "workcell.yaml"), cfg)
            meta.append(json.loads((run / "manifest.json").read_text()))
            cmd = sim.command(run, cfg, "mask", None)
            self.assertEqual("--stage1-only" in cmd, profile == "basic")
            if profile == "basic":
                self.assertEqual(cmd[cmd.index("--push-lookahead") + 1], "0")
            else:
                self.assertNotIn("--push-lookahead", cmd)
            self.assertNotIn("--no-push", cmd)
            self.assertIn("--save-rgbd", cmd)
            self.assertEqual(Path(cmd[cmd.index("--out") + 1]), run / "flow")
        self.assertEqual(len(runs), 3)
        self.assertEqual(len({m["scene_sha256"] for m in meta}), 1)
        self.assertEqual(len({m["config_sha256"] for m in meta}), 2)

    def test_sheet_leaves_real_results_empty_and_does_not_overwrite_them(self):
        run = sim.prepare(self.root, sim.build_config("basic", "stack"), "stack", "gt", None)
        sim.write_sheet(run)
        with (run / "compare.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["결과"] for r in rows[:3]], ["미실행", "", ""])
        self.assertEqual(rows[3]["초기_x_mm"], "-115")
        self.assertEqual(rows[3]["바닥_z_mm"], "40")
        with self.assertRaises(FileExistsError):
            sim.write_sheet(run)

    def test_lift_without_placement_is_not_alignment(self):
        summary = dict(stats=dict(stage1_only=True, stage1_pick_successes=1), outcomes=[],
                       lined_up_ids=[], first_pass_reads={}, final_barcode_reads={})
        row = sim.measurements("pile0", summary, [{"kind": "집기", "success": True, "box": "pile0"}])
        self.assertEqual((row["정렬"], row["결과"]), (0, "미처리"))
        self.assertNotIn("놓기 오차_mm", row)
        self.assertNotIn("최종 판독", row)

    def test_measurements_distinguish_first_read_final_read_and_push(self):
        summary = dict(stats=dict(stage1_only=False), outcomes=[dict(box="pile0", result="normal")],
                       lined_up_ids=["pile0"], first_pass_reads={"pile0": False}, final_barcode_reads={"pile0": True})
        events = [dict(kind="밀기", box="pile0", planned=45, moved=44.236),
                  dict(kind="Stage 1", box="pile0", slot=90, center=[87, 4, 80], yaw_deg=-1)]
        row = sim.measurements("pile0", summary, events)
        self.assertEqual((row["밀린 거리_mm"], row["놓기 오차_mm"], row["놓기 각도_deg"]), (44.24, 5, -1))
        self.assertEqual((row["정렬 후 첫 촬영 판독"], row["최종 판독"]), (0, 1))

    def test_subprocess_without_summary_is_failure_even_with_zero_exit(self):
        with patch.object(sim, "HERE", self.root), patch.object(sys, "argv", ["sim2real.py", "basic"]), \
                patch.object(sim.subprocess, "run") as child, patch("builtins.print"):
            child.return_value.returncode = 0
            self.assertEqual(sim.main(), 1)
            self.assertFalse(list(self.root.rglob("compare.csv")))

    def test_dropped_box_is_not_a_placement(self):
        from types import SimpleNamespace
        from stage1_feedback import landed_on_belt, lifted_body
        cfg = sim.build_config("basic", "single")
        dropped = SimpleNamespace(center=[10, 220, 20], bottom=0)
        self.assertFalse(landed_on_belt(dropped, cfg["belt"], cfg["plane_height"]))
        summary = dict(stats=dict(stage1_only=True), outcomes=[dict(box="pile0", result="떨어뜨림")],
                       lined_up_ids=[], first_pass_reads={}, final_barcode_reads={})
        event = dict(kind="Stage 1", sim_box="pile0", box="track0", slot=90, center=dropped.center, yaw_deg=42)
        self.assertNotIn("놓기 오차_mm", sim.measurements("pile0", summary, [event]))
        before, after = {"a": 80, "b": 80}, {"a": 80, "b": 110}
        for match in (None, "a", "b"):
            self.assertEqual(lifted_body(before, after, match, 15), ("b", 30))
        self.assertEqual(lifted_body(before, before, None, 15), (None, 0))
