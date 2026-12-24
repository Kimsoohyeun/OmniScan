"""정답 이름표(meta·Box.product/barcode·seg)와 pile 접두사 없이 흐름이 도는지 검증한다."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from sim_isaac import flow, flow_line
from sim_isaac.cell_logic import Box, Gallery
from sim_isaac.cell_port import Ask, Check, Verdict
from sim_isaac.ground_truth_cell import GroundTruthConfirmation
from sim_isaac.mock_cell import MockCell, main as mock_main
from test_mock_cell import ColorFeatures, easy_config

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ANSWER_KEYS = ("product", "barcode", "damage", "damage_face")


def strip_box_answers(box: Box) -> Box:
    return replace(box, product=-1, barcode="")


class AnswerHiddenCell:
    """MockCell을 감싸 등록 촬영 밖에서는 정답 키·Box 정답·seg를 숨긴다."""

    def __init__(self, inner: MockCell):
        self._inner = inner
        self._in_reference_capture = False

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in ("_inner", "_in_reference_capture"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    @property
    def meta(self):
        if self._in_reference_capture:
            return self._inner.meta
        return {
            name: {k: v for k, v in entry.items() if k not in ANSWER_KEYS}
            for name, entry in self._inner.meta.items()
        }

    @contextmanager
    def clear_pile_for_reference_photos(self):
        self._in_reference_capture = True
        try:
            with self._inner.clear_pile_for_reference_photos():
                yield
        finally:
            self._in_reference_capture = False

    def box(self, name):
        b = self._inner.box(name)
        return b if self._in_reference_capture else strip_box_answers(b)

    def pile(self):
        boxes = self._inner.pile()
        return boxes if self._in_reference_capture else [strip_box_answers(b) for b in boxes]

    def confirm(self, ask, name, *, arm=None):
        verdict = self._inner.confirm(ask, name, arm=arm)
        if self._in_reference_capture or verdict.pose is None:
            return verdict
        return replace(verdict, pose=strip_box_answers(verdict.pose))

    def shoot(self, cam, depth=False, segment=False, subframes=16, res=None):
        shot = self._inner.shoot(cam, depth=depth, segment=segment, subframes=subframes, res=res)
        if not self._in_reference_capture:
            shot.pop("seg", None)
        return shot


def make_hidden_mock(*args, **kwargs):
    return AnswerHiddenCell(MockCell(*args, **kwargs))


class RenamedMockCell(MockCell):
    """pile0 대신 box-a 같은 이름으로 상자를 노출한다."""

    def _add_box(self, name, entry, size, xyz, rot):
        if name.startswith("pile"):
            idx = int(name.removeprefix("pile"))
            renamed = f"box-{chr(ord('a') + idx)}"
            super()._add_box(renamed, entry, size, xyz, rot)
            self._active.append(renamed)
            return
        super()._add_box(name, entry, size, xyz, rot)


class AnswerRemovalUnitTests(unittest.TestCase):
    def test_box_answer_returns_none_without_answer_keys(self):
        self.assertIsNone(flow.box_answer(SimpleNamespace(), "box-a"))
        self.assertIsNone(flow.box_answer(SimpleNamespace(meta={}), "box-a"))
        self.assertIsNone(flow.box_answer(SimpleNamespace(meta={"box-a": {"size": (80, 40, 30)}}), "box-a"))
        entry = {"product": 2, "barcode": "top", "size": (80, 40, 30)}
        self.assertEqual(flow.box_answer(SimpleNamespace(meta={"box-a": entry}), "box-a"), entry)

    def test_outcome_omits_answers_when_hidden_and_keeps_them_when_present(self):
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        line.outcomes = []
        line.cell = SimpleNamespace(meta={"pile0": {"product": 2, "barcode": "top", "damage": None, "damage_face": None}})
        line.outcome("pile0", "normal", "메모")
        self.assertEqual(
            line.outcomes[-1],
            {"box": "pile0", "product": 2, "barcode": "top", "damage": None, "damage_face": None,
             "result": "normal", "note": "메모"},
        )
        line.cell = SimpleNamespace(meta={"box-a": {"size": (80, 40, 30)}})
        line.outcome("box-a", "normal", "메모")
        self.assertEqual(line.outcomes[-1], {"box": "box-a", "result": "normal", "note": "메모"})

    def test_evaluate_and_record_uses_box_size_and_skips_missing_answers(self):
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        size = (80, 40, 30)
        box = Box("box-a", -1, np.zeros(3), np.eye(3), size, "")
        line.cell = SimpleNamespace(meta={}, box=lambda name: box)
        line.cfg = {"cameras": {}}
        line.seen_flats = None
        line.db = {"2000000000022": 2}
        line.wrist_color_mode = "color"
        line.gallery = None
        line.features = None
        line.top_guesser = None
        line._box_top_feature = None
        line.final_barcode_reads = {}
        line.first_pass_reads = {}
        line.reinducted = {}
        line.registered_inspect = {}
        line.handling_cards_enabled = False
        line.harvester = None
        with patch.object(flow_line, "log") as mock_log:
            verdict, _ = line._evaluate_and_record("box-a", "2000000000022", (2, 0.95), [], "")
        self.assertEqual(verdict["result"], "normal")
        self.assertEqual(line.final_barcode_reads, {})
        self.assertTrue(mock_log.call_args.args[1].startswith("box-a: "))

    def test_finish_normal_on_belt_without_barcode_answer(self):
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        box = Box("box-a", -1, np.zeros(3), np.eye(3), (80, 40, 30), "")
        line.cell = SimpleNamespace(meta={}, box=lambda name: box)
        line.done = set()
        line.reinducted = {}
        line._pending_exits = {}
        line.outcomes = []
        with patch.object(flow_line, "log"):
            line._finish_normal_on_belt("box-a")
        self.assertEqual(line.outcomes[0], {"box": "box-a", "result": "배출 대기", "note": "벨트 끝으로 내보냄 (위를 보는 면 top)"})

    def test_table_shot_and_finish_table_skip_missing_seg_and_answers(self):
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        size = (60, 40, 30)
        box = Box("box-a", -1, np.array([200.0, 0.0, 15.0]), np.eye(3), size, "")
        rgb = np.random.default_rng(0).integers(60, 180, (32, 32, 3), dtype=np.uint8)
        depth = np.full((32, 32), 0.5, dtype=np.float32)
        line.cell = SimpleNamespace(
            meta={},
            box=lambda name: box,
            jobs=[],
            movies=[],
            shoot=lambda cam, **kw: {"rgb": rgb, "depth": depth},
            camera_model=lambda cam: {"eye": np.array([200., -200., 200.]), "look": np.array([0., 1., -1.]) / np.sqrt(2),
                                      "up": np.array([0., 0., 1.]), "hfov": 60, "res": (32, 32)},
        )
        line.cfg = {"cameras": {}, "turntable": {"center_xy": [200.0, 0.0], "diameter": 120.0}}
        line.z0 = 0.0
        line.backgrounds = [{"rgb": rgb.copy(), "depth": depth.copy()}] * 12
        line.stats = {"picks": 0, "scanned": 0, "table_wait_s": 0.0}
        line.db = {}
        line.registered = {}
        line.registered_inspect = {}
        line.ref_flats = {}
        line.tracked = {}
        line.final_barcode_reads = {}
        line.wrist_color_mode = "color"
        line.gallery = Gallery()
        line.features = lambda img, mask: np.ones(4, dtype=np.float32)
        line.reinduct = Mock()
        line.outcome = Mock()
        line.isolate = Mock()

        with TemporaryDirectory() as tmp, patch.object(flow, "OUT", Path(tmp)), patch.object(flow_line, "log") as mock_log:
            view = line.table_shot("box-a", 0, 40.0, 50.0)
            self.assertIsNone(view["iou"])
            self.assertIsNone(view["iou_depth"])
            self.assertNotIn("unusable", view)
            line.cell.shoot = lambda cam, **kw: {"rgb": np.zeros_like(rgb), "depth": depth}
            blank = line.table_shot("box-a", 1, 40.0, 50.0)
            self.assertTrue(blank["unusable"])
            self.assertIsNone(blank["iou"])
            job = SimpleNamespace(
                name="box-a", verdict={"result": "new_product", "product": None, "code": "2000000000091"},
                views=[view], movie=None, seconds=1.0, waited=0, picks0=0, scanned0=0,
                feature=np.ones(4, dtype=np.float32), flats=[], inspect_s=None,
            )
            line.cell.jobs.append(job)
            line.table_job = job
            line.finish_table()
        self.assertIn("2000000000091", line.db)
        self.assertEqual(line.registered, {})
        self.assertEqual(line.final_barcode_reads, {})
        self.assertFalse(any("IoU" in call.args[1] for call in mock_log.call_args_list))

    def test_flow_capture_views_without_seg_skips_iou(self):
        f = flow.Flow.__new__(flow.Flow)
        rgb = np.random.default_rng(0).integers(60, 180, (16, 16, 3), dtype=np.uint8)
        depth = np.full((16, 16), 0.5, dtype=np.float32)
        f.table_cam = "inspect"
        f.z0 = 0.0
        f.cfg = {"turntable": {"center_xy": [200.0, 0.0], "diameter": 120.0}}
        f.backgrounds = [{"rgb": rgb.copy(), "depth": depth.copy()}] * 12
        f.cell = SimpleNamespace(
            turn_angle=0.0,
            shoot=lambda cam, **kw: {"rgb": rgb, "depth": depth},
            camera_model=lambda cam: {"eye": np.array([200., -200., 200.]), "look": np.array([0., 1., -1.]) / np.sqrt(2),
                                      "up": np.array([0., 0., 1.]), "hfov": 60, "res": (16, 16)},
        )
        f.rotate_turntable = Mock()
        with TemporaryDirectory() as tmp, patch.object(flow, "OUT", Path(tmp)), patch.object(flow, "log") as mock_log:
            views = f.capture_views("box-a")
        self.assertEqual(len(views), 12)
        self.assertTrue(all(v["iou"] is None and v["iou_color"] is None and "unusable" not in v for v in views))
        self.assertNotIn("IoU", mock_log.call_args.args[1])

    def test_marked_top_without_seg_returns_rgb_copy(self):
        rgb = np.full((8, 8, 3), 90, dtype=np.uint8)
        cell = SimpleNamespace(shoot=lambda cam, **kw: {"rgb": rgb})
        rec = flow.Recorder(cell, SimpleNamespace(), "box-a", 0)
        marked = rec.marked_top()
        np.testing.assert_array_equal(marked, rgb)
        self.assertIsNot(marked, rgb)

    def test_loaded_boxes_include_one_that_left_the_belt_before_the_first_look(self):
        cell = GroundTruthConfirmation()
        cell.meta = {"box-a": {}, "box-b": {}, "ref0": {}, "hidden0": {}}
        cell.park_slot = {"ref0": 0, "hidden0": 1}
        self.assertEqual(cell.loaded_boxes(), ["box-a", "box-b"])

    def test_dynamic_input_boxes_and_check_lost_without_pile_prefix(self):
        line = flow_line.LineFlow.__new__(flow_line.LineFlow)
        box_a = Box("box-a", -1, np.array([0.0, 0.0, 20.0]), np.eye(3), (60.0, 40.0, 40.0), "")
        box_lost = Box("box-a", -1, np.array([0.0, 400.0, 20.0]), np.eye(3), (60.0, 40.0, 40.0), "")
        on_belt = [box_a]
        boxes = {"box-a": box_a}
        line.cfg = {
            "belt": {"center_x": 0.0, "length": 450.0, "width": 150.0},
            "isolation": {"size": [100.0, 100.0], "trays": []},
        }
        line.z0 = 0.0
        line.input_boxes = []
        line.stats = {"input_boxes": 0}
        line.done = set()
        line.finished = set()
        line.attached = set()
        line.table_job = None
        line.cell = SimpleNamespace(
            meta={},
            pile=lambda: list(on_belt),
            box=lambda name: boxes[name],
            confirm=lambda ask, name, *, arm=None: Verdict(Check.YES, "시험", pose=boxes[name]),
        )
        line.dropped = Mock()

        seen = line.belt_boxes()
        self.assertEqual([b.id for b in seen], ["box-a"])
        self.assertEqual(line.input_boxes, ["box-a"])
        self.assertEqual(line.stats["input_boxes"], 1)

        # 벨트 밖으로 사라지면 pile 접두사나 meta 없이도 이탈로 감지한다.
        on_belt.clear()
        boxes["box-a"] = box_lost
        line.check_lost()
        line.dropped.assert_called_once()
        self.assertEqual(line.dropped.call_args.args[0], "box-a")


class AnswerHiddenMockFlowTests(unittest.TestCase):
    def setUp(self):
        model = patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)})
        model.start()
        self.addCleanup(model.stop)

    def _run_mock(self, cell_cls):
        args, out = flow.args, flow.OUT
        line_args, line_extra = flow_line.args, flow_line.extra
        try:
            with TemporaryDirectory() as tmp, \
                 patch.object(flow, "Features", ColorFeatures), \
                 patch.object(flow, "_logger", None), \
                 patch("sim_isaac.mock_cell.MockCell", cell_cls):
                path = Path(tmp)
                cfg_data = easy_config()
                cfg_data["pile"] = cfg_data["pile"][:2]
                cfg = path / "easy.yml"
                cfg.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
                results = path / "result"
                mock_main(["--config", str(cfg), "--out", str(results), "--no-movie", "--human-remove"])
                summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
                commands = json.loads((results / "commands.json").read_text(encoding="utf-8"))
                return summary, commands
        finally:
            flow.args, flow.OUT = args, out
            flow_line.args, flow_line.extra = line_args, line_extra

    def test_hidden_answers_match_ground_truth_commands_and_results(self):
        gt_summary, gt_commands = self._run_mock(MockCell)
        hid_summary, hid_commands = self._run_mock(make_hidden_mock)
        self.assertEqual(hid_commands, gt_commands)
        self.assertEqual(
            {o["box"]: o["result"] for o in hid_summary["outcomes"]},
            {o["box"]: o["result"] for o in gt_summary["outcomes"]},
        )
        for row in hid_summary["outcomes"]:
            for key in ANSWER_KEYS:
                self.assertNotIn(key, row)

    def test_renamed_boxes_finish_with_same_results(self):
        summary, _ = self._run_mock(RenamedMockCell)
        self.assertEqual(summary["stats"]["input_boxes"], 2)
        self.assertEqual(summary["stats"]["lined_up_boxes"], 2)
        self.assertEqual(
            {o["box"]: o["result"] for o in summary["outcomes"]},
            {"box-a": "normal", "box-b": "normal"},
        )


if __name__ == "__main__":
    unittest.main()
