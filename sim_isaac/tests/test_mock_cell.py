"""모의 셀의 영상 계약과 Isaac 없는 일렬 흐름을 확인한다."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from sim_isaac import flow_line
from sim_isaac.mock_cell import Fault, MODE, MockCell, main
from cell_logic import project
from config import load_config

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def easy_config():
    cfg = load_config("workcell_stage2_fast.yaml")
    cfg["products"] = {2: cfg["products"][2]}
    cfg["pile"] = [
        dict(type="small", product=2, xy=[x, y], layer=0, yaw=yaw, barcode="top")
        for x, y, yaw in [(-38, -20, 18), (35, 15, -14), (117, 0, 0)]
    ]
    return cfg


class ColorFeatures:
    def __call__(self, rgb, mask):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8), [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        return np.sqrt(hist / max(1.0, hist.sum()))


class TestMockCell(unittest.TestCase):
    def setUp(self):
        model = patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)})
        model.start()
        self.addCleanup(model.stop)

    def test_top_image_projection_and_blank_fault(self):
        cfg = easy_config()
        cfg["pile"] = [cfg["pile"][0] | dict(yaw=0)]
        cell = MockCell(cfg, [Fault("빈 영상", "top", occurrence=2)])
        shot = cell.shoot("top", depth=True, segment=True)
        cam, b = cell.camera_model("top"), cell.box("pile0")
        ids, labels = shot["seg"]
        box_id = next(i for i, label in labels.items() if "/Boxes/pile0/" in label)
        yy, xx = np.nonzero(ids == box_id)
        points = np.column_stack((b.footprint(), np.full(4, b.top)))
        uv = project(cam["eye"], cam["look"], cam["up"], points, cam["hfov"], cam["res"])
        self.assertLessEqual(np.abs(uv.min(0) - [xx.min(), yy.min()]).max(), 1)
        self.assertLessEqual(np.abs(uv.max(0) - [xx.max(), yy.max()]).max(), 1)
        self.assertEqual(shot["rgb"].dtype, np.uint8)
        self.assertEqual(shot["depth"].dtype, np.float32)
        np.testing.assert_allclose(shot["depth"][ids == box_id], (cam["eye"][2] - b.top) / 1000)
        blank = cell.shoot("top", depth=True, segment=True)
        self.assertFalse(blank["rgb"].any())
        self.assertTrue(np.isinf(blank["depth"]).all())
        self.assertFalse(blank["seg"][0].any())
        np.testing.assert_array_equal(shot["rgb"], cell.shoot("top")["rgb"])

    def test_three_boxes_run_through_line(self):
        # 실제 런타임은 ResNet을 쓰고, CI에서는 외관 벡터만 색 히스토그램으로 대체한다.
        flow = flow_line.flow
        args = flow.args
        out = flow.OUT
        line_args, line_extra = flow_line.args, flow_line.extra
        try:
            with TemporaryDirectory() as tmp, patch.object(flow, "Features", ColorFeatures), patch.object(flow, "_logger", None):
                path = Path(tmp)
                cfg = path / "easy.yml"
                cfg.write_text(yaml.safe_dump(easy_config()), encoding="utf-8")
                results = path / "result"
                main(["--config", str(cfg), "--out", str(results), "--no-movie", "--human-remove"])
                data = json.loads((results / "summary.json").read_text())
                self.assertEqual(data["cell"], MODE)
                self.assertEqual(data["stats"]["human_removed"], 0)
                self.assertEqual({o["box"]: o["result"] for o in data["outcomes"]},
                                 {f"pile{i}": "normal" for i in range(3)})
                self.assertEqual(sum(data["final_barcode_reads"].values()), 3)
                commands = json.loads((results / "commands.json").read_text())["commands"]
                self.assertTrue({"follow", "gripper", "turn", "belt", "shoot"} <= {c["action"] for c in commands})
        finally:
            flow.args, flow.OUT = args, out
            flow_line.args, flow_line.extra = line_args, line_extra
