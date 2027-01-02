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
from so101 import FIXED_FINGER_X, finger_tip_z, grip_offset, jaw_angle, rpy_matrix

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

    def test_belt_stops_the_boxes_behind_a_stopped_one(self):
        """손끝에 걸려 선 상자를 뒤 상자가 뚫고 지나가면 벨트 분리 뒤의 자리가 실제로 나올 수 없는 자리가 된다."""
        cfg = easy_config()
        cfg["pile"] = [dict(type="small", product=2, xy=[x, 0], layer=0, yaw=0, barcode="top") for x in (-60, 10, 110)]
        cell = MockCell(cfg)
        cell.belt_run(-1)
        cell._gate = [(cell.box("pile0").center - [25 + 5, 0, 0], np.eye(3), np.array([4.0, 12, 20]))]  # pile0의 상류 면 옆
        before = [cell.box(f"pile{i}").center[0] for i in range(3)]
        cell.wait(1.0)  # 70mm
        cell.belt_stop()
        x = [cell.box(f"pile{i}").center[0] for i in range(3)]
        self.assertAlmostEqual(x[0], before[0], delta=1.5)
        self.assertAlmostEqual(x[1] - x[0], 50, delta=1.5)  # 앞 상자에 닿아 선다 (small 길이 50)
        self.assertAlmostEqual(x[2], before[2] - 70, delta=2)  # 닿지 않은 상자는 그대로 간다

    def test_top_image_projection_and_blank_fault(self):
        cfg = easy_config()
        cfg["pile"] = [cfg["pile"][0] | dict(yaw=0)]
        cell = MockCell(cfg, [Fault("빈 영상", "top", occurrence=2)])
        shot = cell.shoot("top", depth=True, segment=True)
        cam, b = cell.camera_model("top"), cell.box("pile0")
        ids, labels = shot["seg"]
        box_id = next(i for i, label in labels.items() if "/Boxes/pile0/" in label)
        seen = ids == box_id
        yy, xx = np.nonzero(seen)

        def pixels(points):
            return project(cam["eye"], cam["look"], cam["up"], points, cam["hfov"], cam["res"])

        # 옆면도 보이므로 바깥 테두리는 꼭짓점 여덟 개와 비교한다. 화소 i의 경계는 i±0.5다.
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        uv = pixels(b.center + (signs * np.asarray(b.size) / 2) @ b.rot.T)
        self.assertLessEqual(np.abs(uv.min(0) - [xx.min() - 0.5, yy.min() - 0.5]).max(), 1)
        self.assertLessEqual(np.abs(uv.max(0) - [xx.max() + 0.5, yy.max() + 0.5]).max(), 1)
        # 윗면의 깊이는 카메라 면까지의 거리이고, 윗면 테두리도 꼭짓점과 맞는다.
        top = seen & np.isclose(shot["depth"], (cam["eye"][2] - b.top) / 1000, atol=1e-6)
        yy, xx = np.nonzero(top)
        uv = pixels(np.column_stack((b.footprint(), np.full(4, b.top))))
        self.assertLessEqual(np.abs(uv.min(0) - [xx.min() - 0.5, yy.min() - 0.5]).max(), 1)
        self.assertLessEqual(np.abs(uv.max(0) - [xx.max() + 0.5, yy.max() + 0.5]).max(), 1)
        self.assertEqual(shot["rgb"].dtype, np.uint8)
        self.assertEqual(shot["depth"].dtype, np.float32)
        blank = cell.shoot("top", depth=True, segment=True)
        self.assertFalse(blank["rgb"].any())
        self.assertTrue(np.isinf(blank["depth"]).all())
        self.assertFalse(blank["seg"][0].any())
        np.testing.assert_array_equal(shot["rgb"], cell.shoot("top")["rgb"])

    def grasp(self, cell, *, shift=(0, 0, 0), yaw=0.0):
        """pile0이 두 손가락 사이에 오게 두고(shift, yaw만큼 어긋나게) 그리퍼를 닫는다."""
        arm = cell.arms["arm1"]
        arm.move(arm.kin.solve_down(np.array([-60.0, 0.0, cell.z0 + 90]), 0.0, grip_offset(40, trim=cell.trim)))
        arm.gripper(jaw_angle(55, cell.trim))
        hand = arm.links["gripper_link"]
        size = cell.box("pile0").size
        center = [FIXED_FINGER_X + size[1] / 2, 0, finger_tip_z(cell.trim) + 18 - size[2] / 2]
        turn = rpy_matrix(0, 0, np.pi / 2 + yaw)
        cell.teleport_pose("pile0", hand[:3, :3] @ (np.add(center, shift)) + hand[:3, 3], hand[:3, :3] @ turn)
        arm.gripper(-0.17)
        return arm

    def test_grasp_needs_real_contact(self):
        for wrong in (dict(), dict(shift=(0, 0, -12)), dict(shift=(0, 32, 0)), dict(shift=(25, 0, 0)), dict(yaw=0.6)):
            with self.subTest(**wrong):
                self.assertEqual(bool(self.grasp(MockCell(easy_config()), **wrong).held), not wrong)

    def test_release_onto_occupied_place_rests_on_top(self):
        cell = MockCell(easy_config())
        other = cell.box("pile2")
        arm = self.grasp(cell)
        b = cell.box("pile0")
        arm.held.clear()
        cell.teleport_pose("pile0", [*other.center[:2], other.center[2] + 5], b.rot)
        cell.land("pile0")
        self.assertAlmostEqual(cell.box("pile0").bottom, other.top + 1)

    def test_pick_and_carry_faults(self):
        for kind, held, dropped in (("놓침", [], False), ("다른 상자를 집음", ["pile1"], False),
                                    ("함께 들림", ["pile0", "pile1"], False), ("운반 중 놓침", [], True)):
            with self.subTest(kind):
                cell = MockCell(easy_config(), [Fault(kind, "pile0", other="pile1")])
                arm = self.grasp(cell)
                if dropped:
                    cell.put_away("pile1")
                    self.assertEqual(list(arm.held), ["pile0"])
                    arm.move(arm.kin.solve_down(np.array([-60.0, 0.0, cell.z0 + 140]), 0.0, grip_offset(40, trim=cell.trim)))
                    self.assertAlmostEqual(cell.box("pile0").bottom, cell.z0 + 1)
                self.assertEqual(sorted(arm.held), held)

    def test_camera_model_hides_real_mount_error(self):
        cfg = easy_config()
        straight = MockCell(cfg)
        cfg["test_top_mount"] = dict(eye=[8, 60, 600], target=[8, 60, 0])
        moved = MockCell(cfg)
        np.testing.assert_array_equal(moved.camera_model("top")["eye"], straight.camera_model("top")["eye"])
        self.assertFalse(np.array_equal(moved.shoot("top")["rgb"], straight.shoot("top")["rgb"]))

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
