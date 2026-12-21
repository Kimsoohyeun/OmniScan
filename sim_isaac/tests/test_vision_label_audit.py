"""Stage 3 독립 검산과 선택적 실모델 추론을 검증한다."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from sim_isaac.vision.dataset import DEFAULT_ROOT, View
from sim_isaac.vision.label_audit import (
    audit_view_result,
    gt_iou_lower_bound,
    mask_iou,
    select_box,
    summarize_audit,
)


class LabelAuditTest(unittest.TestCase):
    def test_mask_iou(self):
        first = np.array([[1, 1, 0], [0, 0, 0]])
        partial = np.array([[0, 1, 1], [0, 0, 0]])
        empty = np.zeros_like(first)
        self.assertEqual(mask_iou(first, first), 1.0)
        self.assertEqual(mask_iou(first, np.roll(first, 1, axis=0)), 0.0)
        self.assertAlmostEqual(mask_iou(first, partial), 1 / 3)
        self.assertEqual(mask_iou(first, empty), 0.0)
        self.assertEqual(mask_iou(empty, empty), 1.0)
        with self.assertRaises(ValueError):
            mask_iou(first, empty.T)

    def test_gt_iou_lower_bound(self):
        self.assertAlmostEqual(gt_iou_lower_bound(0.85, 0.9), 0.75)
        self.assertEqual(gt_iou_lower_bound(0.55, 0.4), 0.0)
        self.assertEqual(gt_iou_lower_bound(1.0, 1.0), 1.0)
        for score in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                gt_iou_lower_bound(score, 0.9)

    def test_select_box_filters_oversize_and_off_center_detections(self):
        boxes = np.array([[0, 0, 100, 90], [30, 40, 30, 55], [5, 15, 25, 45],
                          [36, -10, 64, 52], [35, 30, 65, 70]])
        scores = np.array([0.99, 0.95, 0.91, 0.82, 0.7])
        self.assertEqual(select_box(boxes, scores, (100, 100)), ((36, 0, 64, 52), 0.82))
        self.assertIsNone(select_box(boxes[:3], scores[:3], (100, 100)))

    def test_summarize_partitions_and_uses_active_labeler_gt(self):
        view = View(0, Path("view.jpg"), Path("view_mask.png"), 0.95, 0.4, None, "", "")
        diff = np.ones((2, 5), dtype=bool)
        same = diff.copy()
        boundary = diff.copy()
        boundary[0, :2] = False
        lower = diff.copy()
        lower[0, :3] = False
        records = [
            audit_view_result("a", "color", view, diff, same),
            audit_view_result("a", "color", view, diff, boundary),
            audit_view_result("b", "depth", view, diff, lower),
            audit_view_result("b", "depth", view, diff, None),
        ]

        report = summarize_audit(records)
        self.assertEqual([r["status"] for r in report["records"]],
                         ["pass", "pass", "low_iou", "no_detection"])
        self.assertEqual([r["status"] for r in report["review_queue"]],
                         ["low_iou", "no_detection"])
        self.assertAlmostEqual(records[0].gt_iou_lower_bound, 0.95)
        self.assertAlmostEqual(records[2].gt_iou_lower_bound, 0.1)
        self.assertIsNone(records[3].gt_iou_lower_bound)
        overall = report["overall"]
        self.assertEqual(overall["detection_rate"], 0.75)
        self.assertEqual(overall["review_rate"], 0.5)
        self.assertEqual(overall["iou_sam_diff"],
                         dict(mean=2.5 / 3, median=0.8, p10=0.72, min=0.7, max=1.0))
        self.assertAlmostEqual(overall["gt_iou_lower_bound"]["ge_0_70_rate"], 2 / 3)
        self.assertEqual(report["by_mask_kind"]["color"]["detection_rate"], 1.0)
        self.assertEqual(report["by_mask_kind"]["depth"]["detection_rate"], 0.5)
        self.assertEqual(report["by_trial"]["b"]["review_rate"], 1.0)
        self.assertEqual(summarize_audit(records, 0.7)["overall"]["review_count"], 1)

    def test_empty_and_undetected_groups(self):
        view = View(15, Path("view.jpg"), Path("view_mask.png"), 0.95, 0.4, None, "", "")
        with self.assertRaises(ValueError):
            audit_view_result("a", "unsupported", view, np.ones((2, 2)), None)
        record = audit_view_result("a", "color", view, np.ones((2, 2)), None)
        report = summarize_audit([record])
        self.assertIsNone(report["overall"]["iou_sam_diff"]["mean"])
        self.assertIsNone(report["overall"]["gt_iou_lower_bound"]["ge_0_70_rate"])
        self.assertEqual(report["by_mask_kind"]["depth"]["views"], 0)
        self.assertIsNone(report["by_mask_kind"]["depth"]["review_rate"])
        self.assertEqual(summarize_audit([])["review_queue"], [])
        with self.assertRaises(ValueError):
            summarize_audit([record], -0.1)

    def test_import_has_no_heavy_dependencies(self):
        subprocess.run(
            [sys.executable, "-c", """
import sys
import sim_isaac.vision.label_audit
blocked = {'omni', 'isaacsim', 'flow', 'torch', 'transformers'}
assert not any(set(name.split('.')) & blocked for name in sys.modules)
"""],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )


@unittest.skipUnless(os.getenv("OMNISCAN_LABEL_AUDIT_SMOKE") == "1",
                     "캐시된 모델과 CUDA를 사용하는 선택적 추론 테스트")
class LabelAuditSmokeTest(unittest.TestCase):
    def test_stage3_real_model_prediction(self):
        from sim_isaac.vision.dataset import load_dataset, read_pixels
        from sim_isaac.vision.label_audit import GdinoSam2Auditor

        trials = {trial.trial_id: trial for trial in load_dataset(DEFAULT_ROOT).trials}
        auditor = GdinoSam2Auditor(device="cuda", local_files_only=True)
        for trial_id in ("flow/stage3/pile1", "flow_trial_04/stage3/pile0"):
            with self.subTest(trial=trial_id):
                view = trials[trial_id].views[0]
                rgb, diff = read_pixels(view.image, view.mask)
                prediction = auditor.predict(rgb)
                self.assertIsNotNone(prediction)
                self.assertEqual(prediction.mask.shape, rgb.shape[:2])
                self.assertEqual(prediction.mask.dtype, np.bool_)
                self.assertTrue(prediction.mask.any())
                self.assertGreaterEqual(mask_iou(prediction.mask, diff), 0.80)
