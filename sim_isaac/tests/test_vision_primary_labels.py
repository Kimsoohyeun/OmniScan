"""SAM 2 가중치나 시뮬레이터 없이 주 라벨 판정과 학습 입력을 검증한다."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from sim_isaac.vision.dataset import _pixel_hash, load_dataset, split_trials
from sim_isaac.vision.extractors import sample_metadata
from sim_isaac.vision.head_train import _assign_samples
from sim_isaac.vision.primary_labels import decide_label, postprocess


class PrimaryLabelTest(unittest.TestCase):
    def test_holes_small_notches_and_disconnected_pixels(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[25:75, 25:75] = True
        mask[35:50, 35:50] = False
        mask[33, 25:28] = False
        mask[50:65, 65:75] = False
        mask[10:12, 10:12] = True
        holes_only = postprocess(mask, close=False)
        closed = postprocess(mask)
        self.assertTrue(holes_only[40, 40])
        self.assertFalse(holes_only[33, 26])
        self.assertTrue(closed[33, 26])
        self.assertFalse(closed[57, 70])
        self.assertFalse(closed[10, 10])
        self.assertFalse(postprocess(np.zeros_like(mask)).any())

    def test_decision_prefers_sam_even_if_diff_disagrees(self):
        sam = np.zeros((100, 100), dtype=bool)
        sam[40:60, 40:60] = True
        diff = sam.copy()
        diff[40:60, 60:70] = True
        status, reason, selected = decide_label(sam, sam, 400)
        self.assertEqual((status, reason), ("auto", None))
        self.assertIs(selected, sam)
        status, reason, selected = decide_label(sam, diff, 400)
        self.assertEqual((status, reason), ("review", "diff_disagreement"))
        self.assertIs(selected, sam)

    def test_fallback_and_exclusion_use_the_same_geometry_checks(self):
        diff = np.zeros((100, 100), dtype=bool)
        diff[40:60, 40:60] = True
        sam = np.zeros_like(diff)
        sam[48:52, 48:52] = True
        status, reason, selected = decide_label(sam, diff, 400)
        self.assertEqual((status, reason), ("fallback", "session_area_outlier"))
        self.assertIs(selected, diff)
        self.assertEqual(decide_label(None, diff, None)[0], "fallback")
        edge = diff.copy()
        edge[0, 50] = True
        self.assertEqual(decide_label(None, edge, 400), ("excluded", "no_detection+touches_frame", None))
        self.assertEqual(decide_label(None, np.zeros_like(diff), None)[0], "excluded")

    def test_load_preserves_rgb_split_and_changes_embedding_cache_key(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        root, folder = base / "out", base / "labels"
        name = "view00.png"
        for index in range(3):
            session = root / str(index) / "stage3" / "box"
            session.mkdir(parents=True)
            cv2.imwrite(str(session / name), np.full((20, 20, 3), index, dtype=np.uint8))
            cv2.imwrite(str(session / "view00_mask.png"), np.full((20, 20), 255, dtype=np.uint8))
            (session / "label.json").write_text(json.dumps({
                "box": "box", "result": "normal", "product": 1, "labeler": "색 차이",
                "views": [{"image": name, "bbox": [0, 0, 19, 19], "angle": 0, "iou": 0.9, "iou_depth": 0.7}],
            }, ensure_ascii=False), encoding="utf-8")
        original = load_dataset(root)
        mask = np.zeros((20, 20), dtype=bool)
        mask[8:12, 8:12] = True
        sessions = {}
        excluded_trial = original.trials[0].trial_id
        for trial in original.trials:
            view = trial.views[0]
            dropped = trial.trial_id == excluded_trial
            if not dropped:
                new_mask = folder / "masks" / trial.trial_id / name
                new_mask.parent.mkdir(parents=True)
                cv2.imwrite(str(new_mask), mask.astype(np.uint8) * 255)
            sessions[trial.trial_id] = {"label": trial.label, "records": [{
                "image": name, "angle": view.angle, "image_hash": view.image_hash,
                "diff_mask_hash": view.mask_hash, "mask_hash": None if dropped else _pixel_hash(mask),
                "status": "excluded" if dropped else "review",
            }]}
        (folder / "labels.json").write_text(json.dumps({
            "schema_version": 1, "source": {"sam2": {"repo": "fixture", "revision": "test"}},
            "sessions": sessions,
        }))
        revised = load_dataset(root, labels=folder)
        self.assertEqual(revised.unusable_views, 1)
        self.assertEqual(revised.label_source["counts"], {"auto": 0, "review": 2, "fallback": 0, "excluded": 1})
        expected = split_trials(original)
        actual = split_trials(revised)
        for before, after in ((expected.train, actual.train), (expected.evaluation, actual.evaluation)):
            self.assertEqual([t.trial_id for t in after], [t.trial_id for t in before if t.trial_id != excluded_trial])
        old_assignments, _ = _assign_samples(original.trials, {}, [], 42, 0.25)
        new_assignments, _ = _assign_samples(revised.assignment_trials, old_assignments, [], 42, 0.25)
        self.assertEqual(old_assignments, new_assignments)
        old_samples, new_samples = sample_metadata(original.trials), sample_metadata(revised.trials)
        self.assertLess({s.image_hash for s in new_samples}, {s.image_hash for s in old_samples})
        self.assertTrue(set(new_samples).isdisjoint(old_samples))
        self.assertEqual(load_dataset(root), original)

        cv2.imwrite(str(revised.trials[0].views[0].mask), np.zeros_like(mask, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "라벨 마스크"):
            load_dataset(root, labels=folder)
