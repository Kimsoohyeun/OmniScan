"""모델이나 시뮬레이터 없이 미등록 상품 판정과 보정 경계를 확인한다."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim_isaac.vision.deploy import APPEARANCE_FILENAME, SCHEMA_VERSION, sha256_file
from sim_isaac.vision.extractors import is_monochrome, to_grayscale_rgb
from sim_isaac.vision.unknown import (UNAVAILABLE_MONOCHROME, AppearanceMatcher, calibrate,
                                      load_matcher)


class UnknownTest(unittest.TestCase):
    def test_batch_returns_acceptance_score_threshold_and_nearest_label(self):
        matcher = AppearanceMatcher(
            np.eye(2), np.array([0, 1]), ("a", "b"),
            np.array([[20, 30, 40], [50, 60, 70]]), 0.8,
        )
        accepted, rejected = matcher.predict([[2, 0], [1, 1]])
        self.assertEqual((accepted.label, accepted.nearest, accepted.threshold), ("a", "a", 0.8))
        self.assertAlmostEqual(accepted.score, 1.0)
        self.assertEqual((rejected.label, rejected.nearest), (None, "a"))
        self.assertAlmostEqual(rejected.score, 2 ** -0.5)
        self.assertIsNone(matcher.predict([2, 0], size=(80, 90, 100)).nearest)
        self.assertEqual(matcher.predict([2, 0], size=(45, 25, 35)).label, "a")

    def test_calibration_excludes_shared_session_and_skips_single_session_class(self):
        features = np.array([[1, 0], [1, 0], [0.6, 0.8], [0, 1]])
        labels, groups = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 2])
        cutoff, n = calibrate(features, labels, groups)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(cutoff, 0.6)

    def test_without_any_independent_calibration_views_it_rejects_with_a_nearest_label(self):
        features = np.eye(2)
        labels = np.array([0, 1])
        cutoff, n = calibrate(features, labels, np.array([0, 1]))
        self.assertEqual((cutoff, n), (None, 0))
        matcher = AppearanceMatcher(features, labels, ("a", "b"), np.full((2, 3), np.nan), cutoff)
        result = matcher.predict([1, 0], size=(20, 30, 40))
        self.assertEqual((result.label, result.nearest, result.threshold), (None, "a", None))

    def test_invalid_input_and_unmeasured_reference_size(self):
        matcher = AppearanceMatcher(
            np.eye(2), np.array([0, 1]), ("a", "b"),
            np.array([[20, 30, 40], [np.nan, np.nan, np.nan]]), 0.8,
        )
        self.assertEqual(matcher.predict([0, 1], size=(80, 90, 100)).label, "b")
        for vector in ([0, 0], [1], [np.nan, 1]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                matcher.predict(vector)

    def test_monochrome_detection_and_matcher_rejection(self):
        color = np.zeros((16, 16, 3), dtype=np.uint8)
        color[:, :, 0] = 200
        color[:, :, 2] = 40
        gray_2d = np.full((16, 16), 120, dtype=np.uint8)
        gray_1ch = gray_2d[..., None]
        gray_3ch = to_grayscale_rgb(color)
        mask = np.ones((16, 16), dtype=bool)

        self.assertFalse(is_monochrome(color))
        self.assertFalse(is_monochrome(color, camera_mode="color"))
        self.assertTrue(is_monochrome(color, camera_mode="mono"))
        self.assertTrue(is_monochrome(gray_2d))
        self.assertTrue(is_monochrome(gray_1ch))
        self.assertTrue(is_monochrome(gray_3ch))
        with self.assertRaises(ValueError):
            is_monochrome(color, camera_mode="infrared")

        class FakeExtractor:
            name = "resnet18-hsv"
            dim = 2
            spec_hash = "a" * 64
            uses_color = True

            def __init__(self):
                self.calls = 0

            def extract(self, rgb, m):
                self.calls += 1
                return np.array([1.0, 0.0], dtype=np.float32)

        with TemporaryDirectory() as temp:
            bundle = Path(temp) / "v1"
            bundle.mkdir()
            onnx = bundle / "head.onnx"
            onnx.write_bytes(b"onnx")
            appearance = bundle / APPEARANCE_FILENAME
            np.savez_compressed(
                appearance,
                features=np.eye(2, dtype=np.float32),
                class_ids=np.array([0, 1]),
                sizes_mm=np.array([[20, 30, 40], [50, 60, 70]], dtype=float),
            )
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "backbone": {"name": "resnet18-hsv", "dim": 2, "spec_hash": "a" * 64},
                "model_version": "v1",
                "classes": ["a", "b"],
                "new_labels": [],
                "eval_kind": {"a": "independent_trial", "b": "independent_trial"},
                "sample_assignments": {"0" * 64: "train"},
                "opset": 17,
                "train_trials": 2,
                "eval_trials": 1,
                "onnx_filename": "head.onnx",
                "onnx_sha256": sha256_file(onnx),
                "appearance_reject": {
                    "threshold": 0.8,
                    "calibration_views": 10,
                    "sha256": sha256_file(appearance),
                },
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            matcher = load_matcher(bundle)

        self.assertTrue(matcher.uses_color)
        extractor = FakeExtractor()
        for bad_img, mode in ((gray_2d, None), (gray_1ch, None), (gray_3ch, None), (color, "mono")):
            with self.subTest(shape=bad_img.shape, mode=mode):
                decision = matcher.predict_image(bad_img, mask, extractor, camera_mode=mode)
                self.assertTrue(decision.unavailable)
                self.assertEqual(decision.reason, UNAVAILABLE_MONOCHROME)
                self.assertIsNone(decision.label)
                self.assertIsNone(decision.nearest)
                self.assertIsNone(decision.score)
                self.assertEqual(decision.threshold, 0.8)
        self.assertEqual(extractor.calls, 0)

        mono_vec = matcher.predict([1.0, 0.0], camera_mode="mono")
        self.assertTrue(mono_vec.unavailable)
        self.assertEqual(mono_vec.reason, UNAVAILABLE_MONOCHROME)
        self.assertIsNone(mono_vec.label)

        ok = matcher.predict_image(color, mask, extractor, camera_mode="color")
        self.assertFalse(ok.unavailable)
        self.assertIsNone(ok.reason)
        self.assertEqual(ok.label, "a")
        self.assertEqual(extractor.calls, 1)
