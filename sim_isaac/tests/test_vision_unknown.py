"""모델이나 시뮬레이터 없이 미등록 상품 판정과 보정 경계를 확인한다."""

import unittest

import numpy as np

from sim_isaac.vision.unknown import AppearanceMatcher, calibrate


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
        result = calibrate(features, labels, groups)
        self.assertEqual(result.calibration_views, 3)
        self.assertAlmostEqual(result.q, 0.6)
        self.assertAlmostEqual(result.h, 0.8)
        self.assertEqual(result.threshold, result.q)

    def test_midpoint_includes_cross_class_matches_in_the_same_group(self):
        features = [[1, 0], [0.8, -0.6], [0.6, 0.8], [-1, 0]]
        result = calibrate(features, [0, 0, 1, 2], [0, 1, 0, 2])
        self.assertEqual(result.calibration_views, 2)
        self.assertAlmostEqual(result.q, 0.8)
        self.assertAlmostEqual(result.h, 0.6)
        self.assertAlmostEqual(result.threshold, 0.7)

    def test_one_class_uses_the_fifth_percentile_without_a_midpoint(self):
        result = calibrate([[1, 0], [0.6, 0.8]], [0, 0], [0, 1])
        self.assertIsNone(result.h)
        self.assertAlmostEqual(result.q, 0.6)
        self.assertEqual(result.threshold, result.q)

    def test_without_any_independent_calibration_views_it_rejects_with_a_nearest_label(self):
        features = np.eye(2)
        labels = np.array([0, 1])
        result = calibrate(features, labels, np.array([0, 1]))
        self.assertEqual((result.q, result.h, result.threshold, result.calibration_views), (None, 0.0, None, 0))
        matcher = AppearanceMatcher(features, labels, ("a", "b"), np.full((2, 3), np.nan), result.threshold)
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
