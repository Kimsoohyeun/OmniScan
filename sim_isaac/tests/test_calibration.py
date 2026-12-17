"""카메라 좌표 보정과 모터 유격 회귀 시험."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import calibration_report, fit_camera, JointPlay
from calibration_study import conditions
from perception import camera
from sim2real import build_config


class CalibrationTest(unittest.TestCase):
    def test_holdout_and_origin(self):
        marks = np.array([[x, y, 0] for x in (-150, 150) for y in (-60, 60)])
        train = np.c_[(marks - [10, 60, 600]) * [1, -1, -1], marks]
        check = [[-9, 60, 560, 0, 0, 40]]
        result = calibration_report(train, check, 60)
        np.testing.assert_allclose(result["top"]["eye"], [10, 60, 600])
        np.testing.assert_allclose(result["check_delta_mm"], [[1, 0, 0]], atol=1e-9)
        with self.assertRaises(ValueError):
            fit_camera(train[:, :3] * [1, -1, 1], marks)
        with self.assertRaises(ValueError):
            calibration_report(train, train[:1], 60)
        with self.assertRaises(ValueError):
            fit_camera(np.ones((4, 3)), marks)

    def test_mount_and_calibration_are_separate(self):
        cases = dict(conditions(build_config("basic", "pair", True)))
        mount, calibrated = cases["mount"], cases["calibrated"]
        self.assertEqual(mount["test_top_mount"], calibrated["test_top_mount"])
        self.assertEqual(mount["cameras"], cases["baseline"]["cameras"])
        truth = camera({"cameras": {"top": mount["cameras"]["top"] | mount["test_top_mount"]},
                        "plane_height": mount["plane_height"]})
        point = np.array([100, 20, mount["plane_height"] + 40])
        measured = (point - truth["eye"]) @ truth["R"].T
        def error(cfg):
            cam = camera(cfg)
            return np.linalg.norm(measured @ cam["R"] + cam["eye"] - point)
        self.assertLess(error(calibrated), error(mount))
        self.assertNotIn("joint_error", calibrated["arm1"])

    def test_play_reversal_and_limits(self):
        play = JointPlay([0.], [0.5], [1.])
        def step(deg):
            return np.rad2deg(play.step(np.deg2rad([deg]), -1, 1))[0]
        np.testing.assert_allclose([step(v) for v in (3, 2.5, 2, 1, 1)], [3, 3, 3, 2, 2])
        self.assertAlmostEqual(step(100), np.rad2deg(1))
        with self.assertRaises(ValueError):
            JointPlay([0.], [0.], [-1.])

    def test_each_axis_zero_and_reversal(self):
        for axis in range(5):
            for sign in (-1, 1):
                bias = np.eye(5)[axis] * sign * 0.5
                play = JointPlay(np.zeros(5), bias, np.ones(5))
                actual = [np.rad2deg(play.step(np.deg2rad(np.full(5, q)), -1, 1))
                          for q in (3, 1, 3)]
                np.testing.assert_allclose(actual, np.array([[2.5], [1.5], [2.5]]) + bias)

    def test_zero_error_is_identity(self):
        play = JointPlay(np.zeros(5), [0]*5, [0]*5)
        for q in (np.arange(5)*0.1, np.zeros(5)):
            np.testing.assert_array_equal(play.step(q, -1, 1), q)
