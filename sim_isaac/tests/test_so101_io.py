import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_io import JointMap, SO101Control, read_follower


class SO101IOTest(unittest.TestCase):
    def setUp(self):
        self.model = [[-10] * 6, [20] * 6]
        self.motor = [[12, -5, -5, -5, -5, 10], [-18, 25, 25, 25, 25, 70]]
        self.mapping = JointMap("arm1", self.model, self.motor)
        self.robot = Mock(id="arm1", is_connected=True, is_calibrated=True,
                          config=SimpleNamespace(use_degrees=True))
        self.robot.get_observation.return_value = self.mapping.encode(np.zeros(6))
        self.robot.send_action.side_effect = lambda action: action

    def test_units_sign_and_gripper(self):
        model = np.deg2rad([10] * 6)
        values = self.mapping.encode(model)
        np.testing.assert_allclose(list(values.values()), [-8, 15, 15, 15, 15, 50])
        np.testing.assert_allclose(self.mapping.decode(values), model)

    def test_reading_may_pass_the_reference_poses_a_little(self):
        values = self.mapping.encode(np.deg2rad([-10] * 6))
        values["shoulder_lift.pos"] -= 2
        actual = self.mapping.decode(values)
        self.assertAlmostEqual(np.rad2deg(actual[1]), -12)
        self.assertAlmostEqual(np.rad2deg(self.mapping.nearest(actual)[1]), -10)
        with self.assertRaises(ValueError):
            self.mapping.encode(actual)
        values["shoulder_lift.pos"] -= 2
        with self.assertRaises(ValueError):
            self.mapping.decode(values)

    def test_send_rejects_large_steps_and_out_of_range(self):
        control = SO101Control(self.robot, self.mapping, [3] * 6)
        for target in ([4] * 6, [21] * 6, [float("nan")] * 6):
            with self.assertRaises(ValueError):
                control.send(np.deg2rad(target))
        self.robot.send_action.assert_not_called()
        actual = control.send(np.deg2rad([1] * 6))
        np.testing.assert_allclose(actual, np.deg2rad([1] * 6))
        self.robot.send_action.assert_called_once()

    def test_requires_matched_calibration(self):
        for key, value in (("is_connected", False), ("is_calibrated", False), ("id", "arm2"),
                           ("config", SimpleNamespace(use_degrees=False))):
            with patch.object(self.robot, key, value), self.assertRaises(ValueError):
                SO101Control(self.robot, self.mapping, [3] * 6)

    def test_read_only_cli_uses_bus_without_motor_writes(self):
        self.robot.calibration = {"exists": True}
        observation = self.robot.get_observation.return_value
        self.robot.bus.sync_read.return_value = {key.removesuffix(".pos"): value
                                                 for key, value in observation.items()}
        module = SimpleNamespace(SO101Follower=lambda config: self.robot,
                                 SO101FollowerConfig=lambda **kwargs: SimpleNamespace(**kwargs))
        with patch.dict(sys.modules, {"lerobot.robots.so_follower": module}):
            self.assertEqual(read_follower("/dev/test", "arm1"), observation)
            self.robot.bus.connect.assert_called_once_with()
            self.robot.bus.sync_read.assert_called_once_with("Present_Position")
            self.robot.bus.disconnect.assert_called_once_with(disable_torque=False)
            self.robot.connect.assert_not_called()
            self.robot.send_action.assert_not_called()
            self.robot.is_calibrated = False
            with self.assertRaises(ValueError):
                read_follower("/dev/test", "arm1")
            self.assertEqual(self.robot.bus.sync_read.call_count, 1)
            self.assertEqual(self.robot.bus.disconnect.call_count, 2)
