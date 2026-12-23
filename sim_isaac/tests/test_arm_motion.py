"""팔 보간이 장비에 보내는 목표 순서와 제어 틱을 확인한다."""

import unittest
from types import SimpleNamespace

import numpy as np

from sim_isaac.arm_motion import ArmMotion


class FakeArm(ArmMotion):
    def __init__(self):
        self.events = []
        kin = SimpleNamespace(n=1, expand=lambda q: q[:1])
        super().__init__("arm", kin, 0, self._tick)
        self.target[:] = 0

    def _tick(self):
        self.events.append(("tick",))

    def _send(self):
        self.events.append(("send", *self.target))

    def joints(self):
        return self.target.copy()


class ArmMotionTests(unittest.TestCase):
    def assert_targets(self, arm, expected):
        self.assertEqual([e[0] for e in arm.events], ["send", "tick"] * len(expected))
        np.testing.assert_allclose([e[1:] for e in arm.events[::2]], expected, rtol=0, atol=1e-12)

    def test_move_uses_original_twelve_targets(self):
        arm = FakeArm()
        arm.move([0.12])
        self.assert_targets(arm, [
            (0.002361111111111, 0), (0.008888888888889, 0), (0.01875, 0), (0.031111111111111, 0),
            (0.045138888888889, 0), (0.06, 0), (0.074861111111111, 0), (0.088888888888889, 0),
            (0.10125, 0), (0.111111111111111, 0), (0.117638888888889, 0), (0.12, 0),
        ])

    def test_line_solves_each_segment_then_follows_original_targets(self):
        arm = FakeArm()
        points = []

        def solve(point):
            self.assertEqual(arm.events, [])
            points.append(point.tolist())
            return np.array([0.1 if len(points) == 1 else 0.4])

        arm.line(solve, [0, 0, 0], [10, 0, 0], mm_per_s=150)
        self.assertEqual(points, [[5, 0, 0], [10, 0, 0]])
        self.assert_targets(arm, [(0.03125, 0), (0.1, 0), (0.30625, 0), (0.4, 0)])

    def test_gripper_preserves_arm_target_and_uses_original_targets(self):
        arm = FakeArm()
        arm.target[0] = 0.5
        arm.gripper(0.4, seconds=4 / 60)
        self.assert_targets(arm, [(0.5, 0.0625), (0.5, 0.2), (0.5, 0.3375), (0.5, 0.4)])
