"""민감도 실험의 입력이 한 요인씩 바뀌는지 확인한다."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception import astra_noise
from sensitivity import LEVELS, conditions, physical_inputs, stationary_drift
from sim2real import build_config


class SensitivityTest(unittest.TestCase):
    def test_stationary_drift(self):
        cfg = build_config("basic", "pair", with_pusher=True)
        self.assertIsNone(stationary_drift([], cfg))
        cfg["belt"].update(measure_drift=True, downhill_deg=2.7)
        event = {"kind": "정지 변위", "seconds": 2, "dx_mm": {"pile0": -1.5, "pile1": 0.4}}
        self.assertEqual(stationary_drift([event], cfg), 1.5)
        for events in ([], [event, event], [dict(event, seconds=1)],
                       [dict(event, dx_mm={"pile0": 1, "pile1": float("nan")})],
                       [dict(event, dx_mm={"pile0": 1})]):
            with self.assertRaises(ValueError):
                stationary_drift(events, cfg)

    def test_conditions_keep_box_mass_and_layout(self):
        cfg = build_config("basic", "pair", with_pusher=True)
        baseline = physical_inputs(cfg)
        rows = list(conditions(cfg, LEVELS))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0][3], rows[1][3])
        changed_keys = {"belt": "belt", "com": "content", "depth": "depth_sigma_scale"}
        for _, factor, _, variant in rows[2:]:
            self.assertEqual({k for k in cfg.keys() | variant.keys() if cfg.get(k) != variant.get(k)},
                             {changed_keys[factor]})
            inputs = physical_inputs(variant)
            self.assertEqual([b["mass_g"] for b in baseline["boxes"]], [b["mass_g"] for b in inputs["boxes"]])
            if factor != "com":
                self.assertEqual(baseline["boxes"], inputs["boxes"])
        left, right = (physical_inputs(row[3])["boxes"] for row in rows[4:6])
        self.assertTrue(all(a["com_x_mm"] < 0 < b["com_x_mm"] for a, b in zip(left, right)))

    def test_depth_noise_scale_preserves_dropout_pattern(self):
        depth = np.full((100, 100), 500, np.float32)
        depth[:, 50:] = 550
        a = astra_noise(depth, np.random.default_rng(17), 0.5)
        b = astra_noise(depth, np.random.default_rng(17), 2.0)
        np.testing.assert_array_equal(a == 0, b == 0)
        self.assertGreater(np.std((b - depth)[b > 0]), 3 * np.std((a - depth)[a > 0]))
