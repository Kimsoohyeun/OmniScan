import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_logic import Box
from stage1_plan import Stage1Planning


class BeltGuardTest(unittest.TestCase):
    def test_belt_move_requires_margin_before_last_slot(self):
        planner = Stage1Planning()
        planner.slot_xs = [-180.0, 105.0]
        box = Box("box", 0, np.array([94.98, 0.0, 20.0]), np.eye(3), (50, 40, 40))

        with patch.object(planner, "arm1_grasps", return_value=[object()]):
            self.assertTrue(planner._todo_safe_after_belt([box], 5.0))
            self.assertFalse(planner._todo_safe_after_belt([box], 10.0))
