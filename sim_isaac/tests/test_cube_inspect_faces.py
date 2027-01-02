"""정육면체를 90도 돌려 잡았을 때 검사 카메라에 드러난 미확인 면을 보여 주는지 시험한다."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_reference_photos import load_flow_line


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _grip_clamping_y() -> np.ndarray:
    """박스 +y/-y(side/side2)가 그리퍼 x축(손가락)에 오고 +z(top)가 그리퍼 +z에 오는 잡기 자세."""
    t = np.eye(4)
    t[:3, :3] = np.array([
        [0.0, 1.0, 0.0],   # box +y -> grip +x (손가락 가림)
        [-1.0, 0.0, 0.0],  # box +x -> grip -y (드러남)
        [0.0, 0.0, 1.0],   # box +z -> grip +z (그리퍼 쪽)
    ])
    return t


class CubeInspectFacesTests(unittest.TestCase):
    def _make_line(self, box, seen_faces: set[str], box_in_grip: np.ndarray):
        module = load_flow_line()
        line = module.LineFlow.__new__(module.LineFlow)
        arm = SimpleNamespace(kin=SimpleNamespace(solve_down=Mock(return_value=True)))
        line.cell = SimpleNamespace(
            arms={"arm2": arm},
            ticks=0,
            box=lambda _n: box,
            pile=lambda: [box],
            meta={box.id: {"product": 4, "size": box.size, "barcode": "top"}},
        )
        line.cfg = {"cameras": {"inspect": {}}}
        line.wrist_color_mode = "mono"
        line._inspect_dirty = False
        line._inspect_blocked = False
        line._inspect_view_unusable = False
        line._inspect_attempted = set()
        line._inspect_capture_s = None
        line.db = {}
        line.registered_inspect = {}
        line.ref_flats = {}
        line.stats = {"inspect_boxes": 0, "inspect_s": 0.0}
        line.scan_xy = (125.0, 0.0)
        line.z0 = 0.0
        line.seen_flats = (box.id, [(f, "up", np.zeros((16, 16, 3), dtype=np.uint8), False) for f in seen_faces])
        line.grip_offset = Mock(return_value=np.zeros(3))
        line.held_dims = Mock(return_value=box.size)
        line.reachable = Mock(return_value=[SimpleNamespace(finger_yaw=0.0)])
        line.grasp_box = Mock(return_value=box_in_grip)
        line._place_held_at_scan = Mock()
        captured: list[list[str]] = []

        def fake_show_faces(name, grip, *, only_faces, **kw):
            captured.append(list(only_faces))
            line.last_show_code_face = None
            return None, [{"face": f, "result": "못 읽음"} for f in only_faces], False, grip

        line.show_faces = Mock(side_effect=fake_show_faces)
        return module, line, captured

    def test_rotated_cube_shows_revealed_unseen_back_instead_of_clamped_sides(self) -> None:
        module = load_flow_line()
        cube = module.Box("pile1", 4, np.array([125.0, 0.0, 81.0]), _rot_z(-90.0), (40, 40, 40))
        _, line, captured = self._make_line(cube, {"top", "front"}, _grip_clamping_y())
        with patch.object(module, "log"):
            line.show_at_inspect("pile1", keep_held=True)
        self.assertEqual(captured, [["bottom", "back"]])

    def test_unrotated_cube_keeps_same_bottom_front_back_order(self) -> None:
        module = load_flow_line()
        cube = module.Box("pile1", 4, np.array([125.0, 0.0, 81.0]), np.eye(3), (40, 40, 40))
        _, line, captured = self._make_line(cube, {"top", "side2"}, _grip_clamping_y())
        with patch.object(module, "log"):
            line.show_at_inspect("pile1", keep_held=True)
        self.assertEqual(captured, [["bottom", "front", "back"]])

    def test_cube_with_bottom_and_sides_seen_still_shows_unseen_back(self) -> None:
        module = load_flow_line()
        cube = module.Box("pile1", 4, np.array([125.0, 0.0, 81.0]), _rot_z(-90.0), (40, 40, 40))
        _, line, captured = self._make_line(cube, {"top", "bottom", "front", "side", "side2"}, _grip_clamping_y())
        with patch.object(module, "log"):
            line.show_at_inspect("pile1", keep_held=True)
        self.assertEqual(captured, [["back"]])

    def test_non_cube_behavior_is_unchanged(self) -> None:
        module = load_flow_line()
        rect_box = module.Box("pile0", 0, np.array([125.0, 0.0, 81.0]), np.eye(3), (80, 40, 40))
        # 기존 단위 테스트들처럼 더미 단위행렬 grip을 줘도 직육면체는 (bot, *ends)를 그대로 쓴다
        _, line, captured = self._make_line(rect_box, {"top", "side2"}, np.eye(4))
        with patch.object(module, "log"):
            line.show_at_inspect("pile0", keep_held=True)
        self.assertEqual(captured, [["bottom", "front", "back"]])

    def test_unnamed_cube_prefers_grasp_clamping_seen_far_face_and_ignores_pre_roll_names(self) -> None:
        module = load_flow_line()
        cube = module.Box("pile1", 4, np.array([125.0, 0.0, 81.0]), np.eye(3), (40, 40, 40))
        # 굴림 전에 'front'가 seen_flats에 있었더라도 현재 자세에서는 top과 side2(y축)만 보았다.
        _, line, captured = self._make_line(cube, {"top", "front", "side2"}, _grip_clamping_y())
        line.cell.observes_face_ids = False
        line._pose_seen_faces = {"top", "side2"}
        g_x = SimpleNamespace(finger_yaw=0.0)              # x축(front/back) 잡기
        g_y = SimpleNamespace(finger_yaw=math.pi / 2)      # y축(side/side2) 잡기 -> 이미 본 side2를 쥠
        line.reachable = Mock(return_value=[g_x, g_y])
        seen_order = []

        def pick_first(_arm, _name, opts, **_kw):
            seen_order.extend(opts)
            return _grip_clamping_y()

        line.grasp_box = Mock(side_effect=pick_first)
        with patch.object(module, "log"):
            line.show_at_inspect("pile1", keep_held=True)
        self.assertIs(seen_order[0], g_y)
        self.assertEqual(captured, [["bottom", "front", "back"]])


if __name__ == "__main__":
    unittest.main()
