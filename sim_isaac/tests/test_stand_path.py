"""합판 받침과 낮은 트레이 턱에서 상자 운반 높이·여유와 신상품 트레이 재집기를 확인한다."""

import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sim_isaac import flow_line
from arm_motion import Unreachable
from arm_stands import STAND_CLEAR, StandBlock, stand_blocks, stand_clear_z
from config import load_config
from incline import tray_walls
from mock_cell import MockCell
from normal_spot import Block, SpotPlanner, gaps
from place_path import stand_place_candidates
from so101 import OPEN_GAP, hand_parts
from stand_motion import StandMotion

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL, LINE = "workcell_real_setup.yaml", "workcell_line.yaml"
NAME = "pile0"


def _measure_move(line, arm, move, obstacles, walls=()):
    """관절 이동을 2도 간격으로 표본화해 받침·트레이 턱과의 최소 3D 분리축 거리를 잰다."""
    parts = []
    source = arm._send
    model = SpotPlanner(line.cfg, arm.kin, line.grip_offset)
    if arm.name == "arm1":
        model.camera = []
    prev, held = None, None

    def record():
        nonlocal prev, held
        source()
        carrying = bool(arm.held)
        if prev is not None and np.max(np.abs(arm.actual - prev)) < math.radians(2) and held == carrying:
            return
        prev, held = arm.actual.copy(), carrying
        hand = [("gripper_link", c, r, h) for _, c, r, h in hand_parts(float(arm.actual[-1]), model.trim, model.thickness)]
        parts.extend((arm.links[n][:3, :3] @ c + arm.links[n][:3, 3], arm.links[n][:3, :3] @ r, h)
                     for n, c, r, h in (*model.links, *hand, *model.camera))
        if carrying:
            b = line.cell.box(NAME)
            parts.append((b.center, b.rot, np.asarray(b.size) / 2))

    with patch.object(arm, "_send", record):
        ok = move()
        record()

    def min_gap(others):
        if not others or not parts:
            return math.inf
        return float(np.min([gaps(parts[i:i + 200], others).min(axis=0) for i in range(0, len(parts), 200)]))

    return ok, min_gap(obstacles), min_gap(walls)


def _reset(line, xyz, yaw=0.0, roll=0.0):
    cell = line.cell
    cell.teleport(NAME, xyz, yaw=yaw, roll=roll)
    for arm in cell.arms.values():
        arm.actual[:] = [*arm.park_q, math.radians(40)]
        arm.target[:] = arm.actual
        arm.links = arm.kin.links(arm.park_q)
    line._arm_holding.clear()
    line.held.clear()
    line._plan_box.clear()
    line.finished.clear()
    line.spot_boxes.clear()


class StandPathClearanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for change in (
            patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}),
            patch.object(flow_line.flow, "Features"),
            patch.object(flow_line.flow, "OUT", Path(tmp.name)),
        ):
            change.start()
            self.addCleanup(change.stop)
        self.cfg = load_config(REAL)

    def _make_line(self, kind="standard"):
        cfg = dict(self.cfg, pile=[{"type": kind, "product": 9, "xy": [0, 0], "layer": 0, "yaw": 0, "barcode": "top"}])
        cell = MockCell(cfg)
        line = flow_line.LineFlow(cfg, cell=cell)
        line.plan_log = lambda *a, **k: None
        return line

    def test_pick_near_arm1_stand_keeps_clear(self):
        """상류 모서리와 +y 벨트 가장자리에서 명령된 집기 경로의 여유를 잰다."""
        obstacles = stand_blocks(self.cfg, "arm1") + stand_blocks(self.cfg, "arm2")
        for kind, x, y, yaw in (("cube", -194, 27.2, 4.5), ("tiny", -185, 30.3, -8)):
            with self.subTest(kind=kind):
                line = self._make_line(kind)
                height = self.cfg["box_types"][kind][2]
                _reset(line, (x, y, line.z0 + height / 2), math.radians(yaw))
                arm = line.cell.arms["arm1"]
                b = line.cell.box(NAME)
                options = line.arm1_grasps(b, [b])
                _, gap, _ = _measure_move(
                    line, arm, lambda: line.grasp_box(arm, NAME, options, record=False), obstacles,
                )
                self.assertGreaterEqual(gap, STAND_CLEAR)

    def test_tilted_box_on_flip_plate_is_still_reachable(self):
        """뒤집기 받침에서 12도 기운 상자는 받침에서 멀다. 받침 검사를 켜도 집기 후보가 줄지 않아야 한다."""
        for kind in ("cube", "standard", "small", "tiny"):
            with self.subTest(kind=kind):
                line = self._make_line(kind)
                _reset(line, (125, -100.3, line.z0 + 27), roll=math.radians(-12))
                b = line.cell.box(NAME)
                tilt = flow_line.PLATE_MAX_TILT
                checked = line.reachable("arm2", b, [b], tilt)
                with patch.object(line, "stand_motions", {}):
                    plain = line.reachable("arm2", b, [b], tilt)
                self.assertGreater(len(plain), 0)
                self.assertEqual(len(checked), len(plain))

    def test_release_opens_less_or_stops_near_wall(self):
        """놓을 자리 옆에 벽이 있으면 5mm가 남게 덜 벌리고, 더 가까우면 팔을 움직이기 전에 멈춘다."""
        for distance, fits in ((48.0, True), (36.0, False)):
            with self.subTest(distance=distance):
                line = self._make_line("standard")
                arm = line.cell.arms["arm2"]
                _reset(line, (125, 0, line.z0 + 21))
                b = line.cell.box(NAME)
                bg = line.grasp_box(arm, NAME, line.reachable("arm2", b, [b]), record=False)
                line.lift_to_carry(arm, line.z0 + 40, NAME, bg)
                wall = [StandBlock("벽", (60.0, 190.0), (-distance - 4, -distance), (0.0, line.z0 + 25.0))]
                line.stands, line.stand_motions = wall, {"arm2": StandMotion(line.cfg, "arm2", arm.kin, wall)}
                before = arm.target.copy()

                def place():
                    line.place(arm, NAME, bg, (125, 0), 0.0, line.z0)
                    return True

                if fits:
                    with patch.object(arm, "gripper", wraps=arm.gripper) as gripper:
                        _, gap, _ = _measure_move(line, arm, place, wall)
                    self.assertGreaterEqual(gap, STAND_CLEAR)
                    self.assertLess(gripper.call_args_list[0].args[0], line.jaw_angle(OPEN_GAP) - 0.05)
                else:
                    with self.assertRaises(Unreachable):
                        place()
                    np.testing.assert_array_equal(arm.target, before)

    def test_six_real_box_types_clear_stands_and_tray_lips(self):
        """실물 6종(long 제외)은 턴테이블·격리 트레이 셋에 놓일 때 합판 받침과 5mm 이상, 트레이 턱과 4mm 이상 떨어진다."""
        obstacles = stand_blocks(self.cfg, "arm1") + stand_blocks(self.cfg, "arm2")
        table_xy = self.cfg["turntable"]["center_xy"]
        trays = {t["name"]: t["xy"] for t in self.cfg["isolation"]["trays"]}
        for kind, (_, _, height) in self.cfg["box_types"].items():
            if kind == "long":
                continue
            line = self._make_line(kind)
            arm1, arm2 = line.cell.arms["arm1"], line.cell.arms["arm2"]
            table_start = (*table_xy, line.table_z + height / 2 + 1)
            scan = (*line.scan_xy, line.z0 + height / 2 + 1)
            infeed = (-125, 0, line.z0 + height / 2 + 1)

            def do_place(arm, dest, surface, zone):
                b = line.cell.box(NAME)
                bg = line.grasp_box(arm, NAME, line.reachable(arm.name, b, [b]), record=False)
                self.assertIsNotNone(bg, (kind, arm.name, zone))
                line.lift_to_carry(arm, line.z0 + 40, NAME, bg)
                line.place(arm, NAME, bg, dest, 0.0, surface, zone=zone)
                return float(np.linalg.norm(line.cell.box(NAME).center[:2] - dest)) < 20.0

            cases = [
                ("arm1_table", arm1, infeed, table_xy, line.table_z, "table", ()),
                ("arm2_table", arm2, scan, table_xy, line.table_z, "table", ()),
            ]
            for tray_name in ("new_product", "item_damage", "barcode_damage"):
                xy = trays[tray_name]
                arm = arm1 if xy[0] < 0 else arm2
                walls = [Block("트레이 턱", np.array(c), np.array(size), np.eye(3)) for c, size in tray_walls(self.cfg, xy)]
                cases.append((tray_name, arm, table_start, xy, line.tray_z, "storage", walls))

            for label, arm, start_xyz, dest, surface, zone, walls in cases:
                with self.subTest(kind=kind, op=label):
                    _reset(line, start_xyz)
                    ok, stand_gap, tray_gap = _measure_move(
                        line, arm, lambda a=arm, d=dest, s=surface, z=zone: do_place(a, d, s, z), obstacles, walls
                    )
                    self.assertTrue(ok)
                    self.assertGreaterEqual(stand_gap, STAND_CLEAR - 0.05)
                    if walls:
                        self.assertGreaterEqual(tray_gap, 4.0)

    def test_no_stand_config_leaves_stand_clear_z_inactive(self):
        line_cfg = load_config(LINE)
        cfg = dict(line_cfg, pile=[{"type": "standard", "product": 9, "xy": [0, 0], "layer": 0, "yaw": 0, "barcode": "top"}])
        line = flow_line.LineFlow(cfg, cell=MockCell(cfg))
        self.assertEqual(line.stands, [])
        kin = line.cell.arms["arm1"].kin
        self.assertIsNone(stand_clear_z([], kin, line.grip_offset(40), (80, 40, 40), np.eye(4), (-125, 0, 140), (0, 170, 140), 0.0))

    def test_unreachable_high_stand_raises_before_moving(self):
        """받침이 너무 높아 위로 넘지 못하면 낮게 지나가지 않고, 팔을 움직이기 전에 Unreachable을 낸다."""
        line = self._make_line("standard")
        arm = line.cell.arms["arm1"]
        _reset(line, (-125, 0, line.z0 + 21))
        b = line.cell.box(NAME)
        bg = line.grasp_box(arm, NAME, line.reachable("arm1", b, [b]), record=False)
        line.lift_to_carry(arm, line.z0 + 40, NAME, bg)
        tcp = line.tcp_of(NAME)
        cur = arm.kin.grip(arm.target[:-1], tcp)
        start, cur_yaw = cur[:3, 3], math.atan2(cur[1, 0], cur[0, 0])
        goal = np.array([*self.cfg["turntable"]["center_xy"], line.table_z + 21.0])
        axis = b.lying[0]
        held = math.atan2(bg[1, axis], bg[0, axis])
        held_w, held_h = line.held_dims(NAME)
        # 윗면 240mm 가상 받침은 팔이 넘지 못하므로 후보가 없어야 한다.
        tall_stand = [StandBlock("높은 장애물", (-208.0, -53.0), (68.0, 232.0), (0.0, 240.0))]
        cands = stand_place_candidates(
            arm.kin, tcp, lambda p, fy: line.release_tcp(arm, p, fy, held_w),
            start, arm.target[:-1], cur_yaw, goal, 0.0, held, b.size, bg, held_h,
            (0.0, math.pi), line.carry_height(line.table_z, NAME), line.table_z + held_h + 5, tall_stand,
        )
        self.assertEqual(cands, [])
        before = arm.target.copy()
        with patch.object(line, "stands", tall_stand), self.assertRaises(Unreachable):
            line.place(arm, NAME, bg, self.cfg["turntable"]["center_xy"], 0.0, line.table_z, zone="table")
        np.testing.assert_array_equal(arm.target, before)
        # 팔이 닿지 않는 먼 자리는 지금처럼 Unreachable을 올린다.
        with self.assertRaises(Unreachable):
            line.place(arm, NAME, bg, (-500.0, 500.0), 0.0, line.z0)

    def test_reinduct_tiny_box_from_new_product_tray(self):
        """신상품 트레이에 잠시 둔 tiny 상자를 Arm 1이 다시 집어 벨트에 올릴 수 있어야 한다(real-2 pile4 회귀 방지)."""
        line = self._make_line("tiny")
        arm1 = line.cell.arms["arm1"]
        obstacles = stand_blocks(self.cfg, "arm1") + stand_blocks(self.cfg, "arm2")
        tray_xy = next(t["xy"] for t in self.cfg["isolation"]["trays"] if t["name"] == "new_product")
        for roll_deg in (0.0, 90.0):
            with self.subTest(roll_deg=roll_deg):
                h = 25.0 if roll_deg == 0.0 else 30.0
                _reset(line, (*tray_xy, line.tray_z + h / 2 + 1), roll=math.radians(roll_deg))
                b = line.cell.box(NAME)
                self.assertGreater(len(line.reachable("arm1", b, [b])), 0)
                ok, stand_gap, _ = _measure_move(
                    line, arm1, lambda: (line.move_box("arm1", NAME, (-80.0, 0.0)) or True), obstacles
                )
                self.assertTrue(ok)
                self.assertLess(float(np.linalg.norm(line.cell.box(NAME).center[:2] - [-80.0, 0.0])), 20.0)
                self.assertGreaterEqual(stand_gap, STAND_CLEAR - 0.05)


if __name__ == "__main__":
    unittest.main()
