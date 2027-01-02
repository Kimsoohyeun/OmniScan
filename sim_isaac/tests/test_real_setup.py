"""실물 설정(workcell_real_setup.yaml)이 출력 부품 치수와 맞고, 모의 셀과 흐름 코드가 그 치수를 쓰는지 확인한다."""

import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from sim_isaac import flow_line
from sim_isaac.cad import plywood, specs
from arm_stands import stand_blocks
from sim_isaac.mock_cell import MockCell
from config import load_config
from incline import flip_edge_y, side_guides, side_rails, spot_z, table_z, tray_z
from mock_render import fixtures
from place_path import release_offset
from so101 import GRIP_DEPTH
from trials import HAND_SIDE, corners, inside, make_pile, overlap

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL, LINE = "workcell_real_setup.yaml", "workcell_line.yaml"


def one_box(cfg, xy=(0, 0), yaw=0):
    return dict(cfg, pile=[dict(type="small", product=2, xy=list(xy), layer=0, yaw=yaw, barcode="top")])


class RealSetupMatchesPrintedParts(unittest.TestCase):
    """cad/specs.py나 설정 한쪽만 고치면 실패한다."""

    def setUp(self):
        self.cfg = load_config(REAL)
        self.cams = self.cfg["cameras"]

    def test_belt_and_arm_stands(self):
        belt = self.cfg["belt"]
        self.assertEqual(self.cfg["plane_height"], specs.BELT_Z)
        self.assertEqual(self.cfg["plane_height"] + self.cfg["arm_riser"], specs.ARM_Z)
        self.assertEqual(belt["width"], specs.BELT_WIDTH)
        self.assertEqual([self.cfg[a]["axis_xy"] for a in ("arm1", "arm2")], [[x, specs.ARM_AXES_Y] for x in specs.ARM_AXES_X])
        self.assertNotIn("downhill_deg", belt)  # 크래들로 수평을 맞춘다
        rail, drop = belt["side_rail_mm"]
        self.assertEqual(belt["width"] / 2 + rail, specs.FRAME_WIDTH / 2)
        self.assertEqual(self.cfg["plane_height"] - drop, specs.FRAME_RAIL_Z)
        self.assertLessEqual(belt["side_ledge_mm"], rail)
        self.assertEqual(HAND_SIDE, belt["width"] / 2 + belt["side_ledge_mm"])

    def test_plywood_stands(self):
        cell = MockCell(one_box(self.cfg))
        for arm, stand in zip(("arm1", "arm2"), plywood.STANDS, strict=True):
            with self.subTest(arm=arm):
                actual = stand_blocks(self.cfg, arm)
                expected = plywood.collision_envelope(stand)
                self.assertEqual([block.name for block in actual], [block.name for block in expected])
                self.assertEqual(max(block.z[1] for block in actual if block.name == "윗판"), specs.ARM_Z)
                for block, cad in zip(actual, expected, strict=True):
                    np.testing.assert_allclose((block.x, block.y, block.z), (cad.x, cad.y, cad.z), atol=0.0001, rtol=0)
                    self.assertTrue(any(np.allclose(s.center, block.center) and np.allclose(s.size, block.size)
                                        for s in cell._fixed), block.name)

    def test_side_guides(self):
        belt = self.cfg["belt"]
        gap, rise = belt["guide_mm"]
        self.assertEqual(belt["width"] / 2 + gap, specs.FRAME_WIDTH / 2)  # 프레임 옆벽 바깥에 붙인다
        self.assertEqual(rise, specs.GUIDE_RISE)
        for lo, hi in belt["guide_x_mm"].values():
            self.assertEqual(hi - lo, specs.GUIDE_LENGTH)
        self.assertEqual([sum(belt["guide_x_mm"][k]) / 2 for k in ("front", "back")], [-35, 0])  # cad/README.md 설치 좌표
        for (_, y, _), (_, thick, _) in side_guides(belt, specs.BELT_Z):
            self.assertEqual((abs(y) - thick / 2, thick), (specs.FRAME_WIDTH / 2, specs.GUIDE_THICKNESS))

    def test_flip_plate(self):
        plate = self.cfg["flip_plate"]
        (x, y), (length, depth) = plate["center_xy"], plate["size"]
        part = next(p for p in specs.PARTS if p.key == "flip")
        self.assertEqual((x, plate["edge_y"]), specs.FLIP_ORIGIN)
        self.assertEqual((length, depth), part.bounds[:2])
        self.assertEqual(y + depth / 2, plate["edge_y"] + specs.FLIP_RUNOUT)
        self.assertEqual(y + depth / 2, -specs.FRAME_WIDTH / 2)
        self.assertEqual(y - depth / 2, plate["edge_y"] - specs.FLIP_LENGTH)
        self.assertEqual(plate["incline"], specs.FLIP_ANGLE)
        self.assertGreaterEqual(x - length / 2 - self.cfg["belt"]["guide_x_mm"]["front"][1], 5)

    def test_trays_and_turntable(self):
        trays = {t["name"]: tuple(t["xy"]) for t in self.cfg["isolation"]["trays"]}
        self.assertEqual(tuple(trays[k] for k in ("new_product", "item_damage", "barcode_damage")), specs.TRAY_CENTERS)
        part = next(p for p in specs.PARTS if p.key == "tray")
        self.assertEqual([v + 8 for v in self.cfg["isolation"]["size"]], list(part.bounds[:2]))  # 벽 4mm
        self.assertEqual(self.cfg["turntable"]["center_xy"], [0, specs.TABLE_CENTER_Y])
        self.assertEqual(table_z(self.cfg), specs.TABLE_Z)
        isolation = self.cfg["isolation"]
        self.assertEqual(tray_z(self.cfg), specs.TRAY_FLOOR)
        self.assertEqual(isolation["wall_mm"], [(part.bounds[0] - isolation["size"][0]) / 2, part.bounds[2] - specs.TRAY_FLOOR])

    def test_heights_are_the_belt_height_unless_configured(self):
        cfg = load_config(LINE)
        self.assertEqual({table_z(cfg), tray_z(cfg), spot_z(cfg)}, {cfg["plane_height"]})

    def test_cameras(self):
        inspect, table = self.cams["inspect"], self.cams["table"]
        self.assertEqual(tuple(inspect["eye"][:2]), specs.INSPECTION_CENTER)
        self.assertEqual(inspect["eye"][2] + specs.BELT_Z, specs.LENS_Z)
        self.assertEqual(inspect["plate_z"] + specs.BELT_Z, specs.ACRYLIC_Z)
        mast_y, lens_y, lens_z = specs.table_camera_position(3 * specs.MAST_PLATE_THICKNESS)
        np.testing.assert_allclose(table["eye"], [0, lens_y, lens_z - specs.BELT_Z], atol=0.01)
        np.testing.assert_allclose(table["target"], [0, specs.TABLE_CENTER_Y, specs.TABLE_Z - specs.BELT_Z])
        self.assertAlmostEqual(table["mount_xy"][1], mast_y, places=2)
        look = np.subtract(table["target"], table["eye"])
        self.assertAlmostEqual(math.degrees(math.atan2(-look[2], -look[1])), specs.TABLE_CAMERA_TILT, places=1)
        self.assertEqual({table["hfov"], inspect["hfov"]}, {specs.TABLE_CAMERA_FOV})
        self.assertEqual(self.cams["top"]["eye"], [0, 60, 600])  # cad/README.md 12번

    def test_stage2_settings_of_the_real_cell(self):
        self.assertEqual(self.cams["wrist"]["color_mode"], "mono")
        fast = load_config("workcell_stage2_fast.yaml")
        self.assertEqual(self.cfg["stage2"], fast["stage2"])
        for key in ("wrist", "assist"):
            self.assertEqual(self.cams[key], fast["cameras"][key])


class PlateIsSeparateFromBeltWidth(unittest.TestCase):
    def setUp(self):
        for change in (patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}), patch.object(flow_line.flow, "Features")):  # torch 없이 돈다
            change.start()
            self.addCleanup(change.stop)
        self.lines = {}
        for name in (REAL, LINE):
            cfg = one_box(load_config(name), (250, 0))
            self.lines[name] = flow_line.LineFlow(cfg, cell=MockCell(cfg))

    def test_turntable_uses_the_inboard_overhang(self):
        line = self.lines[REAL]
        self.assertEqual(line.table_stand_gap(40), 53)
        self.assertEqual(line.table_stand_gap(10), 67)
        self.assertEqual(self.lines[LINE].table_stand_gap(40), 69)

    def test_default_edge_is_the_belt_edge(self):
        cfg = load_config(LINE)
        self.assertEqual(flip_edge_y(cfg), -75)
        cfg["belt"]["width"] = 100
        self.assertEqual(flip_edge_y(cfg), -50)
        self.assertEqual(flip_edge_y(load_config(REAL)), specs.FLIP_ORIGIN[1])

    def test_program_surface_matches_the_printed_plate(self):
        line = self.lines[REAL]
        for y, z in ((0, specs.BELT_Z), (-specs.FRAME_WIDTH / 2, specs.BELT_Z), (specs.FLIP_ORIGIN[1], specs.BELT_Z),
                     (specs.FLIP_ORIGIN[1] - specs.FLIP_LENGTH, specs.FLIP_FAR_Z)):
            self.assertAlmostEqual(line.plate_z(y), z)
        for height, gap in ((25, 40), (30, 40), (40, 35), (50, 30)):
            pivot = line.plate_pivot(height)
            np.testing.assert_allclose(pivot, [specs.FLIP_ORIGIN[0], specs.FLIP_ORIGIN[1] - gap,
                                               specs.BELT_Z + gap * math.tan(math.radians(specs.FLIP_ANGLE))])

    def test_mock_cell_plate_matches_the_printed_plate(self):
        cfg = load_config(REAL)
        plate = [s for s in fixtures(cfg) if tuple(s.color) == (140, 145, 153)]
        base = next(s for s in plate if s.rot is None)
        slope = next(s for s in plate if s.rot is not None)
        self.assertEqual((base.center[1] + base.size[1] / 2, base.center[1] - base.size[1] / 2), (-50, -175))
        top = np.array([[0, y * slope.size[1] / 2, slope.size[2] / 2] for y in (1, -1)]) @ slope.rot.T + slope.center
        np.testing.assert_allclose(top[:, 1:], [[-75, specs.BELT_Z], [-175, specs.FLIP_FAR_Z]], atol=1e-6)
        cell = MockCell(one_box(cfg))
        for y, tilt in ((-62, 0), (-110, specs.FLIP_ANGLE)):  # 평탄부에서는 반듯하고 경사에서는 12도로 눕는다
            cell.teleport("pile0", (125, y, specs.BELT_Z + 60))
            cell.land("pile0")
            self.assertAlmostEqual(math.degrees(cell.box("pile0").tilt), tilt, places=4)

    def test_arm_poses_equal_the_verified_layout(self):
        """받침과 팔의 상대 자리가 150mm 설정과 같으므로, 굴리는 관절값도 높이 차이 15mm를 빼면 같다."""
        paths = []
        for name in (REAL, LINE):
            line = self.lines[name]
            kin, width, height = line.cell.arms["arm2"].kin, 40.0, 40.0
            tcp, pivot = line.grip_offset(width), line.plate_pivot(height)
            grip = pivot + line.tilt_about_x([0.0, -width / 2, height - line.roll_depth(height) + GRIP_DEPTH], line.plate_incline)
            limit = line.roll_limit(height, width)
            path = line.roll_path(kin, grip, pivot, 0.0, tcp, limit, start=line.plate_incline)
            self.assertGreaterEqual(limit, math.degrees(math.atan2(width, height)) + flow_line.ROLL_MARGIN)
            for q in path[::5]:
                self.assertGreaterEqual(line.finger_low(kin, q), 1)
            paths.append(np.array(path))
        np.testing.assert_allclose(paths[0], paths[1], atol=1e-9)

    def test_trays_leave_both_finger_directions(self):
        line = self.lines[REAL]
        for tray in line.cfg["isolation"]["trays"]:
            kin = line.cell.arms[flow_line.TRAY_ARM[tray["name"]]].kin
            for kind in ("standard", "tiny"):
                _, width, height = line.cfg["box_types"][kind]
                for shift in (-3, 3):  # 손으로 놓는 트레이의 자리 오차
                    point = np.array([tray["xy"][0], tray["xy"][1] + shift, line.tray_z + height - 20 + GRIP_DEPTH])
                    for yaw in (math.pi / 2, -math.pi / 2):
                        self.assertIsNotNone(kin.solve_down(point, yaw, line.grip_offset(width)), (tray, kind, shift, yaw))
                        self.assertIsNotNone(release_offset(kin, line.grip_offset, point, yaw, width), (tray, kind, shift, yaw))


class SideFixtures(unittest.TestCase):
    def setUp(self):
        for change in (patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}), patch.object(flow_line.flow, "Features")):  # torch 없이 돈다
            change.start()
            self.addCleanup(change.stop)

    def test_only_drawn_when_configured(self):
        belt = load_config(LINE)["belt"]
        self.assertEqual((side_rails(belt, 60), side_guides(belt, 60)), ([], []))
        old = dict(belt, guide_mm=[7.5, 8])
        self.assertEqual(side_guides(old, 60), [])

    def test_box_rests_on_the_lower_rail(self):
        cell = MockCell(one_box(load_config(REAL)))
        for y, bottom in ((40, 0), (45, -2.5)):
            cell.teleport("pile0", (100, y, specs.BELT_Z + 50))
            cell.settle_box("pile0")
            self.assertAlmostEqual(cell.box("pile0").bottom - specs.BELT_Z - 1, bottom)

    def test_guide_stops_a_pushed_box_and_props_a_dropped_one(self):
        cell = MockCell(one_box(load_config(REAL)))
        for x, free in ((0, False), (-150, True)):  # 뒤 가이드는 x -55~55에만 있다
            cell.teleport("pile0", (x, 32, specs.BELT_Z + 21))
            self.assertEqual(cell._guide_push(cell.box("pile0")), 0 if free else -2)
        cell.teleport("pile0", (0, 34, specs.BELT_Z + 60))
        cell.land("pile0")
        self.assertAlmostEqual(cell.box("pile0").bottom, specs.BELT_Z + specs.GUIDE_RISE + 1)

    def test_parked_arms_do_not_hold_up_the_turntable_photos(self):
        """상판이 높아져 화면에 팔 받침이 걸쳐도 기다리지 않는다. 팔이 가운데로 들어오면 기다린다."""
        cell = MockCell(one_box(load_config(REAL)))
        line = flow_line.LineFlow(cell.cfg, cell=cell)
        hull = line.table_hull(40 + 15)
        self.assertFalse(line.table_blocked(hull))
        arm = cell.arms["arm2"]
        point = [*cell.cfg["turntable"]["center_xy"], specs.TABLE_Z + 30]
        arm.actual[:-1] = next(q for yaw in np.linspace(-math.pi, math.pi, 13)
                               if (q := arm.kin.solve_down(point, yaw, line.grip_offset(40))) is not None)
        self.assertTrue(line.table_blocked(hull))


class HandPile(unittest.TestCase):
    def test_piles_a_person_can_stack_on_the_real_belt(self):
        real, wide = load_config(REAL), load_config(LINE)
        for seed in range(6):
            pile, same = make_pile(seed, real, "hand"), make_pile(seed, wide, "hand")
            spot = ("xy", "yaw", "z")
            self.assertEqual(*([{k: v for k, v in e.items() if k not in spot} for e in p] for p in (pile, same)))
            self.assertIn(len(pile), (3, 4, 5))
            poly = [corners(np.array(e["xy"]), real["box_types"][e["type"]], e["yaw"]) for e in pile]
            for i, (e, p) in enumerate(zip(pile, poly)):
                self.assertLessEqual(np.abs(p[:, 1]).max(), HAND_SIDE)
                self.assertGreaterEqual(p[:, 0].min(), -95)  # 벨트 시작(더미 자리에서 -102.5)보다 안쪽
                self.assertLessEqual(e["layer"], 1)
                for j in range(i):
                    if pile[j]["layer"] == e["layer"]:
                        self.assertFalse(overlap(p, poly[j]))
                if e["layer"]:
                    self.assertNotEqual(e["type"], "long")
                    below = [(q, real["box_types"][o["type"]][2]) for q, o in zip(poly, pile) if o["layer"] == 0 and overlap(p, q)]
                    self.assertEqual(e["z"], max(h for _, h in below))
                    self.assertTrue(any(h == e["z"] and inside(q, np.array([e["xy"]])) for q, h in below))


if __name__ == "__main__":
    unittest.main()
