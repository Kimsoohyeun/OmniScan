"""정상 상자를 책상 위 정상 자리에 내려놓는 계산과 흐름을 Isaac 없이 시험한다."""

import math
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim_isaac import flow_line
from sim_isaac.cad import specs
from sim_isaac.mock_cell import MockCell
import normal_spot
from cell_logic import Box
from cell_port import Ask, Check, Unconfirmed, Verdict
from config import load_config
from normal_spot import CLEAR, Held, SpotPlanner, blocks, gaps, upright
from so101 import GRIP_DEPTH, rot_z
from stage2_logic import plan_one_grip
from mock_device import BlindDevice, shuffled_box_masks
from tracked_cell import TrackedCell

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL = "workcell_real_setup.yaml"
SHAPES = ("small", "standard", "flat", "long")


def held(size, shift=0.0):
    """길이 방향이 손가락과 직각이 되게 위에서 쥔 상자. shift: 가운데에서 비껴 잡은 거리."""
    height = size[2] - min(22, size[2] - 5) + GRIP_DEPTH
    in_grip = np.eye(4)
    in_grip[:3, :3], in_grip[:3, 3] = rot_z(math.pi / 2), [0, shift, size[2] / 2 - height]
    return Held(size[1], height, in_grip, Box("x", 0, np.zeros(3), np.eye(3), tuple(map(float, size))))


class SpotTest(unittest.TestCase):
    def setUp(self):
        for change in (patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}), patch.object(flow_line.flow, "Features")):  # torch 없이 돈다
            change.start()
            self.addCleanup(change.stop)
        self.cfg = load_config(REAL)
        self.cfg["pile"] = [dict(type=k, product=2, xy=[-60 + 40 * i, 0], layer=0, yaw=0, barcode="top") for i, k in enumerate(SHAPES)]
        self.cell = MockCell(self.cfg)
        self.line = flow_line.LineFlow(self.cfg, cell=self.cell)
        for i in range(len(SHAPES)):
            self.cell.teleport(f"pile{i}", (-600, 200 * i, 30))

    def at_scan(self, kind):
        name = f"pile{SHAPES.index(kind)}"
        height = self.cfg["box_types"][kind][2]
        self.cell.teleport(name, (*self.line.scan_xy, self.line.z0 + height / 2 + 1))
        return name


class Planner(SpotTest):
    def test_fixed_things_match_the_printed_parts(self):
        found = {b.name: b for b in blocks(self.cfg)}
        house = next(p for p in specs.PARTS if p.key == "inspection").bounds
        self.assertEqual(tuple(found["검사 카메라 집"].center[:2]), specs.INSPECTION_CENTER)
        np.testing.assert_allclose(found["검사 카메라 집"].size, house)
        cradle = [p.bounds for p in specs.PARTS if p.key == "cradle"]
        np.testing.assert_allclose(found["크래들"].size, [max(b[i] for b in cradle) for i in (1, 0, 2)])
        self.assertEqual(found["크래들"].center[0] + found["크래들"].size[0] / 2, 230)  # cad/README.md 설치 좌표
        np.testing.assert_allclose(found["컨베이어"].size, [460, specs.FRAME_WIDTH, specs.BELT_Z])
        slope = found["뒤집기 받침 경사"]
        self.assertAlmostEqual((slope.center + slope.rot @ (slope.size * [0, -.5, .5]))[2], specs.FLIP_FAR_Z)
        self.assertEqual(self.line.spot.floor, 0)  # 책상

    def test_area_stays_clear_of_everything_around_it(self):
        area = upright("구역", self.cfg["normal_spot"]["area_x"], self.cfg["normal_spot"]["area_y"], 70)
        solid = [(b.center, b.rot, b.size / 2) for b in blocks(self.cfg)]
        self.assertGreaterEqual(gaps(solid, [area]).min(), CLEAR)

    def test_gaps(self):
        part = [(np.zeros(3), np.eye(3), np.ones(3) * 5)]
        for center, rot, want in (([20, 0, 0], np.eye(3), 10), ([12, 0, 0], rot_z(math.pi / 4), 12 - 5 - 5 * math.sqrt(2)), ([6, 0, 0], np.eye(3), -4)):
            other = normal_spot.Block("x", np.array(center, float), np.full(3, 10.0), rot)
            self.assertAlmostEqual(gaps(part, [other])[0, 0], want)

    def test_every_box_size_has_a_place(self):
        planner, (xs, ys) = self.line.spot, self.line.spot.area
        for kind, size in self.cfg["box_types"].items():
            grips = [held(size, s) for s in ((-25, 25) if size[0] > 100 else (0,))]  # 긴 상자는 비껴 쥐어야 한다
            found = [(h, planner.find(h)) for h in grips]
            h, spot = next(((h, s) for h, s in found if s), (None, None))
            self.assertIsNotNone(spot, kind)
            poses, box = planner.poses(h, spot.xy, spot.finger_yaw)
            self.assertGreaterEqual(planner.path_gap(poses, planner.blocks, h)[0], CLEAR)
            foot = box.footprint()
            self.assertTrue(np.all(foot >= [xs[0], ys[0]]) and np.all(foot <= [xs[1], ys[1]]), kind)
            self.assertAlmostEqual(math.remainder(box.yaw - spot.yaw, math.pi), 0)
            # 상자는 둘레 물체보다 높은 곳에서 곧게 내려온다
            grip = [planner.kin.grip(q, planner.grip_offset(h.width))[:3, 3] for q, _, holding in poses if holding]
            self.assertLess(np.ptp(np.array(grip)[:, :2], axis=0).max(), 0.1)
            self.assertGreaterEqual(max(g[2] for g in grip) - h.height, planner.over)

    def test_next_box_keeps_away_from_the_last_one(self):
        planner, h = self.line.spot, held(self.cfg["box_types"]["small"])
        _, first = planner.poses(h, planner.find(h).xy, planner.find(h).finger_yaw)
        spot = planner.find(h, [first])
        if spot is not None:
            poses, second = planner.poses(h, spot.xy, spot.finger_yaw)
            self.assertGreaterEqual(planner.path_gap(poses, [first], h)[0], CLEAR)
        everywhere = [Box("full", 0, np.array([282.0, -95.0, 20.0]), np.eye(3), (95.0, 159.0, 40.0))]
        self.assertIsNone(planner.find(h, everywhere))


class Flow(SpotTest):
    def test_only_the_real_setup_uses_it(self):
        cfg = load_config("workcell_stage2_fast.yaml")
        self.assertNotIn("normal_spot", cfg)
        line = flow_line.LineFlow(cfg, cell=MockCell(cfg))
        self.assertIsNone(line.spot)
        self.assertNotIn("spot_placed", line.stats)

    def test_normal_box_ends_on_the_desk(self):
        for kind in ("small", "long"):
            name = self.at_scan(kind)
            self.line._finish_normal_on_belt(name)
            box = self.cell.box(name)
            self.assertAlmostEqual(box.bottom, 0, delta=1.5)
            self.assertTrue(self.line.spot.inside(box))
            self.assertEqual(self.line.outcomes[-1]["result"], "normal")
            self.assertIn(name, self.line.finished)
            self.assertFalse(self.line.done)  # 벨트로 내보낼 것이 없다
        self.assertEqual((self.line.stats["spot_placed"], self.line.stats["spot_emptied"]), (2, 1))

    def test_box_the_grip_cannot_place_is_gripped_again(self):
        name, arm = self.at_scan("long"), self.cell.arms["arm2"]
        box = self.cell.box(name)
        middle = [g for g in self.line.reachable("arm2", box, []) if g.shift == 0]
        in_grip = self.line.grasp_box(arm, name, middle, record=False)
        self.line._place_held_to_exit(name, in_grip, 0.0, (0.0, math.pi))
        self.assertEqual(self.line.outcomes[-1]["result"], "normal")
        self.assertEqual(list(self.line.spot_boxes), [name])

    def test_full_spot_is_emptied_in_one_call(self):
        asked = []
        with patch.object(self.cell, "ask_person", side_effect=lambda name, why, also=(): asked.append((name, also, why, dict(self.line._arm_holding)))):
            self.line.spot_boxes = {n: Box(n, 0, np.array([282.0, y, 20.0]), np.eye(3), (90.0, 70.0, 40.0)) for n, y in (("a", -55.0), ("b", -135.0))}
            self.line._finish_normal_on_belt(self.at_scan("small"))
        self.assertEqual(asked, [("a", ("b",), flow_line.SPOT_FULL_WHY, {})])  # 팔이 빈손일 때 한 번만 부른다
        self.assertEqual(list(self.line.spot_boxes), ["pile0"])
        stats = self.line.stats
        self.assertEqual((stats["spot_emptied"], stats["spot_emptied_boxes"], stats["human_removed"]), (1, ["a", "b"], 0))

    def test_box_seen_in_the_area_is_avoided(self):
        self.cell.observed = {"left": Box("left", 0, np.array([282.0, -95.0, 20.0]), np.eye(3), (95.0, 159.0, 40.0)),
                              "belt": Box("belt", 0, np.array([0.0, 0.0, 95.0]), np.eye(3), (70.0, 40.0, 40.0))}
        self.assertEqual(list(self.line.boxes_in_spot()), ["left"])

    def test_not_normal_until_it_is_seen_there(self):
        real = self.cell.confirm
        for check in (Check.NO, Check.UNKNOWN):
            answer = lambda ask, name, *, arm=None, check=check: Verdict(check, "시험") if ask is Ask.PLACED else real(ask, name, arm=arm)  # noqa: E731
            with patch.object(self.cell, "confirm", side_effect=answer), self.assertRaises(Unconfirmed):
                self.line._finish_normal_on_belt(self.at_scan("small"))
            self.assertFalse(self.line.outcomes or self.line.spot_boxes or self.line.finished)

    def test_box_in_the_area_does_not_hide_the_inspect_camera(self):
        (x0, x1), (y0, y1) = self.line.spot.area
        self.cell.teleport("pile0", ((x0 + x1) / 2, y1 - 35, 35), math.pi / 2)
        self.line.finished.add("pile0")
        self.assertEqual(self.line._inspect_removal_candidates(), [])
        self.cell.teleport("pile0", (*specs.INSPECTION_CENTER, 90))
        self.assertEqual([b.id for b in self.line._inspect_removal_candidates()], ["pile0"])

    def test_one_grip_goes_straight_to_the_spot(self):
        kw = dict(dims=(70, 40, 40), turntable_gap=69, table_busy=False, reinducted=False, code_on_top=False,
                  inspect_code_unrollable=False, inspect_found_new_code=False, can_place_exit=False)
        self.assertEqual(plan_one_grip({"result": "normal"}, **kw).action, "place_scan")
        self.assertEqual(plan_one_grip({"result": "normal"}, exit_to_spot=True, **kw).action, "direct_exit")
        self.assertEqual(plan_one_grip({"result": "hold"}, exit_to_spot=True, **kw).action, "direct_turntable")


class Tracked(SpotTest):
    """정답을 숨긴 셀이 바닥 높이가 다른 구역을 알아보고 놓인 것을 확인한다."""

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(3)
        self.tracked = TrackedCell(BlindDevice(self.cell), self.cfg, shuffled_box_masks(rng))
        self.line = flow_line.LineFlow(self.cfg, cell=self.tracked)

    def test_each_zone_measures_from_its_own_floor(self):
        spots = {"spot": (282, -95, 0), "storage": (*self.cfg["isolation"]["trays"][1]["xy"], specs.TRAY_FLOOR),
                 "table": (0, specs.TABLE_CENTER_Y, specs.TABLE_Z), "belt": (-60, 0, specs.BELT_Z)}
        for (zone, (x, y, floor)), kind in zip(spots.items(), ("small", "standard", "flat", "long")):
            self.cell.teleport(f"pile{SHAPES.index(kind)}", (x, y, floor + self.cfg["box_types"][kind][2] / 2 + 0.5))
        self.tracked.look()
        seen = {t.zone: t for t in self.tracked.ledger._tracks.values()}
        self.assertEqual(set(seen), set(spots))
        for (zone, (x, y, floor)), kind in zip(spots.items(), ("small", "standard", "flat", "long")):
            self.assertEqual(seen[zone].kind, kind)
            np.testing.assert_allclose(seen[zone].pose.center[:2], [x, y], atol=4)
            self.assertAlmostEqual(seen[zone].pose.bottom, floor, delta=6)

    def test_box_on_the_desk_is_confirmed(self):
        for kind in ("small", "long"):
            self.at_scan(kind)
            self.tracked._person = lambda name, pose, why: [self.cell.teleport(b, (-600, 200, 30)) for b in ("pile0",)]
            self.tracked.look()
            name = self.tracked.pile()[0].id
            self.line._finish_normal_on_belt(name)
            self.assertEqual(self.line.outcomes[-1]["result"], "normal")
            self.assertEqual(self.tracked.ledger.box(name).zone, "spot")
            self.assertFalse(self.tracked.pile())


if __name__ == "__main__":
    unittest.main()
