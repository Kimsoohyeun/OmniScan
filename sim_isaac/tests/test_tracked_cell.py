"""정답을 숨긴 TrackedCell의 확인·추적·감싸기 계약을 검증한다."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

_SIM = str(Path(__file__).resolve().parents[1])
if _SIM not in sys.path:
    sys.path.insert(0, _SIM)

import flow_line
from box_ledger import BoxLedger, Check, DepthSurface, Detection, Observation, Region
from cell_logic import Box, grip_depth
from cell_port import Ask, Unconfirmed, Verdict
from config import load_config
from mock_cell import Fault, MockCell
from so101 import GRIP_DEPTH
from tracked_cell import BlindDevice, TrackedCell, shuffled_box_masks

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HAS_ARM_MODEL = (FIXTURES / "so101_new_calib.urdf").is_file() or bool(os.environ.get("SO101_DIR"))


def _test_cfg(pile: list[dict]) -> dict:
    cfg = load_config("workcell_line.yaml")
    cfg["pile"] = pile
    return cfg


def _make_pair(pile: list[dict], faults=(), *, seed: int = 7, top_label=None):
    cfg = _test_cfg(pile)
    raw = MockCell(cfg, faults)
    rng = np.random.default_rng(seed)
    tracked = TrackedCell(BlindDevice(raw), cfg, shuffled_box_masks(rng), rng=rng, top_label=top_label)
    return cfg, raw, tracked


@unittest.skipUnless(HAS_ARM_MODEL, "SO-101 팔 모델 URDF가 필요합니다.")
class TrackedCellTests(unittest.TestCase):
    def setUp(self):
        if (FIXTURES / "so101_new_calib.urdf").is_file() and not os.environ.get("SO101_DIR"):
            env = patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)})
            env.start()
            self.addCleanup(env.stop)
        for target, attr, val in (
            (flow_line.flow, "Features", None),
            (flow_line.flow, "log", None),
            (flow_line, "log", None),
            (flow_line.flow, "open_log", lambda *a, **kw: None),
            (flow_line.LineFlow, "plan_log", None),
        ):
            p = patch.object(target, attr, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def _pick_place(self, line, tracked, arm_name, tid, options, dest_xy, yaw, surface_z, zone, *, turns=None, prefer_high=False):
        arm = tracked.arms[arm_name]
        bg = flow_line.flow.Flow.grasp_box(line, arm, tid, options, record=False, attempts=1)
        self.assertIsNotNone(bg)
        line.lift_to_carry(arm, line.z0 + 40, tid, bg)
        line.place(arm, tid, bg, dest_xy, yaw, surface_z, turns=turns, prefer_high=prefer_high, zone=zone)
        return tracked.confirm(Ask.PLACED, tid, arm=arm)

    def test_blind_device_blocks_all_ground_truth_access(self):
        cfg = _test_cfg([dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")])
        blind = BlindDevice(MockCell(cfg))
        for forbidden in ("box", "pile", "confirm", "meta", "track_bodies", "teleport",
                          "teleport_pose", "put_away", "attach", "settle_box", "_boxes"):
            with self.subTest(attr=forbidden), self.assertRaises(PermissionError):
                getattr(blind, forbidden)

    def test_belt_pick_and_place_normal_with_blind_device(self):
        pile = [
            dict(type="standard", product=0, xy=[-30, -25], layer=0, yaw=12, barcode="top"),
            dict(type="small", product=2, xy=[65, 25], layer=0, yaw=-15, barcode="side"),
        ]
        cfg, raw, tracked = _make_pair(pile, seed=11)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        boxes = tracked.pile()
        self.assertEqual(len(boxes), 2)
        target = min(boxes, key=lambda b: b.center[0])
        slot = line.free_slot(boxes, target.id)
        self.assertIsNotNone(slot)
        opts = line.arm1_grasps(target, boxes)
        verdict = self._pick_place(line, tracked, "arm1", target.id, opts, (slot, 0.0), 0.0, line.z0, "belt", prefer_high=True)
        self.assertIs(verdict.check, Check.YES)
        self.assertIsNotNone(verdict.pose)
        gt = raw.box("pile0")
        self.assertLess(float(np.linalg.norm(verdict.pose.center[:2] - gt.center[:2])), 6.0)

    def test_pick_and_place_faults_never_return_false_yes(self):
        base_pile = [
            dict(type="standard", product=0, xy=[-35, -22], layer=0, yaw=0, barcode="top"),
            dict(type="small", product=2, xy=[35, 22], layer=0, yaw=0, barcode="side"),
        ]

        # 1) 놓침 -> LIFTED NO
        cfg, _, tracked = _make_pair(base_pile, [Fault("놓침", "*", occurrence=1)], seed=12)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        b = min(tracked.pile(), key=lambda x: x.center[0])
        with self.assertRaises(Unconfirmed) as ctx:
            flow_line.flow.Flow.grasp_box(line, tracked.arms["arm1"], b.id, line.arm1_grasps(b, tracked.pile()), record=False, attempts=1)
        self.assertIs(ctx.exception.ask, Ask.LIFTED)
        self.assertIs(ctx.exception.verdict.check, Check.NO)

        # 2) 운반 중 놓침 -> HELD NO, PLACED NO
        cfg, _, tracked = _make_pair(base_pile, [Fault("운반 중 놓침", "*", occurrence=1)], seed=13)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        arm1 = tracked.arms["arm1"]
        boxes = tracked.pile()
        b = min(boxes, key=lambda x: x.center[0])
        slot = line.free_slot(boxes, b.id)
        bg = flow_line.flow.Flow.grasp_box(line, arm1, b.id, line.arm1_grasps(b, boxes), record=False, attempts=1)
        with self.assertRaises(Unconfirmed) as ctx:
            line.lift_to_carry(arm1, line.z0 + 40, b.id, bg)
        self.assertIs(ctx.exception.ask, Ask.HELD)
        self.assertIs(ctx.exception.verdict.check, Check.NO)
        arm1.gripper(line.jaw_angle(flow_line.OPEN_GAP), 0.3)
        goal = Box(b.id, -1, np.array([slot, 0.0, line.z0 + b.dims[2] / 2 + 1.0]), b.rot.copy(), b.size, "")
        tracked.placed(arm1, b.id, goal, "belt")
        arm1.park()
        self.assertIs(tracked.confirm(Ask.PLACED, b.id, arm=arm1).check, Check.NO)

        # 3) 함께 들림 / 다른 상자를 집음 / 놓은 자리 어긋남 -> PLACED NO
        for kind in ("함께 들림", "다른 상자를 집음", "놓은 자리 어긋남"):
            with self.subTest(fault=kind):
                cfg, _, tracked = _make_pair(base_pile, [Fault(kind, "*", occurrence=1)], seed=14)
                line = flow_line.LineFlow(cfg, cell=tracked)
                tracked.look()
                boxes = tracked.pile()
                b = min(boxes, key=lambda x: x.center[0])
                slot = line.free_slot(boxes, b.id)
                v = self._pick_place(line, tracked, "arm1", b.id, line.arm1_grasps(b, boxes),
                                     (slot, 0.0), 0.0, line.z0, "belt", prefer_high=True)
                self.assertIs(v.check, Check.NO)
                if kind == "함께 들림":
                    self.assertTrue(len(v.neighbors) >= 1)

        # 4) 단발 빈 영상은 재촬영으로 복구(YES), 2연속 빈 영상은 UNKNOWN
        for count, expected in ((1, Check.YES), (2, Check.UNKNOWN)):
            with self.subTest(blank_count=count):
                faults = [Fault("빈 영상", "top", occurrence=2 + k) for k in range(count)]
                cfg, _, tracked = _make_pair(base_pile, faults, seed=15)
                line = flow_line.LineFlow(cfg, cell=tracked)
                tracked.look()
                boxes = tracked.pile()
                b = min(boxes, key=lambda x: x.center[0])
                slot = line.free_slot(boxes, b.id)
                v = self._pick_place(line, tracked, "arm1", b.id, line.arm1_grasps(b, boxes),
                                     (slot, 0.0), 0.0, line.z0, "belt", prefer_high=True)
                self.assertIs(v.check, expected)

    def test_short_distance_double_lift_is_rejected(self):
        """함께 들린 이웃이 근거리(30mm)의 빈 벨트에 함께 내려앉아도 NO로 차단한다."""
        pile = [
            dict(type="small", product=2, xy=[36.7, 22.2], layer=0, yaw=0, barcode="side"),
            dict(type="mini", product=6, xy=[-9.0, -23.2], layer=0, yaw=5, barcode="top"),
        ]
        cfg, _, tracked = _make_pair(pile, [Fault("함께 들림", "*", occurrence=1)], seed=16)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        boxes = tracked.pile()
        target = min(boxes, key=lambda x: x.center[0])
        v = self._pick_place(line, tracked, "arm1", target.id, line.arm1_grasps(target, boxes),
                             (-160.0, 0.0), 0.0, line.z0, "belt", prefer_high=True)
        self.assertIs(v.check, Check.NO)
        self.assertEqual(len(v.neighbors), 1)

    def test_stacked_double_lift_and_knocked_peer_are_never_yes(self):
        """포개진 2층 함께 들림으로 새 상자가 드러나거나 평평한 2층 이웃이 크게 밀리면 YES를 주지 않는다."""
        # 1) 포개진 2층(small 2개) 함께 들림 -> 목표 자리에 숨은 아래 상자 출현
        pile_stack = [
            dict(type="small", product=2, xy=[168.7, 25.8], layer=0, yaw=0, barcode="top"),
            dict(type="small", product=2, xy=[168.7, 25.8], layer=1, z=40, yaw=0, barcode="side"),
            dict(type="mini", product=6, xy=[-13.1, 17.4], layer=0, yaw=0, barcode="top"),
        ]
        cfg, _, tracked = _make_pair(pile_stack, [Fault("함께 들림", "*", occurrence=1)], seed=17)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        boxes = tracked.pile()
        top_box = max(boxes, key=lambda x: x.top)
        opts = line.arm1_grasps(top_box, boxes)
        if opts:
            v = self._pick_place(line, tracked, "arm1", top_box.id, opts, (105.0, 0.0), 0.0, line.z0, "belt", prefer_high=True)
            self.assertIsNot(v.check, Check.YES)

        # 2) 평평한 2층 이웃이 59mm 밀려 떨어짐 -> NO
        pile_knock = [
            dict(type="flat", product=5, xy=[97.3, 33.7], layer=0, yaw=0, barcode="top"),
            dict(type="standard", product=0, xy=[-7.5, 33.5], layer=0, yaw=0, barcode="top"),
            dict(type="small", product=2, xy=[-7.5, 33.5], layer=1, z=40, yaw=0, barcode="side"),
        ]
        cfg, raw, tracked = _make_pair(pile_knock, seed=18)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        boxes = tracked.pile()
        target = max(boxes, key=lambda x: x.center[0])
        arm1 = tracked.arms["arm1"]
        bg = flow_line.flow.Flow.grasp_box(line, arm1, target.id, line.arm1_grasps(target, boxes), record=False, attempts=1)
        line.lift_to_carry(arm1, line.z0 + 40, target.id, bg)
        # 운반 중 2층 이웃(pile2)이 쳐서 59mm 옆 바닥으로 떨어진 상황을 모사
        raw.teleport("pile2", (-76.2, 14.9, line.z0 + 21.0), 0.0)
        line.place(arm1, target.id, bg, (-40.0, 0.0), 0.0, line.z0, prefer_high=True, zone="belt")
        self.assertIs(tracked.confirm(Ask.PLACED, target.id, arm=arm1).check, Check.NO)

    def test_belt_move_arrived_normal_and_shortfall(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        for fault, expected in (((), Check.YES), ([Fault("벨트가 덜 감", "*", occurrence=1)], Check.NO)):
            with self.subTest(shortfall=bool(fault)):
                cfg, _, tracked = _make_pair(pile, fault, seed=21)
                line = flow_line.LineFlow(cfg, cell=tracked)
                tracked.look()
                b = tracked.pile()[0]
                x0 = b.center[0]
                tracked.belt_run(1)
                for _ in range(60):  # 70mm 이동
                    tracked.tick()
                tracked.belt_stop()
                tracked.wait(0.3)
                v = tracked.confirm(Ask.ARRIVED, b.id)
                self.assertIs(v.check, expected)
                if expected is Check.YES:
                    self.assertIsNotNone(v.pose)
                    self.assertAlmostEqual(v.pose.center[0] - x0, 70.0, delta=6.0)

    def test_exit_confirmed_with_following_peer_and_rejected_when_remaining(self):
        pile = [
            dict(type="small", product=2, xy=[250, 0], layer=0, yaw=0, barcode="top"),      # x=125
            dict(type="standard", product=0, xy=[85, 10], layer=0, yaw=0, barcode="side"),  # x=-40 (출구 이동 후 x=125로 진입)
        ]
        # 정상 배출: 뒤 상자가 출구 경로 안에 사선 투영되어 들어와도 배출 확인 YES + 장부 제거
        cfg, raw, tracked = _make_pair(pile, seed=22)
        tracked.look()
        lead = max(tracked.pile(), key=lambda x: x.center[0])
        tracked.belt_run(1)
        exited = False
        for _ in range(145):  # ~169mm 이동
            tracked.tick()
            if not exited and raw.box("pile0").center[0] >= 223.0:
                raw.put_away("pile0")
                exited = True
        tracked.belt_stop()
        tracked.wait(0.3)
        v = tracked.confirm(Ask.EXITED, lead.id)
        self.assertIs(v.check, Check.YES)
        self.assertNotIn(lead.id, [b.id for b in tracked.pile()])

        # 실패(이동 부족): 상자가 벨트에 남음 -> EXITED NO
        cfg, _, tracked = _make_pair(pile, seed=23)
        tracked.look()
        lead = max(tracked.pile(), key=lambda x: x.center[0])
        tracked.belt_run(1)
        for _ in range(30):  # 35mm 이동 (벨트에 남음)
            tracked.tick()
        tracked.belt_stop()
        tracked.wait(0.3)
        self.assertIs(tracked.confirm(Ask.EXITED, lead.id).check, Check.NO)

    def test_person_removes_box_or_leaves_it(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top"),
                dict(type="small", product=2, xy=[250, 0], layer=0, yaw=0, barcode="side")]
        for removes in (True, False):
            with self.subTest(removes=removes):
                _, raw, tracked = _make_pair(pile, seed=41)
                tracked.look()
                name = min(tracked.pile(), key=lambda b: b.center[0]).id
                calls = []

                def person(box_id, pose, why):
                    calls.append((box_id, why))
                    self.assertLess(float(np.linalg.norm(pose.center - raw.box("pile0").center)), 10.0)
                    if removes:
                        raw.put_away("pile0")

                tracked._person = person
                tracked.ask_person(name, "바코드를 못 읽음")
                self.assertEqual(calls, [(name, "바코드를 못 읽음")])
                left = [b.id for b in tracked.pile()]
                self.assertNotIn(name, left)
                self.assertEqual(len(left), 1 if removes else 2)
        _, _, tracked = _make_pair(pile, seed=41)
        with self.assertRaises(RuntimeError):
            tracked.ask_person("track0", "부를 사람이 없음")

    def test_flip_plate_roll_normal_and_failed(self):
        pile = [dict(type="flat", product=5, xy=[250, 0], layer=0, yaw=0, barcode="top")]
        for fault, expected in (((), Check.YES), ([Fault("굴림 실패", "*", occurrence=1)], Check.UNKNOWN)):
            with self.subTest(roll_fault=bool(fault)):
                cfg, _, tracked = _make_pair(pile, fault, seed=31)
                line = flow_line.LineFlow(cfg, cell=tracked)
                tracked.look()
                b = tracked.pile()[0]
                arm2 = tracked.arms["arm2"]
                plate_y = line.plate_y(b.dims[1], b.dims[2])
                surface = line.plate_z(plate_y - b.dims[1] / 2)
                tcp = line.grip_offset(b.dims[1])
                pt = np.array([line.scan_xy[0], plate_y, surface + b.dims[2] + 1 - grip_depth(b, line.depth) + GRIP_DEPTH])
                opts, yaw_goal = [], 0.0
                for yg in (0.0, math.pi):
                    cand = [g for g in line.reachable("arm2", b, [b])
                            if all(arm2.kin.solve_down(pt + [0, 0, up], g.finger_yaw + yg - b.yaw, tcp) is not None for up in (0, 40))
                            and line.release_tcp(arm2, pt, g.finger_yaw + yg - b.yaw, b.dims[1]) is not None]
                    if cand:
                        opts, yaw_goal = cand, yg
                        break
                vp = self._pick_place(line, tracked, "arm2", b.id, opts, (line.scan_xy[0], plate_y), yaw_goal, surface, "plate", turns=(0.0,))
                self.assertIs(vp.check, Check.YES)
                bp = tracked.box(b.id)
                line.roll(b.id, line.roll_limit(bp.dims[2], bp.dims[1]))
                vr = tracked.confirm(Ask.ROLLED, b.id, arm=arm2)
                self.assertIs(vr.check, expected)

    def test_turntable_rotate_and_push_arrived(self):
        pile = [
            dict(type="small", product=2, xy=[250, 0], layer=0, yaw=0, barcode="top"),
            dict(type="standard", product=0, xy=[-10, 0], layer=0, yaw=0, barcode="side"),
            dict(type="mini", product=6, xy=[56, 0], layer=0, yaw=0, barcode="top"),
        ]
        cfg, _, tracked = _make_pair(pile, seed=32)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look()
        boxes = tracked.pile()
        scan_box = max(boxes, key=lambda x: x.center[0])
        with line.aside("arm1"):
            arm2 = tracked.arms["arm2"]
            bg = flow_line.flow.Flow.grasp_box(line, arm2, scan_box.id, line.reachable("arm2", scan_box, boxes), record=False, attempts=1)
            line.lift_to_carry(arm2, line.z0 + 40, scan_box.id, bg)
            line.place(arm2, scan_box.id, bg, tuple(cfg["turntable"]["center_xy"]), 0.0, line.z0, zone="table")
        self.assertIs(tracked.confirm(Ask.PLACED, scan_box.id, arm=arm2).check, Check.YES)
        tracked.turn_to(30.0)
        self.assertIs(tracked.confirm(Ask.ARRIVED, scan_box.id).check, Check.YES)

        # 밀기(touched) 후 ARRIVED 확인
        rem = tracked.pile()
        p_opts = line.push_options(rem, rem)
        if p_opts:
            line.push(p_opts[0])
            self.assertIs(tracked.confirm(Ask.ARRIVED, p_opts[0].box_id).check, Check.YES)

    def test_confirm_requires_stopped_belt_and_parked_arms(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        cfg, raw, tracked = _make_pair(pile, seed=41)
        tracked.look()
        b = tracked.pile()[0]

        # 벨트가 도는 중에는 촬영하지 않고 UNKNOWN
        tracked.belt_run(1)
        with patch.object(raw, "shoot", side_effect=AssertionError("벨트 구동 중 촬영됨")):
            for ask in (Ask.PLACED, Ask.ARRIVED, Ask.ROLLED, Ask.EXITED):
                self.assertIs(tracked.confirm(ask, b.id).check, Check.UNKNOWN)
        tracked.belt_stop()

        # 팔이 대기 자세에서 벗어나 있으면 촬영하지 않고 UNKNOWN
        arm1 = tracked.arms["arm1"]
        moved_q = arm1.park_q.copy()
        moved_q[0] -= math.radians(25.0)
        arm1.move(moved_q)
        with patch.object(raw, "shoot", side_effect=AssertionError("팔 미비킴 상태에서 촬영됨")):
            for ask in (Ask.PLACED, Ask.ARRIVED, Ask.ROLLED, Ask.EXITED):
                self.assertIs(tracked.confirm(ask, b.id).check, Check.UNKNOWN)
        arm1.park()

    def test_unreadable_jaw_returns_unknown_for_lifted_and_held(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        cfg, _, tracked = _make_pair(pile, seed=42)
        tracked.look()
        b = tracked.pile()[0]
        arm1 = tracked.arms["arm1"]
        nan_joints = arm1.joints()
        nan_joints[-1] = math.nan
        with patch.object(arm1._arm, "joints", return_value=nan_joints):
            self.assertIs(tracked.confirm(Ask.LIFTED, b.id, arm=arm1).check, Check.UNKNOWN)
            self.assertIs(tracked.confirm(Ask.HELD, b.id, arm=arm1).check, Check.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
