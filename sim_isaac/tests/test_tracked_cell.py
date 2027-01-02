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
from box_ledger import Check
from cell_logic import Box, grip_depth
from cell_port import CAMERA_DOWN_STREAK, Ask, CameraDown, Unconfirmed
from config import load_config
from mock_cell import Fault, MockCell
from so101 import GRIP_DEPTH
from mock_device import BlindDevice, shuffled_box_masks
from tracked_cell import TURN_SETTLE_S, TrackedCell

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HAS_ARM_MODEL = (FIXTURES / "so101_new_calib.urdf").is_file() or bool(os.environ.get("SO101_DIR"))


def _test_cfg(pile: list[dict]) -> dict:
    cfg = load_config("workcell_line.yaml")
    cfg["pile"] = pile
    return cfg


def _make_pair(pile: list[dict], faults=(), *, seed: int = 7, top_label=None, height_bias_mm: float = 0.0):
    cfg = _test_cfg(pile)
    raw = MockCell(cfg, faults)
    rng = np.random.default_rng(seed)
    tracked = TrackedCell(BlindDevice(raw, rng, height_bias_mm=height_bias_mm), cfg, shuffled_box_masks(rng), top_label=top_label)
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

    def _mark_checked(self, line, name):
        line.done.add(name)
        line.tracked[name] = "2000000000008"
        line._pending_exits[name] = len(line.outcomes)
        line.outcome(name, "배출 대기")

    def _assert_requires_recheck(self, line, names):
        self.assertTrue(set(names).isdisjoint(line.done))
        self.assertTrue(set(names).isdisjoint(line.finished))
        self.assertTrue(set(names).isdisjoint(line.tracked))
        self.assertNotIn("normal", [o["result"] for o in line.outcomes])
        self.assertEqual(set(line.input_boxes), set(names))

    def test_revealed_support_invalidates_history_written_after_earlier_notice(self):
        from tracked_check import _EpisodeRunner, _run_batch

        original = _EpisodeRunner.run_belt_transfer

        def transfer(runner, *args, **kwargs):
            self.assertEqual(runner.gt_map["track3"], "pile4")
            self.assertEqual(runner.gt_map["track2"], "pile1")
            consumed = runner.line._clear_box_history()
            self.assertTrue({"track2", "track3"} <= consumed)
            self._mark_checked(runner.line, "track2")
            result = original(runner, *args, **kwargs)
            runner.line._clear_box_history()
            self.assertNotIn("track2", runner.line.tracked)
            self.assertNotIn("track2", runner.line.done)
            return result

        with patch.object(_EpisodeRunner, "run_belt_transfer", transfer):
            _run_batch((552, 1, 20261223))

    def test_scan_stops_before_using_local_barcode_after_identity_change(self):
        cfg, _, tracked = _make_pair([dict(type="flat", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")])
        line = flow_line.LineFlow(cfg, cell=tracked)
        name = line.belt_boxes()[0].id

        def read_then_change(*args, **kwargs):
            line.seen_flats = (name, [])
            line._pose_seen_faces = {"top"}
            line._inspect_attempted = {"side1"}
            with patch.object(tracked, "take_identity_changes", return_value={name}):
                line._clear_box_history()
            return "2000000000008", None, []

        with (patch.object(line, "find_barcode", side_effect=read_then_change),
              patch.object(line, "show_at_inspect", return_value=(None, None, [], False)) as inspect,
              patch.object(line, "_evaluate_and_record", return_value=({"result": "normal"}, [])) as evaluate,
              patch.object(line, "_finish_normal_on_belt")):
            line.judge_at_scan(name)
        inspect.assert_not_called()
        evaluate.assert_not_called()
        self.assertFalse(line._pose_seen_faces | line._inspect_attempted)

    def test_invalidated_scan_restarts_before_replanning_the_belt(self):
        cfg, raw, tracked = _make_pair([dict(type="flat", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")])
        line = flow_line.LineFlow(cfg, cell=tracked)
        box = raw.box("pile0")
        raw.teleport_pose(box.id, [*line.scan_xy, box.center[2]], box.rot)
        tracked.look_from_view()
        name = min(line.belt_boxes(), key=lambda b: np.linalg.norm(b.center[:2] - line.scan_xy)).id
        with patch.object(line, "_judge_at_scan", side_effect=(flow_line.InspectionInvalidated("시험"), None)) as judge:
            line.judge_at_scan(name)
        self.assertEqual(judge.call_count, 2)

    def test_recheck_keeps_already_delivered_boxes_out_of_the_processing_queue(self):
        pile = [dict(type=kind, product=i, xy=xy, layer=0, yaw=0, barcode="top")
                for i, (kind, xy) in enumerate((("flat", (110, 0)), ("flat", (-80, 0)), ("small", (10, 50))))]
        cfg, _, tracked = _make_pair(pile, seed=13)
        line = flow_line.LineFlow(cfg, cell=tracked)
        tracked.look_from_view()
        spot, tray, belt = sorted(line.belt_boxes(), key=lambda b: b.center[0])
        # 정상 자리와 트레이에 이미 내보낸 이름이 이후의 관측에서 다시 들어온다.
        line.spot_boxes[spot.id] = spot
        line.tray_box["item_damage"] = tray.id
        line.finished.update({spot.id, tray.id, belt.id})
        line.outcome(spot.id, "normal")
        line.outcome(tray.id, "item_damage")
        self._mark_checked(line, belt.id)

        with patch.object(tracked, "take_identity_changes", return_value={spot.id, tray.id, belt.id}):
            waiting = line.belt_boxes()
        self.assertEqual([b.id for b in waiting], [belt.id])
        self.assertEqual([o["result"] for o in line.outcomes], ["normal", "item_damage", "판정 취소"])

    def test_belt_with_bad_travel_does_not_keep_old_inspection(self):
        for faster in (False, True):
            with self.subTest(faster=faster):
                pile = [dict(type="flat", product=0, xy=[125, 6], layer=0, yaw=-12, barcode="top"),
                        dict(type="flat", product=1, xy=[250, 0], layer=0, yaw=0, barcode="top")]
                faults = [] if faster else [Fault("벨트가 덜 감", "*", occurrence=1)]
                cfg, raw, tracked = _make_pair(pile, faults, seed=13)
                cfg["belt"]["exit_by"] = "whole"
                raw.falls_off = True
                if faster:
                    belt_run = raw.belt_run

                    def fast_belt(direction):
                        belt_run(direction)
                        raw._belt *= 2

                    raw.belt_run = fast_belt
                line = flow_line.LineFlow(cfg, cell=tracked)
                names = [b.id for b in sorted(line.belt_boxes(), key=lambda b: b.center[0])]
                self._mark_checked(line, names[0] if faster else names[1])
                tracked._person = lambda name, pose, why: None
                line.run_belt(lambda: False, "벨트 이동 오차 시험", distance_mm=105 if faster else 161)
                survivors = line.belt_boxes()
                self.assertEqual(raw.fallen, ["pile1"] if faster else [])
                self.assertTrue(survivors)
                self._assert_requires_recheck(line, names)

    def test_wrong_or_double_pick_does_not_keep_old_inspection(self):
        pile = [dict(type="standard", product=0, xy=[-35, -22], layer=0, yaw=0, barcode="top"),
                dict(type="standard", product=1, xy=[45, 22], layer=0, yaw=0, barcode="side")]
        for kind in ("함께 들림", "다른 상자를 집음"):
            with self.subTest(kind=kind):
                cfg, raw, tracked = _make_pair(pile, [Fault(kind, "*", occurrence=1)], seed=14)
                line = flow_line.LineFlow(cfg, cell=tracked)
                boxes = sorted(line.belt_boxes(), key=lambda b: b.center[0])
                target, done = boxes
                self._mark_checked(line, done.id)
                arm = tracked.arms["arm1"]
                opts = line.arm1_grasps(target, boxes)
                bg = flow_line.flow.Flow.grasp_box(line, arm, target.id, opts, record=False, attempts=1)
                self.assertIsNotNone(bg)
                line.lift_to_carry(arm, line.z0 + 40, target.id, bg)
                slot = line.free_slot(boxes, target.id)
                line.place(arm, target.id, bg, (slot, 0.0), 0.0, line.z0, zone="belt")
                self.assertIs(line.confirm(Ask.PLACED, target.id, arm=arm).check, Check.NO)
                self.assertEqual(raw._fired, {0})
                self._assert_requires_recheck(line, [b.id for b in boxes])

    def test_partial_detection_after_push_clears_history_without_counting_twice(self):
        from tracked_check import CheckStats, _EpisodeRunner, _make_pile

        # 이 시드의 밀기에서 small 두 개가 붙어 하나의 윗면 일부만 cube로 보인다.
        rng = np.random.default_rng(20261223 + 645)
        self.assertLess(rng.random(), 0.75)
        rig = _EpisodeRunner(_test_cfg(_make_pile(rng, "push")), [], rng, CheckStats())
        line = rig.line
        names = line.input_boxes.copy()
        neighbor = max(line.belt_boxes(), key=lambda b: b.center[1])
        self._mark_checked(line, neighbor.id)
        rig.run_push()
        line.belt_boxes()
        self._assert_requires_recheck(line, names)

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
        self.assertIs(tracked.confirm(Ask.ARRIVED, scan_box.id).check, Check.UNKNOWN)  # 아직 멈추지 않았다
        tracked.wait(TURN_SETTLE_S)
        self._aside(cfg, tracked)  # 대기 자세의 팔은 턴테이블 위 상자 바로 옆까지 가린다
        self.assertIs(tracked.confirm(Ask.ARRIVED, scan_box.id).check, Check.YES)
        for arm in tracked.arms.values():
            arm.park()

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

    # -- 모름을 줄인 뒤의 약속 --
    @staticmethod
    def _aside(cfg, tracked, *names):
        """이 팔들을 위 카메라를 가리지 않는 보는 자세로 비킨다."""
        for name in names or ("arm1", "arm2"):
            arm = tracked.arms[name]
            arm.move(arm.kin.expand(np.radians(cfg[name]["view_pose"])))

    def _to_tray(self, faults=(), *, seed=51, look_first=True):
        """스캔 자리의 상자를 Arm 2로 바코드 불량 트레이에 놓는다. 처음에 비켜서 한 번 보면 트레이가 빈 것을 안다."""
        pile = [dict(type="small", product=2, xy=[250, 0], layer=0, yaw=0, barcode="top"),
                dict(type="standard", product=0, xy=[-20, 0], layer=0, yaw=0, barcode="side")]
        cfg, raw, tracked = _make_pair(pile, faults, seed=seed)
        line = flow_line.LineFlow(cfg, cell=tracked)
        if look_first:
            self._aside(cfg, tracked)
            tracked.look()
            for arm in tracked.arms.values():
                arm.park()
        tracked.look()
        boxes = tracked.pile()
        b = max(boxes, key=lambda x: x.center[0])
        tray = next(t["xy"] for t in cfg["isolation"]["trays"] if t["name"] == "barcode_damage")
        verdict = self._pick_place(line, tracked, "arm2", b.id, line.reachable("arm2", b, boxes), tuple(tray), 0.0, line.z0, "storage")
        return cfg, raw, tracked, b.id, verdict

    def test_two_stacked_flats_lifted_together_are_never_yes(self):
        """25mm 두 장이 한 덩어리로 보여 50mm 상자 하나와 헷갈려도, 함께 옮긴 것을 맞다고 하지 않는다."""
        pile = [dict(type="flat", product=5, xy=[60, 0], layer=0, yaw=0, barcode="top"),
                dict(type="flat", product=5, xy=[60, 0], layer=1, z=25, yaw=0, barcode="top"),
                dict(type="cube", product=4, xy=[-20, 25], layer=0, yaw=0, barcode="top")]
        for seed in range(6):
            for bias in (-2.0, 0.0, 2.0):
                with self.subTest(seed=seed, bias=bias):
                    cfg, raw, tracked = _make_pair(pile, [Fault("함께 들림", "*", occurrence=1)], seed=seed, height_bias_mm=bias)
                    line = flow_line.LineFlow(cfg, cell=tracked)
                    tracked.look()
                    boxes = tracked.pile()
                    b = max(boxes, key=lambda x: x.top)
                    v = self._pick_place(line, tracked, "arm1", b.id, line.arm1_grasps(b, boxes), (0.0, 0.0), 0.0, line.z0,
                                         "belt", prefer_high=True)
                    self.assertIsNot(v.check, Check.YES)

    def test_height_bias_of_two_millimeters_keeps_answers(self):
        """카메라 높이 보정이 2mm 어긋나도 같은 영상의 벨트 면을 기준으로 재므로 정상 놓기를 확인한다."""
        pile = [dict(type="standard", product=0, xy=[-30, -25], layer=0, yaw=12, barcode="top"),
                dict(type="small", product=2, xy=[65, 25], layer=0, yaw=-15, barcode="side")]
        for bias in (-2.0, 2.0):
            with self.subTest(bias=bias):
                cfg, raw, tracked = _make_pair(pile, seed=11, height_bias_mm=bias)
                line = flow_line.LineFlow(cfg, cell=tracked)
                boxes = tracked.pile()
                b = min(boxes, key=lambda x: x.center[0])
                v = self._pick_place(line, tracked, "arm1", b.id, line.arm1_grasps(b, boxes), (line.free_slot(boxes, b.id), 0.0),
                                     0.0, line.z0, "belt", prefer_high=True)
                self.assertIs(v.check, Check.YES)
                self.assertLess(abs(v.pose.center[2] - raw.box("pile0").center[2]), 1.5)

    def test_shoot_hides_answer_labels_and_loaded_boxes_are_first_seen(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top"),
                dict(type="small", product=2, xy=[70, 0], layer=0, yaw=0, barcode="top")]
        _, _, tracked = _make_pair(pile)
        self.assertNotIn("seg", tracked.shoot("top", depth=True, segment=True))
        loaded = tracked.loaded_boxes()
        self.assertEqual(sorted(loaded), sorted(b.id for b in tracked.pile()))
        self.assertFalse(set(loaded) & {"pile0", "pile1"})
        tracked.look()
        self.assertEqual(tracked.loaded_boxes(), loaded)

    def test_belt_place_is_confirmed_while_turntable_turns(self):
        """턴테이블이 도는 동안에도 벨트에서 집고 놓은 것을 확인하고, 돌고 있는 상자는 모른다고 한다."""
        pile = [dict(type="standard", product=0, xy=[-30, -20], layer=0, yaw=0, barcode="top"),
                dict(type="small", product=2, xy=[45, 20], layer=0, yaw=0, barcode="side"),
                dict(type="mini", product=6, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        cfg, raw, tracked = _make_pair(pile, seed=52)
        raw.teleport("pile2", (*cfg["turntable"]["center_xy"], raw.z0 + 60.0), 0.4)
        raw.land("pile2")
        line = flow_line.LineFlow(cfg, cell=tracked)
        boxes = tracked.pile()
        on_table = next(tracked.ledger.box(n).pose for n in tracked.observed if tracked.ledger.box(n).zone == "table")
        belt = [b for b in boxes if b.id != on_table.id]
        target = min(belt, key=lambda b: b.center[0])

        class Spin:
            def on_tick(self):
                tracked.turn_to(tracked.turn_angle + 0.5)

        spin = Spin()
        raw.jobs.append(spin)
        v = self._pick_place(line, tracked, "arm1", target.id, line.arm1_grasps(target, belt), (line.free_slot(belt, target.id), 0.0),
                             0.0, line.z0, "belt", prefer_high=True)
        self.assertIs(v.check, Check.YES)
        self.assertNotIn(on_table.id, v.neighbors)
        self.assertIs(tracked.confirm(Ask.ARRIVED, on_table.id).check, Check.UNKNOWN)
        raw.jobs.remove(spin)
        tracked.wait(TURN_SETTLE_S)
        after = tracked.confirm(Ask.ARRIVED, on_table.id)
        self.assertIs(after.check, Check.YES)
        self.assertLess(float(np.linalg.norm(after.pose.center - raw.box("pile2").center)), 6.0)

    def test_turntable_box_taken_along_while_turning_is_not_yes(self):
        """도는 턴테이블 위 상자가 회전으로 갈 수 없는 자리로 옮겨졌으면 벨트에서 놓은 것도 맞다고 하지 않는다."""
        pile = [dict(type="tiny", product=7, xy=[158, 22], layer=0, yaw=0, barcode="top"),
                dict(type="flat", product=5, xy=[-3, -2], layer=0, yaw=0, barcode="top"),
                dict(type="tiny", product=7, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        for moved_mm, expected in ((0.0, Check.YES), (30.0, Check.UNKNOWN)):
            with self.subTest(moved_mm=moved_mm):
                cfg, raw, tracked = _make_pair(pile, seed=55)
                cx, cy = cfg["turntable"]["center_xy"]
                raw.teleport("pile2", (cx, cy, raw.z0 + 60.0), 0.0)
                raw.land("pile2")
                line = flow_line.LineFlow(cfg, cell=tracked)
                boxes = tracked.pile()
                b = max(boxes, key=lambda x: x.center[0])
                arm1 = tracked.arms["arm1"]
                bg = flow_line.flow.Flow.grasp_box(line, arm1, b.id, line.arm1_grasps(b, boxes), record=False, attempts=1)
                line.lift_to_carry(arm1, line.z0 + 40, b.id, bg)
                tracked.turn_to(30.0)
                raw.teleport("pile2", (cx, cy + moved_mm, raw.z0 + 60.0), 0.5)
                raw.land("pile2")
                line.place(arm1, b.id, bg, (105.0, 0.0), 0.0, line.z0, prefer_high=True, zone="belt")
                self.assertIs(tracked.confirm(Ask.PLACED, b.id, arm=arm1).check, expected)

    def test_view_pose_reveals_tray_after_unknown(self):
        cfg, _, tracked, name, first = self._to_tray()
        self.assertIs(first.check, Check.UNKNOWN)  # 대기 자세의 Arm 2가 트레이를 가린다
        self._aside(cfg, tracked)
        self.assertIs(tracked.confirm(Ask.PLACED, name, arm=tracked.arms["arm2"]).check, Check.YES)

    def test_tray_never_seen_empty_stays_unknown(self):
        cfg, _, tracked, name, first = self._to_tray(look_first=False)
        self._aside(cfg, tracked)
        self.assertIs(first.check, Check.UNKNOWN)
        self.assertIs(tracked.confirm(Ask.PLACED, name, arm=tracked.arms["arm2"]).check, Check.UNKNOWN)

    def test_remembered_departure_is_dropped_after_any_event(self):
        """"목표만 떠났다"를 기억한 뒤 벨트, 회전, 다른 팔 동작이 있으면 그 기억을 쓰지 않는다."""
        def belt(cfg, tracked):
            tracked.belt_run(1)
            tracked.tick()
            tracked.belt_stop()
            tracked.wait(0.3)

        def reach(cfg, tracked):
            arm = tracked.arms["arm1"]
            q = arm.park_q.copy()
            q[0] -= math.radians(25.0)
            arm.move(q)

        for event, keeps in ((None, True), (belt, False), (reach, False)):
            with self.subTest(event=getattr(event, "__name__", "없음")):
                cfg, _, tracked, name, _ = self._to_tray()
                grip = tracked.ledger._grip
                self.assertEqual(grip.lifted[0], tracked.ledger._events)
                if event is not None:
                    event(cfg, tracked)
                self.assertEqual(tracked.ledger._grip is grip and grip.lifted[0] == tracked.ledger._events, keeps)

    def test_mixed_clear_poses_are_accepted_and_other_poses_are_not(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        cfg, _, tracked = _make_pair(pile, seed=53)
        tracked.look()
        name = tracked.pile()[0].id
        for names in (("arm1",), ("arm2",), ("arm1", "arm2")):
            for arm in tracked.arms.values():
                arm.park()
            self._aside(cfg, tracked, *names)
            self.assertIs(tracked.confirm(Ask.ARRIVED, name).check, Check.YES)
        arm = tracked.arms["arm1"]
        arm.move(arm.kin.expand(np.radians(np.add(cfg["arm1"]["view_pose"], [8, 0, 0, 0, 0]))))
        self.assertIs(tracked.confirm(Ask.ARRIVED, name).check, Check.UNKNOWN)

    def test_view_poses_keep_joint_margin_and_show_every_place(self):
        cfg = load_config("workcell_line.yaml")
        for name, arm in MockCell(dict(cfg, pile=[])).arms.items():
            q = np.radians(cfg[name]["view_pose"])
            lo, hi = arm.kin.lower[:len(q)], arm.kin.upper[:len(q)]
            self.assertGreaterEqual(math.degrees(float(np.minimum(q - lo, hi - q).min())), 5.0)
        import tracked_check
        for row in tracked_check.measure_zone_visibility(cfg):
            if row["arms"] == "두 팔 보는 자세":
                for kind, (seen, spots) in row["seen"].items():
                    self.assertEqual(seen, spots, (row["zone"], kind))

    def test_top_camera_that_stays_blind_stops_the_cell(self):
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top")]
        blanks = [Fault("빈 영상", "top", occurrence=n) for n in range(3, 40)]
        _, raw, tracked = _make_pair(pile, blanks, seed=54)
        tracked.look()
        name = tracked.pile()[0].id
        self.assertIs(tracked.confirm(Ask.ARRIVED, name).check, Check.YES)
        tracked.belt_run(1)
        for _ in range(CAMERA_DOWN_STREAK + 1):  # 찍지 않고 답한 것은 고장으로 세지 않는다
            self.assertIs(tracked.confirm(Ask.ARRIVED, name).check, Check.UNKNOWN)
        tracked.belt_stop()
        for _ in range(CAMERA_DOWN_STREAK - 1):
            self.assertIs(tracked.confirm(Ask.ARRIVED, name).check, Check.UNKNOWN)
        with self.assertRaises(CameraDown):
            tracked.confirm(Ask.ARRIVED, name)

    def test_wrong_box_fault_never_picks_the_support_of_the_target(self):
        """목표를 받치는 상자를 집으면 목표도 함께 들린다. 그 경우는 '함께 들림'이지 '다른 상자를 집음'이 아니다."""
        pile = [dict(type="standard", product=0, xy=[0, 0], layer=0, yaw=0, barcode="top"),
                dict(type="cube", product=4, xy=[0, 0], layer=1, z=40, yaw=0, barcode="top")]
        raw = MockCell(_test_cfg(pile))
        self.assertEqual(raw._supporters("pile1"), {"pile0"})
        self.assertEqual(raw._supporters("pile0"), set())

    def test_look_from_view_clears_unparked_idle_arm(self):
        """손목 촬영 직후 대기 자세가 아닌 빈 팔도 비켜 관측한 뒤 대기 자세로 돌아온다."""
        pile = [dict(type="standard", product=0, xy=[125, 0], layer=0, yaw=0, barcode="top")]
        cfg, _, tracked = _make_pair(pile, seed=55)
        arm2 = tracked.arms["arm2"]
        q_work = arm2.park_q.copy()
        q_work[0] -= math.radians(30.0)
        q_work[1] += math.radians(20.0)
        arm2.move(q_work)
        tracked.look_from_view()
        self.assertTrue(np.allclose(arm2.joints()[:-1], arm2.park_q, atol=0.05))
        # 관측 직후 집기 비교 시 팔이 작업 영역에 남아 있지 않았어야 한다.
        self.assertEqual(len(tracked.pile()), 1)


if __name__ == "__main__":
    unittest.main()
