"""실험 장비와 정답 ID를 쓰지 않는 상부 인지·선택 회귀 시험."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_rgbd import Replay, compare, replay
from stage1_plan import Tracks
from sim2real import build_config


class Reachable:
    def solve_down(self, *args):
        return np.zeros(5)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = build_config("basic", "single")
        for key in ("pile", "products", "pile_zone_xy"):
            del self.cfg[key]
        self.cfg["cameras"]["top"].update(eye=[0, 0, 600], target=[0, 0, 0])
        self.depth = np.full((480, 640), 600, np.float32)
        self.masks = np.zeros((2, 480, 640), bool)
        # 두 검출 모두 벨트 방향에 수직. 동일한 높이와 집기 여유로 동점이다.
        for mask, x in zip(self.masks, (240, 360)):
            mask[201:279, x-20:x+20] = True
            self.depth[mask] = 560
        self.file = self.root / "step_01.npz"

    def test_order_and_no_ground_truth(self):
        np.savez(self.file, depth_mm=self.depth, masks=self.masks)
        with patch("perception.match_detections", side_effect=AssertionError):
            rows = replay(self.cfg, self.root, kin=Reachable())
            self.assertEqual(rows, replay(self.cfg, self.root, reverse=True, kin=Reachable()))
        self.assertEqual(list(rows[0]["tracks"]), ["track0", "track1"])
        self.assertEqual(rows[0]["decision"]["action"], "pick")
        self.assertEqual(rows[0]["decision"]["track"], "track0")

    def test_raw_rgb_only_requires_aligned_depth(self):
        rgb = np.zeros((480, 640, 3), np.uint8)
        np.savez(self.file, rgb=rgb, depth_mm=self.depth)
        rows = replay(self.cfg, self.root, predict=lambda _: [], kin=Reachable())
        self.assertEqual(rows[0]["decision"], {"action": "empty"})
        np.savez(self.file, rgb=rgb[:20], depth_mm=self.depth)
        with self.assertRaises(ValueError):
            replay(self.cfg, self.root, predict=lambda _: [], kin=Reachable())

    def test_missing_frame_and_bad_depth(self):
        np.savez(self.root / "step_02.npz", depth_mm=self.depth, masks=self.masks)
        with self.assertRaises(ValueError):
            replay(self.cfg, self.root, kin=Reachable())
        with self.assertRaises(ValueError):
            Replay(self.cfg, Reachable()).step(self.depth * 0, self.masks)

    def test_one_to_one_tracks_support_and_motion(self):
        t = Tracks()
        self.assertEqual(t.update([[0, 0, 55]]), ["track0"])
        self.assertEqual(t.update([[0, 0, 20], [0, 1, 55]]), ["track1", "track0"])
        t.predict(dict(action="push", track="track1", direction=[-1, 0], distance=45), [])
        self.assertEqual(t.update([[-44, 0, 20], [-40, 1, 20]]), ["track1", "track2"])
        self.assertEqual(t.update([[0, 0, 55]]), ["track3"])

    def test_check_rejects_changed_action_or_missing_frame(self):
        log = self.root / "log.jsonl"
        row = dict(frame=1, tracks={}, decision={"action": "stuck"})
        log.write_text(json.dumps(dict(kind="관측 판단", **row)) + '\n{"kind":"끝"}\n')
        compare([row], log)
        with self.assertRaises(ValueError):
            compare([dict(frame=1, tracks={}, decision={"action": "empty"})], log)
        with self.assertRaises(ValueError):
            compare([row, row], log)

    def test_failed_lift_keeps_track_and_stops_at_two_attempts(self):
        planner = Replay(self.cfg, Reachable())
        # 움직이지 않은 상자를 새 ID로 계속 집으려 하지 않아야 한다.
        observations = [planner.step(self.depth, self.masks[:1]) for _ in range(3)]
        self.assertEqual([r["decision"]["action"] for r in observations], ["pick", "pick", "stuck"])
        self.assertEqual([list(r["tracks"]) for r in observations], [["track0"]] * 3)

    def test_retry_preserves_upper_id_when_lower_box_appears(self):
        from types import SimpleNamespace
        tracks = Tracks()
        tracks.update([[-114, -7, 60]])
        tracks.predict(dict(action="pick", track="track0", slot=90),
                       [SimpleNamespace(id="track0", dims=[80, 40, 40])])
        self.assertEqual(tracks.update([[-123, -5, 23], [-114, -13, 63]]), ["track1", "track0"])
        tracks.predict(dict(action="pick", track="track0", slot=90),
                       [SimpleNamespace(id="track0", dims=[80, 40, 40])])
        self.assertEqual(tracks.update([[-124, -6, 23], [89, 0, 23]]), ["track1", "track0"])

    def test_depth_in_metres_is_not_a_valid_mm_frame(self):
        with self.assertRaisesRegex(ValueError, "mm"):
            Replay(self.cfg, Reachable()).step(self.depth / 1000, self.masks)

    def test_video_after_finish_is_valid(self):
        row = dict(frame=1, tracks={}, decision={"action": "empty"})
        log = self.root / "log.jsonl"
        log.write_text(json.dumps(dict(kind="관측 판단", **row)) + '\n{"kind":"끝"}\n{"kind":"영상"}\n')
        compare([row], log)

    def test_arm1_ik_without_simulator(self):
        from so101 import So101, pusher_tcp
        cfg = build_config("basic", "pair", with_pusher=True)
        arm = cfg["arm1"]
        kin = So101(arm["axis_xy"], arm["facing"], cfg["plane_height"] + cfg["arm_riser"],
                    urdf=Path(__file__).parent / "fixtures/so101_new_calib.urdf")
        self.assertEqual(max(Replay(cfg, kin).slot_xs), 90)
        tcp = pusher_tcp(arm["pusher"])
        self.assertIsNotNone(kin.solve_down([-81, -30, 70], 0, tcp))
        self.assertIsNone(kin.solve_down([900, -30, 70], 0, tcp))
