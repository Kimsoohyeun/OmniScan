"""실험 장비와 정답 ID를 쓰지 않는 상부 인지·선택 회귀 시험."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_rgbd import Replay, compare, replay, feedback
from stage1_plan import Tracks
from sim2real import build_config, configure_feeding, configure_stage1_guard


class Reachable:
    axis = np.zeros(3)
    facing = 0.0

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

    def test_plan_timeout_is_visible_in_the_replayed_decision(self):
        self.cfg.setdefault("stage1", {})["plan_time_limit_s"] = 0
        planner = Replay(self.cfg, Reachable())
        result = planner.step(self.depth, self.masks)
        self.assertEqual(len(result["tracks"]), 2)
        self.assertEqual(result["decision"], {"action": "stuck", "plan_timed_out": True})
        self.assertFalse(planner._stage1_picks)

    def test_advance_only_with_a_lined_front_and_exit_clearance(self):
        from cell_logic import Box
        cfg = build_config("basic", "pair")
        planner = Replay(cfg, Reachable())
        rear = Box("rear", 0, np.array([-130., 45., planner.z0 + 20]), np.eye(3), (50, 40, 40))
        front = Box("front", 0, np.array([60., 0., planner.z0 + 20]), np.eye(3), (50, 40, 40))
        self.assertIsNone(planner.room_advance([rear, front], [rear]))
        configure_feeding(cfg, "advance")
        with patch.object(planner, "arm1_grasps", return_value=[object()]), \
                patch.object(planner, "choose_slot", return_value=None):
            cmd, _ = next(planner.basic_choices([rear, front], [rear]))
        self.assertEqual(cmd, {"action": "advance", "track": "front", "distance": 25.0})
        self.assertIsNone(planner.room_advance([rear, front], [rear, front]))
        front.center[0] = 180
        self.assertIsNone(planner.room_advance([rear, front], [rear]))

    def test_staging_extends_observation_but_not_placement(self):
        from cell_logic import Box
        from incline import input_area
        cfg = build_config("basic", "pair")
        configure_feeding(cfg, "staging")
        planner = Replay(cfg, Reachable())
        self.assertEqual(input_area(cfg)["length"], 700)
        self.assertEqual(cfg["belt"]["length"], 450)
        staged = Box("stage", 0, np.array([-350., 0., planner.z0 + 20]), np.eye(3), (50, 40, 40))
        self.assertFalse(planner.lined_up([staged], use_gt=True)["stage"])
        self.assertGreaterEqual(planner.free_slot([staged], staged.id), planner.belt_start + 25)

    def test_side_support_prevents_elevated_box_from_counting_as_aligned(self):
        cfg = self.cfg
        configure_stage1_guard(cfg, "side")
        planner = Replay(cfg, Reachable())
        side = np.full((480, 832), 650., dtype=np.float32)
        mask = np.zeros_like(self.masks[:1])
        mask[0, 220:260, 280:360] = True
        depth = np.where(mask[0], 535., 600.)
        with patch("perception.side_support", return_value={
            "track0": dict(elevated=True, below=100, above=0),
        }):
            decision = planner.step(depth, mask, side)["decision"]
            self.assertNotEqual(decision["action"], "aligned")
            self.assertEqual(planner._perc_layer, {"track0": 1})
        with patch("perception.side_support", return_value={
            "track0": dict(elevated=False, below=0, above=100),
        }):
            self.assertEqual(planner.step(depth, mask, side)["decision"]["action"], "stuck")
            self.assertEqual(planner.side_blocked, {"track0"})

    def test_side_support_counts_only_points_near_the_observed_box(self):
        from cell_logic import Box
        import perception
        cfg = self.cfg
        configure_stage1_guard(cfg, "side")
        z0 = cfg["plane_height"]
        box = Box("target", 0, np.array([0., 0., z0 + 45]), np.eye(3), (80, 40, 40))
        side = np.full((480, 832), 650., dtype=np.float32)
        points = np.array([[0., 0., z0 + 10], [70., 0., z0 + 12], [0., 0., z0 + 78]])
        with patch("perception.to_world", return_value=points):
            self.assertEqual(perception.side_support(cfg, side, [box]),
                             {"target": dict(elevated=True, below=1, above=1)})
        with self.assertRaises(ValueError):
            perception.side_support(cfg, np.zeros_like(side), [box])

    def test_merged_mask_with_two_top_levels_blocks_alignment_and_motion(self):
        cfg = self.cfg
        configure_stage1_guard(cfg, "side")
        side = np.full((480, 832), 650., dtype=np.float32)
        mask = np.zeros_like(self.masks[:1])
        mask[0, 219:261, 297:343] = True
        belt_depth = cfg["cameras"]["top"]["eye"][2]
        depth = np.full_like(self.depth, belt_depth)
        depth[mask[0]] = belt_depth - 80
        planner = Replay(cfg, Reachable())
        with patch("perception.side_support", return_value={
            "track0": dict(elevated=False, below=0, above=0),
        }):
            self.assertEqual(planner.step(depth, mask, side)["decision"], {"action": "aligned"})
            depth[219:261, 297:315] = belt_depth - 40
            self.assertEqual(planner.step(depth, mask, side)["decision"], {"action": "stuck"})
            self.assertEqual(planner.side_evidence["track0"]["mask_levels_mm"], [40.0, 80.0])

    def test_mask_top_levels_rejects_a_sloped_plane_between_two_tops(self):
        import perception

        rng = np.random.default_rng(2)

        def surface(count, xmin, xmax, height, slope=0.0):
            x = rng.uniform(xmin, xmax, count)
            y = rng.uniform(-20, 20, count)
            z = height + slope * (x - xmin) + rng.normal(0, 0.55, count)
            return np.column_stack((x, y, z))

        points = np.vstack((surface(1100, -15, 15, 105), surface(180, -16, 8, 80),
                            surface(230, 12, 36, 80, slope=0.55)))
        with patch.object(perception, "to_world", return_value=points):
            levels = perception.mask_top_levels({}, self.depth, self.masks[0], 0)
        self.assertEqual(len(levels), 2)
        np.testing.assert_allclose(levels, [80, 105], atol=2)

    def test_stack_recovery_pushes_once_and_requires_clear_corridor_and_side_view(self):
        cfg = self.cfg
        configure_stage1_guard(cfg, "both")
        cfg["stack_recovery"] = True
        cfg["arm1"]["pusher"] = [60, 6, 24]
        depth = np.full_like(self.depth, 600)
        masks = np.zeros_like(self.masks)
        masks[0, 220:260, 150:225] = True
        depth[220:260, 150:175] = 560
        depth[220:260, 175:225] = 520
        masks[1, 226:254, 375:415] = True
        depth[masks[1]] = 575
        side = np.full((480, 832), 650., dtype=np.float32)
        def side_evidence(_, __, boxes):
            # 합쳐진 원래 상자는 1층으로 오분류되고, 깊이에서 뽑은 윗상자 아래에는 받침이 보인다.
            return {b.id: dict(elevated=b.bottom >= cfg["plane_height"] + 10, below=100, above=0) for b in boxes}

        with patch("perception.side_support", side_effect=side_evidence):
            planner = Replay(cfg, Reachable())
            decision = planner.step(depth, masks, side)["decision"]
            self.assertEqual((decision["action"], decision["direction"]), ("push", [1.0, 0.0]))
            self.assertEqual((decision["height"], decision["distance"]), (110.0, 85.0))
            self.assertEqual(planner.step(depth, masks, side)["decision"], {"action": "stuck"})
            depth[220:260, 230:255] = 560
            self.assertEqual(Replay(cfg, Reachable()).step(depth, masks, side)["decision"], {"action": "stuck"})
            depth[220:260, 230:255] = 600
            evidence = [
                {name: dict(elevated=False, below=0, above=0) for name in ("track0", "track1")},
                {"track0": dict(elevated=True, below=100, above=273)},
            ]
            with patch("perception.side_support", side_effect=evidence):
                self.assertEqual(Replay(cfg, Reachable()).step(depth, masks, side)["decision"], {"action": "stuck"})

    def test_independent_replay_does_not_assume_motion_between_frames(self):
        mask = self.masks[:1]
        for frame in range(1, 5):
            np.savez(self.root / f"step_{frame:02d}.npz", depth_mm=self.depth, masks=mask)
        independent = replay(self.cfg, self.root, independent=True, kin=Reachable())
        sequential = replay(self.cfg, self.root, kin=Reachable())
        self.assertEqual([row["decision"]["action"] for row in independent], ["pick"] * 4)
        self.assertEqual(independent[0]["decision"], independent[-1]["decision"])
        self.assertNotEqual(sequential[-1]["decision"], independent[-1]["decision"])

    def test_replay_uses_recorded_push_lookahead(self):
        folder = self.root / "perception"
        folder.mkdir()
        np.savez(folder / self.file.name, depth_mm=self.depth, masks=self.masks)
        log = self.root / "log.jsonl"

        def observe_lookahead(planner, *_):
            return {"push_lookahead": planner.push_lookahead}

        with patch.object(Replay, "step", observe_lookahead):
            self.assertEqual(replay(self.cfg, folder, kin=Reachable())[0]["push_lookahead"], 0)
            for value, expected in ((None, 0), (0, 0), (1, 1), (2, 2)):
                with self.subTest(value=value):
                    event = {"kind": "시작"}
                    if value is not None:
                        event["push_lookahead"] = value
                    log.write_text(json.dumps(event) + "\n", encoding="utf-8")
                    self.assertEqual(replay(self.cfg, folder, kin=Reachable())[0]["push_lookahead"], expected)

    def test_replay_counts_and_resets_preparatory_pushes(self):
        from cell_logic import Push

        planner = Replay(self.cfg, Reachable())
        self.assertEqual(planner.push_lookahead, 1)
        direction = np.array([1., 0.])
        decision = dict(action="push", track="track0", direction=direction.tolist(), distance=10.)
        for gain, expected in ((1., 0), (0.5, 1)):
            push = Push("track0", np.zeros(2), direction, 10., gain)
            with patch.object(planner, "basic_choices", return_value=iter([(decision, push)])):
                planner.step(self.depth, self.masks)
            self.assertEqual(planner._prep_pushes, expected)
        planner.reset_history()
        self.assertEqual(planner._prep_pushes, 0)

    def test_stack_push_feedback_accepts_two_new_tracks_from_one_mask(self):
        rows = [
            dict(frame=1, tracks={"merged": [-120, 0, 40]},
                 decision=dict(action="push", track="merged", direction=[1, 0], distance=85, height=110)),
            dict(frame=2, tracks={"upper": [-40, 0, 60], "lower": [-55, 0, 20]},
                 decision=dict(action="stuck")),
        ]
        self.assertEqual(feedback(rows), [
            dict(frame=1, action="push", track="merged", error_mm=None,
                 next_action="stuck", reason="stack_push_reobserved"),
        ])

    def test_feedback_requires_next_observation_of_same_track(self):
        rows = [
            dict(frame=1, tracks={"a": [10, 0, 20]},
                 decision=dict(action="push", track="a", direction=[-1, 0], distance=5)),
            dict(frame=2, tracks={"a": [2, 4, 20]}, decision=dict(action="pick", track="a", slot=90)),
            dict(frame=3, tracks={"a": [89, -1, 20]}, decision=dict(action="aligned")),
        ]
        retry = dict(frame=2, tracks={}, decision=dict(action="recapture"))
        retried = [rows[0], retry, dict(rows[1], frame=3), dict(rows[2], frame=4)]
        self.assertEqual(feedback(retried)[0]["error_mm"], 5)
        stopped = dict(frame=3, tracks={}, decision=dict(action="stop"))
        self.assertIsNone(feedback([rows[0], retry, stopped])[0]["error_mm"])
        with self.assertRaises(ValueError):
            feedback(retried[:2])
        push, place = feedback(rows)
        self.assertEqual(push["error_mm"], 5)
        self.assertEqual(place["delta_xy_mm"], [-1, -1])
        for bad in (rows[:2], rows[:2] + [dict(rows[2], tracks={})], rows[:2] + [dict(rows[2], frame=4)]):
            with self.assertRaises(ValueError):
                feedback(bad)

    def test_reobserve_lateral_offset(self):
        # 같은 첫 관측 뒤 놓기 위치만 바꿔 다음 집기 좌표를 확인한다.
        for offset in (0, 50):
            planner = Replay(self.cfg, Reachable())
            first = planner.step(self.depth, self.masks[:1])["decision"]
            self.assertEqual(first["action"], "pick")
            mask = np.zeros_like(self.masks[:1])
            mask[0, 220+offset:260+offset, 280:360] = True
            after = planner.step(np.where(mask[0], 560., 600.), mask)
            decision = after["decision"]
            self.assertEqual(decision["action"], "pick" if offset else "aligned")
            if offset:
                self.assertEqual(decision["point"][:2], after["tracks"][decision["track"]][:2])

    def test_missing_box_depth_retries_then_stops_without_consuming_tracks(self):
        planner = Replay(self.cfg, Reachable())
        bad = self.depth.copy()
        bad[self.masks[0]] = 0
        for expected in ("recapture", "stop"):
            result = planner.step(bad, self.masks)
            self.assertEqual(result["decision"]["action"], expected)
            self.assertFalse(result["tracks"])
        self.assertEqual(planner.tracks.next_id, 0)

    def test_recapture_resets_on_good_frame(self):
        planner = Replay(self.cfg, Reachable())
        bad = np.where(self.masks[0], 0, self.depth)
        for depth, expected in ((bad, "recapture"), (self.depth, "pick"), (bad, "recapture")):
            self.assertEqual(planner.step(depth, self.masks)["decision"]["action"], expected)

    def test_slot_ignores_spread_noise_but_keeps_obstacles(self):
        import perception
        cam = perception.camera(self.cfg)
        z0 = self.cfg["plane_height"]
        depth = np.full_like(self.depth, 600)
        depth[::3, ::3] = 593
        def blocked():
            return perception.slot_occupied(cam, depth, z0, (0, 0), (80, 40))[0]
        self.assertFalse(blocked())
        depth[230:250, 310:330] = 593
        self.assertTrue(blocked())
        depth[:] = 600
        depth[::3, ::3] = 570
        self.assertTrue(blocked())
        depth[:] = 0
        self.assertTrue(blocked())

    def test_ignore_tiny_and_off_belt_masks(self):
        masks = np.zeros_like(self.masks)
        masks[0, 0:20, 0:20] = True
        masks[1, 235:237, 310:317] = True
        depth = np.where(masks.any(axis=0), 0, self.depth)
        row = Replay(self.cfg, Reachable()).step(depth, np.concatenate([masks, self.masks]))
        self.assertEqual(row["decision"]["action"], "pick")

    def test_occluded_slot_is_not_free(self):
        import perception
        cam = perception.camera(self.cfg)
        depth = np.full_like(self.depth, 600)
        blocked, _, _ = perception.slot_occupied(cam, depth, self.cfg["plane_height"], (0, 0),
                                                  (80, 40), exclude_mask=np.ones_like(depth, bool))
        self.assertTrue(blocked)

    def test_no_depth_is_not_a_free_slot(self):
        planner = Replay(self.cfg, Reachable())
        depth = np.where(self.masks[0], self.depth, 0)
        self.assertNotEqual(planner.step(depth, self.masks[:1])["decision"]["action"], "pick")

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

    def test_lateral_recovery_only_for_unique_matching_placement(self):
        from types import SimpleNamespace
        for y, types, expected in ((40, ["small"], "track0"), (-41, ["small"], "track0"),
                                   (51, ["small"], "track1"), (40, ["standard"], "track1"),
                                   (40, ["small", "small"], "track1")):
            tracks = Tracks()
            tracks.update([[-120, 20, 20]], ["small"])
            tracks.predict(dict(action="pick", track="track0", slot=60),
                           [SimpleNamespace(id="track0", dims=[50, 40, 40])])
            centers = [[60, y, 23], [60, -y, 23]][:len(types)]
            self.assertEqual(tracks.update(centers, types)[0], expected)

    def test_recovery_slot_and_center_push(self):
        cfg = build_config("basic", "pair", with_pusher=True)
        planner = Replay(cfg, Reachable())
        from cell_logic import Box, Grasp
        b = Box("a", 0, np.array([-60., -41., planner.z0 + 20]), np.eye(3), (50, 40, 40))
        planner._perc_layer = {"a": 0}
        planner._perc_depth = None
        _, _, slot = planner.choose_slot([b], [(b, [Grasp("a", b.center, np.pi / 2, 0)])], presorted=True)
        self.assertEqual(slot, max(planner.slot_xs) - 30)
        from types import SimpleNamespace
        import stage1_plan
        # 일반 후보가 있어도 대상 필터를 통과하지 못하면 중앙 밀기를 검토한다.
        original = stage1_plan.pushes
        def candidates(*args):
            if args[-1] == stage1_plan.LINE_PUSH_DISTANCES:
                return [SimpleNamespace(box_id="ready", direction=np.array([1., 0.]))]
            return original(*args)
        with patch.object(planner, "arm1_grasps", return_value=[]), patch("stage1_plan.pushes", candidates):
            cmd, _ = next(planner.basic_choices([b], [b]))
        self.assertEqual(cmd["action"], "push")
        self.assertGreater(cmd["direction"][1], 0)

    def test_recovery_margin_preserves_priority(self):
        from types import SimpleNamespace
        planner = Replay(build_config("basic", "pair"), Reachable())
        choices = [(SimpleNamespace(id=name), [SimpleNamespace(end_width=None)]) for name in ("upper", "lower")]
        with patch.object(planner, "free_slot", side_effect=[None, 90, 60]):
            box, _, slot = planner.choose_slot([], choices, presorted=True)
        self.assertEqual((box.id, slot), ("upper", 90))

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
