"""Stage 2 취급 카드·top 짐작·힌트 흐름 순수 단위 시험 (Isaac Sim·torch 불필요)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SIM_DIR.parent
for _p in (str(SIM_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cell_logic import Box, Gallery, judge  # noqa: E402
from config import load_config  # noqa: E402
from prescan import PrescanFaceResult, decode_ean13, face_toward  # noqa: E402
from sim_isaac.box_model import DAMAGES, _draw_face, ean13  # noqa: E402
from sim_isaac.handling import (  # noqa: E402
    BoxPose,
    load_cards,
    new_card,
    plan_handling,
    record_barcode,
    record_roll,
)
from sim_isaac.vision.extractors import is_monochrome, to_grayscale_rgb  # noqa: E402
from sim_isaac.vision.harvest import BarcodeHarvester, load_harvested_trials  # noqa: E402
from stage2_logic import (  # noqa: E402
    LOOK,
    TopCameraGuesser,
    barcode_read_face,
    harvest_normal_views,
    resolve_color_appearance,
    rollable_faces,
    run_find_barcode,
    run_one_grip_flow,
    update_handling_cards,
)
from surface_check import (  # noqa: E402
    DIFF_LAB,
    DIFF_LAB_MONO,
    EDGE_PX,
    MIN_AREA,
    MIN_AREA_MONO,
    changed_mask,
    damage_score,
    is_damaged,
    summarize_faces_damage,
)
import trials  # noqa: E402


def _rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class FakeHandlingStage2Ops:
    """find_barcode 및 검사 카메라 힌트 호출 순서를 기록하는 가짜 Stage 2 셀."""

    def __init__(
        self,
        *,
        barcode_face: str | None,
        code: str = "2000000000008",
        size: tuple[float, float, float] = (80.0, 40.0, 40.0),
        wrist_can_see: tuple[str, ...] = ("far",),
        roll_limit_deg: float = 66.0,
        fail_first_roll: bool = False,
        inspect_drops: bool = False,
        mono_wrist: bool = False,
        rot: np.ndarray | None = None,
    ) -> None:
        self.barcode_face = barcode_face
        self.code = code
        self.wrist_can_see = set(wrist_can_see)
        self.roll_limit_deg = roll_limit_deg
        self.fail_first_roll = fail_first_roll
        self.inspect_drops = inspect_drops
        self.mono_wrist = mono_wrist
        init_rot = np.eye(3) if rot is None else np.asarray(rot, dtype=float)
        self._box = Box(
            "pile0", 0, np.array([125.0, 0.0, 60.0 + size[2] / 2.0]), init_rot, size, barcode=barcode_face or "none"
        )
        self.events: list[tuple] = []
        self.scan_calls = 0
        self.wrist_side_calls = 0
        self.inspect_far_calls = 0
        self.inspect_calls = 0
        self.inspect_boxes = 0
        self.inspect_s = 0.0
        self.turn_around_calls = 0
        self.turn_quarter_calls = 0
        self.roll_calls = 0
        self.rolls_recorded: list[tuple[str, float, bool]] = []
        self.stats = {"end_reads": 0, "unrollable": 0}
        self.logs: list[str] = []
        self.dropped = False
        self.dropped_calls = 0
        self.seen_flats: set[str] = set()
        self.seen_by_inspect: set[str] = set()

    def reset_seen_flats(self, name: str) -> None:
        self.seen_flats = set()
        self.events.append(("reset_seen_flats", name))

    def box(self, name: str) -> Box:
        return self._box

    def prescan(self, name: str) -> dict[str, PrescanFaceResult]:
        self.events.append(("prescan", name))
        up = face_toward(self._box, (0, 0, 1))
        near = face_toward(self._box, (0, 1, 0))
        return {
            up: PrescanFaceResult(up, self.code if up == self.barcode_face else None, True, 3.3, 0.0, "top"),
            near: PrescanFaceResult(near, self.code if near == self.barcode_face else None, True, 2.7, 6.0, "mirror"),
        }

    def scan(self, name: str):
        self.scan_calls += 1
        up = face_toward(self._box, (0, 0, 1))
        self.seen_flats.add(up)
        self.events.append(("scan", name, up))
        got = self.code if up == self.barcode_face else None
        feat = None if self.mono_wrist else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return got, feat

    def record_first_pass(self, name: str, read_code: str | None) -> None:
        self.events.append(("record_first_pass", name, read_code))

    def inspect_far(self, name: str, code: str) -> None:
        self.inspect_far_calls += 1
        self.seen_flats.add(face_toward(self._box, (0, -1, 0)))
        self.events.append(("inspect_far", name, code))

    def is_tracked(self, name: str) -> bool:
        return False

    def tracked_code(self, name: str) -> str:
        return ""

    def wrist_read(self, name: str, which: str):
        face = face_toward(self._box, LOOK[which])
        if which not in self.wrist_can_see:
            return None, None, face
        self.wrist_side_calls += 1
        self.seen_flats.add(face)
        self.events.append(("wrist_read", name, which, face))
        got = self.code if face == self.barcode_face else None
        return got, np.zeros((16, 16, 3), dtype=np.uint8), face

    def show_at_inspect(self, name: str, *, known_code=None, appearance=None, keep_held: bool = False):
        b = self._box
        bot = face_toward(b, (0, 0, -1))
        ends = [f for f in ("top", "bottom", "front", "back", "side", "side2") if f not in rollable_faces(b)]
        unseen = [f for f in (bot, *ends) if f not in self.seen_flats]
        if not unseen:
            return (None, None, [], False, None) if keep_held else (None, None, [], False)
        self.inspect_calls += 1
        self.events.append(("show_at_inspect", name, tuple(unseen), keep_held))
        if self.inspect_drops:
            self.dropped = True
            self.dropped_calls += 1
            shown = [{"face": unseen[0], "result": "떨어뜨림"}]
            return (None, None, shown, True, None) if keep_held else (None, None, shown, True)
        self.inspect_boxes += 1
        self.inspect_s += 27.0
        found_code = None
        found_face = None
        shown = []
        for f in unseen:
            self.seen_flats.add(f)
            self.seen_by_inspect.add(f)
            got = self.code if f == self.barcode_face else None
            if got is not None and found_code is None:
                found_code = got
                found_face = f
            shown.append({"face": f, "result": got or "못 읽음", "view": "inspect"})
        held = (np.eye(4), 0.0, (0.0, math.pi)) if keep_held else None
        if keep_held:
            return found_code, found_face, shown, False, held
        return found_code, found_face, shown, False

    def inc_stat(self, key: str) -> None:
        self.stats[key] = self.stats.get(key, 0) + 1
        self.events.append(("inc_stat", key))

    def log_stage2(self, name: str, text: str, **kw) -> None:
        self.logs.append(text)

    def turn_around(self, name: str) -> bool:
        self.turn_around_calls += 1
        self.events.append(("turn_around", name))
        self._box = Box(
            self._box.id, self._box.product, self._box.center,
            _rot_z(180.0) @ self._box.rot, self._box.size, self._box.barcode,
        )
        return True

    def turn_quarter(self, name: str) -> bool:
        self.turn_quarter_calls += 1
        self.events.append(("turn_quarter", name))
        self._box = Box(
            self._box.id, self._box.product, self._box.center,
            _rot_z(90.0) @ self._box.rot, self._box.size, self._box.barcode,
        )
        return True

    def roll_limit(self, h: float, w: float) -> float:
        return self.roll_limit_deg

    def roll_up(self, name: str, far: str) -> bool:
        self.roll_calls += 1
        self.events.append(("roll_up", name, far))
        if self.fail_first_roll and self.roll_calls == 1:
            self.rolls_recorded.append((far, 18.0, False))
            return False
        self._box = Box(
            self._box.id, self._box.product, self._box.center,
            _rot_x(-90.0) @ self._box.rot, self._box.size, self._box.barcode,
        )
        ok = face_toward(self._box, (0, 0, 1)) == far
        self.rolls_recorded.append((far, 18.0, ok))
        return ok

    def remaining_inspect_find(self, already_seen: set[str]) -> str | None:
        """find_barcode 종료 후 show_at_inspect가 못 본 바닥면·끝면에서 바코드를 읽는 단계 모사."""
        b = self._box
        bot = face_toward(b, (0, 0, -1))
        ends = [f for f in ("top", "bottom", "front", "back", "side", "side2") if f not in rollable_faces(b)]
        unseen = [f for f in (bot, *ends) if f not in already_seen]
        for f in unseen:
            if f == self.barcode_face:
                return self.code
        return None


class TestHandlingCardStage2Flow(unittest.TestCase):
    ALL_FACES = ("top", "bottom", "side", "side2", "front", "back")

    def _plan_for(self, hint_face: str, box: Box, *, extra_card=None):
        card = extra_card or record_barcode(new_card("product:0"), hint_face, read_ok=True)
        pose = BoxPose.from_rot(box.rot)
        return plan_handling(card, pose, appearance_accepted=True)

    def test_all_six_faces_correct_hint(self) -> None:
        for face in self.ALL_FACES:
            with self.subTest(face=face):
                ops = FakeHandlingStage2Ops(barcode_face=face)
                plan = self._plan_for(face, ops.box("pile0"))
                code, feat, shown, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
                self.assertEqual(code, ops.code)
                self.assertIsNotNone(feat)
                self.assertEqual(barcode_read_face(shown, code), face)
                self.assertTrue(any("정답 자세 사용" in msg for msg in ops.logs))

                self.assertTrue(any(ev[0] == "record_first_pass" for ev in ops.events))
                if face == "top":
                    self.assertTrue(on_top)
                    self.assertEqual(ops.scan_calls, 1)
                    self.assertEqual(ops.roll_calls, 0)
                    self.assertEqual(ops.wrist_side_calls, 0)
                elif face == "side2":  # far
                    self.assertTrue(on_top)
                    self.assertEqual(ops.roll_calls, 1)
                    self.assertEqual(ops.turn_around_calls, 0)
                    self.assertEqual(ops.wrist_side_calls, 0)
                    self.assertEqual(ops.scan_calls, 2)  # 처음 윗면 + 굴린 뒤 side2
                elif face == "side":  # near
                    self.assertTrue(on_top)
                    self.assertEqual(ops.turn_around_calls, 1)
                    self.assertEqual(ops.roll_calls, 1)
                    self.assertEqual(ops.wrist_side_calls, 0)
                    self.assertEqual(ops.scan_calls, 2)  # 처음 윗면 + 굴린 뒤 side
                elif face == "bottom":
                    self.assertTrue(on_top)
                    self.assertEqual(ops.wrist_side_calls, 1)  # 굴리기 전 먼 옆면 확인
                    self.assertEqual(ops.roll_calls, 2)
                    self.assertEqual(ops.scan_calls, 2)  # 처음 윗면 + 두 번 굴린 뒤 bottom
                else:  # front, back
                    self.assertFalse(on_top)
                    self.assertEqual(ops.inspect_calls, 1)
                    self.assertEqual(ops.inspect_boxes, 1)
                    self.assertEqual(ops.seen_by_inspect, {"bottom", "front", "back"})
                    self.assertEqual(ops.roll_calls, 0)
                    self.assertEqual(ops.wrist_side_calls, 1)  # 집기 전 먼 옆면 확인
                    self.assertEqual(ops.scan_calls, 1)  # 처음 윗면
                    self.assertEqual(ops.stats["end_reads"], 1)
                    # 판정 단계에서 show_at_inspect를 다시 불러도 못 본 면이 없어 상자를 다시 집지 않는다
                    ic2, if2, sh2, drop2 = ops.show_at_inspect("pile0", known_code=code)
                    self.assertIsNone(ic2)
                    self.assertIsNone(if2)
                    self.assertEqual(sh2, [])
                    self.assertFalse(drop2)
                    self.assertEqual(ops.inspect_calls, 1)
                    self.assertEqual(ops.inspect_boxes, 1)
                    self.assertEqual(ops.inspect_s, 27.0)

    def test_hint_early_read_on_initial_top_or_far_abandons_hint(self) -> None:
        # 힌트가 바닥/끝면이어도 처음 윗면에서 바코드를 읽으면 굴림·집기 없이 즉시 끝낸다
        for hint_face in ("bottom", "front", "side2", "side"):
            with self.subTest(actual="top", hint=hint_face):
                ops = FakeHandlingStage2Ops(barcode_face="top")
                plan = self._plan_for(hint_face, ops.box("pile0"))
                code, _, shown, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
                self.assertEqual(code, ops.code)
                self.assertTrue(on_top)
                self.assertEqual(ops.scan_calls, 1)
                self.assertEqual(ops.roll_calls, 0)
                self.assertEqual(ops.wrist_side_calls, 0)
                self.assertEqual(ops.inspect_calls, 0)
                self.assertEqual(barcode_read_face(shown, code), "top")
                self.assertIn(("record_first_pass", "pile0", ops.code), ops.events)

        # 힌트가 바닥/끝면이고 먼 옆면(side2)에 바코드가 있으면 힌트를 버리고 기존 흐름대로 1회 굴려 올린다
        for hint_face in ("bottom", "front"):
            with self.subTest(actual="side2", hint=hint_face):
                ops = FakeHandlingStage2Ops(barcode_face="side2")
                plan = self._plan_for(hint_face, ops.box("pile0"))
                code, _, shown, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
                self.assertEqual(code, ops.code)
                self.assertTrue(on_top)
                self.assertEqual(ops.roll_calls, 1)
                self.assertEqual(ops.turn_around_calls, 0)
                self.assertEqual(ops.inspect_calls, 0)
                self.assertEqual(barcode_read_face(shown, code), "side2")

    def test_all_six_faces_wrong_hint_always_finds_barcode_and_never_misses(self) -> None:
        # 6개 실제 바코드 면 × 다른 5개 오답 힌트 = 30가지 전수 확인
        for actual in self.ALL_FACES:
            for wrong_hint in self.ALL_FACES:
                if wrong_hint == actual:
                    continue
                with self.subTest(actual=actual, wrong_hint=wrong_hint):
                    ops = FakeHandlingStage2Ops(barcode_face=actual)
                    plan = self._plan_for(wrong_hint, ops.box("pile0"))
                    code, feat, shown, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
                    seen_faces = {s["face"] for s in shown if s.get("result") != "떨어뜨림"}
                    # 모든 힌트 경로에서 처음 윗면은 반드시 확인한다
                    self.assertIn("top", seen_faces)
                    # 처음 윗면·사전 먼 옆면에서 바코드를 먼저 읽어 힌트를 버린 경우가 아니면 틀린 힌트 면도 본 면으로 남는다
                    early_stop = actual == "top" or (actual == "side2" and wrong_hint in ("bottom", "front", "back"))
                    if not early_stop:
                        self.assertIn(wrong_hint, seen_faces)
                    if actual in ("top", "bottom", "side", "side2"):
                        self.assertEqual(code, ops.code)
                        if actual == "bottom" and wrong_hint in ("front", "back"):
                            # 끝면 힌트의 show_at_inspect가 바닥면까지 한 번에 보여 바코드를 읽는다
                            self.assertFalse(on_top)
                            self.assertEqual(ops.inspect_calls, 1)
                            self.assertEqual(ops.stats["end_reads"], 0)
                        else:
                            self.assertTrue(on_top)
                        self.assertEqual(barcode_read_face(shown, code), actual)
                    else:
                        if wrong_hint in ("front", "back"):
                            # 다른 끝면 힌트의 show_at_inspect가 반대쪽 끝면까지 한 번에 보여 바코드를 읽는다
                            self.assertEqual(code, ops.code)
                            self.assertFalse(on_top)
                            self.assertEqual(ops.inspect_calls, 1)
                            self.assertEqual(ops.stats["end_reads"], 1)
                            self.assertEqual(barcode_read_face(shown, code), actual)
                        else:
                            # 끝면은 show_at_inspect에서 나머지 못 본 끝면을 보여 주며 찾아야 한다
                            self.assertIsNone(code)
                            final_code = ops.remaining_inspect_find(seen_faces)
                            self.assertEqual(final_code, ops.code)

    def test_no_card_and_conflicting_card_use_no_hint(self) -> None:
        pose = BoxPose.from_rot(np.eye(3))
        p_none = plan_handling(None, pose, appearance_accepted=True)
        self.assertFalse(p_none.use_hint)

        mixed = record_barcode(record_barcode(new_card("product:0"), "top", read_ok=True), "side", read_ok=True)
        self.assertEqual(mixed.barcode_status, "uncertain")
        p_mixed = plan_handling(mixed, pose, appearance_accepted=True)
        self.assertFalse(p_mixed.use_hint)
        self.assertEqual(p_mixed.reason, "barcode_uncertain")

        # 힌트가 비활성인 경우 기존 탐색과 호출 순서가 완전히 같다
        ops_base = FakeHandlingStage2Ops(barcode_face="bottom")
        ops_mixed = FakeHandlingStage2Ops(barcode_face="bottom")
        run_find_barcode(ops_base, "pile0")
        run_find_barcode(ops_mixed, "pile0", handling_plan=p_mixed)
        self.assertEqual(ops_mixed.events, ops_base.events)

    def test_all_options_off_matches_baseline_call_sequence_exactly(self) -> None:
        for face in (*self.ALL_FACES, None):
            with self.subTest(face=face):
                ops_a = FakeHandlingStage2Ops(barcode_face=face)
                ops_b = FakeHandlingStage2Ops(barcode_face=face)
                r_a = run_find_barcode(ops_a, "pile0")
                r_b = run_find_barcode(ops_b, "pile0", prescan_enabled=False, handling_plan=None)
                self.assertEqual(r_a[0], r_b[0])
                self.assertEqual(r_a[2], r_b[2])
                self.assertEqual(r_a[3], r_b[3])
                self.assertEqual(ops_a.events, ops_b.events)
                self.assertEqual(ops_a.logs, ops_b.logs)

    def test_top_camera_guesser_isolation_insufficient_refs_and_judge_independence(self) -> None:
        guesser = TopCameraGuesser(min_refs=2)
        f0_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        f0_b = np.array([0.99, 0.14, 0.0], dtype=np.float32)
        f1_a = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # 등록 영상 0개 → 짐작 안 함
        self.assertFalse(guesser.guess(f0_a, (80, 40, 40)).accepted)
        self.assertEqual(guesser.guess(f0_a, (80, 40, 40)).reason, "insufficient_refs")

        # 턴테이블·손목·비정상·흑백 영상은 top 등록 목록에 들어가지 않음
        self.assertFalse(guesser.add_normal(f0_a, "product:0", (80, 40, 40), camera="table"))
        self.assertFalse(guesser.add_normal(f0_a, "product:0", (80, 40, 40), camera="wrist"))
        self.assertFalse(guesser.add_normal(f0_a, "product:0", (80, 40, 40), verdict="item_damage"))
        self.assertFalse(guesser.add_normal(f0_a, "product:0", (80, 40, 40), camera_mode="mono"))
        self.assertEqual(guesser.count, 0)

        # 1장만 등록 → 보정 쌍이 모자라 짐작 안 함
        self.assertTrue(guesser.add_normal(f0_a, "product:0", (80, 40, 40)))
        self.assertFalse(guesser.guess(f0_a, (80, 40, 40)).accepted)
        self.assertEqual(guesser.guess(f0_a, (80, 40, 40)).reason, "insufficient_refs")

        # 정상 top 2장째 등록 → 이제 짐작 가능
        self.assertTrue(guesser.add_normal(f0_b, "product:0", (80, 40, 40)))
        g_ok = guesser.guess(f0_a, (80, 40, 40))
        self.assertTrue(g_ok.accepted)
        self.assertEqual(g_ok.product, "product:0")

        # 다른 상품(1장뿐)은 min_refs=2 미달이라 짐작 안 함
        self.assertTrue(guesser.add_normal(f1_a, "product:1", (80, 40, 40)))
        g_short = guesser.guess(f1_a, (80, 40, 40))
        self.assertFalse(g_short.accepted)
        self.assertEqual(g_short.reason, "insufficient_refs")

        # 흑백 질의 거부
        g_mono = guesser.guess(f0_a, (80, 40, 40), camera_mode="mono")
        self.assertFalse(g_mono.accepted)
        self.assertEqual(g_mono.reason, "monochrome_input")

        # 짐작이 틀려도 judge 판정에는 들어가지 않고 바코드와 실제 외관 비교로만 판정한다
        db = {"2000000000008": 0, "2000000000015": 1}
        wrong_guess_product = g_ok.product  # "product:0"으로 짐작했지만 실제 바코드는 상품 1
        self.assertEqual(wrong_guess_product, "product:0")
        verdict = judge("2000000000015", db, (1, 0.92), 0.7, damaged=False)
        self.assertEqual(verdict, {"result": "normal", "product": 1})
        verdict_new = judge("2000000000099", db, (0, 0.95), 0.7, damaged=False)
        self.assertEqual(verdict_new["result"], "new_product")

    def test_card_persistence_and_damaged_rolls_excluded(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "handling_cards.json"
            cards = load_cards(path, missing_ok=True)
            self.assertEqual(cards, {})

            # 정상 판정: 바코드 면 + 굴림 성공/실패 기록 및 원자적 저장
            cards = update_handling_cards(
                cards,
                product="product:0",
                barcode_face="side2",
                rolls=[("side2", 18.0, False), ("side", 18.0, True)],
                verdict_result="normal",
                save_path=path,
                now="2026-12-22T06:00:00+00:00",
            )
            reloaded = load_cards(path)
            self.assertEqual(reloaded["product:0"].barcode_face, "side2")
            self.assertEqual(len(reloaded["product:0"].rolls), 2)

            # 파손 판정 상자의 굴림은 기록하지 않는다
            cards = update_handling_cards(
                reloaded,
                product="product:0",
                barcode_face="side2",
                rolls=[("side2", 18.0, False)],
                verdict_result="item_damage",
                save_path=path,
                now="2026-12-22T06:01:00+00:00",
            )
            reloaded2 = load_cards(path)
            self.assertEqual(reloaded2["product:0"].barcode_evidence, 2)
            r_side2 = [r for r in reloaded2["product:0"].rolls if r.direction == "side2"][0]
            self.assertEqual((r_side2.success, r_side2.fail), (0, 1))  # 파손 굴림 실패가 추가되지 않음

    def test_dropped_during_end_face_hint_aborts_cleanly(self) -> None:
        ops = FakeHandlingStage2Ops(barcode_face="front", inspect_drops=True)
        plan = self._plan_for("front", ops.box("pile0"))
        code, _, shown, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
        self.assertTrue(ops.dropped)
        self.assertEqual(ops.dropped_calls, 1)
        self.assertEqual(ops.inspect_boxes, 0)
        self.assertEqual(ops.inspect_s, 0.0)
        self.assertIsNone(code)
        self.assertFalse(on_top)
        self.assertEqual(ops.scan_calls, 1)
        self.assertEqual(ops.wrist_side_calls, 1)
        self.assertEqual(ops.roll_calls, 0)
        self.assertEqual(shown[-1]["result"], "떨어뜨림")

    def test_deferred_end_face_hint_leaves_inspect_pick_for_judgement(self) -> None:
        ops = FakeHandlingStage2Ops(barcode_face="front", mono_wrist=True)
        plan = self._plan_for("front", ops.box("pile0"))
        code, feature, _, _ = run_find_barcode(ops, "pile0", handling_plan=plan, defer_inspect=True)
        self.assertIsNone(code)
        self.assertIsNone(feature)
        self.assertEqual(ops.inspect_calls, 0)

    def test_end_face_hint_with_one_grip_never_double_picks_or_double_counts(self) -> None:
        # 끝면 힌트로 show_at_inspect가 바닥·두 끝면을 한 번에 보인 뒤,
        # 판정 단계의 one_grip 흐름은 못 본 면이 없어 다시 집지 않고 unheld 경로로 마무리해야 한다.
        for actual, hint in (("front", "front"), ("side", "front")):
            with self.subTest(actual=actual, hint=hint):
                ops = FakeHandlingStage2Ops(barcode_face=actual)
                plan = self._plan_for(hint, ops.box("pile0"))
                code, feat, shown, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
                self.assertEqual(code, ops.code)
                self.assertEqual(ops.inspect_calls, 1)
                self.assertEqual(ops.inspect_boxes, 1)
                self.assertEqual(ops.inspect_s, 27.0)

                calls: list[tuple] = []
                db = {ops.code: 0}

                class _OneGripAdapter:
                    def show_at_inspect(self, n, **kw):
                        return ops.show_at_inspect(n, **kw)

                    def clear_seen_flats(self):
                        calls.append(("clear_seen_flats",))

                    def record_inspect_barcode(self, n, ic, iface):
                        calls.append(("record_inspect_barcode", n, ic, iface))
                        return True

                    def check_held_dropped(self, n, bg, phase):
                        calls.append(("check_held_dropped",))
                        return False

                    def dropped(self, n, phase):
                        calls.append(("dropped", n, phase))

                    def evaluate_and_record(self, n, c, app, sh, nt):
                        verdict = judge(c, db, app, 0.7, damaged=False)
                        calls.append(("evaluate_and_record", n, verdict["result"]))
                        return verdict, feat, []

                    def park_arm2(self):
                        calls.append(("park_arm2",))

                    def finish_unheld(self, n, verdict, f, flats):
                        calls.append(("finish_unheld", n, verdict["result"]))

                    def is_table_busy(self):
                        return False

                    def place_held_to_turntable(self, *a):
                        calls.append(("place_held_to_turntable",))

                    def place_held_to_tray(self, *a):
                        calls.append(("place_held_to_tray",))

                    def place_held_to_exit(self, *a):
                        calls.append(("place_held_to_exit",))

                    def place_held_to_scan(self, *a):
                        calls.append(("place_held_to_scan",))

                    def finish_normal_on_belt(self, n):
                        calls.append(("finish_normal_on_belt", n))

                    def stage3(self, *a):
                        calls.append(("stage3",))

                res = run_one_grip_flow(
                    _OneGripAdapter(),
                    "pile0",
                    code=code,
                    appearance=(0, 0.95),
                    shown=shown,
                    note="",
                    code_on_top=on_top,
                    dims=ops.box("pile0").dims,
                    turntable_gap=69.0,
                    reinducted=False,
                    can_place_exit_fn=lambda *_: True,
                )
                self.assertFalse(res["dropped"])
                self.assertIsNone(res["plan"])
                self.assertEqual(res["verdict"]["result"], "normal")
                self.assertEqual(ops.inspect_calls, 1)
                self.assertEqual(ops.inspect_boxes, 1)
                self.assertEqual(ops.inspect_s, 27.0)
                self.assertIn(("finish_unheld", "pile0", "normal"), calls)
                self.assertNotIn(("place_held_to_exit",), calls)
                self.assertNotIn(("place_held_to_scan",), calls)

    def test_inspect_hint_face_removed_from_flow_line(self) -> None:
        source = (SIM_DIR / "flow_line.py").read_text(encoding="utf-8")
        self.assertNotIn("_inspect_hint_face", source)
        self.assertNotIn("def inspect_hint_face", source)

    def test_exhaustive_hint_sweep_no_miss_coverage_and_no_extra_work(self) -> None:
        # 바코드 6면 × 힌트 6면 × 상자 자세 8가지 × prescan 켬/끔 × 굴림 실패 유무 (1,152건)
        # + 굴림 불가(roll_limit=40도) 6 × 6 × 8 × 2 (576건) 전수 검증
        rots = [a @ b for a in (_rot_x(0), _rot_x(90), _rot_x(180), _rot_x(270)) for b in (np.eye(3), _rot_z(180))]

        def run_case(
            *,
            bar: str,
            hint: str | None,
            rot: np.ndarray,
            prescan: bool,
            fail_first_roll: bool,
            roll_limit_deg: float,
        ) -> dict:
            ops = FakeHandlingStage2Ops(
                barcode_face=bar,
                rot=rot,
                fail_first_roll=fail_first_roll,
                roll_limit_deg=roll_limit_deg,
                mono_wrist=True,
            )
            plan = self._plan_for(hint, ops.box("pile0")) if hint is not None else None
            code, _, shown, _ = run_find_barcode(ops, "pile0", prescan_enabled=prescan, handling_plan=plan)
            ins_code, _, ins_shown, dropped = ops.show_at_inspect("pile0", known_code=code)
            self.assertFalse(dropped)
            final_code = code if code is not None else ins_code
            return {
                "found": final_code == ops.code,
                "cov": frozenset(ops.seen_flats),
                "total_views": len(shown) + len(ins_shown),
                "rolls": ops.roll_calls,
                "turns": ops.turn_around_calls,
                "inspect_calls": ops.inspect_calls,
                "current_near": face_toward(ops.box("pile0"), (0, 1, 0)),
            }

        for rot_idx, rot in enumerate(rots):
            init_box = Box("pile0", 0, np.array([125.0, 0.0, 80.0]), rot, (80.0, 40.0, 40.0))
            init_near = face_toward(init_box, (0, 1, 0))
            for prescan in (False, True):
                for fail_first_roll, roll_limit_deg in ((False, 66.0), (True, 66.0), (False, 40.0)):
                    for bar in self.ALL_FACES:
                        base = run_case(
                            bar=bar,
                            hint=None,
                            rot=rot,
                            prescan=prescan,
                            fail_first_roll=fail_first_roll,
                            roll_limit_deg=roll_limit_deg,
                        )
                        for hint in self.ALL_FACES:
                            got = run_case(
                                bar=bar,
                                hint=hint,
                                rot=rot,
                                prescan=prescan,
                                fail_first_roll=fail_first_roll,
                                roll_limit_deg=roll_limit_deg,
                            )
                            ctx = dict(
                                rot=rot_idx,
                                prescan=prescan,
                                fail_first_roll=fail_first_roll,
                                roll_limit=roll_limit_deg,
                                bar=bar,
                                hint=hint,
                            )
                            # (가) 기존 탐색이 찾은 바코드를 힌트 때문에 놓치지 않는다
                            if base["found"]:
                                self.assertTrue(got["found"], f"바코드 누락: {ctx}")
                            # 검사 카메라 중복 집기가 일어나지 않는다
                            self.assertLessEqual(got["inspect_calls"], 1, f"검사 카메라 중복 집기: {ctx}")

                            if hint == bar:
                                # (나) 할 일 1의 파손 확인 면 조건
                                missing = set(self.ALL_FACES) - set(got["cov"])
                                if roll_limit_deg >= 60.0 and not fail_first_roll:
                                    self.assertGreaterEqual(len(got["cov"]), 5, f"확인 면 부족: {ctx}, cov={got['cov']}")
                                    self.assertTrue(
                                        missing <= {init_near},
                                        f"가까운 옆면 외 누락: {ctx}, missing={missing}, init_near={init_near}",
                                    )
                                else:
                                    # 굴림 불가(roll_limit=40도) 또는 굴림 실패 시 힌트 없을 때보다 적게 보지 않거나
                                    # 5면 이상(빠지는 면은 가까운 옆면 1개 이하)을 유지한다
                                    ok_degraded = (len(got["cov"]) >= len(base["cov"])) or (
                                        len(got["cov"]) >= 5 and len(missing) <= 1 and missing <= {init_near, got["current_near"]}
                                    )
                                    self.assertTrue(
                                        ok_degraded,
                                        f"굴림 불가·실패 확인 면 부족: {ctx}, got={len(got['cov'])}, base={len(base['cov'])}, missing={missing}",
                                    )

                                # (다) 힌트가 맞으면 본 면·굴림·돌리기가 기존보다 많지 않다
                                self.assertLessEqual(
                                    got["total_views"], base["total_views"], f"본 면 증가: {ctx}, {got} vs {base}"
                                )
                                self.assertLessEqual(
                                    got["rolls"], base["rolls"], f"굴림 증가: {ctx}, {got} vs {base}"
                                )
                                self.assertLessEqual(
                                    got["turns"], base["turns"], f"돌리기 증가: {ctx}, {got} vs {base}"
                                )

    def test_long_box_and_unrollable_flat_box_with_hints(self) -> None:
        # 긴 상자(150x40x40): 힌트 적중/오답 모두 정상 동작
        long_ok = FakeHandlingStage2Ops(barcode_face="bottom", size=(150.0, 40.0, 40.0))
        plan_b = self._plan_for("bottom", long_ok.box("pile0"))
        code, _, _, on_top = run_find_barcode(long_ok, "pile0", handling_plan=plan_b)
        self.assertEqual(code, long_ok.code)
        self.assertTrue(on_top)
        self.assertEqual(long_ok.roll_calls, 2)
        self.assertEqual(long_ok.wrist_side_calls, 1)

        long_wrong = FakeHandlingStage2Ops(barcode_face="side", size=(150.0, 40.0, 40.0))
        code_w, _, _, on_top_w = run_find_barcode(long_wrong, "pile0", handling_plan=plan_b)
        self.assertEqual(code_w, long_wrong.code)
        self.assertTrue(on_top_w)

        # 납작한 굴림 불가 상자(60x40x25, roll_limit=57): 옆면 힌트여도 굴리지 않고 먼 쪽에서 읽고 끝냄
        flat = FakeHandlingStage2Ops(barcode_face="side2", size=(60.0, 40.0, 25.0), roll_limit_deg=57.0)
        plan_f = self._plan_for("side2", flat.box("pile0"))
        code_f, feat_f, _, on_top_f = run_find_barcode(flat, "pile0", handling_plan=plan_f)
        self.assertEqual(code_f, flat.code)
        self.assertFalse(on_top_f)
        self.assertIsNotNone(feat_f)
        self.assertEqual(flat.roll_calls, 0)

    def test_bottom_hint_prefers_higher_roll_success_direction(self) -> None:
        card = record_barcode(new_card("product:0"), "bottom", read_ok=True)
        card = record_roll(card, "side2", 18.0, success=False)
        card = record_roll(card, "side", 18.0, success=True)
        ops = FakeHandlingStage2Ops(barcode_face="bottom")
        plan = self._plan_for("bottom", ops.box("pile0"), extra_card=card)
        self.assertEqual(plan.roll_order, ("side", "bottom"))
        code, _, _, on_top = run_find_barcode(ops, "pile0", handling_plan=plan)
        self.assertEqual(code, ops.code)
        self.assertTrue(on_top)
        self.assertEqual(ops.turn_around_calls, 1)  # side(near)를 먼저 굴리려고 180도 돌림
        self.assertEqual(ops.roll_calls, 2)

    def test_config_handling_cards_default_off_and_fast_on(self) -> None:
        base_cfg = load_config("workcell_line.yaml")
        fast_cfg = load_config("workcell_stage2_fast.yaml")
        self.assertFalse((base_cfg.get("stage2") or {}).get("handling_cards", False))
        self.assertTrue(fast_cfg["stage2"]["handling_cards"])


class TestMonoWristCamera(unittest.TestCase):
    def test_mono_conversion_barcode_and_damage_check_on_synthetic_face(self) -> None:
        code, _ = ean13(0)
        color_ref = np.asarray(_draw_face(0, 80, 40, with_barcode=True).convert("RGB"))
        color_dmg = np.asarray(_draw_face(0, 80, 40, with_barcode=True, damage="wet", seed=3).convert("RGB"))
        mono_ref = to_grayscale_rgb(color_ref)
        mono_dmg = to_grayscale_rgb(color_dmg)

        self.assertEqual(mono_ref.shape, color_ref.shape)
        self.assertTrue(is_monochrome(mono_ref))
        self.assertTrue(np.array_equal(mono_ref[..., 0], mono_ref[..., 1]))
        self.assertTrue(np.array_equal(mono_ref[..., 0], mono_ref[..., 2]))

        # 흑백 3채널 영상에서 바코드 판독과 파손 확인이 동작한다
        self.assertEqual(decode_ean13([mono_ref]), code)
        self.assertEqual(damage_score(mono_ref, [mono_ref])[0], 0.0)
        self.assertGreater(damage_score(mono_dmg, [mono_ref])[0], MIN_AREA)

    def test_mono_damage_score_uses_18_on_30_synthetic_cases_and_keeps_color_bit_identical(self) -> None:
        import cv2

        self.assertEqual(DIFF_LAB, 28.0)
        self.assertEqual(DIFF_LAB_MONO, 18.0)
        self.assertEqual((MIN_AREA, MIN_AREA_MONO), (0.01, 0.005))

        # 컬러·흑백 경계값(평균 보정 후 Lab L* 차이 ~23): 둘 다 컬러면 기준 28로 0.0, 둘 다 흑백이면 기준 18로 검출
        col_ref = np.full((64, 64, 3), (120, 125, 130), dtype=np.uint8)
        col_q = col_ref.copy()
        col_q[16:48, 16:48] = (200, 205, 210)  # L* 차이 ~31, 평균 보정 후 패치 구간 ~23 (< 28, > 18)
        col_score, col_mask = damage_score(col_q, [col_ref], edge=EDGE_PX)
        self.assertEqual(col_score, 0.0)
        self.assertFalse(bool(col_mask.any()))

        mono_ref_patch = to_grayscale_rgb(col_ref)
        mono_q_patch = to_grayscale_rgb(col_q)
        mono_score, mono_mask = damage_score(mono_q_patch, [mono_ref_patch], edge=EDGE_PX)
        self.assertGreater(mono_score, MIN_AREA)
        self.assertTrue(bool(mono_mask.any()))

        # 2차원 단일 채널 흑백 입력도 3채널 흑백과 같은 결과를 낸다
        mono_2d_score, mono_2d_mask = damage_score(mono_q_patch[..., 0], [mono_ref_patch[..., 0]], edge=EDGE_PX)
        self.assertEqual(mono_2d_score, mono_score)
        self.assertTrue(np.array_equal(mono_2d_mask, mono_mask))

        # 한쪽만 흑백이면 카메라 모드 불일치·캐시 혼입을 숨기지 않고 명확한 오류를 낸다
        with self.assertRaises(ValueError):
            changed_mask(mono_q_patch, col_ref, edge=EDGE_PX)
        with self.assertRaises(ValueError):
            damage_score(col_q, [mono_ref_patch], edge=EDGE_PX)

        # 컬러 경로 비트 동일성 확인 (직접 DIFF_LAB=28 계산과 완전 일치)
        sample_ref = np.asarray(_draw_face(0, 80, 40, with_barcode=True).convert("RGB"))
        sample_dmg = np.asarray(_draw_face(0, 80, 40, with_barcode=True, damage="torn", seed=3).convert("RGB"))
        got_score, got_mask = damage_score(sample_dmg, [sample_ref])
        self.assertEqual(got_score, float(got_mask.mean()))
        self.assertGreater(got_score, MIN_AREA)

        # 합성 30건(상품 10종 × 파손 3종) 흑백 검출 28건 이상·정상 10건 오탐 0건 고정
        rng = np.random.default_rng(0)

        def degrade(img, w_mm: int, h_mm: int) -> np.ndarray:
            arr = cv2.resize(np.asarray(img), (w_mm * 8, h_mm * 8), interpolation=cv2.INTER_AREA).astype(np.float32)
            mat = np.float32([[1, 0, rng.uniform(-2, 2)], [0, 1, rng.uniform(-2, 2)]])
            arr = cv2.warpAffine(arr, mat, (arr.shape[1], arr.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            arr = cv2.GaussianBlur(arr, (3, 3), 0.8) * rng.uniform(0.85, 1.1) + rng.normal(0, 3, arr.shape)
            return np.clip(arr, 0, 255).astype(np.uint8)

        mono_hits = 0
        normal_false_positives = 0
        worst_normal = 0.0
        for product in range(10):
            w_mm, h_mm = 80, 40
            ref_rgb = cv2.resize(
                np.asarray(_draw_face(product, w_mm, h_mm, True)),
                (w_mm * 8, h_mm * 8),
                interpolation=cv2.INTER_AREA,
            )
            ref_mono = to_grayscale_rgb(ref_rgb)
            q_normal = to_grayscale_rgb(degrade(_draw_face(product, w_mm, h_mm, True), w_mm, h_mm))
            n_score = damage_score(q_normal, [ref_mono])[0]
            worst_normal = max(worst_normal, n_score)
            if is_damaged(n_score, q_normal):
                normal_false_positives += 1
            for kind in DAMAGES:
                q_dmg = to_grayscale_rgb(
                    degrade(_draw_face(product, w_mm, h_mm, True, kind, product * 7 + 3), w_mm, h_mm)
                )
                if is_damaged(damage_score(q_dmg, [ref_mono])[0], q_dmg):
                    mono_hits += 1

        self.assertGreaterEqual(mono_hits, 28, f"흑백 파손 검출 {mono_hits}/30건 (< 28)")
        self.assertEqual(normal_false_positives, 0, f"흑백 정상 오탐 {normal_false_positives}건 (최대 {worst_normal:.4f})")

    def test_mono_brightness_gradient_normal_not_flagged_and_product6_torn_detected(self) -> None:
        import cv2

        # 밝기 기울기(방향마다 ±8%)·어긋남·잡음이 들어간 흑백 정상 면은 파손으로 잡히지 않는다.
        # 모서리에서 ±26%까지 기울면 상품 9가 0.72%로 걸린다. 실물에서는 조명과 노출을 고정해야 한다
        rng = np.random.default_rng(1001)
        for product, (w_mm, h_mm) in enumerate(((80, 40), (150, 40), (50, 40), (80, 40), (40, 40), (60, 40), (45, 30), (40, 30), (50, 40), (40, 30))):
            ref_mono = to_grayscale_rgb(
                cv2.resize(np.asarray(_draw_face(product, w_mm, h_mm, True)), (w_mm * 8, h_mm * 8), interpolation=cv2.INTER_AREA)
            )
            h, w = ref_mono.shape[:2]
            gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :] * 0.08 + np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None] * -0.08
            shifted = cv2.warpAffine(
                ref_mono.astype(np.float32),
                np.float32([[1, 0, 1.5], [0, 1, -1.2]]),
                (w, h),
                borderMode=cv2.BORDER_REPLICATE,
            )
            shaded = cv2.GaussianBlur(shifted, (5, 5), 1.0) * (0.9 * (1.0 + gx))[..., None]
            shaded = np.clip(shaded + rng.normal(0.0, 3.0, (h, w, 1)), 0, 255).astype(np.uint8)
            q_mono = to_grayscale_rgb(shaded)
            score, _ = damage_score(q_mono, [ref_mono], edge=EDGE_PX)
            self.assertFalse(is_damaged(score, q_mono), f"정상 기울기 면 오검: product={product}, score={score:.4f}")

        # 문제 사례였던 상품 6 torn(바코드 면, 45x30mm) 흑백이 새 기준으로 잡힌다
        ref6 = to_grayscale_rgb(
            cv2.resize(np.asarray(_draw_face(6, 45, 30, True)), (45 * 8, 30 * 8), interpolation=cv2.INTER_AREA)
        )
        for dmg_seed in (0, 3, 13, 26, 39):
            q6 = to_grayscale_rgb(
                cv2.resize(
                    np.asarray(_draw_face(6, 45, 30, True, "torn", dmg_seed)),
                    (45 * 8, 30 * 8),
                    interpolation=cv2.INTER_AREA,
                )
            )
            score6, _ = damage_score(q6, [ref6], edge=EDGE_PX)
            self.assertTrue(
                is_damaged(score6, q6),
                f"상품 6 torn 바코드 면 누락: seed={dmg_seed}, score={score6:.4f} (기준 {MIN_AREA_MONO:.4f})",
            )

    def test_mixed_mono_and_color_faces_use_per_face_limit_and_ratio(self) -> None:
        # 흑백 면(0.5%)과 컬러 면(1%)이 섞였을 때 면별 기준으로 판정하고, 대표 면은 score/기준이 가장 큰 면이다
        mono = np.full((32, 32, 3), 120, dtype=np.uint8)
        color = np.zeros((32, 32, 3), dtype=np.uint8)
        color[..., 0] = 200
        color[..., 2] = 40

        # 흑백 0.7%(기준 대비 1.4x, 파손) + 컬러 0.9%(기준 대비 0.9x, 정상) → 파손 True, 대표 면은 흑백 면
        dmg, face, is_dmg = summarize_faces_damage([("top", 0.007, mono), ("bottom", 0.009, color)])
        self.assertTrue(is_dmg)
        self.assertEqual(face, "top")
        self.assertAlmostEqual(dmg, 0.007)

        # 흑백 0.4%(0.8x, 정상) + 컬러 0.6%(0.6x, 정상) → 파손 False, 대표 면은 기준 대비 비율이 큰 흑백 면
        dmg2, face2, is_dmg2 = summarize_faces_damage([("top", 0.004, mono), ("bottom", 0.006, color)])
        self.assertFalse(is_dmg2)
        self.assertEqual(face2, "top")
        self.assertAlmostEqual(dmg2, 0.004)

        # 흑백 0.3%(0.6x, 정상) + 컬러 1.2%(1.2x, 파손) → 파손 True, 대표 면은 컬러 면
        dmg3, face3, is_dmg3 = summarize_faces_damage([("top", 0.003, mono), ("bottom", 0.012, color)])
        self.assertTrue(is_dmg3)
        self.assertEqual(face3, "bottom")
        self.assertAlmostEqual(dmg3, 0.012)

        # flow_line.py에서 MIN_AREA를 직접 비교하는 코드가 남아 있지 않은지 확인 (주석 제외)
        src_lines = (SIM_DIR / "flow_line.py").read_text(encoding="utf-8").splitlines()
        code_refs = [line for line in src_lines if "MIN_AREA" in line.split("#", 1)[0]]
        self.assertEqual(code_refs, [], f"flow_line.py에 MIN_AREA 직접 참조가 남음: {code_refs}")

    def test_resolve_color_appearance_skips_mono_and_uses_color_fallback_or_unavailable(self) -> None:
        gal = Gallery()
        gal.add(np.array([1.0, 0.0], dtype=np.float32), 0, (80, 40, 40))
        color_img = np.zeros((16, 16, 3), dtype=np.uint8)
        color_img[:, :, 0] = 200
        color_img[:, :, 2] = 40
        mono_img = to_grayscale_rgb(color_img)

        extract_calls = []

        def fake_feat(img, mask):
            extract_calls.append(img.shape)
            return np.array([1.0, 0.0], dtype=np.float32)

        # 흑백 입력만 있으면 특징 추출기를 부르지 않고 판정 불가로 남긴다
        res_mono = resolve_color_appearance(
            [("wrist", mono_img, None, "mono"), ("inspect", color_img, None, "mono")],
            gal,
            (80, 40, 40),
            feature_fn=fake_feat,
        )
        self.assertTrue(res_mono.unavailable)
        self.assertEqual(res_mono.appearance, (None, None))
        self.assertEqual(len(extract_calls), 0)

        # 컬러 inspect 영상이 있으면 흑백 wrist를 건너뛰고 컬러 inspect로 비교한다
        res_ins = resolve_color_appearance(
            [("wrist", mono_img, None, "mono"), ("inspect", color_img, None, "color")],
            gal,
            (80, 40, 40),
            feature_fn=fake_feat,
        )
        self.assertFalse(res_ins.unavailable)
        self.assertEqual(res_ins.source, "inspect")
        self.assertEqual(res_ins.appearance[0], 0)
        self.assertAlmostEqual(res_ins.appearance[1], 1.0)
        self.assertEqual(len(extract_calls), 1)

        # 5MP 컬러가 없고 top 컬러 등록 영상이 충분하면 top으로 대체한다
        top_g = TopCameraGuesser(min_refs=2)
        top_vec = np.array([1.0, 0.0], dtype=np.float32)
        top_g.add_normal(top_vec, "product:0", (80, 40, 40))
        top_g.add_normal(np.array([0.99, 0.14], dtype=np.float32), "product:0", (80, 40, 40))
        res_top = resolve_color_appearance(
            [("wrist", mono_img, None, "mono")],
            Gallery(),
            (80, 40, 40),
            feature_fn=fake_feat,
            top_guesser=top_g,
            top_feature=top_vec,
        )
        self.assertFalse(res_top.unavailable)
        self.assertEqual(res_top.source, "top")
        self.assertEqual(res_top.appearance[0], 0)

        # 컬러 손목 설정에서는 검사 카메라·top 특징을 섞지 않고 손목 컬러 영상만 사용한다
        res_color_no_wrist = resolve_color_appearance(
            [("inspect", color_img, None, "color")],
            gal,
            (80, 40, 40),
            feature_fn=fake_feat,
            top_guesser=top_g,
            top_feature=top_vec,
            wrist_color_mode="color",
        )
        self.assertTrue(res_color_no_wrist.unavailable)
        self.assertIsNone(res_color_no_wrist.source)

        res_color_wrist = resolve_color_appearance(
            [("inspect", color_img, None, "color"), ("wrist", color_img, None, "color")],
            gal,
            (80, 40, 40),
            feature_fn=fake_feat,
            wrist_color_mode="color",
        )
        self.assertFalse(res_color_wrist.unavailable)
        self.assertEqual(res_color_wrist.source, "wrist")

        # 끝면 힌트에서 컬러 손목은 손목 윗면 특징만 반환하고, 흑백 손목은 None을 반환해 검사 카메라 대체로 넘긴다
        ops_color = FakeHandlingStage2Ops(barcode_face="front", mono_wrist=False)
        plan_front = plan_handling(
            record_barcode(new_card("product:0"), "front", read_ok=True),
            BoxPose.from_rot(ops_color.box("pile0").rot),
            appearance_accepted=True,
        )
        c_col, f_col, _, _ = run_find_barcode(ops_color, "pile0", handling_plan=plan_front)
        self.assertEqual(c_col, ops_color.code)
        self.assertIsNotNone(f_col)
        self.assertEqual(ops_color.scan_calls, 1)

        ops_mono = FakeHandlingStage2Ops(barcode_face="front", mono_wrist=True)
        c_mon, f_mon, _, _ = run_find_barcode(ops_mono, "pile0", handling_plan=plan_front)
        self.assertEqual(c_mon, ops_mono.code)
        self.assertIsNone(f_mon)
        self.assertEqual(ops_mono.scan_calls, 1)
        self.assertEqual(ops_mono.inspect_calls, 1)

    def test_judge_handles_appearance_unavailable_without_silent_normal_or_damage(self) -> None:
        db = {"2000000000008": 0}
        # 등록 바코드 + 파손 없음 + 외관 판정 불가 → normal이나 item_damage가 아닌 hold
        v_hold = judge("2000000000008", db, (None, None), 0.7, damaged=False)
        self.assertEqual(v_hold["result"], "hold")
        self.assertEqual(v_hold["product"], 0)
        self.assertEqual(v_hold.get("reason"), "appearance_unavailable")

        # 등록 바코드 + 파손 확인 + 외관 판정 불가 → item_damage 유지
        v_dmg = judge("2000000000008", db, (None, None), 0.7, damaged=True)
        self.assertEqual(v_dmg["result"], "item_damage")

        # 미등록 바코드 + 외관 판정 불가 → new_product 유지
        v_new = judge("2000000000099", db, (None, None), 0.7, damaged=False)
        self.assertEqual(v_new["result"], "new_product")

        # 바코드 없음 + 외관 판정 불가 → hold
        v_none = judge(None, db, (None, None), 0.7, damaged=False)
        self.assertEqual(v_none["result"], "hold")

    def test_run_find_barcode_with_mono_wrist_does_not_repeat_scans(self) -> None:
        # mono 손목은 feature=None을 반환하지만 중복 윗면 촬영 없이 정상 종료해야 한다
        ops = FakeHandlingStage2Ops(barcode_face="bottom", mono_wrist=True)
        code, feat, shown, on_top = run_find_barcode(ops, "pile0")
        self.assertEqual(code, ops.code)
        self.assertIsNone(feat)
        self.assertTrue(on_top)
        self.assertLessEqual(ops.scan_calls, 3)

    def test_config_wrist_color_mode_default_color_and_fast_mono(self) -> None:
        base_cfg = load_config("workcell_line.yaml")
        fast_cfg = load_config("workcell_stage2_fast.yaml")
        self.assertEqual(base_cfg["cameras"]["wrist"].get("color_mode", "color"), "color")
        self.assertEqual(fast_cfg["cameras"]["wrist"]["color_mode"], "mono")


class TestHarvestStage2Integration(unittest.TestCase):
    def test_harvest_disabled_does_nothing(self) -> None:
        code0, _ = ean13(0)
        color = np.zeros((16, 16, 3), dtype=np.uint8)
        color[:, :, 0] = 210
        color[:, :, 2] = 50
        outcomes = harvest_normal_views(
            None,
            views=[("inspect", "bottom", color, None, "color")],
            product=0,
            barcode=code0,
            verdict="normal",
            damaged=False,
        )
        self.assertEqual(outcomes, [])

    def test_harvest_collects_only_normal_color_and_skips_mono_damaged_unregistered_hold(self) -> None:
        code0, _ = ean13(0)
        code_new, _ = ean13(99)
        color = np.zeros((16, 16, 3), dtype=np.uint8)
        color[:, :, 0] = 210
        color[:, :, 1] = 80
        color[:, :, 2] = 40
        mono = to_grayscale_rgb(color)

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "harvest"
            harvester = BarcodeHarvester(root)

            # 파손·미등록·바코드 훼손·보류는 아무것도 모으지 않는다
            for bad_verdict, prod, code, dmg in (
                ("item_damage", 0, code0, True),
                ("new_product", None, code_new, False),
                ("barcode_damage", 0, None, False),
                ("hold", None, None, False),
                ("hold", 0, code0, False),
            ):
                out = harvest_normal_views(
                    harvester,
                    views=[("inspect", "bottom", color, None, "color")],
                    product=prod,
                    barcode=code,
                    verdict=bad_verdict,
                    damaged=dmg,
                )
                self.assertEqual(out, [])
            self.assertEqual(harvester.saved_count, 0)
            self.assertFalse(root.exists())

            # 정상 판정: 흑백 손목 영상은 건너뛰고 컬러 검사 영상만 저장한다
            out_ok = harvest_normal_views(
                harvester,
                views=[
                    ("wrist", "top", mono, None, "mono"),
                    ("wrist", "side2", color, None, "mono"),
                    ("inspect", "bottom", color, None, "color"),
                ],
                product=0,
                barcode=code0,
                verdict="normal",
                damaged=False,
            )
            self.assertEqual(len(out_ok), 1)
            self.assertTrue(out_ok[0].saved)
            self.assertEqual(harvester.saved_count, 1)
            trials = load_harvested_trials(root)
            self.assertEqual(len(trials), 1)
            self.assertEqual(trials[0].label, "product:0")
            self.assertEqual(trials[0].views[0].code, code0)

    def test_config_harvest_dir_default_off_and_fast_on(self) -> None:
        base_cfg = load_config("workcell_line.yaml")
        fast_cfg = load_config("workcell_stage2_fast.yaml")
        self.assertIsNone((base_cfg.get("stage2") or {}).get("harvest_dir"))
        self.assertEqual(fast_cfg["stage2"]["harvest_dir"], "harvest")


class TestTrialsFixedProductFace(unittest.TestCase):
    # 변경 전 trials.make_pile(seed, cfg, density) 출력의 정확한 SHA-256 스냅샷
    BASELINE_HASHES = {
        (0, None): "30dbcd35af4cbf8a3a425436b5abcb51e7a60fa451c4bc8e3d387bdd5f805272",
        (1, None): "3837529d4fa028d707c9b9d18e35fff657a08df6f4b2ba46c0852bc40db8d33e",
        (7, None): "575ed5b3b72ee423bc123c9a9792f0d24f14eb98429c6a3c59369b7aa02b0f51",
        (100, "low"): "9445d9b41e510ea9ef434a1160c8697d7478b6d5ef51ef597188fdf4cbf5047f",
        (100, "mid"): "e5b1c9891610b1c50c68df3f9505c874b5000f32244ff92ce0284467b1f748e9",
        (100, "high"): "d63e52536cef7e443bf477e02b21038b9bfa440a0cb28db082cb82af9da5a5c2",
    }

    def test_default_mode_produces_exact_same_pile_as_before(self) -> None:
        cfg = load_config("workcell_line.yaml")
        for (seed, density), want_hash in self.BASELINE_HASHES.items():
            with self.subTest(seed=seed, density=density):
                pile_default = trials.make_pile(seed, cfg, density=density)
                pile_explicit = trials.make_pile(seed, cfg, density=density, fixed_product_face=False)
                self.assertEqual(pile_default, pile_explicit)
                got_hash = hashlib.sha256(json.dumps(pile_default, sort_keys=True).encode()).hexdigest()
                self.assertEqual(got_hash, want_hash)

    def test_fixed_product_face_keeps_same_face_within_and_across_seeds(self) -> None:
        cfg = load_config("workcell_line.yaml")
        seen_by_product: dict[int, set[str]] = {}
        for density in (None, "low", "mid", "high"):
            for seed in range(5):
                pile = trials.make_pile(seed, cfg, density=density, fixed_product_face=True)
                for entry in pile:
                    if entry["barcode"] == "none":
                        continue
                    p = entry["product"]
                    want = trials.product_barcode_face(p, cfg)
                    self.assertEqual(entry["barcode"], want)
                    seen_by_product.setdefault(p, set()).add(entry["barcode"])
        self.assertGreaterEqual(len(seen_by_product), 5)
        for p, faces in seen_by_product.items():
            self.assertEqual(len(faces), 1, f"상품 {p}에 서로 다른 바코드 면이 섞임: {faces}")


class TestDeduplicatedHelpersAndNoTorchImport(unittest.TestCase):
    def test_face_helpers_share_single_definition_in_cell_logic(self) -> None:
        import cell_logic
        import prescan
        import stage2_logic

        self.assertIs(prescan.face_toward, cell_logic.face_toward)
        self.assertIs(stage2_logic.face_toward, cell_logic.face_toward)
        self.assertIs(stage2_logic.rollable_faces, cell_logic.rollable_faces)
        self.assertIs(stage2_logic.LOOK, cell_logic.LOOK)
        self.assertIs(stage2_logic.FACE_KO, cell_logic.FACE_KO)

    def test_pure_modules_import_without_torch_or_isaac(self) -> None:
        code = (
            "import builtins, sys\n"
            "blocked = {'torch', 'torchvision', 'omni', 'isaacsim', 'pxr'}\n"
            "orig = builtins.__import__\n"
            "def guarded(name, *a, **kw):\n"
            "    if name.split('.')[0] in blocked:\n"
            "        raise ImportError('blocked: ' + name)\n"
            "    return orig(name, *a, **kw)\n"
            "builtins.__import__ = guarded\n"
            "sys.path.insert(0, 'sim_isaac')\n"
            "import cell_logic, prescan, stage2_logic, trials\n"
            "import sim_isaac.handling, sim_isaac.vision.unknown, sim_isaac.vision.harvest\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
