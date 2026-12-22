"""상품별 취급 카드 모듈(sim_isaac/handling.py)의 단위 시험."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from sim_isaac.handling import (
    SCHEMA_VERSION,
    BoxPose,
    fallback_inspect_order,
    load_cards,
    new_card,
    plan_handling,
    preferred_roll_depth,
    record_barcode,
    record_roll,
    save_cards,
)


class HandlingCardTest(unittest.TestCase):
    def test_barcode_evidence_marks_conflicting_faces_uncertain_without_majority_override(self):
        card = new_card("product:0", now="2026-12-22T00:00:00+00:00")
        self.assertEqual(card.barcode_status, "unknown")
        self.assertIsNone(card.barcode_face)

        # 바코드를 실제로 읽지 못한 면은 근거로 세지 않는다.
        card = record_barcode(card, "top", read_ok=False)
        self.assertEqual(card.barcode_counts, {})
        self.assertEqual(card.barcode_status, "unknown")

        for _ in range(5):
            card = record_barcode(card, "side", read_ok=True)
        self.assertEqual(card.barcode_status, "confirmed")
        self.assertEqual(card.barcode_face, "side")
        self.assertEqual(card.barcode_evidence, 5)

        # 5대 1이라도 다른 면이 나오면 다수결로 덮지 않고 '확실하지 않음'으로 둔다.
        card = record_barcode(card, "top", read_ok=True)
        self.assertEqual(card.barcode_status, "uncertain")
        self.assertIsNone(card.barcode_face)
        self.assertEqual(card.barcode_counts, {"side": 5, "top": 1})

        pose = BoxPose.from_rot(np.eye(3))
        plan = plan_handling(card, pose, appearance_accepted=True)
        self.assertFalse(plan.use_hint)
        self.assertEqual(plan.reason, "barcode_uncertain")
        self.assertEqual(plan.inspect_order, ())
        self.assertEqual(plan.roll_order, ())

    def test_damaged_box_rolls_are_excluded_from_card(self):
        card = new_card("product:2")
        card = record_roll(card, "side2", 18.0, success=True, damaged=False)
        card = record_roll(card, "side2", 18.0, success=False, damaged=True)
        card = record_roll(card, "side", 20.0, success=False, damaged=True)
        self.assertEqual(len(card.rolls), 1)
        self.assertEqual((card.rolls[0].success, card.rolls[0].fail), (1, 0))
        self.assertEqual(preferred_roll_depth(card, "side2"), 18.0)

    def test_plan_for_each_face_and_wrong_hint_fallback_never_repeats_seen_face(self):
        # 기본 자세(rot=I): up=top, down=bottom, far=side2, near=side, ends=(front, back)
        pose = BoxPose.from_rot(np.eye(3))
        self.assertEqual((pose.up_face, pose.far_face, pose.near_face), ("top", "side2", "side"))
        self.assertEqual(set(pose.rollable), {"top", "bottom", "side", "side2"})

        # 외관 거부 또는 카드 없음 -> 빈 힌트
        card_side = record_barcode(new_card("product:1"), "side", read_ok=True)
        rejected = plan_handling(card_side, pose, appearance_accepted=False)
        self.assertFalse(rejected.use_hint)
        self.assertEqual(rejected.reason, "appearance_rejected")
        self.assertEqual(rejected.inspect_order, ())

        no_card = plan_handling(None, pose, appearance_accepted=True)
        self.assertFalse(no_card.use_hint)
        self.assertEqual(no_card.reason, "no_card")

        # 힌트가 side(near)일 때: 먼저 side를 보고 1회 굴림 계획
        hint = plan_handling(card_side, pose, appearance_accepted=True)
        self.assertTrue(hint.use_hint)
        self.assertEqual(hint.inspect_order, ("side",))
        self.assertEqual(hint.roll_order, ("side",))

        # 힌트가 틀렸을 때(side를 봤으나 바코드 없음): 빈 힌트로 기존 탐색 복귀, side는 다시 보지 않음
        seen = ["side"]
        after_miss = plan_handling(card_side, pose, appearance_accepted=True, seen_faces=seen)
        self.assertFalse(after_miss.use_hint)
        self.assertEqual(after_miss.reason, "target_already_seen")
        rest = fallback_inspect_order(pose, seen_faces=seen)
        self.assertNotIn("side", rest)
        self.assertEqual(rest, ("top", "side2", "bottom", "front", "back"))
        self.assertEqual(len(rest), len(set(rest)))

        # 끝면(front)은 굴려 올릴 수 없으므로 roll_order가 비어야 한다.
        card_front = record_barcode(new_card("product:3"), "front", read_ok=True)
        front_plan = plan_handling(card_front, pose, appearance_accepted=True)
        self.assertTrue(front_plan.use_hint)
        self.assertEqual(front_plan.inspect_order, ("front",))
        self.assertEqual(front_plan.roll_order, ())

        # 바닥면(bottom)은 2회 굴림. 굴림 성공률이 더 높은 방향(side)을 첫 단계로 선택한다.
        card_bottom = record_barcode(new_card("product:4"), "bottom", read_ok=True)
        card_bottom = record_roll(card_bottom, "side2", 18.0, success=False)
        card_bottom = record_roll(card_bottom, "side", 18.0, success=True)
        bottom_plan = plan_handling(card_bottom, pose, appearance_accepted=True)
        self.assertEqual(bottom_plan.inspect_order, ("bottom",))
        self.assertEqual(bottom_plan.roll_order, ("side", "bottom"))

    def test_atomic_save_load_roundtrip_and_interrupted_write_preserves_existing_file(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cards.json"
            c0 = record_roll(record_barcode(new_card("product:0"), "top", read_ok=True), "side2", 18.0, success=True)
            save_cards(path, {"product:0": c0})
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], SCHEMA_VERSION)
            loaded = load_cards(path)
            self.assertEqual(loaded, {"product:0": c0})

            # 저장 도중 fsync 단계에서 중단돼도 기존 파일은 손상되지 않고 임시 파일도 남지 않는다.
            c1 = record_barcode(new_card("product:1"), "side", read_ok=True)
            with patch("sim_isaac.handling.os.fsync", side_effect=OSError("disk interrupted")):
                with self.assertRaises(OSError):
                    save_cards(path, {"product:0": c0, "product:1": c1})
            self.assertEqual(load_cards(path), {"product:0": c0})
            self.assertEqual([p.name for p in Path(temp).iterdir()], ["cards.json"])

            # 지원하지 않는 버전은 거부한다.
            path.write_text(json.dumps({"version": 999, "cards": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "버전"):
                load_cards(path)


if __name__ == "__main__":
    unittest.main()
