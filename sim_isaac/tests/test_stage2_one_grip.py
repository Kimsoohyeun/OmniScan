"""Stage 2 한 번 집어서 끝내기(one-grip) 분기 단위 시험 (Isaac Sim 불필요)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from cell_logic import judge  # noqa: E402
from config import load_config  # noqa: E402
from stage2_logic import exit_place_x, plan_one_grip, run_one_grip_flow, turntable_fits  # noqa: E402


class FakeOneGripOps:
    """가짜 Arm 2·셀 어댑터. 집기/이동/판정 기록 호출 순서를 기록한다."""

    def __init__(
        self,
        *,
        db: dict[str, int],
        ins_code: str | None = None,
        ins_face: str | None = None,
        ins_unrollable: bool = False,
        ins_dropped: bool = False,
        ins_held: bool = True,
        held_dropped: bool = False,
        damaged: bool = False,
        table_busy: bool = False,
    ) -> None:
        self.db = db
        self.ins_code = ins_code
        self.ins_face = ins_face
        self.ins_unrollable = ins_unrollable
        self.ins_dropped = ins_dropped
        self.ins_held = ins_held
        self.held_dropped = held_dropped
        self.damaged = damaged
        self.table_busy = table_busy
        self.calls: list[tuple] = []
        self.picks = 0
        self.seen_cleared = False
        self.verdict_records: list[dict] = []

    def show_at_inspect(self, name, *, known_code=None, appearance=None, keep_held=False):
        self.calls.append(("show_at_inspect", name, keep_held))
        if self.ins_held or self.ins_dropped:
            self.picks += 1
        if self.ins_dropped:
            self.calls.append(("dropped", name, "검사 카메라에 면 보여 주기"))
            return None, None, [{"face": "bottom", "result": "떨어뜨림"}], True, None
        shown = [{"face": self.ins_face or "bottom", "result": self.ins_code or "못 읽음"}]
        held = (np.eye(4), 0.0, (0.0, np.pi)) if self.ins_held else None
        return self.ins_code, self.ins_face, shown, False, held

    def clear_seen_flats(self) -> None:
        self.seen_cleared = True

    def record_inspect_barcode(self, name, ins_code, ins_face) -> bool:
        self.calls.append(("record_inspect_barcode", name, ins_code, ins_face))
        return self.ins_unrollable

    def check_held_dropped(self, name, box_in_grip, phase) -> bool:
        self.calls.append(("check_held_dropped", name, phase))
        return self.held_dropped

    def dropped(self, name, phase) -> None:
        self.calls.append(("dropped", name, phase))

    def evaluate_and_record(self, name, code, appearance, shown, note):
        verdict = judge(code, self.db, appearance, 0.7, damaged=self.damaged)
        self.verdict_records.append({"name": name, "code": code, "verdict": verdict, "shown": shown})
        self.calls.append(("evaluate_and_record", name, verdict["result"]))
        return verdict, np.ones(4), []

    def park_arm2(self) -> None:
        self.calls.append(("park_arm2",))

    def finish_unheld(self, name, verdict, feature, flats) -> None:
        self.calls.append(("finish_unheld", name, verdict["result"]))

    def is_table_busy(self) -> bool:
        return self.table_busy

    def place_held_to_turntable(self, name, box_in_grip, verdict, feature, flats) -> None:
        self.calls.append(("place_held_to_turntable", name, verdict["result"]))

    def place_held_to_tray(self, name, box_in_grip, kind, verdict) -> None:
        self.calls.append(("place_held_to_tray", name, kind))

    def place_held_to_exit(self, name, box_in_grip, yaw0, turns) -> None:
        self.calls.append(("place_held_to_exit", name))

    def place_held_to_scan(self, name, box_in_grip, yaw0, turns) -> None:
        self.calls.append(("place_held_to_scan", name))

    def finish_normal_on_belt(self, name) -> None:
        self.calls.append(("finish_normal_on_belt", name))

    def stage3(self, name, verdict, feature, flats) -> None:
        self.calls.append(("stage3", name, verdict["result"]))
        # 기존 stage3는 턴테이블/트레이 이동을 위해 다시 집는다 (긴 상자는 사람 호출)
        if verdict["result"] != "normal":
            self.picks += 1


class TestStage2OneGrip(unittest.TestCase):
    DB = {"2000000000008": 0}
    GAP = 69.0  # workcell_line.yaml: |0 - 125| - 56 = 69mm (standard r=44.7 통과, long r=77.6 초과)

    def test_default_config_disables_one_grip(self) -> None:
        cfg = load_config("workcell_line.yaml")
        self.assertFalse((cfg.get("stage2") or {}).get("one_grip", False))

    def test_geometry_helpers(self) -> None:
        self.assertTrue(turntable_fits((80, 40, 40), self.GAP))
        self.assertFalse(turntable_fits((150, 40, 40), self.GAP))
        self.assertAlmostEqual(exit_place_x(125.0, 225.0, 185.0, 80.0), 183.0)
        self.assertAlmostEqual(exit_place_x(125.0, 225.0, 185.0, 50.0), 185.0)
        self.assertAlmostEqual(exit_place_x(125.0, 225.0, 185.0, 150.0), 148.0)
        self.assertIsNone(exit_place_x(125.0, 225.0, 185.0, 180.0))

    def test_normal_top_direct_exit_when_reachable(self) -> None:
        ops = FakeOneGripOps(db=self.DB)
        res = run_one_grip_flow(
            ops, "pile0", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertFalse(res["dropped"])
        self.assertEqual(res["plan"].action, "direct_exit")
        self.assertEqual(ops.picks, 1)
        self.assertIn(("place_held_to_exit", "pile0"), ops.calls)
        self.assertNotIn(("place_held_to_scan", "pile0"), ops.calls)

    def test_normal_end_face_unrollable_direct_exit(self) -> None:
        ops = FakeOneGripOps(db=self.DB, ins_code="2000000000008", ins_face="front", ins_unrollable=True)
        res = run_one_grip_flow(
            ops, "pile0", code=None, appearance=(0, 0.92), shown=[], note="",
            code_on_top=False, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertEqual(res["plan"].action, "direct_exit")
        self.assertEqual(res["verdict"]["result"], "normal")
        self.assertIn(("record_inspect_barcode", "pile0", "2000000000008", "front"), ops.calls)

    def test_normal_unreachable_exit_falls_back_to_scan(self) -> None:
        ops = FakeOneGripOps(db=self.DB)
        res = run_one_grip_flow(
            ops, "pile0", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: False,
        )
        self.assertEqual(res["plan"].action, "place_scan")
        self.assertIn(("place_held_to_scan", "pile0"), ops.calls)
        self.assertIn(("finish_normal_on_belt", "pile0"), ops.calls)

    def test_normal_rollable_face_first_read_at_inspect_keeps_existing_rule(self) -> None:
        ops = FakeOneGripOps(db=self.DB, ins_code="2000000000008", ins_face="bottom", ins_unrollable=False)
        res = run_one_grip_flow(
            ops, "pile0", code=None, appearance=(0, 0.95), shown=[], note="",
            code_on_top=False, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertEqual(res["verdict"]["result"], "normal")
        self.assertEqual(res["plan"].action, "place_scan")
        self.assertIn(("place_held_to_scan", "pile0"), ops.calls)

    def test_exception_direct_to_turntable_saves_repick(self) -> None:
        for case_name, kwargs, want_result in [
            ("item_damage", dict(code="2000000000008", appearance=(0, 0.95), damaged=True), "item_damage"),
            ("new_product", dict(code=None, appearance=(0, 0.4), ins_code="2000000000099", ins_face="front"), "new_product"),
            ("barcode_damage", dict(code=None, appearance=(0, 0.92)), "barcode_damage"),
            ("hold", dict(code=None, appearance=(None, 0.0)), "hold"),
        ]:
            with self.subTest(case=case_name):
                ops = FakeOneGripOps(
                    db=self.DB,
                    ins_code=kwargs.get("ins_code"),
                    ins_face=kwargs.get("ins_face", "bottom"),
                    damaged=kwargs.get("damaged", False),
                )
                res = run_one_grip_flow(
                    ops, "pile1", code=kwargs["code"], appearance=kwargs["appearance"], shown=[], note="",
                    code_on_top=kwargs["code"] is not None, dims=(80, 40, 40), turntable_gap=self.GAP,
                    reinducted=False, can_place_exit_fn=lambda *_: True,
                )
                self.assertEqual(res["verdict"]["result"], want_result)
                self.assertEqual(res["plan"].action, "direct_turntable")
                self.assertEqual(ops.picks, 1)  # 스캔 지점에 놓았다 다시 집지 않음
                self.assertIn(("place_held_to_turntable", "pile1", want_result), ops.calls)
                self.assertNotIn(("place_held_to_scan", "pile1"), ops.calls)

    def test_exception_turntable_busy_places_at_scan_and_waits(self) -> None:
        ops = FakeOneGripOps(db=self.DB, damaged=True, table_busy=True)
        res = run_one_grip_flow(
            ops, "pile2", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertEqual(res["plan"].action, "place_scan_then_stage3")
        self.assertIn(("place_held_to_scan", "pile2"), ops.calls)
        self.assertIn(("stage3", "pile2", "item_damage"), ops.calls)
        self.assertEqual(ops.picks, 2)

    def test_exception_long_box_follows_human_call_rule(self) -> None:
        ops = FakeOneGripOps(db=self.DB, damaged=True, table_busy=False)
        res = run_one_grip_flow(
            ops, "pile3", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(150, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertEqual(res["plan"].action, "place_scan_then_stage3")
        self.assertIn(("place_held_to_scan", "pile3"), ops.calls)
        self.assertIn(("stage3", "pile3", "item_damage"), ops.calls)

    def test_exception_reinducted_goes_direct_to_arm2_tray(self) -> None:
        ops = FakeOneGripOps(db=self.DB, damaged=True, table_busy=True)
        res = run_one_grip_flow(
            ops, "pile4", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=True,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertEqual(res["plan"].action, "direct_tray")
        self.assertEqual(res["plan"].tray_kind, "item_damage")
        self.assertEqual(ops.picks, 1)
        self.assertIn(("place_held_to_tray", "pile4", "item_damage"), ops.calls)

    def test_exception_reinducted_new_product_uses_stage3_for_arm1_tray(self) -> None:
        plan = plan_one_grip(
            {"result": "new_product", "product": None, "code": "2000000000099"},
            dims=(80, 40, 40), turntable_gap=self.GAP, table_busy=False, reinducted=True,
            code_on_top=False, inspect_code_unrollable=True, inspect_found_new_code=True, can_place_exit=False,
        )
        self.assertEqual(plan.action, "place_scan_then_stage3")

    def test_dropped_during_inspect_aborts_cleanly(self) -> None:
        ops = FakeOneGripOps(db=self.DB, ins_dropped=True)
        res = run_one_grip_flow(
            ops, "pile5", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertTrue(res["dropped"])
        self.assertTrue(ops.seen_cleared)
        self.assertEqual(len(ops.verdict_records), 0)

    def test_dropped_after_inspect_before_move_aborts_cleanly(self) -> None:
        ops = FakeOneGripOps(db=self.DB, held_dropped=True)
        res = run_one_grip_flow(
            ops, "pile6", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertTrue(res["dropped"])
        self.assertTrue(ops.seen_cleared)
        self.assertEqual(len(ops.verdict_records), 0)
        self.assertIn(("dropped", "pile6", "한 번 집기 판정 직전"), ops.calls)

    def test_unheld_skips_direct_move_and_finishes_normally(self) -> None:
        ops = FakeOneGripOps(db=self.DB, ins_held=False)
        res = run_one_grip_flow(
            ops, "pile7", code="2000000000008", appearance=(0, 0.95), shown=[], note="",
            code_on_top=True, dims=(80, 40, 40), turntable_gap=self.GAP, reinducted=False,
            can_place_exit_fn=lambda *_: True,
        )
        self.assertFalse(res["dropped"])
        self.assertIsNone(res["plan"])
        self.assertIn(("finish_unheld", "pile7", "normal"), ops.calls)


if __name__ == "__main__":
    unittest.main()
