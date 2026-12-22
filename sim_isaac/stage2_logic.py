"""Stage 2 순수 판단·흐름 논리. Isaac Sim 없이 단위 시험할 수 있게 분리한다.

- one-grip: 검사 카메라에 면을 보인 뒤 박스를 든 채로 최종 판정하고 다음 목적지를 고른다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_TRAY_MAP = {
    "new_product": "new_product",
    "barcode_damage": "barcode_damage",
    "item_damage": "item_damage",
    "hold": "barcode_damage",
}
DEFAULT_TRAY_ARM = {
    "new_product": "arm1",
    "item_damage": "arm2",
    "barcode_damage": "arm2",
}


@dataclass(frozen=True)
class OneGripPlan:
    """검사 카메라 촬영 직후 박스를 든 상태에서 수행할 다음 동작.

    action:
      - "direct_turntable": 내려놓지 않고 바로 턴테이블로 옮겨 Stage 3 시작
      - "direct_tray": 내려놓지 않고 바로 Arm 2 격리 트레이로 옮김 (다시 올린 예외 상자)
      - "direct_exit": 내려놓지 않고 벨트 하류 배출 자리에 바로 놓음 (정상)
      - "place_scan": 스캔 지점에 놓은 뒤 정상 배출 처리
      - "place_scan_then_stage3": 스캔 지점에 내려놓고 기존 stage3 규칙 수행 (턴테이블 사용 중·긴 상자·Arm 1 트레이)
    """

    action: str
    reason: str
    tray_kind: str | None = None


def turntable_fits(dims: tuple[float, float, float], turntable_gap: float, margin: float = 5.0) -> bool:
    """박스가 턴테이블에서 두 팔 받침에 닿지 않고 돌 수 있는 크기인가 (flow_line.stage3와 같은 식)."""
    radius = math.hypot(float(dims[0]), float(dims[1])) / 2.0
    return radius <= turntable_gap - margin


def exit_place_x(
    scan_x: float,
    belt_end_x: float,
    exit_x: float,
    box_length: float,
    edge_margin: float = 2.0,
    min_advance: float = 15.0,
) -> float | None:
    """정상 상자를 바로 내려놓을 벨트 하류 배출 x 좌표. 스캔 지점보다 충분히 앞이지 않으면 None."""
    target = min(float(exit_x), float(belt_end_x) - float(box_length) / 2.0 - float(edge_margin))
    if target <= float(scan_x) + float(min_advance):
        return None
    return target


def plan_one_grip(
    verdict: dict,
    *,
    dims: tuple[float, float, float],
    turntable_gap: float,
    table_busy: bool,
    reinducted: bool,
    code_on_top: bool,
    inspect_code_unrollable: bool,
    inspect_found_new_code: bool,
    can_place_exit: bool,
    tray_map: dict[str, str] | None = None,
    tray_arm: dict[str, str] | None = None,
) -> OneGripPlan:
    """박스를 검사 카메라 위에 들고 판정을 마친 뒤 어디로 옮길지 정한다.

    기존 stage3·정상 배출 규칙을 그대로 유지하되, 불필요한 '스캔 지점 내려놓기 + 다시 집기'를 없앤다.
    """
    result = verdict["result"]
    trays = tray_map or DEFAULT_TRAY_MAP
    arms = tray_arm or DEFAULT_TRAY_ARM

    if result == "normal":
        can_direct_exit = code_on_top or (inspect_found_new_code and inspect_code_unrollable)
        if can_direct_exit and can_place_exit:
            return OneGripPlan("direct_exit", "정상 상자이고 하류 배출 자리에 바로 놓을 수 있음")
        if not can_direct_exit:
            return OneGripPlan("place_scan", "검사 카메라에서 굴림 가능 면 바코드를 읽어 기존 규칙대로 스캔 지점에 놓음")
        return OneGripPlan("place_scan", "하류 배출 자리에 닿지 않아 스캔 지점에 놓음")

    if not turntable_fits(dims, turntable_gap):
        return OneGripPlan("place_scan_then_stage3", "턴테이블에 들어가지 않는 긴 상자")

    if reinducted:
        kind = result if result in trays else "hold"
        tray_name = trays[kind]
        if arms.get(tray_name) == "arm2":
            return OneGripPlan("direct_tray", "다시 올린 예외 상자를 Arm 2 트레이로 바로 격리", tray_kind=kind)
        return OneGripPlan("place_scan_then_stage3", "Arm 1 담당 트레이는 스캔 지점에 내려놓고 stage3에 위임", tray_kind=kind)

    if table_busy:
        return OneGripPlan("place_scan_then_stage3", "턴테이블 사용 중이라 스캔 지점에 내려놓고 대기")

    return OneGripPlan("direct_turntable", "예외 상자를 내려놓지 않고 바로 턴테이블로 이동")


def run_one_grip_flow(
    ops,
    name: str,
    *,
    code: str | None,
    appearance: tuple[int | None, float],
    shown: list[dict],
    note: str,
    code_on_top: bool,
    dims: tuple[float, float, float],
    turntable_gap: float,
    reinducted: bool,
    can_place_exit_fn,
) -> dict:
    """one-grip 켜짐 상태에서 검사 카메라 촬영 → 판정 → 직접 이동/내려놓기 전체 분기.

    ops는 LineFlow 또는 단위 시험용 가짜 셀/팔 어댑터다.
    반환: {"dropped": bool, "verdict": dict | None, "plan": OneGripPlan | None}
    """
    ins_code, ins_face, ins_shown, dropped, held = ops.show_at_inspect(
        name, known_code=code, appearance=appearance, keep_held=True
    )
    if dropped:
        ops.clear_seen_flats()
        return {"dropped": True, "verdict": None, "plan": None}

    shown = shown + ins_shown
    inspect_found_new_code = False
    inspect_code_unrollable = False
    if code is None and ins_code is not None:
        code = ins_code
        inspect_found_new_code = True
        inspect_code_unrollable = ops.record_inspect_barcode(name, ins_code, ins_face)

    if held is not None:
        box_in_grip, yaw0, turns = held
        if ops.check_held_dropped(name, box_in_grip, "한 번 집기 판정 직전"):
            ops.clear_seen_flats()
            ops.dropped(name, "한 번 집기 판정 직전")
            return {"dropped": True, "verdict": None, "plan": None}

    verdict, feature, seen_for_table = ops.evaluate_and_record(name, code, appearance, shown, note)

    if held is None:
        # 볼 면이 없었거나 집지 못해 건너뛴 경우: 기존 비-보유 경로로 마무리
        ops.park_arm2()
        ops.finish_unheld(name, verdict, feature, seen_for_table)
        return {"dropped": False, "verdict": verdict, "plan": None}

    box_in_grip, yaw0, turns = held

    table_busy = ops.is_table_busy()
    can_exit = bool(can_place_exit_fn(name, box_in_grip, yaw0, turns)) if verdict["result"] == "normal" else False
    plan = plan_one_grip(
        verdict,
        dims=dims,
        turntable_gap=turntable_gap,
        table_busy=table_busy,
        reinducted=reinducted,
        code_on_top=code_on_top,
        inspect_code_unrollable=inspect_code_unrollable,
        inspect_found_new_code=inspect_found_new_code,
        can_place_exit=can_exit,
    )

    if plan.action == "direct_turntable":
        ops.place_held_to_turntable(name, box_in_grip, verdict, feature, seen_for_table)
    elif plan.action == "direct_tray":
        ops.place_held_to_tray(name, box_in_grip, plan.tray_kind or verdict["result"], verdict)
    elif plan.action == "direct_exit":
        ops.place_held_to_exit(name, box_in_grip, yaw0, turns)
    elif plan.action == "place_scan":
        ops.place_held_to_scan(name, box_in_grip, yaw0, turns)
        ops.finish_normal_on_belt(name)
    else:
        ops.place_held_to_scan(name, box_in_grip, yaw0, turns)
        ops.park_arm2()
        ops.stage3(name, verdict, feature, seen_for_table)

    return {"dropped": False, "verdict": verdict, "plan": plan}
