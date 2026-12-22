"""Stage 2 순수 판단·흐름 논리. Isaac Sim 없이 단위 시험할 수 있게 분리한다.

- one-grip: 검사 카메라에 면을 보인 뒤 박스를 든 채로 최종 판정하고 다음 목적지를 고른다.
- find_barcode: 사전 스캔(prescan) 결과를 반영한 바코드 면 탐색·돌리기·굴리기 순서 논리.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from box_model import FACES
from prescan import face_toward, reliable_seen

LOOK = {
    "up": (0, 0, 1),
    "far": (0, -1, 0),
    "near": (0, 1, 0),
    "plus_x": (1, 0, 0),
    "minus_x": (-1, 0, 0),
}
SIDE_VIEWS = ("far", "near", "plus_x", "minus_x")
FACE_KO = {"top": "윗면", "bottom": "바닥면", "front": "끝면", "back": "끝면", "side": "긴 옆면", "side2": "긴 옆면"}


def face_normal(box, face: str) -> np.ndarray:
    return box.rot @ np.cross(*(np.asarray(a, float) for a in FACES[face]))


def rollable_faces(box) -> list[str]:
    """벨트 방향(x)을 축으로 굴려 위로 올릴 수 있는 면 (flow_line.rollable_faces와 같은 식)."""
    return [f for f in FACES if abs(float(face_normal(box, f)[0])) < 0.5]


def run_find_barcode(
    ops,
    name: str,
    *,
    prescan_enabled: bool = False,
    roll_margin: float = 8.0,
) -> tuple[str | None, object, list[dict], bool]:
    """스캔 지점 박스의 바코드를 찾고 위로 맞춘다 (flow_line.LineFlow.find_barcode 순수 순서 논리).

    prescan_enabled=False면 기존 탐색과 100% 동일하게 동작한다.
    prescan_enabled=True면 팔이 움직이기 전에 고정 카메라(+거울) 결과를 seen에 먼저 넣고:
      - 윗면에서 이미 읽었으면 바코드 탐색 없이 외관·파손용 손목 윗면 사진 1장만 찍고 끝낸다.
      - 가까운 옆면(+y)을 화질 충족 상태로 이미 봤으면 확인만 하려는 180도 돌리기를 건너뛴다.
      - 화질 미달로 못 읽은 면은 seen에 넣지 않아 기존 탐색이 이어지게 한다.
    반환: (바코드, 외관 특징, 본 면 목록, code_on_top)
    """
    ops.reset_seen_flats(name)
    seen: dict[str, str | None] = {}
    shown: list[dict] = []
    known: str | None = None
    known_face: str | None = None
    feature = None
    turned = False
    faced = False
    quartered = False
    code_on_top = False
    rescan = True
    rolled = 0
    prescan_up_code: str | None = None

    if prescan_enabled:
        b0 = ops.box(name)
        up0 = face_toward(b0, (0, 0, 1))
        near0 = face_toward(b0, (0, 1, 0))
        pre_results = ops.prescan(name)
        for face, val in reliable_seen(pre_results).items():
            seen[face] = val
            res_obj = pre_results[face]
            shown.append({"face": face, "rolls": 0, "result": val or "못 읽음", "view": f"prescan_{res_obj.source}"})
        if seen.get(up0):
            prescan_up_code = seen[up0]
            ops.record_first_pass(name, prescan_up_code)
            # 외관 특징(gallery)과 윗면 파손 검사(ref_flats)는 손목 윗면 사진에 의존하므로 1장만 찍되 바코드 탐색은 다시 하지 않는다.
            scan_code, feature = ops.scan(name)
            code = prescan_up_code or scan_code
            code_on_top = True
            ops.inspect_far(name, code)
            return code, feature, shown, code_on_top
        if seen.get(near0):
            known, known_face = seen[near0], near0

    for _ in range(9):
        b = ops.box(name)
        up = face_toward(b, (0, 0, 1))
        need_scan = rescan or up not in seen or feature is None
        if prescan_enabled and rolled > 0 and not known and up in seen and seen[up] is None and feature is not None:
            # 굴린 뒤 이미 손목/사전스캔으로 확인한 면이 중간에 위로 올라온 경우: 중복 윗면 촬영을 건너뛴다.
            need_scan = False
        if need_scan:
            is_first_shot = (len(shown) == 0) if not prescan_enabled else (feature is None)
            code, feature = ops.scan(name)
            if is_first_shot:
                ops.record_first_pass(name, code)
            seen[up] = code
            shown.append({"face": up, "rolls": rolled, "result": code or "못 읽음"})
        else:
            code = seen[up]
        rescan = True
        if code:
            code_on_top = True
            ops.inspect_far(name, code)
            return code, feature, shown, code_on_top
        if ops.is_tracked(name) and not known:
            ops.log_stage2(name, f"{name}: 턴테이블에서 읽어 붙여 둔 바코드 {ops.tracked_code(name)}가 있어 다른 면은 찾지 않는다")
            return None, feature, shown, code_on_top
        if known and known_face == up:
            return known, feature, shown, code_on_top
        if not known:
            for which in SIDE_VIEWS:
                face = face_toward(b, LOOK[which])
                if face in seen:
                    continue
                got, flat, _ = ops.wrist_read(name, which)
                if flat is None:
                    continue
                seen[face] = got
                shown.append({"face": face, "rolls": rolled, "result": got or "못 읽음", "view": which})
                if got:
                    known, known_face = got, face
                    break
        far, near = face_toward(b, (0, -1, 0)), face_toward(b, (0, 1, 0))
        if known and known_face not in rollable_faces(b):
            ops.inc_stat("end_reads")
            ops.log_stage2(
                name,
                f"{name}: {FACE_KO[known_face]}({known_face})에서 바코드 {known}를 읽음. 끝면은 굴려 올릴 수 없어 읽은 값으로 판정한다",
                face=known_face,
            )
            return known, feature, shown, code_on_top
        if known and known_face == near and not faced:
            ops.log_stage2(name, f"{name}: 바코드가 Arm 2 쪽 {FACE_KO[near]}({near})에 있다. 제자리에서 180도 돌려 먼 쪽으로 보낸다")
            faced = True
            if ops.turn_around(name):
                if prescan_enabled:
                    rescan = False
                continue
        left = [face for face in rollable_faces(b) if face not in seen]
        ends = [face for face in FACES if face not in seen and face not in left and face not in rollable_faces(b)]
        if not known and not left and ends and abs(float(b.dims[0] - b.dims[1])) < 3 and not quartered:
            ops.log_stage2(
                name,
                f"{name}: 굴려 올릴 수 있는 면에 바코드가 없다. 길이와 폭이 같은 박스라 제자리에서 90도 돌려 "
                f"벨트 방향 끝의 면 {ends}을 먼 쪽과 Arm 2 쪽으로 보낸다",
                unseen=ends,
            )
            quartered = True
            if ops.turn_quarter(name):
                rescan, faced, turned = False, False, False
                continue
        if not known and not left:
            break
        if not known and near in left and not faced:
            ops.log_stage2(
                name,
                f"{name}: 윗면과 먼 쪽 면에 바코드가 없다. 굴리기 전에 제자리에서 180도 돌려 Arm 2 쪽 "
                f"{FACE_KO[near]}({near})을 먼 쪽에서 본다",
                face=near,
            )
            faced = True
            if ops.turn_around(name):
                rescan = False
                continue
        h, w = float(b.dims[2]), float(b.dims[1])
        need, limit = math.degrees(math.atan2(w, h)) + roll_margin, ops.roll_limit(h, w)
        if limit < need:
            ops.inc_stat("unrollable")
            ops.log_stage2(
                name,
                f"{name}: 폭 {w:.0f}, 높이 {h:.0f}mm로 누운 박스는 {need - roll_margin:.0f}도를 넘겨야 넘어가는데 {limit:.0f}도까지만 "
                f"굴릴 수 있다. 굴리지 않고 " + ("읽어 둔 바코드로 판정한다" if known else f"판정한다 (못 본 긴 면 {left})"),
                need=need,
                limit=limit,
                unseen=left,
            )
            break
        ops.log_stage2(
            name,
            f"{name}: " + (
                f"바코드가 먼 쪽 {FACE_KO[far]}({far})에 있다. 그 면이 위로 오게 굴린다"
                if known else
                f"윗면과 본 옆면에 바코드가 없다. 아직 못 본 긴 면 {left}. 먼 쪽 {FACE_KO[far]}({far})을 위로 올린다"
            ),
            target=far,
        )
        rolled += 1
        if not ops.roll_up(name, far):
            if known:
                now_up = face_toward(ops.box(name), (0, 0, 1))
                if now_up != up:
                    code, feature = ops.scan(name)
                    shown.append({"face": now_up, "rolls": rolled, "result": code or "못 읽음"})
                    if code:
                        code_on_top = True
                        return code, feature, shown, code_on_top
                return known, feature, shown, code_on_top
            if face_toward(ops.box(name), (0, 0, 1)) == up:
                if turned:
                    now = ops.box(name)
                    ends = [face for face in FACES if face not in seen and face not in rollable_faces(now)]
                    if ends and abs(float(now.dims[0] - now.dims[1])) < 3 and not quartered:
                        ops.log_stage2(
                            name,
                            f"{name}: 반대로도 넘어가지 않았다. 길이와 폭이 같은 박스라 제자리에서 90도 돌려 벨트 방향 끝의 면 "
                            f"{ends}을 먼 쪽과 Arm 2 쪽으로 보낸다",
                            unseen=ends,
                        )
                        quartered = True
                        if ops.turn_quarter(name):
                            rescan, faced, turned = False, False, False
                            continue
                    ops.log_stage2(name, f"{name}: 반대로도 넘어가지 않았다. 못 본 긴 면 {left}을 남기고 판정한다", unseen=left)
                    break
                ops.log_stage2(name, f"{name}: 굴렸지만 넘어가지 않았다. 스캔 지점에서 180도 돌려 반대쪽 면부터 굴린다")
                turned = True
                if not ops.turn_around(name):
                    break
    return known, feature, shown, code_on_top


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
