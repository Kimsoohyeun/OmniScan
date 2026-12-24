"""움직이는 컨베이어 라인을 여러 시드와 조건으로 돌리고 지표를 낸다.

박스가 제멋대로(간격, 위치, 방향, 크기, 놓인 자세가 무작위로, 일부는 붙거나 겹쳐서) 들어오고,
팔이 벨트를 따라가며 밀어서 떼어 놓고 집어 목적지별 팔레트에 놓는다. 집지 못한 박스는 벨트 끝의 수거함으로 떨어진다.

사용법: 레포 루트에서
  python sim/scripts/run_conveyor.py                         # 설정 그대로, 시드 0~9
  python sim/scripts/run_conveyor.py --sweep mode            # 바로 집기만 / 밀기 추가 / 벨트 늦추기만 / 밀기 + 벨트 늦추기
  python sim/scripts/run_conveyor.py --sweep load            # 벨트 속도와 들어오는 간격을 바꿔 가며 (한계 찾기)
  python sim/scripts/run_conveyor.py --sweep speed_error     # 팔이 아는 벨트 속도가 실제와 다를 때
  python sim/scripts/run_conveyor.py --sweep perception      # 인지 오차를 없음 / 잰 값 / 2배 / 4배로 키워 가며
  python sim/scripts/run_conveyor.py --sweep perception_parts  # 인지 오차를 종류별로 하나씩만 켜서(4배)
  python sim/scripts/run_conveyor.py --sweep defect          # 불량품 없음 / 본 면만 검사 / 모든 면 검사(밀리면 바로 놓음, 밀려도 모두 봄)
  python sim/scripts/run_conveyor.py --sweep damage          # 파손을 알아보는 방법: 자국이 보이면 찾음 / 영상을 등록 사진과 견줌
  python sim/scripts/run_conveyor.py --sweep flip            # 위에서 안 읽히는 박스: 들어 보이기 / 뒤집기 받침에서 굴리기
  python sim/scripts/run_conveyor.py --sweep products        # 신상품 없음 / 찍어서 등록 / 등록하지 않고 예외 받침
  python sim/scripts/run_conveyor.py --sweep arms            # 한 팔(모두 팔레트로) / 두 팔(Arm 1 떼어 놓기, Arm 2 판독, 정상품은 벨트 끝으로), 들어오는 간격 둘
  python sim/scripts/run_conveyor.py --config conveyor_dual  # 두 팔 라인만
  python sim/scripts/run_conveyor.py --seeds 3 --set conveyor.speed=0.05 --tag fast
  python sim/scripts/run_conveyor.py --seeds 20 --first-seed 100 --tag unseen   # 고치면서 보지 않은 시드로
결과는 sim/out/conveyor/<tag>/ 에 쌓인다. 모든 값은 시뮬레이션 값이고, 벨트 속도와 간격은 가정한 값이다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import _bootstrap  # noqa: F401

from omniscan_sim.config import load_config, set_by_path
from omniscan_sim.conveyor_task import LineParams, run_line, summarize
from omniscan_sim.line_interfaces import DEFECT, EXCEPTION
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.push_policy import make_policy
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_conveyor import barcode_toward, generate_stream, is_dual, make_dual_line, make_line, run_dual

from run_episode import parse_overrides

SWEEP_SPEEDS = (0.03, 0.05, 0.08)  # 벨트 속도(m/s)
SWEEP_INTERVALS = (20.0, 14.0, 10.0, 7.0)  # 박스가 들어오는 간격의 평균(초)
SWEEP_MODES = (  # (이름, conveyor.task에 덮어쓸 값)
    ("바로 집기만", {"push": False, "slow_ratio": None}),
    ("밀기 추가", {"push": True, "slow_ratio": None}),
    ("혼잡할 때 벨트 늦추기만", {"push": False}),
    ("밀기 + 혼잡할 때 벨트 늦추기", {"push": True}),
)
SHAPES = ("alone", "base", "top")
SHAPE_NAMES = {"alone": "따로", "base": "겹침의 아래", "top": "겹침의 위"}
SWEEP_SPEED_ERRORS = (-0.20, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.20)  # 팔이 아는 속도의 오차(비율)
SWEEP_ERROR_SCALES = (0.0, 1.0, 2.0, 4.0)  # 인지 오차의 배수. 1이 Isaac Sim 쪽에서 잰 값
PARTS_SCALE = 4.0  # 종류별로 볼 때의 배수
ERROR_PARTS = (  # (이름, 켜 두는 설정 값들)
    ("못 찾음만", ("miss_rate",)),
    ("잘못 찾음만", ("false_rate",)),
    ("위치·방향만", ("position_sigma", "yaw_sigma")),
    ("크기(종류)만", ("size_error_rate",)),
    ("층만", ("layer_error_rate",)),
)
ERROR_KEYS = tuple(key for _, keys in ERROR_PARTS for key in keys)
SUMMARY_KEYS = (
    "fed", "placed", "misplaced", "missed", "missed_too_wide", "lost", "unread", "read_on_belt", "read_in_hand", "read_on_plate", "rolls", "to_defect", "registered",
    "unaccounted", "pick_attempts", "pick_failures", "pushes", "duration", "correct",
)
SWEEP_DEFECT = (  # (이름, conveyor.defect에 덮어쓸 값)
    ("불량품 없음", {"enabled": False}),
    ("본 면만 검사", {"inspect": "seen"}),
    ("모든 면 검사(밀리면 바로 놓음)", {"inspect": "all"}),
    ("모든 면 검사(밀려도 모두 봄)", {"inspect": "all", "inspect_cycle": 0.0}),
)
SWEEP_DAMAGE = (  # (이름, conveyor.defect에 덮어쓸 값). 파손을 알아보는 방법
    ("자국이 보이면 찾음", {"check": "visible"}),
    ("영상을 등록 사진과 견줌", {"check": "image"}),
)
SWEEP_FLIP = (  # (이름, conveyor.scan에 덮어쓸 값)
    ("집어서 판독 자리에 들어 보이기", {"hidden": "show"}),
    ("뒤집기 받침에서 굴리기", {"hidden": "flip"}),
    ("뒤집기 받침에서 굴리기(굴리는 동안 벨트 20%)", {"hidden": "flip", "flip": {"belt_ratio": None}}),
)
SWEEP_PRODUCTS = (  # (이름, conveyor.products에 덮어쓸 값)
    ("신상품 없음", {"new_share": 0.0}),
    ("신상품을 찍어 등록", {"register": True}),
    ("신상품을 등록하지 않고 예외 받침", {"register": False}),
)
PRODUCT_KEYS = ("new", "new_correct", "new_to_exception", "registered", "repeat", "repeat_correct", "unread", "known_right", "known_wrong", "known_hold", "unknown_hold", "unknown_wrong")
DEFECT_KEYS = ("item", "item_caught", "item_escaped", "barcode", "barcode_caught", "barcode_to_pallet", "good", "good_correct", "good_to_defect", "good_to_exception")
# 바코드 읽기: 바코드가 위로 놓여 들어오는 비율을 바꿔 가며. 나머지는 아래:긴 옆면:끝면 = 4:3:3으로 나눈다.
SWEEP_SCAN_UP = (0.9, 0.7, 0.5, 0.3)
# 한 팔과 두 팔: (이름, 설정 파일). 들어오는 간격의 평균(초)마다 견준다
SWEEP_ARMS = (("한 팔: 모든 박스를 팔레트로", "conveyor"), ("두 팔: 떼어 놓기 + 판독, 정상품은 벨트 끝으로", "conveyor_dual"))
SWEEP_ARMS_LOADS = (  # (이름, 덮어쓸 값)
    ("평균 10초", {"conveyor.mean_interval": 10.0}),
    ("평균 6초", {"conveyor.mean_interval": 6.0}),
    ("평균 10초, 붙어 30%·겹쳐 35%", {"conveyor.mean_interval": 10.0, "conveyor.burst_ratio": 0.30, "conveyor.stack_ratio": 0.35}),
)
TOWARD = ("up", "down", "long_side", "end")
TOWARD_NAMES = {"up": "위", "down": "아래", "long_side": "긴 옆면", "end": "끝면"}


def run_one(job: dict) -> dict:
    """조건 하나, 시드 하나를 돌린다."""
    overrides = json.loads(job["overrides"])
    cfg = load_config(job["config"], overrides)
    specs, feed = generate_stream(cfg, job["seed"])
    started = time.perf_counter()
    dual = is_dual(cfg)
    with SimWorld(cfg, specs) as world:
        arm1 = None
        if dual:  # Arm 1이 떼어 놓고 Arm 2가 읽는다. 정상품은 벨트 끝으로 나간다
            cell1, cell, conveyor, pallets = make_dual_line(world, feed, seed=job["seed"])
            result, arm1 = run_dual(world, cell1, cell, policy=make_policy("rule", cfg, job["seed"]))
        else:
            cell, conveyor, pallets = make_line(world, feed, seed=job["seed"])
            result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, job["seed"]))
        summary = summarize(result, conveyor.fed_at, conveyor.fell_at)
        bases = set(conveyor.stacked_on.values())
        first = {} if conveyor.database is None else {conveyor.products[r.box_id]: r.finished_at for r in result.records.values() if r.registered}
        initial = set() if conveyor.database is None else set(conveyor.database.looks) - set(conveyor.database.added)

        def known_at(box_id: int) -> set[int]:
            """그 박스의 처리를 마쳤을 때(놓쳤으면 벨트를 벗어났을 때) DB에 있던 상품."""
            done = result.records[box_id].finished_at if box_id in result.records else None
            done = conveyor.fell_at.get(box_id) if done is None else done
            return initial | {p for p, at in first.items() if done is not None and at <= done}

        boxes = []
        max_width = float(cfg.grasp.max_width)
        for item in feed:
            record = result.records.get(item.box_id)
            size = world.specs[item.box_id].size
            # 가야 할 곳(정답)과 간 곳. 겉면 파손은 불량 받침, 바코드 훼손은 예외 받침, 나머지는 목적지 팔레트가 맞다.
            expected = conveyor.expected(item.box_id)
            went = ""
            if record is not None and record.outcome in ("placed", "misplaced"):
                went = record.destination or ""
            elif record is not None and record.outcome == "unread":
                went = EXCEPTION
            correct = bool(record is not None and went == expected and record.outcome in ("placed", "unread"))
            shipped = dual and item.box_id in conveyor.exited
            if shipped:
                # 벨트 끝으로 나갔다(출고). 바코드가 읽혔고 그때 DB에 있던 상품이면 목적지대로 나간 것이다. 아니면 사람이 다시 봐야 한다
                in_db = conveyor.database is None or item.product in known_at(item.box_id)
                went = conveyor.destinations[item.box_id] if item.box_id in conveyor.read_at and in_db else ""
                correct = went == expected
            # 놓인 자세에서 좁은 쪽이 그리퍼보다 넓으면 집을 수 없는 박스다(정답 치수로 판단).
            narrow = min(size[0], size[2] if conveyor._on_side[item.box_id] else size[1])
            boxes.append({
                "label": job["label"], "seed": job["seed"], "box": item.box_id, "destination": item.destination,
                "fed_at": round(conveyor.fed_at[item.box_id], 2) if item.box_id in conveyor.fed_at else None,
                "outcome": "shipped" if shipped else record.outcome if record else ("missed" if item.box_id in conveyor.fell_at else "unaccounted" if item.box_id in conveyor.fed_at else "not_fed"),
                "attempts": record.attempts if record else 0,
                "last_status": record.last_status if record else "",
                "started_at": record.started_at if record else None,
                "finished_at": record.finished_at if record else None,
                "position_error": record.position_error if record else None,
                "yaw_error": record.yaw_error if record else None,
                "no_window_checks": result.skipped.get(item.box_id, 0),
                "seen_graspable": item.box_id in result.seen_graspable,
                "reasons": "+".join(sorted(result.reasons.get(item.box_id, ()))),
                "kind": item.kind,
                "length": round(world.specs[item.box_id].size[0], 4),
                "width": round(world.specs[item.box_id].size[1], 4),
                "height": round(world.specs[item.box_id].size[2], 4),
                "on_side": bool(conveyor._on_side[item.box_id]),
                "too_wide": bool(narrow > max_width),
                # 들어온 모양: 다른 박스 위에 겹쳐 떨어졌다(top), 그런 박스를 얹고 있다(base), 따로 들어왔다(alone)
                "shape": "top" if item.box_id in conveyor.stacked_on else "base" if item.box_id in bases else "alone",
                "pushes_on": result.pushes_on.get(item.box_id, 0),
                # 바코드: 들어올 때 향한 쪽(정답), 읽힌 곳(belt, hand:<카메라>), 들어 보였을 때의 기록
                "barcode_toward": barcode_toward(world.specs[item.box_id].barcode_face, bool(conveyor._on_side[item.box_id])),
                "read_where": conveyor.read_at[item.box_id][1] if item.box_id in conveyor.read_at else "",
                "show_detail": record.show_detail if record else "",
                "rolls": record.rolls if record else 0,  # 뒤집기 받침에서 굴린 횟수
                # 불량: 종류(정답), 가야 할 곳(정답), 간 곳, 맞게 분류했는가, 파손을 찾은 곳, 판독 자리에 들어 보였는가
                "defect": item.defect, "expected": expected, "went": went, "correct": correct,
                "defect_found": conveyor.defect_found[item.box_id][1] if item.box_id in conveyor.defect_found else "",
                "shown": bool(record.shown) if record else False,
                # 상품: 번호(정답), 처음에 DB에 없던 상품인가, 이 박스로 등록했는가, 읽었을 때 DB에 없었는가, 외관으로 알아본 상품과 유사도,
                # 이 박스를 다 처리했을 때(놓쳤으면 벨트를 벗어났을 때) 그 상품이 DB에 있었는가
                "product": item.product, "new": conveyor.is_new(item.box_id),
                "registered": bool(record.registered) if record else False, "unknown_code": bool(record.new_product) if record else False,
                "identified": record.identified if record else None, "similarity": record.similarity if record else None,
                "in_db": item.product in known_at(item.box_id) if conveyor.database is not None else None,
            })
        statuses: dict[str, int] = {}
        for event in result.events:
            if event["kind"] == "pick":
                statuses[event["status"]] = statuses.get(event["status"], 0) + 1
    return {
        "label": job["label"], "seed": job["seed"], "speed": float(cfg.conveyor.speed),
        "mean_interval": float(cfg.conveyor.mean_interval),
        **summary, "missed_too_wide": sum(1 for box in boxes if box["outcome"] == "missed" and box["too_wide"]),
        "correct": sum(1 for box in boxes if box["correct"]),
        "dual": dual,
        "shipped": sum(1 for b in boxes if b["outcome"] == "shipped"),
        "shipped_read": sum(1 for b in boxes if b["outcome"] == "shipped" and b["went"]),
        # 사람이 다시 봐야 하는 박스: 읽히지 않고 벨트 끝으로 나갔거나, 놓쳤거나, 집으려다 잃었다
        "unhandled": sum(1 for b in boxes if (b["outcome"] == "shipped" and not b["went"]) or b["outcome"] in ("missed", "unaccounted", "pick_failed")),
        "arm1": {"moves": arm1.unstacked, "fails": arm1.unstack_failed, "pushes": arm1.pushes, "busy": round(arm1.busy_time, 2)} if arm1 is not None else None,
        "defect_on": conveyor.defect,
        "defects": {
            "item": sum(1 for b in boxes if b["defect"] == "item"),
            "item_caught": sum(1 for b in boxes if b["defect"] == "item" and b["went"] == DEFECT),
            "item_escaped": sum(1 for b in boxes if b["defect"] == "item" and b["went"] not in ("", DEFECT, EXCEPTION)),
            "barcode": sum(1 for b in boxes if b["defect"] == "barcode"),
            "barcode_caught": sum(1 for b in boxes if b["defect"] == "barcode" and b["went"] == EXCEPTION),
            "barcode_to_pallet": sum(1 for b in boxes if b["defect"] == "barcode" and b["went"] not in ("", DEFECT, EXCEPTION)),
            "good": sum(1 for b in boxes if not b["defect"]),
            "good_correct": sum(1 for b in boxes if not b["defect"] and b["correct"]),
            "good_to_defect": sum(1 for b in boxes if not b["defect"] and b["went"] == DEFECT),
            "good_to_exception": sum(1 for b in boxes if not b["defect"] and b["went"] == EXCEPTION),
        },
        "products_on": conveyor.database is not None,
        "products": {
            "new": sum(1 for b in boxes if b["new"] and not b["defect"]),
            "new_correct": sum(1 for b in boxes if b["new"] and not b["defect"] and b["correct"]),
            "new_to_exception": sum(1 for b in boxes if b["new"] and not b["defect"] and b["went"] == EXCEPTION),
            "registered": sum(1 for b in boxes if b["registered"]),
            # 같은 상품이 등록된 뒤에 온 박스(놓친 것도 센다)
            "repeat": sum(1 for b in boxes if b["new"] and not b["defect"] and b["in_db"] and not b["unknown_code"] and not b["registered"]),
            "repeat_correct": sum(1 for b in boxes if b["new"] and not b["defect"] and b["in_db"] and not b["unknown_code"] and not b["registered"] and b["correct"]),
            # 바코드를 못 읽어 예외 받침에 놓은 박스를 외관으로 알아봤는가
            "unread": sum(1 for b in boxes if b["outcome"] == "unread" and not b["unknown_code"]),
            "known_right": sum(1 for b in boxes if b["outcome"] == "unread" and not b["unknown_code"] and b["in_db"] and b["identified"] == b["product"]),
            "known_wrong": sum(1 for b in boxes if b["outcome"] == "unread" and not b["unknown_code"] and b["in_db"] and b["identified"] not in (None, b["product"])),
            "known_hold": sum(1 for b in boxes if b["outcome"] == "unread" and not b["unknown_code"] and b["in_db"] and b["identified"] is None),
            "unknown_hold": sum(1 for b in boxes if b["outcome"] == "unread" and not b["unknown_code"] and not b["in_db"] and b["identified"] is None),
            "unknown_wrong": sum(1 for b in boxes if b["outcome"] == "unread" and not b["unknown_code"] and not b["in_db"] and b["identified"] is not None),
        } if conveyor.database is not None else {},
        "label_ious": [] if cell.products is None else [round(v, 4) for v in cell.products.label_ious],
        "exchanges": pallets.exchanges, "statuses": statuses,
        "shapes": {shape: [sum(1 for b in boxes if b["shape"] == shape), sum(1 for b in boxes if b["shape"] == shape and b["outcome"] == "placed")] for shape in SHAPES},
        "push_statuses": {status: sum(1 for e in result.events if e["kind"] == "push" and e["status"] == status) for status in sorted({e["status"] for e in result.events if e["kind"] == "push"})},
        "kinds": {kind: [sum(1 for b in boxes if b["kind"] == kind), sum(1 for b in boxes if b["kind"] == kind and b["outcome"] == "placed")] for kind in sorted({b["kind"] for b in boxes})},
        "perception_errors": dict(getattr(cell.perception, "counts", {})),  # 씌운 인지 오차의 수(오차를 켰을 때만)
        "scan": conveyor.scan,
        "toward": {t: {
            "fed": sum(1 for b in boxes if b["barcode_toward"] == t),
            "placed": sum(1 for b in boxes if b["barcode_toward"] == t and b["outcome"] == "placed"),
            "unread": sum(1 for b in boxes if b["barcode_toward"] == t and b["outcome"] == "unread"),
            "belt": sum(1 for b in boxes if b["barcode_toward"] == t and b["read_where"] == "belt"),
            "hand": sum(1 for b in boxes if b["barcode_toward"] == t and b["read_where"].startswith("hand")),
            "plate": sum(1 for b in boxes if b["barcode_toward"] == t and b["read_where"] == "plate"),
            "rolls": sum(b["rolls"] for b in boxes if b["barcode_toward"] == t),
            "cannot_flip": sum(1 for b in boxes if b["barcode_toward"] == t and b["show_detail"] == "cannot_flip"),
            "regrasp": sum(1 for b in boxes if b["barcode_toward"] == t and "regrasp" in b["show_detail"]),
        } for t in TOWARD},
        "wall_seconds": round(time.perf_counter() - started, 1), "boxes": boxes,
    }


def aggregate(rows: list[dict]) -> dict:
    total = {key: sum(row[key] for row in rows) for key in SUMMARY_KEYS}
    cycles = [row["cycle_time"] for row in rows if row["cycle_time"] is not None]
    hours = total["duration"] / 3600.0
    statuses: dict[str, int] = {}
    for row in rows:
        for status, count in row["statuses"].items():
            statuses[status] = statuses.get(status, 0) + count
    return {
        **total,
        "runs": len(rows),
        "placed_ratio": total["placed"] / total["fed"] if total["fed"] else 0.0,
        "fed_per_hour": total["fed"] / hours if hours else 0.0,
        "throughput_per_hour": total["placed"] / hours if hours else 0.0,
        "cycle_time": sum(cycles) / len(cycles) if cycles else None,
        "statuses": statuses,
        "slow": sum(row["slow_ratio_of_time"] * row["duration"] for row in rows) / total["duration"] if total["duration"] else 0.0,
        "shapes": {shape: [sum(row["shapes"][shape][k] for row in rows) for k in (0, 1)] for shape in SHAPES},
        "push_statuses": {status: sum(row["push_statuses"].get(status, 0) for row in rows) for status in sorted({s for row in rows for s in row["push_statuses"]})},
        "kinds": {kind: [sum(row["kinds"].get(kind, [0, 0])[k] for row in rows) for k in (0, 1)] for kind in sorted({k for row in rows for k in row["kinds"]})},
    }


def kind_table(groups: dict[str, list[dict]]) -> str:
    """박스 종류별로 바르게 놓은 비율. 종류를 정해 두지 않은 흐름이면 빈 글이다."""
    totals = {label: aggregate(rows)["kinds"] for label, rows in groups.items()}
    kinds = sorted({kind for per in totals.values() for kind in per if kind})
    if not kinds:
        return ""
    lines = ["| 조건 | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for label, per in totals.items():
        cells = [f"{per[k][1]}/{per[k][0]} ({100 * per[k][1] / per[k][0]:.1f}%)" if per.get(k, [0])[0] else "-" for k in kinds]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n\n박스 종류별로 바르게 놓은 수\n\n" + "\n".join(lines)


def error_table(groups: dict[str, list[dict]]) -> str:
    """씌운 인지 오차의 수. 오차를 켠 조건이 없으면 빈 글이다."""
    names = (("seen", "본 횟수(박스×장면)"), ("missed", "못 찾음"), ("false", "잘못 찾음"), ("size", "크기를 잘못 앎"), ("layer", "층을 잘못 앎"))
    lines = []
    for label, rows in groups.items():
        total = {key: sum(row["perception_errors"].get(key, 0) for row in rows) for key, _ in names}
        if total["seen"]:
            lines.append(f"| {label} | " + " | ".join(str(total[key]) for key, _ in names) + " |")
    if not lines:
        return ""
    head = ["| 조건 | " + " | ".join(name for _, name in names) + " |", "|---|" + "---|" * len(names)]
    return "\n\n씌운 인지 오차의 수(장면마다 센다. 같은 박스가 여러 번 세진다)\n\n" + "\n".join(head + lines)


def scan_table(groups: dict[str, list[dict]]) -> str:
    """바코드가 향한 쪽별로 읽힌 곳과 결과. 읽기를 따진 조건이 없으면 빈 글이다."""
    lines = []
    for label, rows in groups.items():
        if not rows[0].get("scan"):
            continue
        for t in TOWARD:
            total = {key: sum(row["toward"][t].get(key, 0) for row in rows) for key in ("fed", "placed", "unread", "belt", "hand", "regrasp", "plate", "rolls", "cannot_flip")}
            if not total["fed"]:
                continue
            lines.append(
                f"| {label} | {TOWARD_NAMES[t]} | {total['fed']} | {total['belt']} | {total['hand']} ({total['regrasp']}) | "
                f"{total['plate']} ({total['rolls']}) | {total['placed']} ({100 * total['placed'] / total['fed']:.1f}%) | {total['unread']} ({total['cannot_flip']}) |"
            )
    if not lines:
        return ""
    head = [
        "| 조건 | 바코드가 향한 쪽 | 들어온 수 | 벨트 위에서 읽힘 | 들어 보여 읽힘 (그중 다시 잡은 뒤) | 받침에서 굴려 읽힘 (굴린 횟수의 합) | 바르게 놓음 | 못 읽어 예외 받침 (그중 굴릴 수 없어 바로 놓은 것) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    return "\n\n바코드가 향한 쪽별 결과(향한 쪽은 들어올 때의 정답 자세로 나눈 것이다. 겹쳐 들어와 가려졌다가 나중에 읽힌 것도 벨트 위에서 읽힌 것에 든다)\n\n" + "\n".join(head + lines)


def defect_table(groups: dict[str, list[dict]]) -> str:
    """불량품이 간 곳. 불량품을 섞은 조건이 없으면 빈 글이다."""
    lines = []
    for label, rows in groups.items():
        if not rows[0].get("defect_on"):
            continue
        d = {key: sum(row["defects"][key] for row in rows) for key in DEFECT_KEYS}
        fed, correct = sum(row["fed"] for row in rows), sum(row["correct"] for row in rows)
        lines.append(
            f"| {label} | {d['item']} | {d['item_caught']} | {d['item_escaped']} | {d['item'] - d['item_caught'] - d['item_escaped']} | "
            f"{d['barcode']} | {d['barcode_caught']} | {d['barcode_to_pallet']} | {d['barcode'] - d['barcode_caught'] - d['barcode_to_pallet']} | "
            f"{d['good']} | {d['good_correct']} | {d['good_to_defect']} | {d['good_to_exception']} | {correct}/{fed} ({100 * correct / fed:.1f}%) |"
        )
    if not lines:
        return ""
    head = [
        "| 조건 | 겉면 파손 | 불량 받침으로(찾음) | 팔레트로 나감(놓침) | 놓지 못함 | 바코드 훼손 | 예외 받침으로 | 팔레트로 나감 | 놓지 못함 | 정상 | 맞는 팔레트에 바르게 | 불량 받침으로 | 예외 받침으로 | 맞게 분류(전체) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    return (
        "\n\n불량품이 간 곳(정답과 견준 것이다. 놓지 못함은 놓치거나, 집으려다 잃거나, 자리에서 벗어나게 놓은 것이다. "
        "맞게 분류는 가야 할 곳의 자리에 바르게 놓은 수다)\n\n" + "\n".join(head + lines)
    )


def product_table(groups: dict[str, list[dict]]) -> str:
    """신상품 등록과 외관으로 알아보기. 상품을 따진 조건이 없으면 빈 글이다."""
    lines = []
    for label, rows in groups.items():
        if not rows[0].get("products_on"):
            continue
        p = {key: sum(row["products"][key] for row in rows) for key in PRODUCT_KEYS}
        ious = [v for row in rows for v in row["label_ious"]]
        label_text = f"{len(ious)}장, 평균 {sum(ious) / len(ious):.3f}, 최소 {min(ious):.3f}" if ious else "-"
        lines.append(
            f"| {label} | {p['new']} | {p['new_correct']} | {p['new_to_exception']} | {p['registered']} | {p['repeat']} ({p['repeat_correct']}) | {p['unread']} | "
            f"{p['known_right']} / {p['known_wrong']} / {p['known_hold']} | {p['unknown_hold']} / {p['unknown_wrong']} | {label_text} |"
        )
    if not lines:
        return ""
    head = [
        "| 조건 | 들어온 신상품 (불량 빼고) | 가야 할 곳에 바르게 | 예외 받침으로 | 등록한 횟수 | 등록 뒤 다시 온 것 (바르게) | 바코드를 못 읽은 박스 | 그중 DB에 있는 상품: 맞게 앎 / 틀리게 앎 / 모름 | 그중 DB에 없는 상품: 모름 / 틀리게 앎 | 자동 라벨과 정답의 IoU |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    return "\n\n신상품과 외관으로 알아보기\n\n" + "\n".join(head + lines)


def shape_table(groups: dict[str, list[dict]]) -> str:
    """들어온 모양별로 바르게 놓은 비율."""
    lines = [
        "| 조건 | " + " | ".join(SHAPE_NAMES[s] for s in SHAPES) + " | 민 횟수 (결과) | 벨트를 늦춘 시간 |",
        "|---|" + "---|" * (len(SHAPES) + 2),
    ]
    for label, rows in groups.items():
        a = aggregate(rows)
        cells = [f"{a['shapes'][s][1]}/{a['shapes'][s][0]} ({100 * a['shapes'][s][1] / a['shapes'][s][0]:.1f}%)" if a["shapes"][s][0] else "-" for s in SHAPES]
        pushes = json.dumps(a["push_statuses"], ensure_ascii=False) if a["push_statuses"] else ""
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {a['pushes']} {pushes} | {100 * a['slow']:.0f}% |")
    return "\n".join(lines)


def arms_table(groups: dict[str, list[dict]]) -> str:
    """한 팔과 두 팔을 견준 표. 맞게 처리한 수는 가야 할 곳(정상품은 목적지, 파손은 불량 받침, 바코드 훼손은 예외 받침)에 간 수다."""
    lines = [
        "| 조건 | 평균 간격 | 들어온 수 | 맞게 처리 | 시간당 맞게 처리 | 정상품을 목적지로 | 읽히지 않고 나감·놓침 | 파손 찾음 / 놓침 | 바코드 훼손 예외로 | Arm 1 떼어 놓기 (실패) / 밀기 | 판독 팔이 집은 횟수 | 걸린 시간 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, rows in groups.items():
        fed, correct = sum(r["fed"] for r in rows), sum(r["correct"] for r in rows)
        hours = sum(r["duration"] for r in rows) / 3600.0
        good = sum(r["defects"]["good_correct"] for r in rows) if rows[0].get("defect_on") else correct
        lost = sum(r["unhandled"] for r in rows)
        caught = sum(r["defects"]["item_caught"] for r in rows)
        items = sum(r["defects"]["item"] for r in rows)
        barcode = f"{sum(r['defects']['barcode_caught'] for r in rows)}/{sum(r['defects']['barcode'] for r in rows)}"
        arm1 = [r["arm1"] for r in rows if r.get("arm1")]
        arm1_text = f"{sum(a['moves'] for a in arm1)} ({sum(a['fails'] for a in arm1)}) / {sum(a['pushes'] for a in arm1)}" if arm1 else "-"
        lines.append(
            f"| {label} | {rows[0]['mean_interval']:g}초 | {fed} | {correct} ({100 * correct / fed:.1f}%) | {correct / hours:.0f} | {good} | {lost} | "
            f"{caught}/{items} / {items - caught} | {barcode} | {arm1_text} | {sum(r['pick_attempts'] for r in rows)} | {sum(r['duration'] for r in rows) / 60:.0f}분 |"
        )
    return (
        "\n\n한 팔과 두 팔(맞게 처리: 정상품은 목적지 팔레트나 출고, 파손은 불량 받침, 바코드 훼손은 예외 받침에 간 수. "
        "두 팔 라인의 출고는 바코드가 읽히고 DB에 있는 상품으로 벨트 끝을 나간 것이다)\n\n" + "\n".join(lines)
    )


def table(groups: dict[str, list[dict]]) -> str:
    lines = [
        "| 조건 | 벨트 속도 | 평균 간격 | 들어온 수 | 바르게 놓음 (그중 불량 받침) | 자리 벗어남 | 놓침 (그중 너무 넓어 집을 수 없는 것) | 집으려다 잃음 | 못 읽어 예외 받침 | 집기 실패(시도) | 시간당 들어온 수 | 시간당 놓은 수 | 한 개 평균 시간 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, rows in groups.items():
        a = aggregate(rows)
        cycle = "-" if a["cycle_time"] is None else f"{a['cycle_time']:.1f}초"
        lines.append(
            f"| {label} | {rows[0]['speed'] * 1000:.0f}mm/s | {rows[0]['mean_interval']:g}초 | {a['fed']} | "
            f"{a['placed']} ({100 * a['placed_ratio']:.1f}%, {a['to_defect']}) | {a['misplaced']} | {a['missed']} ({a['missed_too_wide']}) | {a['lost']} | {a['unread']} | "
            f"{a['pick_failures']} ({a['pick_attempts']}) | {a['fed_per_hour']:.0f} | {a['throughput_per_hour']:.0f} | {cycle} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="conveyor")
    parser.add_argument("--seeds", type=int, default=10, help="시드 수")
    parser.add_argument("--first-seed", type=int, default=0, help="첫 시드. 고치면서 본 시드(0~19)와 다른 시드로 재려면 100처럼 준다")
    parser.add_argument("--sweep", choices=("mode", "load", "speed_error", "perception", "perception_parts", "scan", "defect", "damage", "flip", "products", "arms"), default=None, help="arms: 한 팔과 두 팔을 들어오는 부하 셋에서 견줌. damage: 파손을 자국이 보이면 찾음, 영상을 등록 사진과 견줌. products: 신상품 없음, 찍어서 등록, 등록하지 않음. flip: 위에서 읽히지 않는 박스를 들어 보이기, 뒤집기 받침에서 굴리기. defect: 불량품 없음, 본 면만 검사, 모든 면 검사. scan: 바코드가 위로 놓여 들어오는 비율을 바꿔 가며. mode: 처리 방식 비교. load: 벨트 속도와 들어오는 간격을 바꿔 가며. speed_error: 팔이 아는 벨트 속도의 오차를 바꿔 가며. perception: 인지 오차의 크기를 바꿔 가며. perception_parts: 인지 오차를 종류별로 하나씩만 켜서")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="설정 덮어쓰기. 예: conveyor.speed=0.05")
    parser.add_argument("--tag", default=None, help="결과 폴더 이름")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()

    base = parse_overrides(args.overrides)
    conditions: list[tuple] = []  # (이름, 덮어쓸 값[, 설정 파일])
    if args.sweep == "arms":
        for load, values in SWEEP_ARMS_LOADS:
            for name, config in SWEEP_ARMS:
                overrides = json.loads(json.dumps(base))
                for key, value in values.items():
                    set_by_path(overrides, key, value)
                conditions.append((f"{name}, {load}", overrides, config))
    elif args.sweep == "mode":
        for name, task in SWEEP_MODES:
            overrides = json.loads(json.dumps(base))
            for key, value in task.items():
                set_by_path(overrides, f"conveyor.task.{key}", value)
            conditions.append((name, overrides))
    elif args.sweep == "speed_error":
        for error in SWEEP_SPEED_ERRORS:
            overrides = json.loads(json.dumps(base))
            set_by_path(overrides, "conveyor.speed_error", error)
            conditions.append((f"속도를 {100 * error:+.0f}% 다르게 안다", overrides))
    elif args.sweep == "flip":
        for name, values in SWEEP_FLIP:
            overrides = json.loads(json.dumps(base))
            for key, value in values.items():
                set_by_path(overrides, f"conveyor.scan.{key}", value)
            conditions.append((name, overrides))
    elif args.sweep == "products":
        for name, values in SWEEP_PRODUCTS:
            overrides = json.loads(json.dumps(base))
            for key, value in values.items():
                set_by_path(overrides, f"conveyor.products.{key}", value)
            conditions.append((name, overrides))
    elif args.sweep in ("defect", "damage"):
        for name, values in SWEEP_DEFECT if args.sweep == "defect" else SWEEP_DAMAGE:
            overrides = json.loads(json.dumps(base))
            for key, value in values.items():
                set_by_path(overrides, f"conveyor.defect.{key}", value)
            conditions.append((name, overrides))
    elif args.sweep == "scan":
        off = json.loads(json.dumps(base))
        set_by_path(off, "conveyor.scan.enabled", False)
        conditions.append(("읽기를 따지지 않음(모두 위, 목적지를 미리 앎)", off))
        for up in SWEEP_SCAN_UP:
            overrides = json.loads(json.dumps(base))
            for key, share in (("up", up), ("down", 0.4 * (1 - up)), ("long_side", 0.3 * (1 - up)), ("end", 0.3 * (1 - up))):
                set_by_path(overrides, f"conveyor.scan.faces.{key}", round(share, 4))
            conditions.append((f"바코드가 위로 {100 * up:.0f}%", overrides))
    elif args.sweep == "perception":
        for scale in SWEEP_ERROR_SCALES:
            overrides = json.loads(json.dumps(base))
            set_by_path(overrides, "conveyor.perception_error.scale", scale)
            conditions.append(("인지 오차 없음" if scale == 0 else f"인지 오차 {scale:g}배", overrides))
    elif args.sweep == "perception_parts":
        for name, keep in ERROR_PARTS:
            overrides = json.loads(json.dumps(base))
            set_by_path(overrides, "conveyor.perception_error.scale", PARTS_SCALE)
            for key in ERROR_KEYS:
                if key not in keep:
                    set_by_path(overrides, f"conveyor.perception_error.{key}", 0.0)
            conditions.append((f"{name} ({PARTS_SCALE:g}배)", overrides))
    elif args.sweep == "load":
        for interval in SWEEP_INTERVALS:
            for speed in SWEEP_SPEEDS:
                overrides = json.loads(json.dumps(base))
                set_by_path(overrides, "conveyor.speed", speed)
                set_by_path(overrides, "conveyor.mean_interval", interval)
                conditions.append((f"{speed * 1000:.0f}mm/s, 평균 {interval:g}초", overrides))
    else:
        conditions.append(("설정 그대로" if not base else " ".join(args.overrides), base))
    jobs = [
        {"config": condition[2] if len(condition) > 2 else args.config, "label": condition[0], "seed": seed, "overrides": json.dumps(condition[1])}
        for condition in conditions
        for seed in range(args.first_seed, args.first_seed + args.seeds)
    ]
    tag = args.tag or (f"sweep_{args.sweep}" if args.sweep else "base")
    folder = out_dir("conveyor", tag)
    print(f"{len(conditions)}개 조건 × 시드 {args.seeds}개 = {len(jobs)}번, 프로세스 {args.workers}개")
    started = time.perf_counter()
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_one, jobs))
    else:
        rows = [run_one(job) for job in jobs]

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["label"], []).append(row)
    box_rows = [box for row in rows for box in row.pop("boxes")]
    with open(folder / "boxes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(box_rows[0].keys()))
        writer.writeheader()
        writer.writerows(box_rows)
    with open(folder / "runs.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    text = (
        "# 움직이는 컨베이어 라인 시뮬레이션 지표\n\n"
        "시뮬레이션 값이다. 벨트 속도와 박스가 들어오는 방식은 가정한 값이다. 인지는 정답 자세를 쓰고, "
        "인지 오차를 켠 조건에서는 그 위에 오차를 씌운다(오차의 크기는 Isaac Sim 쪽 렌더 영상에서 잰 값의 배수다).\n\n"
        + table(groups)
        + (arms_table(groups) if any(row.get("dual") for row in rows) or args.sweep == "arms" else "")
        + f"\n\n행방을 모르는 박스(위 표의 어디에도 들지 않는다): {sum(row['unaccounted'] for row in rows)}개"
        + "\n\n들어온 모양별로 바르게 놓은 수\n\n"
        + shape_table(groups)
        + scan_table(groups)
        + defect_table(groups)
        + product_table(groups)
        + kind_table(groups)
        + error_table(groups)
        + "\n\n집기 결과별 횟수\n\n"
        + "\n".join(f"- {label}: {json.dumps(aggregate(rows_)['statuses'], ensure_ascii=False)}" for label, rows_ in groups.items())
        + "\n"
    )
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"걸린 시간 {time.perf_counter() - started:.0f}초. 결과: {(folder / 'summary.md').relative_to(REPO_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
