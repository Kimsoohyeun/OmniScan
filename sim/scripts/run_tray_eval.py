"""고정 트레이 + 한 팔(Arm 1) 구조의 비교 실험을 한 번에 돌리고 집계표를 낸다.

  푸셔 폭 비교(닫은 그리퍼 그대로, 30mm, 60mm): 밀 때 도는 정도, 집을 때 필요한 손가락 틈, 더미 비우기
  밀기의 효과: 같은 더미를 "밀지 않고 바로 집기"와 "밀어서 드러낸 뒤 집기"로 처리해 비교
  벽에 붙은 박스: 밀어서 꺼낼 수 있는 배치와 없는 배치

사용법: 레포 루트에서
  python sim/scripts/run_tray_eval.py                       # 전부 (프로세스 6개로 10분 안팎)
  python sim/scripts/run_tray_eval.py --seeds 5 --parts piles
  python sim/scripts/run_tray_eval.py --set surface.friction=0.5 --tag friction_0.5
결과는 sim/out/tray_eval/<tag>/ 에 쌓인다. 모든 값은 시뮬레이션 값이다.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import _bootstrap  # noqa: F401

from omniscan_sim import metrics
from omniscan_sim.paths import REPO_DIR, out_dir

import tray_experiments as te
from run_episode import parse_overrides

PARTS = ("rotation", "gap", "wall", "piles")
ROTATION_OFFSETS = (0.0, 0.005, 0.010, 0.015, 0.020)
ROTATION_TRAVEL = 0.040
GAP_WIDTHS = (0.030, 0.035, 0.040)
GAP_VALUES = tuple(g / 1000.0 for g in range(0, 41, 2))
SHIFT_VALUES = tuple(s / 1000.0 for s in range(0, 76, 5))
SHIFT_WIDTH, SHIFT_GAP = 0.035, 0.0006
SIDES = ("fixed", "jaw")
SIDE_LABELS = {"fixed": "고정 손가락 쪽", "jaw": "움직이는 손가락 쪽"}


def _pct(numerator: float, denominator: float) -> str:
    return "-" if not denominator else f"{100.0 * numerator / denominator:.1f}%"


def _ratio(numerator: float, denominator: float, digits: int = 2) -> str:
    return "-" if not denominator else f"{numerator / denominator:.{digits}f}"


def _threshold(rows: list[dict], key: str) -> float | None:
    """`key` 값을 키워 갈 때, 그 값부터는 끝까지 성공하는 가장 작은 값."""
    ordered = sorted(rows, key=lambda r: r[key])
    found = None
    for row in reversed(ordered):
        if not row["ok"]:
            break
        found = row[key]
    return found


# ---------------------------------------------------------------- 집계


def summarize_piles(piles: list[dict]) -> list[dict]:
    """푸셔 × 더미 난이도 × 처리 방식별 집계."""
    out = []
    keys = sorted({(p["pusher"], p["level"], p["mode"]) for p in piles}, key=lambda k: (k[0], te.LEVELS.index(k[1]), te.MODES.index(k[2])))
    for pusher, level, mode in keys:
        group = [p for p in piles if (p["pusher"], p["level"], p["mode"]) == (pusher, level, mode)]
        boxes = sum(p["boxes"] for p in group)
        out.append(
            {
                "pusher": pusher,
                "level": level,
                "mode": mode,
                "piles": len(group),
                "boxes": boxes,
                "cleared": sum(p["cleared"] for p in group),
                "placed": sum(p["placed"] for p in group),
                "pushes": sum(p["pushes"] for p in group),
                "push_rounds": sum(p["push_rounds"] for p in group),
                "rounds_ok": sum(p["rounds_ok"] for p in group),
                "round_boxes_after": sum(p["round_boxes_after"] for p in group),
                "round_pickable_after": sum(p["round_pickable_after"] for p in group),
                "initial_graspable": sum(p["initial_graspable"] for p in group),
                "pick_attempts": sum(p["pick_attempts"] for p in group),
                "picked": sum(p["picked"] for p in group),
                "duration": sum(p["duration"] for p in group),
            }
        )
    return out


def format_piles(summary: list[dict]) -> str:
    lines = [
        "| 푸셔 | 더미 | 처리 방식 | 더미 수 | 더미 비우기 성공률 | 꺼낸 물건 비율 | 물건당 밀기 횟수 | 집기 성공률 | 물건당 시간(시뮬레이션 초) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in summary:
        lines.append(
            f"| {te.pusher_label(e['pusher'])} | {te.LEVEL_LABELS[e['level']]} | {te.MODE_LABELS[e['mode']]} | {e['piles']} "
            f"| {_pct(e['cleared'], e['piles'])} ({e['cleared']}/{e['piles']}) | {_pct(e['placed'], e['boxes'])} ({e['placed']}/{e['boxes']}) "
            f"| {_ratio(e['pushes'], e['boxes'])} | {_pct(e['picked'], e['pick_attempts'])} ({e['pick_attempts']}회) | {_ratio(e['duration'], e['boxes'], 1)} |"
        )
    return "\n".join(lines)


def format_push_effect(summary: list[dict]) -> str:
    """밀기의 효과: 같은 더미에서 밀지 않을 때와 밀 때의 차이, 밀기 전후 집기 가능 비율."""
    lines = [
        "| 푸셔 | 더미 | 비우기: 판정대로만 집기 | 비우기: 바로 집기 | 비우기: 밀고 집기 | 밀기의 효과(바로 집기 대비) | 처음 상태의 집기 가능 비율 | 밀기 직전 → 직후 집기 가능 비율 | 집을 것이 생긴 밀기 묶음 | 물건당 밀기 횟수 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    by = {(e["pusher"], e["level"], e["mode"]): e for e in summary}
    for pusher, level in sorted({(e["pusher"], e["level"]) for e in summary}, key=lambda k: (k[0], te.LEVELS.index(k[1]))):
        strict, direct, push = (by.get((pusher, level, mode)) for mode in te.MODES)
        if direct is None or push is None:
            continue
        gain = 100.0 * (push["cleared"] / push["piles"] - direct["cleared"] / direct["piles"])
        lines.append(
            f"| {te.pusher_label(pusher)} | {te.LEVEL_LABELS[level]} | {'-' if strict is None else _pct(strict['cleared'], strict['piles'])} "
            f"| {_pct(direct['cleared'], direct['piles'])} | {_pct(push['cleared'], push['piles'])} | {gain:+.1f}%p "
            f"| {_pct(push['initial_graspable'], push['boxes'])} | 0% → {_pct(push['round_pickable_after'], push['round_boxes_after'])} "
            f"| {push['rounds_ok']}/{push['push_rounds']} | {_ratio(push['pushes'], push['boxes'])} |"
        )
    return "\n".join(lines)


def format_pusher_overall(summary: list[dict]) -> str:
    """푸셔별 합계(밀고 집기 방식, 세 난이도 합산)."""
    lines = ["| 푸셔 | 더미 수 | 더미 비우기 성공률 | 꺼낸 물건 비율 | 물건당 밀기 횟수 | 집을 것이 생긴 밀기 묶음 |", "| --- | --- | --- | --- | --- | --- |"]
    for pusher in sorted({e["pusher"] for e in summary}):
        group = [e for e in summary if e["pusher"] == pusher and e["mode"] == te.MODE_PUSH]
        if not group:
            continue
        total = {k: sum(e[k] for e in group) for k in ("piles", "boxes", "cleared", "placed", "pushes", "rounds_ok", "push_rounds")}
        lines.append(
            f"| {te.pusher_label(pusher)} | {total['piles']} | {_pct(total['cleared'], total['piles'])} ({total['cleared']}/{total['piles']}) "
            f"| {_pct(total['placed'], total['boxes'])} | {_ratio(total['pushes'], total['boxes'])} | {total['rounds_ok']}/{total['push_rounds']} |"
        )
    return "\n".join(lines)


def format_pile_failures(items: list[dict]) -> str:
    counts: dict[tuple, int] = {}
    for row in items:
        if row["outcome"] == te.SCANNED or row["mode"] != te.MODE_PUSH:
            continue
        key = (row["pusher"], row["level"], row["outcome"], row["reason"])
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return "없음"
    lines = ["| 푸셔 | 더미 | 결과 | 사유 | 건수 |", "| --- | --- | --- | --- | --- |"]
    for (pusher, level, outcome, reason), count in sorted(counts.items(), key=lambda kv: (kv[0][0], te.LEVELS.index(kv[0][1]), -kv[1])):
        lines.append(f"| {te.pusher_label(pusher)} | {te.LEVEL_LABELS[level]} | {outcome} | {reason or '-'} | {count} |")
    return "\n".join(lines)


def format_rotation(rows: list[dict]) -> str:
    offsets = sorted({r["offset"] for r in rows})
    lines = [
        "| 푸셔 | " + " | ".join(f"중심에서 {o * 1000:.0f}mm 어긋남" for o in offsets) + " |",
        "| --- |" + " --- |" * len(offsets),
    ]
    for pusher in sorted({r["pusher"] for r in rows}):
        cells = []
        for offset in offsets:
            group = [r for r in rows if r["pusher"] == pusher and r["offset"] == offset]
            turns = [r["rotation_deg"] for r in group if r["rotation_deg"] is not None]
            bad = sum(r["status"] != "pushed" for r in group)
            text = "-" if not turns else f"중앙값 {statistics.median(turns):.1f}°, 최대 {max(turns):.1f}°"
            cells.append(text + (f" (밀지 못함 {bad}건)" if bad else ""))
        lines.append(f"| {te.pusher_label(pusher)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_gaps(rows: list[dict]) -> str:
    widths = sorted({r["width"] for r in rows if r["shift"] == 0.0})
    lines = [
        "| 푸셔 | 손가락 | " + " | ".join(f"박스 폭 {w * 1000:.0f}mm" for w in widths) + " |",
        "| --- | --- |" + " --- |" * len(widths),
    ]
    for pusher in sorted({r["pusher"] for r in rows}):
        for side in SIDES:
            cells = []
            for width in widths:
                group = [r for r in rows if (r["pusher"], r["side"], r["width"]) == (pusher, side, width) and r["shift"] == 0.0]
                found = _threshold(group, "gap")
                cells.append("잡지 못함" if found is None else f"{found * 1000:.0f}mm")
            lines.append(f"| {te.pusher_label(pusher)} | {SIDE_LABELS[side]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_shift(rows: list[dict]) -> str:
    lines = ["| 푸셔 | 이웃이 길이 방향으로 이만큼 어긋나 있어야 고정 손가락이 들어간다 |", "| --- | --- |"]
    for pusher in sorted({r["pusher"] for r in rows}):
        group = [r for r in rows if r["pusher"] == pusher]
        found = _threshold(group, "shift")
        lines.append(f"| {te.pusher_label(pusher)} | {'끝까지 어긋나도 안 됨' if found is None else f'{found * 1000:.0f}mm'} |")
    return "\n".join(lines)


def format_wall(rows: list[dict]) -> str:
    lines = [
        "| 푸셔 | 배치 | 처음부터 집을 수 있다고 본 더미 | 밀지 않고 바로 집기 | 밀어서 드러낸 뒤 집기 | 밀기 횟수(밀고 집기) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for pusher in sorted({r["pusher"] for r in rows}):
        for case in te.WALL_CASES:
            cells = []
            pushes = ready = total = 0
            for mode in (te.MODE_DIRECT, te.MODE_PUSH):
                group = [r for r in rows if (r["pusher"], r["case"], r["mode"]) == (pusher, case, mode)]
                cells.append("-" if not group else f"{sum(r['cleared'] for r in group)}/{len(group)}")
                if mode == te.MODE_PUSH:
                    pushes, total = sum(r["pushes"] for r in group), len(group)
                    ready = sum(r["initial_graspable"] == r["boxes"] for r in group)
            lines.append(f"| {te.pusher_label(pusher)} | {te.WALL_CASE_LABELS[case]} | {ready}/{total} | {cells[0]} | {cells[1]} | {pushes} |")
    return "\n".join(lines)


def format_wall_by_wall(rows: list[dict]) -> str:
    lines = ["| 푸셔 | 처리 방식 | " + " | ".join(te.WALL_LABELS[w] for w in te.WALLS) + " |", "| --- | --- |" + " --- |" * len(te.WALLS)]
    for pusher in sorted({r["pusher"] for r in rows}):
        for mode in (te.MODE_DIRECT, te.MODE_PUSH):
            cells = []
            for wall in te.WALLS:
                group = [r for r in rows if (r["pusher"], r["mode"], r["wall"]) == (pusher, mode, wall)]
                cells.append("-" if not group else f"{sum(r['cleared'] for r in group)}/{len(group)}")
            lines.append(f"| {te.pusher_label(pusher)} | {te.MODE_LABELS[mode]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- 실행


def _map(function, jobs: list, workers: int) -> list:
    if not jobs:
        return []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(function, jobs, chunksize=2))  # 순서를 지켜 받으므로 결과 파일이 실행마다 같다
    return [function(job) for job in jobs]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    parser.add_argument("--seeds", type=int, default=30, help="더미 시드 개수 (0부터). v2 7.2의 조건마다 30회")
    parser.add_argument("--levels", nargs="+", default=list(te.LEVELS), choices=te.LEVELS)
    parser.add_argument("--modes", nargs="+", default=list(te.MODES), choices=te.MODES)
    parser.add_argument("--pushers", nargs="+", type=float, default=list(te.PUSHERS), help="납작 푸셔의 폭(m). 0은 닫은 그리퍼 그대로")
    parser.add_argument("--boxes", type=int, default=12, help="도는 정도를 잴 박스 수")
    parser.add_argument("--wall-seeds", type=int, default=3, help="벽 배치마다 돌릴 시드 수")
    parser.add_argument("--set", nargs="*", default=[], metavar="경로=값", help="설정 값 덮어쓰기. 예: surface.friction=0.5")
    parser.add_argument("--tag", default="default", help="결과 폴더 이름")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    pushers = [float(p) for p in args.pushers]
    started = time.perf_counter()
    folder = out_dir("tray_eval", args.tag)
    settings = ", ".join(args.set) if args.set else "configs/tray.yaml 그대로"
    sections = [
        f"# 고정 트레이 + 한 팔 평가 집계 ({args.tag})",
        f"설정: {settings}. 모든 값은 시뮬레이션 값이다. 실제 장비의 성능이 아니다.",
    ]
    record: dict = {"settings": args.set, "seeds": args.seeds}

    if "rotation" in args.parts:
        jobs = [(p, s, o, ROTATION_TRAVEL, overrides) for p in pushers for o in ROTATION_OFFSETS for s in range(args.boxes)]
        rows = _map(te.rotation_job, jobs, args.workers)
        metrics.write_csv(folder / "rotation.csv", rows)
        record["rotation"] = rows
        sections += [
            "## 푸셔 폭과 밀 때 박스가 도는 정도",
            f"박스 {args.boxes}개(치수는 설정의 범위에서 무작위)를 긴 옆면에서 {ROTATION_TRAVEL * 1000:.0f}mm 밀었을 때 돈 각. 푸셔 중심이 박스 중심에서 어긋난 거리별.",
            format_rotation(rows),
        ]

    if "gap" in args.parts:
        jobs = [(p, side, w, g, 0.0, overrides) for p in pushers for side in SIDES for w in GAP_WIDTHS for g in GAP_VALUES]
        jobs += [(p, "fixed", SHIFT_WIDTH, SHIFT_GAP, s, overrides) for p in pushers for s in SHIFT_VALUES if s > 0.0]
        rows = _map(te.gap_job, jobs, args.workers)
        metrics.write_csv(folder / "gaps.csv", [{k: r.get(k) for k in ("pusher", "side", "width", "gap", "shift", "status", "ok", "neighbor_moved")} for r in rows])
        record["gaps"] = rows
        sections += [
            "## 푸셔 폭과 집을 때 필요한 손가락 틈",
            "같은 크기의 이웃 박스가 옆면을 마주 보고 있을 때, 이웃과의 틈이 이 값 이상이면 이웃을 5mm 넘게 밀지 않고 집어서 벨트에 놓았다(2mm 간격으로 확인).",
            format_gaps([r for r in rows if r["shift"] == 0.0]),
            f"이웃이 옆면에 붙어 있을 때(틈 {SHIFT_GAP * 1000:.1f}mm, 박스 폭 {SHIFT_WIDTH * 1000:.0f}mm, 길이 65mm). 5mm 간격으로 확인.",
            format_shift([r for r in rows if r["shift"] > 0.0]),
        ]

    if "wall" in args.parts:
        jobs = [
            (case, wall, seed, mode, p, overrides)
            for p in pushers for case in te.WALL_CASES for wall in te.WALLS for seed in range(args.wall_seeds) for mode in (te.MODE_DIRECT, te.MODE_PUSH)
        ]
        rows = _map(te.wall_job, jobs, args.workers)
        metrics.write_csv(folder / "wall.csv", rows)
        record["wall"] = rows
        sections += [
            "## 벽에 붙은 박스",
            f"배치마다 벽 4면 × 시드 {args.wall_seeds}개. 숫자는 박스를 모두 벨트에 올린 더미 수 / 돌린 더미 수.",
            format_wall(rows),
            "벽별 합계(다섯 배치 합산)",
            format_wall_by_wall(rows),
        ]

    if "piles" in args.parts:
        jobs = [(level, seed, mode, p, overrides) for p in pushers for level in args.levels for mode in args.modes for seed in range(args.seeds)]
        results = _map(te.pile_job, jobs, args.workers)
        items = [row for r in results for row in r["items"]]
        piles = [r["pile"] for r in results]
        events = [event for r in results for event in r["events"]]
        metrics.write_jsonl(folder / "items.jsonl", items)
        metrics.write_csv(folder / "piles.csv", piles)
        metrics.write_jsonl(folder / "events.jsonl", events)
        summary = summarize_piles(piles)
        record["piles"] = summary
        sections += [
            "## 더미 비우기: 푸셔 × 더미 난이도 × 처리 방식",
            f"난이도마다 시드 {args.seeds}개. 같은 시드는 같은 더미다.",
            format_piles(summary),
            "## 밀기의 효과",
            "밀기 묶음은 집을 수 있는 박스가 하나도 없을 때만 시작하므로 직전의 집기 가능 비율은 정의상 0%다.",
            format_push_effect(summary),
            "## 푸셔별 합계 (밀어서 드러낸 뒤 집기)",
            format_pusher_overall(summary),
            "## 밀고 집기에서 벨트에 올리지 못한 박스의 사유",
            format_pile_failures(items),
        ]

    text = "\n\n".join(sections)
    (folder / "summary.md").write_text(text + "\n", encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)
    print(f"\n실행 시간 {time.perf_counter() - started:.0f}초 (프로세스 {args.workers}개)")
    print(f"결과 폴더: {folder.relative_to(REPO_DIR).as_posix()}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
