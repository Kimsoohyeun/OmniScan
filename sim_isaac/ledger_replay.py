"""저장 RGB-D와 동작 로그로 상자 장부를 채점한다. 프레임 쌍마다 장부를 새로 만든다."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re

import cv2
import numpy as np
import yaml

import perception
from box_ledger import BoxLedger, Check, DepthSurface, Detection, Observation, Region, Verdict
from config import load_config

ARRIVAL_MM = 8  # 밀기·벨트 도착과 놓은 자리의 허용 오차
BELT_ERROR_MM = 5  # 저장 실행에는 벨트 오차 한계가 없으므로 재생에 사용하는 가정.
LINE_EXIT_X = 185  # 이 세대의 로그는 여기서 판정 완료 상자를 시뮬레이터 밖으로 옮긴다.


def region(x0, x1, half_width, z):
    return Region(np.array([[x0, -half_width], [x1, -half_width],
                            [x1, half_width], [x0, half_width]]), z)


def frames(log):
    """같은 프레임의 판단과 두 촬영 사이의 로그를 원래 순서로 묶는다."""
    number = None
    events = []
    observed = None
    for event in log:
        if event["kind"] == "인지" and "step" in event:
            if number is not None:
                yield number, event["step"], events, observed
            number, events, observed = event["step"], [], event
        elif number is not None:
            events.append(event)


def decode(cfg, cam, depth, masks, tick, area):
    found = perception.perceive_belt(cfg, depth, masks)
    detections = tuple(Detection(f["type"], perception.perceived_box(f, "", cfg, area.z),
                                 mask=masks[f["mask_index"]]) for f in found)
    face = min(np.prod(sorted(size)[:2]) for size in cfg["box_types"].values())
    return Observation(tick, detections, DepthSurface(depth, cam, min_box_face_mm2=face), area,
                       valid=not perception.insufficient_depth(cfg, cam, depth, masks))


def match_source(frame, position):
    if position is None or not frame.detections:
        return None
    distances = sorted((np.linalg.norm(d.pose.center - position), j)
                       for j, d in enumerate(frame.detections))
    distance, index = distances[0]
    if distance > 25 or (len(distances) > 1 and distances[1][0] - distance < 5):
        return None
    return index


def logged_source(frame, name, positions, observed):
    if name in positions:
        return match_source(frame, positions[name])
    # 일부 녹화에는 정지 후 인지 좌표가 없고 분류와 기울기만 기록되어 있다.
    # 로그 표지와 일치하는 검출이 둘 이상이면 이름을 추측하지 않는다.
    annotation = observed.get(name)
    if annotation is None:
        return None
    candidates = [i for i, d in enumerate(frame.detections)
                  if d.kind == annotation["est_type"]
                  and abs(np.rad2deg(d.pose.tilt) - annotation["tilt_deg"]) <= 3]
    return candidates[0] if len(candidates) == 1 else None


def flat_pose(box, slot, z):
    a, b, up = box.lying
    rotation = np.eye(3)[:, np.argsort((a, b, up))]
    rotation[:, 1] *= np.linalg.det(rotation)
    center = np.array([slot, 0, z + box.dims[2] / 2])
    return replace(box, center=center, rot=rotation)


def carry(before, after, index, goal, zone):
    """표준 순서(관측, 쥠, 놓음, 관측)로 옮김과 놓음을 묻는다. 도중 관측은 쓰지 않는다."""
    if index is None:
        unknown = Verdict(Check.UNKNOWN, "로그 목표를 관측 상자 하나에 대응할 수 없습니다.")
        return unknown, unknown
    ledger = BoxLedger()
    names = ledger.observe(before)
    if not names:
        unknown = Verdict(Check.UNKNOWN, "집기 전 깊이 관측이 유효하지 않습니다.")
        return unknown, unknown
    ledger.grip(1, names[index], np.eye(4), np.eye(4))
    ledger.place(1, names[index], goal, zone)
    ledger.observe(after)
    return ledger.confirm_lift(names[index]), ledger.confirm_place(names[index])


def floor_depth(cam, shape, z):
    y, x = np.ogrid[:shape[0], :shape[1]]
    axis = cam["R"][:, 2]
    return (z - cam["eye"][2]) / (axis[2] + axis[0] * (x + .5 - cam["cx"]) / cam["fx"]
                                  + axis[1] * (y + .5 - cam["cy"]) / cam["fy"])


def without(cam, raw, frame, index, z):
    """검출 하나를 옆면까지 지우고 받침 평면으로 바꾼다. 다른 상자의 화소는 남긴다."""
    depth, masks = raw
    pose = frame.detections[index].pose
    corners = np.array([[x, y, h] for x in (-1, 1) for y in (-1, 1) for h in (-1, 1)]) * np.array(pose.size) / 2
    outline = cv2.convexHull(np.rint(perception.project(cam, corners @ pose.rot.T + pose.center)).astype(np.int32))
    area = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(area, outline, 1)
    area = cv2.dilate(area, np.ones((3, 3), np.uint8)).astype(bool)
    keep = [i for i, m in enumerate(masks) if not np.array_equal(m, frame.detections[index].mask)]
    for i in keep:
        area &= ~masks[i]
    area |= frame.detections[index].mask
    return np.where(area, floor_depth(cam, depth.shape, z), depth), masks[keep]


def same_place(detection, pose, kind):
    return detection.kind == kind and np.linalg.norm(detection.pose.center - pose.center) <= 25


def faults(cam, before, after, raw_before, raw_after, index, goal, z):
    """실제 전후 영상에 실패를 합성해 (이름, 깊이, 마스크, 옮김 정답, 놓음 정답)을 낸다. None은 채점하지 않는다."""
    depth0, masks0 = raw_before
    depth1, masks1 = raw_after
    target = before.detections[index]

    def separation(detection):
        a, b = target.pose.footprint(), detection.pose.footprint()
        gap = np.maximum(np.maximum(a.min(axis=0) - b.max(axis=0), b.min(axis=0) - a.max(axis=0)), 0)
        return np.linalg.norm(gap)

    peers = sorted((j for j in range(len(before.detections)) if j != index),
                   key=lambda j: separation(before.detections[j]))
    for j in peers[:2]:
        neighbor = before.detections[j]
        kinds, near = {neighbor.kind, target.kind}, separation(neighbor) <= 8
        small = kinds & {"mini", "tiny"}
        suffix = ""
        if near and max(target.pose.tilt, neighbor.pose.tilt) > np.deg2rad(12):
            suffix = " 기운 이웃"
        elif near and small and kinds & {"standard", "long"}:
            suffix = f" {min(small)} 큰 상자 인접"
        yield "다른 상자" + suffix, *without(cam, raw_before, before, j, z), False, False
        # 목표 밑에서 드러난 상자를 지우지 않도록 집기 전 이웃과 종류와 자리가 같은 검출만 지운다.
        same = [k for k, d in enumerate(after.detections) if same_place(d, neighbor.pose, neighbor.kind)
                and not (goal is not None and same_place(d, goal, target.kind))]
        if len(same) == 1:
            yield "함께 들림" + suffix, *without(cam, raw_after, after, same[0], z), False, None

    yield "못 듦", depth0, masks0, False, False
    blank, keep = without(cam, raw_before, before, index, z)
    shift = np.float32([[1, 0, 12 * cam["fx"] / np.nanmedian(depth0[depth0 > 0])], [0, 1, 0]])
    size = depth0.shape[::-1]
    slid = cv2.warpAffine(target.mask.astype(np.uint8), shift, size, flags=cv2.INTER_NEAREST).astype(bool)
    yield ("제자리 밀림", np.where(slid, cv2.warpAffine(depth0, shift, size, flags=cv2.INTER_NEAREST), blank),
           np.concatenate((keep, slid[None])), False, False)

    belt = before.work_area.polygon
    spots = {"목표 자리": target.pose.center}
    if peers:
        spots["이웃"] = before.detections[peers[0]].pose.center
    if goal is not None:
        spots["놓을 자리"] = goal.center
    objects = [d.pose.center[:2] for f in (before, after) for d in f.detections]
    objects += [spot[:2] for spot in spots.values()]
    grid = np.array([[x, y] for x in np.arange(belt[:, 0].min() + 25, belt[:, 0].max() - 25, 10)
                     for y in (belt[:, 1].min() + 25, 0, belt[:, 1].max() - 25)])
    clearance = np.array([min(np.linalg.norm(point - o) for o in objects) for point in grid])
    if clearance.max() >= 90:  # 44 mm 가림과 가장 긴 상자가 겹치지 않는 거리
        spots["빈 벨트"] = np.r_[grid[clearance.argmax()], z]
    y, x = np.ogrid[:depth1.shape[0], :depth1.shape[1]]
    arm = floor_depth(cam, depth1.shape, z) - 130
    for spot, center in spots.items():
        u, v = np.rint(perception.project(cam, [center])[0]).astype(int)
        half = int(np.ceil(22 * cam["fx"] / np.linalg.norm(cam["eye"] - center)))
        patch = (abs(x - u) <= half) & (abs(y - v) <= half)
        truth = (None if spot == "빈 벨트" else False), (False if spot == "놓을 자리" else None)
        yield f"팔 가림({spot})", np.where(patch, arm, depth1), masks1, *truth
        yield f"큰 빈 구멍({spot})", np.where(patch, 0, depth1), masks1, *truth


def load_run(run):
    configs = [run / name for name in ("workcell.yaml", "workcell_final.yaml")]
    path = next(p for p in configs if p.is_file())
    cfg = load_config(path.resolve())
    # 초기 상대 배치가 같으면 장비, 로그, 해상도 및 반복 실행을 한 더미로 묶는다.
    keys = ("type", "product", "xy", "yaw", "layer", "z", "pitch_deg", "roll_deg")
    scene = json.dumps([{k: b[k] for k in keys if k in b} for b in cfg["pile"]], sort_keys=True)
    return cfg, scene


def category(cfg, log):
    ground_truth = next((e["boxes"] for e in log if e["kind"] == "초기 자세"), {})
    if (any(float(b.get("tilt_deg", 0)) > 12 for b in ground_truth.values())
            or any(max(abs(b.get("pitch_deg", 0)), abs(b.get("roll_deg", 0))) > 12
                   for b in cfg["pile"])):
        return "기움"
    if (any(b.get("layer", 0) > 0 for b in cfg["pile"])
            or any(b["bottom"] >= cfg["plane_height"] + 5 for b in ground_truth.values())):
        return "2단"
    return "반듯함"


def replay(run, flow, cfg, log, *, inject):
    cam = perception.camera(cfg)
    belt = perception.input_area(cfg)
    start = belt["center_x"] - belt["length"] / 2
    end = belt["center_x"] + belt["length"] / 2
    half = belt["width"] / 2
    area = region(start, end, half, cfg["plane_height"])
    outlet = region(LINE_EXIT_X - 20, LINE_EXIT_X, half, area.z)

    def read(number, tick):
        with np.load(flow / "perception" / f"step_{number:02d}.npz", allow_pickle=False) as saved:
            raw = saved["depth_mm"], saved["masks"]
        return decode(cfg, cam, *raw, tick, area), raw

    def ask(i, event, before, after, index, goal, zone, lift_truth, place_truth):
        lifted, placed = carry(before, after, index, goal, zone)
        yield i, event, "옮김" if zone == "belt" else "벨트 밖 옮김", lift_truth, lifted
        if zone == "belt":
            yield i, event, "놓음", place_truth, placed

    for i, j, events, observed in frames(log):
        if j != i + 1:
            continue
        decisions = [e for e in events if e["kind"] == "관측 판단" and e["frame"] == i]
        logged_boxes = observed.get("boxes", {})
        positions = {}
        for event in events:
            if event["kind"] == "관측 판단":
                positions.update(event.get("tracks", {}))
            elif event["kind"] == "Stage 1" and "todo" in event and isinstance(event.get("boxes"), dict):
                positions.update(event["boxes"])
        decisions = [e["decision"] for e in decisions]
        placement = [e for e in events if e["kind"] == "Stage 1" and {"slot", "center"} <= e.keys()]
        grips = [e for e in events if e["kind"] == "집기" and "success" in e]
        pushes = [e for e in events if e["kind"] == "밀기" and "moved" in e]
        belts = [e for e in events if e["kind"] == "벨트" and "moved" in e]
        exits = [e["box"] for e in events if e["kind"] == "벨트" and "끝으로 나감" in e["text"]]
        if sum(map(bool, (grips, pushes, belts))) != 1 or any(
                e["kind"] in ("사람 개입", "뒤집기", "떨어뜨림", "격리", "등록") for e in events):
            continue
        if not all((flow / "perception" / f"step_{n:02d}.npz").is_file() for n in (i, j)):
            continue
        before, raw_before = read(i, 0)
        after, raw_after = read(j, 2)

        if len(grips) == 1 and (placement or str(grips[0]["success"]) != "True"):
            index = logged_source(before, grips[0]["box"], positions, logged_boxes)
            source = None if index is None else before.detections[index]
            success = bool(placement) and str(grips[0]["success"]) == "True"
            if not success:
                goal = None if source is None else flat_pose(source.pose, area.polygon[:, 0].max() + 200, area.z)
                yield from ask(i, "집기 실패", before, after, index, goal, "storage", False, False)
                continue
            place = placement[0]
            goal = None if source is None else flat_pose(source.pose, place["slot"], area.z)
            misplaced = (any("잘못 놓임" in e["text"] for e in events)
                         or np.linalg.norm(np.array(place["center"][:2]) - [place["slot"], 0]) > ARRIVAL_MM)
            yield from ask(i, "잘못 놓임" if misplaced else "정상", before, after, index, goal, "belt",
                           None if misplaced else True, not misplaced)
            if source is None or misplaced:
                continue
            landed = [k for k, d in enumerate(after.detections) if same_place(d, goal, source.kind)]
            if inject:
                for fault, depth, masks, lifted, placed in faults(cam, before, after, raw_before, raw_after,
                                                                  index, goal, area.z):
                    yield from ask(i, fault, before, decode(cfg, cam, depth, masks, 2, area),
                                   index, goal, "belt", lifted, placed)
            if len(landed) != 1:
                continue
            # 놓은 상자를 후 영상에서 지우면 벨트 밖에 놓은 장면이 된다. 같은 실패를 다시 합성한다.
            raw_gone = without(cam, raw_after, after, landed[0], area.z)
            gone = decode(cfg, cam, *raw_gone, 2, area)
            away = flat_pose(source.pose, area.polygon[:, 0].max() + 200, area.z)
            cases = [("정상", *raw_gone, True, None)]
            if inject:
                cases += faults(cam, before, gone, raw_before, raw_gone, index, None, area.z)
            for fault, depth, masks, lifted, _ in cases:
                yield from ask(i, fault, before, decode(cfg, cam, depth, masks, 2, area),
                               index, away, "storage", lifted, None)
            continue
        if not (len(pushes) == 1 or len(belts) == 1):
            continue

        ledger = BoxLedger()
        names = ledger.observe(before)
        if pushes:
            event = pushes[0]
            box = event["box"]
            direction = next((d["direction"] for d in decisions if d["action"] == "push"), None)
            if direction is None:
                match = re.search(r"를 (\[[^\]]+\]) 방향으로", event["text"])
                direction = json.loads(match[1]) if match else None
            index = logged_source(before, box, positions, logged_boxes)
            if direction is not None and index is not None and names:
                offset = np.r_[direction, 0] * event["planned"]
                ledger.arm_touch(1, names)
                ledger.observe(after)
                goal = before.detections[index].pose.center + offset
                truth = abs(event["planned"] - event["moved"]) <= ARRIVAL_MM
                yield i, "정상" if truth else "거리 미달", "밀기", truth, ledger.confirm_arrival(names[index], goal)
            continue

        event = belts[0]
        if "벨트 분리" in event["text"]:
            # 손끝이 한 박스를 막는 밀기여서 공통 벨트 이동으로 채점할 수 없다.
            ledger.arm_touch(1, names)
            ledger.observe(after)
            continue
        scan = re.match(r"(\S+)을 스캔 지점으로 옮김", event["text"])
        index = logged_source(before, scan[1], positions, logged_boxes) if scan else None
        command = next((d["distance"] for d in decisions if d["action"] == "advance"), None)
        if index is not None:
            command = cfg["scan_slot_xy"][0] - before.detections[index].pose.center[0]
        # 지령이 저장되지 않은 벨트 구간은 로그의 이동량을 재생 입력으로만 쓴다.
        ledger.belt_move(1, event["moved"] if command is None else command, BELT_ERROR_MM)
        ledger.observe(after)
        if not scan and command is not None and names and not exits:
            # advance는 박스 ID 없이 벨트 지령과 구동 거리를 남긴다. 선두 상자로 거리를 대조한다.
            lead = max(range(len(names)), key=lambda k: before.detections[k].pose.center[0])
            goal = before.detections[lead].pose.center + [command, 0, 0]
            truth = abs(command - event["moved"]) <= ARRIVAL_MM
            yield i, "정상" if truth else "거리 미달", "벨트", truth, ledger.confirm_arrival(names[lead], goal)
        if index is not None and names and scan[1] not in exits:
            goal = before.detections[index].pose.center + [command, 0, 0]
            truth = abs(command - event["moved"]) <= ARRIVAL_MM
            yield i, "정상" if truth else "거리 미달", "벨트", truth, ledger.confirm_arrival(names[index], goal)
        for name in exits:
            index = logged_source(before, name, positions, logged_boxes)
            if index is not None and names:
                yield i, "정상", "배출", True, ledger.confirm_exit(names[index], outlet)
            else:
                yield i, "정상", "배출", True, Verdict(Check.UNKNOWN, "배출 목표의 관측 위치가 로그에 없습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="작업 설정과 flow 또는 flow-*가 있는 실행 폴더")
    parser.add_argument("--inject", action="store_true", help="성공한 집기 쌍에서 실패 영상을 합성한다")
    parser.add_argument("--rows", action="store_true", help="집계와 함께 프레임별 판정을 JSON으로 쓴다")
    args = parser.parse_args()
    seen = set()
    counts, piles, reasons = Counter(), Counter(), Counter()
    skipped = Counter()
    for run in args.runs:
        try:
            cfg, scene = load_run(run)
            if scene in seen:
                skipped["같은 더미"] += 1
                continue
            flow = next(p for p in sorted(run.glob("flow*")) if (p / "perception").is_dir()
                        and (p / "log.jsonl").is_file())
            log = [json.loads(line) for line in (flow / "log.jsonl").read_text().splitlines()]
            group = category(cfg, log)
            rows = list(replay(run, flow, cfg, log, inject=args.inject))
        except (OSError, StopIteration, ValueError, KeyError, yaml.YAMLError) as exc:
            skipped["자료 오류"] += 1
            print(json.dumps({"실행": run.name, "오류": str(exc)}, ensure_ascii=False))
            continue
        if not rows:
            skipped["채점할 관측 쌍 없음"] += 1
            continue
        seen.add(scene)
        piles[group] += 1
        for i, event, question, truth, result in rows:
            wrong = truth is False and result.check is Check.YES
            counts[group, question, event, truth, result.check] += 1
            if truth and result.check is not Check.YES:
                reasons[question, group, result.check.name, result.reason] += 1
            if args.rows or wrong:
                print(json.dumps({"더미": run.name, "분류": group, "프레임": i, "동작": event, "질문": question,
                                  "정답": truth, "판정": result.check.name, "이유": result.reason,
                                  "이웃": len(result.neighbors)}, ensure_ascii=False))

    groups, questions = ("반듯함", "2단", "기움"), ("옮김", "놓음", "벨트 밖 옮김", "밀기", "벨트", "배출")

    def ratio(question, names):
        cells = [(check, n) for (g, q, _, truth, check), n in counts.items() if truth and q == question and g in names]
        total = sum(n for _, n in cells)
        yes = sum(n for check, n in cells if check is Check.YES)
        return f"{yes}/{total} ({yes / total:.0%})" if total else "–"

    print("| 정상 동작의 YES | " + " | ".join(f"{g} ({piles[g]}더미)" for g in groups) + " | 전체 |")
    print("| --- " * 5 + "|")
    for question in questions:
        cells = [ratio(question, (g,)) for g in groups] + [ratio(question, groups)]
        print(f"| {question} | " + " | ".join(cells) + " |")
    # 정답이 없는 줄은 판정만 센다. 상관없는 벨트를 가린 장면과 잘못 놓은 상자의 옮김이다.
    print("\n| 실패 장면 | 질문 | 채점 | YES | NO | UNKNOWN |\n| --- | --- | --- | ---: | ---: | ---: |")
    keys = {(e, q, truth) for _, q, e, truth, _ in counts if not truth}
    for event, question, truth in sorted(keys, key=str):
        n = {c: sum(counts[g, question, event, truth, c] for g in groups) for c in Check}
        print(f"| {event} | {question} | {'잘못된 YES' if truth is False else '참고'} | "
              f"{n[Check.YES]} | {n[Check.NO]} | {n[Check.UNKNOWN]} |")
    for (question, group, check, reason), n in reasons.most_common():
        print(f"- 정상인데 {check}: {question} · {group} · {reason} ({n}건)")
    print(json.dumps({"제외한 실행": dict(skipped)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
