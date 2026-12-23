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

ARRIVAL_MM = 8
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


def lift(before, after, index, destination):
    if index is None:
        return Verdict(Check.UNKNOWN, "로그 목표를 관측 상자 하나에 대응할 수 없습니다.")
    ledger = BoxLedger()
    names = ledger.observe(before)
    if not names:
        return Verdict(Check.UNKNOWN, "집기 전 깊이 관측이 유효하지 않습니다.")
    name = names[index]
    ledger.grip(1, name, np.eye(4), np.eye(4))
    if destination is not None:
        ledger.place(1, name, destination)
    ledger.observe(after)
    return ledger.confirm_lift(name)


def synthetic(cam, before, after, raw_before, raw_after, index, destination, area):
    """같은 배경과 이웃 관측에 실패만 바꾼다. 받침은 벨트 평면으로 합성한다."""
    depth0, masks0 = raw_before
    depth1, masks1 = raw_after
    target = before.detections[index]
    y, x = np.ogrid[:depth0.shape[0], :depth0.shape[1]]
    axis = cam["R"][:, 2]
    floor = (area.z - cam["eye"][2]) / (
        axis[2] + axis[0] * (x + .5 - cam["cx"]) / cam["fx"]
        + axis[1] * (y + .5 - cam["cy"]) / cam["fy"])

    def without(depth, masks, detection):
        keep = [m for m in masks if not np.array_equal(m, detection.mask)]
        return np.where(detection.mask, floor, depth), np.asarray(keep, bool).reshape(-1, *depth.shape)

    def separation(detection):
        a, b = target.pose.footprint(), detection.pose.footprint()
        gap = np.maximum(np.maximum(a.min(axis=0) - b.max(axis=0),
                                    b.min(axis=0) - a.max(axis=0)), 0)
        return np.linalg.norm(gap)

    peers = sorted((d for j, d in enumerate(before.detections) if j != index), key=separation)
    for neighbor in peers[:2]:
        kinds = {neighbor.kind, target.kind}
        small = kinds & {"mini", "tiny"}
        if max(target.pose.tilt, neighbor.pose.tilt) > np.deg2rad(12) and separation(neighbor) <= 8:
            suffix = " 기운 이웃"
        elif small and kinds & {"standard", "long"} and separation(neighbor) <= 8:
            suffix = f" {min(small)} 큰 상자 인접"
        else:
            suffix = ""
        yield "다른 상자" + suffix, *without(depth0, masks0, neighbor)
        j = match_source(after, neighbor.pose.center)
        if destination is not None and j is not None:
            yield "함께 들림" + suffix, *without(depth1, masks1, after.detections[j])

    yield "못 듦", depth0, masks0
    blank, keep = without(depth0, masks0, target)
    shift = np.float32([[1, 0, 12 * cam["fx"] / np.nanmedian(depth0[depth0 > 0])], [0, 1, 0]])
    size = depth0.shape[::-1]
    moved = cv2.warpAffine(target.mask.astype(np.uint8), shift, size, flags=cv2.INTER_NEAREST).astype(bool)
    shifted = cv2.warpAffine(depth0, shift, size, flags=cv2.INTER_NEAREST)
    yield "제자리 밀림", np.where(moved, shifted, blank), np.concatenate((keep, moved[None]))

    uv = np.rint(perception.project(cam, [target.pose.center])[0]).astype(int)
    u, v = uv
    half = int(np.ceil(22 * cam["fx"] / np.linalg.norm(cam["eye"] - target.pose.center)))
    patch = (abs(x - u) <= half) & (abs(y - v) <= half)
    yield "팔 가림", np.where(patch, floor - 130, depth1), masks1
    yield "큰 빈 구멍", np.where(patch, 0, depth1), masks1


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

    for i, j, events, observed in frames(log):
        if j != i + 1:
            continue
        decisions = [e for e in events if e["kind"] == "관측 판단" and e["frame"] == i]
        logged_boxes = observed.get("boxes", {})
        positions = {}
        for event in events:
            if event["kind"] == "관측 판단":
                positions.update(event["tracks"])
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

        if len(grips) == 1 and (placement or not grips[0]["success"]):
            grip = grips[0]
            index = logged_source(before, grip["box"], positions, logged_boxes)
            destination = None
            if index is not None and placement:
                destination = flat_pose(before.detections[index].pose, placement[0]["slot"], area.z)
            yield (i, "옮겨 놓은 뒤 집기 확인" if placement else "기록된 집기 실패",
                   bool(placement and grip["success"]), lift(before, after, index, destination))
            if inject and index is not None and placement and grip["success"]:
                for fault, depth, masks in synthetic(cam, before, after, raw_before, raw_after,
                                                     index, destination, area):
                    yield i, fault, False, lift(before, decode(cfg, cam, depth, masks, 2, area),
                                               index, destination)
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
                yield i, "밀기 거리 대조", truth, ledger.confirm_arrival(names[index], goal)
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
            yield i, "벨트 지령 거리 대조", truth, ledger.confirm_arrival(names[lead], goal)
        if index is not None and names and scan[1] not in exits:
            goal = before.detections[index].pose.center + [command, 0, 0]
            truth = abs(command - event["moved"]) <= ARRIVAL_MM
            yield i, "벨트 도착", truth, ledger.confirm_arrival(names[index], goal)
        for name in exits:
            index = logged_source(before, name, positions, logged_boxes)
            if index is not None and names:
                yield i, "기록된 배출", True, ledger.confirm_exit(names[index], outlet)
            else:
                yield i, "기록된 배출", True, Verdict(Check.UNKNOWN, "배출 목표의 관측 위치가 로그에 없습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="작업 설정과 flow 또는 flow-*가 있는 실행 폴더")
    parser.add_argument("--inject", action="store_true", help="성공한 집기 쌍에서 실패 영상을 합성한다")
    parser.add_argument("--rows", action="store_true", help="집계와 함께 프레임별 판정을 JSON으로 쓴다")
    args = parser.parse_args()
    seen = set()
    counts = Counter()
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
        counts[group, "더미"] += 1
        for i, event, truth, result in rows:
            counts[group, "판정"] += 1
            if truth:
                counts[group, "정상"] += 1
                counts[group, "정상 YES"] += result.check is Check.YES
            elif result.check is Check.YES:
                counts[group, "잘못된 YES"] += 1
            counts[group, f"{event} {result.check.name}"] += 1
            if result.check is Check.UNKNOWN:
                counts[group, f"UNKNOWN {result.reason}"] += 1
                if truth:
                    counts[group, f"정상 UNKNOWN {result.reason}"] += 1
            if args.rows or (result.check is Check.YES and not truth):
                print(json.dumps({"더미": run.name, "분류": group, "프레임": i,
                                  "동작": event, "정답": truth, "판정": result.check.name,
                                  "이유": result.reason}, ensure_ascii=False))
    groups = ("반듯함", "2단", "기움")
    if not args.rows:
        print("| 분류 | 더미 | 판정 | 잘못된 YES | 정상 YES |")
        print("| --- | ---: | ---: | ---: | ---: |")
    for group in groups:
        row = {metric: value for (g, metric), value in counts.items() if g == group}
        for key in ("더미", "판정", "정상", "정상 YES", "잘못된 YES"):
            row.setdefault(key, 0)
        if args.rows:
            print(json.dumps({"분류": group, **row}, ensure_ascii=False))
        else:
            yes, total = row["정상 YES"], row["정상"]
            rate = f"{yes}/{total} ({yes / total:.1%})" if total else "–"
            print(f"| {group} | {row['더미']} | {row['판정']} | {row['잘못된 YES']} | {rate} |")
    if not args.rows:
        for (group, metric), count in counts.items():
            if metric.startswith("정상 UNKNOWN "):
                print(f"- {group} · {metric} ({count}건)")
    print(json.dumps({"제외한 실행": dict(skipped)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
