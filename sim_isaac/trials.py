"""여러 무작위 더미로 일렬 배치 흐름을 되풀이해 성공률을 낸다. Isaac Sim은 실행마다 따로 띄운다 (python 하나에 장면 하나).

실행: python sim_isaac/trials.py make --seeds 0-19         (더미 설정만 만든다: out/trials/workcell_trial_XX.yaml)
      python sim_isaac/trials.py run --seeds 0-19 --jobs 2  (만들고 돌린다. 한 번에 약 20~40분, 두 개씩 동시에)
      python sim_isaac/trials.py report --seeds 0-19        (끝난 실행의 결과를 모아 out/trials/report.md와 report.json으로)

더미 만들기
  - 박스 4~6개. 상품은 products 표에서 고르고 (DB 상품이 많게, 신상품은 실행마다 0~2개), 상품마다 박스 크기는 정해져 있다
  - 바코드 면은 윗면, 바닥면, 긴 옆면 둘, 끝면 둘 중에서 고르고 (끝면은 드물게), 8%는 바코드를 가린다 (none)
  - DB 상품의 20%는 겉면 파손(찢김, 눌림, 얼룩)이 있다. 70%는 바코드 면에, 30%는 다른 면에 둔다
  - 1층은 Arm 1 앞 더미 자리(벨트 시작 쪽)에 겹치지 않게 흩고, 1~2개를 그 위에 얹는다 (2층)

정답 (기대하는 마지막 처리)
  DB 상품, 파손 없음 → normal (벨트 끝으로)      바코드를 가린 DB 상품 → barcode_damage 트레이
  DB 상품, 파손 있음 → item_damage 트레이        바코드를 가린 신상품 → hold (판단 보류 트레이)
    (단, 바코드 면의 wet 얼룩으로 바코드가 안 읽히면 barcode_damage 트레이)
  신상품 → 등록한 뒤 다시 올려 normal            끝면 바코드 → 턴테이블에서 읽어 정정한 뒤 다시 올려 normal
  긴 박스(150mm)가 예외면 → 사람 호출 (턴테이블에 들어가지 않는다)
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from box_model import FACES, MODULE_MM, _draw_face, barcode_scale, ean13, face_size_mm  # noqa: E402
from config import load_config  # noqa: E402

OUT = HERE / "out" / "trials"
FACE_WEIGHTS = {"top": 0.3, "bottom": 0.16, "side": 0.2, "side2": 0.2, "front": 0.07, "back": 0.07}
DAMAGES = ("torn", "crushed", "wet")
WRIST_PX_PER_BAR = 4.7  # 손목 카메라(140mm, hfov 66도, 가로 2592px)의 막대당 픽셀 수 (0.33mm 기준)
_DETECTOR = cv2.barcode.BarcodeDetector()


def corners(xy, size, yaw_deg) -> np.ndarray:
    a = math.radians(yaw_deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return np.array([xy + u * x * size[0] / 2 + v * y * size[1] / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def overlap(p: np.ndarray, q: np.ndarray, margin: float = 0.0) -> bool:
    for poly in (p, q):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            a, b = p @ n, q @ n
            if a.max() + margin <= b.min() or b.max() + margin <= a.min():
                return False
    return True


def make_pile(seed: int, cfg: dict) -> list[dict]:
    """자리가 모자라면 같은 상품 구성으로 놓는 자리만 다시 뽑는다."""
    rng = np.random.default_rng(1000 + seed)
    for _ in range(100):
        try:
            return _make_pile(rng, seed, cfg)
        except RuntimeError:
            continue
    raise RuntimeError(f"seed {seed}: 더미를 만들지 못했다")


def _make_pile(rng: np.random.Generator, seed: int, cfg: dict) -> list[dict]:
    products = cfg["products"]
    known = [p for p, v in products.items() if v["db"]]
    new = [p for p, v in products.items() if not v["db"]]
    n = int(rng.integers(4, 7))
    n_new = int(rng.choice([0, 1, 1, 2]))
    chosen = list(rng.choice(new, size=min(n_new, len(new)), replace=False)) + list(rng.choice(known, size=n - min(n_new, len(new))))
    rng.shuffle(chosen)
    half_w = cfg["belt"]["width"] / 2
    entries, layer0 = [], []
    for product in chosen:
        product = int(product)
        kind = products[product]["type"]
        size = cfg["box_types"][kind]
        faces = [f for f in FACES if barcode_scale(*face_size_mm(f, size)) is not None]
        w = np.array([FACE_WEIGHTS[f] for f in faces])
        barcode = "none" if rng.random() < 0.08 else str(rng.choice(faces, p=w / w.sum()))
        entry = {"type": kind, "product": product, "barcode": barcode}
        if product in known and barcode != "none" and rng.random() < 0.2:
            entry["damage"] = str(rng.choice(DAMAGES))
            entry["damage_face"] = barcode if rng.random() < 0.7 else str(rng.choice([f for f in FACES if f != barcode]))
        entries.append(entry)
    # 2층에 올릴 박스: 긴 박스는 빼고 1~2개 (박스가 4개면 1개)
    upper = [i for i, e in enumerate(entries) if e["type"] != "long"]
    rng.shuffle(upper)
    upper = set(upper[: int(rng.integers(1, 3)) if n > 4 else 1])
    for i, e in enumerate(entries):
        if i in upper:
            continue
        size = cfg["box_types"][e["type"]]
        for _ in range(500):
            yaw = float(rng.uniform(-90, 90))
            xy = np.array([rng.uniform(-70, 80), rng.uniform(-45, 45)])
            poly = corners(xy, size, yaw)
            if np.abs(poly[:, 1]).max() > half_w - 8 or poly[:, 0].min() < -95:  # 벨트 폭 안, 벨트 시작(-100)보다 안쪽
                continue
            if not any(overlap(poly, q, 2.0) for q, _ in layer0):
                break
        else:
            raise RuntimeError(f"seed {seed}: 1층에 {e}을 놓을 자리가 없다")
        e.update(xy=[round(float(xy[0]), 1), round(float(xy[1]), 1)], yaw=round(yaw, 1), layer=0, z=0)
        layer0.append((poly, size[2]))
    layer1 = []
    for i in sorted(upper):
        e = entries[i]
        size = cfg["box_types"][e["type"]]
        for _ in range(500):
            base_poly, _ = layer0[int(rng.integers(len(layer0)))]
            center = base_poly.mean(axis=0) + rng.uniform(-15, 15, 2)
            yaw = float(rng.uniform(-90, 90))
            poly = corners(center, size, yaw)
            under = [(q, h) for q, h in layer0 if overlap(poly, q)]
            if np.abs(poly[:, 1]).max() > half_w - 4 or any(overlap(poly, q, 2.0) for q in layer1):
                continue
            # 무게중심 아래에 받치는 박스가 있어야 한다 (가운데 점이 받침 다각형 안)
            if not any(overlap(corners(center, (6, 6), 0), q) for q, _ in under):
                continue
            break
        else:
            raise RuntimeError(f"seed {seed}: 2층에 {e}을 올릴 자리가 없다")
        e.update(xy=[round(float(center[0]), 1), round(float(center[1]), 1)], yaw=round(yaw, 1), layer=1,
                 z=max(h for _, h in under))
        layer1.append(poly)
    return entries


def trials_dir(perception: str = "gt") -> Path:
    return OUT if perception == "gt" else HERE / "out" / f"trials_{perception}"


def write_config(seed: int, perception: str = "gt") -> Path:
    cfg = load_config("workcell_line.yaml")
    pile = make_pile(seed, cfg)
    root = trials_dir(perception)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"workcell_trial_{seed:02d}.yaml"
    body = {"base": "workcell_line.yaml", "pile": pile}
    path.write_text(f"# trials.py가 만든 무작위 더미 (seed {seed})\n" + yaml.safe_dump(body, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    return path


def seeds_of(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def out_dir(seed: int, perception: str = "gt") -> Path:
    if perception == "gt":
        return HERE / "out" / f"flow_trial_{seed:02d}"
    return trials_dir(perception) / f"flow_{seed:02d}"


def run(seeds: list[int], jobs: int, perception: str = "gt", weights: str = "") -> None:
    python = sys.executable
    root = trials_dir(perception)
    queue = list(seeds)
    running: dict[int, tuple[subprocess.Popen, float]] = {}
    while queue or running:
        while queue and len(running) < jobs:
            seed = queue.pop(0)
            cfg = write_config(seed, perception)
            log = root / f"trial_{seed:02d}.log"
            cmd = [python, str(HERE / "flow_line.py"), "--config", str(cfg.relative_to(HERE)), "--no-movie"]
            if perception != "gt":
                cmd += ["--perception", perception, "--out", str(out_dir(seed, perception))]
            if weights:
                cmd += ["--weights", weights]
            running[seed] = (subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, cwd=root), time.time())
            print(f"[시작] seed {seed} ({perception})", flush=True)
            time.sleep(60)  # 두 실행이 한꺼번에 장면을 만들면 시작이 느려진다
        for seed, (proc, t0) in list(running.items()):
            if proc.poll() is not None:
                print(f"[끝] seed {seed} ({perception}): {(time.time() - t0) / 60:.1f}분, 종료 코드 {proc.returncode}", flush=True)
                del running[seed]
        time.sleep(10)


def _valid_ean13(text: str) -> bool:
    return len(text) == 13 and text.isdigit() and \
        (10 - sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(text[:12])) % 10) % 10 == int(text[12])


def _decode_barcode(images: list[np.ndarray]) -> str | None:
    """flow.decode와 같은 EAN-13 디코더. flow.py를 불러오면 Isaac Sim이 뜨므로 같은 로직만 둔다."""
    for im in images:
        for scale in (1, 2, 0.5):
            x = im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale,
                                                 interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
            _, texts, kinds, _ = _DETECTOR.detectAndDecodeWithType(cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
            for text, kind in zip(texts or (), kinds or ()):
                if kind == "EAN_13" and _valid_ean13(text):
                    return text
    return None


@functools.lru_cache(maxsize=None)
def wet_barcode_readable(product: int, size_mm: tuple[float, float, float], face: str) -> bool:
    """바코드 면에 wet 얼룩이 있을 때 손목 카메라 해상도(막대당 약 4.7px)에서 원래 EAN-13을 읽을 수 있는지 본다."""
    w_mm, h_mm = face_size_mm(face, list(size_mm))
    img = np.asarray(_draw_face(product, w_mm, h_mm, True, "wet", product * 7 + len(face)))
    px_per_mm = WRIST_PX_PER_BAR / MODULE_MM
    w, h = round(w_mm * px_per_mm), round(h_mm * px_per_mm)
    interp = cv2.INTER_CUBIC if w > img.shape[1] else cv2.INTER_AREA
    resized = cv2.resize(img, (w, h), interpolation=interp)
    return _decode_barcode([resized]) == ean13(product)[0]


def expected(entry: dict, known: set, box_types: dict | None = None) -> str:
    """기대하는 마지막 처리."""
    is_known = entry["product"] in known
    if entry["barcode"] == "none":
        final = "barcode_damage" if is_known else "hold"
    elif entry.get("damage") and is_known:
        if entry["damage"] == "wet" and entry.get("damage_face") == entry["barcode"]:
            types = box_types if box_types is not None else load_config("workcell_line.yaml")["box_types"]
            readable = wet_barcode_readable(entry["product"], tuple(types[entry["type"]]), entry["barcode"])
            final = "item_damage" if readable else "barcode_damage"
        else:
            final = "item_damage"
    else:
        final = "normal"  # 신상품은 등록한 뒤, 끝면 바코드는 정정한 뒤 다시 올려 normal
    if entry["type"] == "long" and (final != "normal" or not is_known or entry["barcode"] in ("front", "back")):
        final = "사람 호출"
    return final


def report(seeds: list[int], perception: str = "gt") -> None:
    root = trials_dir(perception)
    cfg = load_config("workcell_line.yaml")
    known = {p for p, v in cfg["products"].items() if v["db"]}
    rows, totals = [], {"boxes": 0, "ok": 0, "failed": 0, "dropped": 0, "runs": 0, "crashed": 0}
    by_kind: dict[str, list[int]] = {}
    by_type: dict[str, list[int]] = {}
    damage_seen = {"barcode_face": [0, 0], "other_face": [0, 0], "seen_face": [0, 0]}
    verdict_hits: dict[str, list[int]] = {}
    table = {"jobs": 0, "seconds": [], "picks_meanwhile": 0, "scanned_meanwhile": 0, "iou": [], "iou_depth": [], "wait": []}
    damage_scores = {"normal": [], "damaged": []}
    hidden = {"처음 DB": [0, 0], "끝난 뒤 DB": [0, 0]}
    minutes = []
    work = {k: 0 for k in ("rolls", "roll_fails", "unrollable", "end_reads", "wrist_shots", "inspect_boxes", "inspect_shots", "table_jobs", "reinducted")}
    inspect_s = 0.0
    sim_minutes = []
    perc = {"calls": 0, "found": 0, "visible": 0, "ghosts": 0, "time_s": [], "render_s": [], "infer_s": [],
            "planned": 0, "plan_pos": [], "plan_yaw": [], "plan_type_ok": 0, "plan_layer_ok": 0, "confusion": {},
            "all_boxes": 0, "all_pos": [], "all_yaw": [], "all_type_ok": 0, "all_layer_ok": 0}
    for seed in seeds:
        path = root / f"workcell_trial_{seed:02d}.yaml"
        folder = out_dir(seed, perception)
        summary = folder / "summary.json"
        if not path.exists():
            continue
        totals["runs"] += 1
        pile = yaml.safe_load(path.read_text(encoding="utf-8"))["pile"]
        if not summary.exists():
            totals["crashed"] += 1
            rows.append({"seed": seed, "crashed": True})
            continue
        data = json.loads(summary.read_text(encoding="utf-8"))
        events = [json.loads(line) for line in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if events and "wall_s" in events[-1]:
            minutes.append(events[-1]["wall_s"] / 60)
        last: dict[str, dict] = {}
        first_verdict: dict[str, str] = {}
        first_checked: dict[str, set] = {}  # 첫 판정에서 파손 검사로 본 면
        for o in data["outcomes"]:
            last[o["box"]] = o
        for ev in events:
            box = ev.get("box")
            if ev.get("kind") == "판정" and box and "verdict" in ev and box not in first_verdict:
                first_verdict[box] = ev["verdict"]["result"]
                first_checked[box] = {f.split("/")[0] for f in ev.get("faces_checked", [])}
            if ev.get("kind") == "판정" and box and "damage" in ev and box.startswith("pile"):
                i = int(box[4:])
                checked = {f.split("/")[0] for f in ev.get("faces_checked", [])}
                if not pile[i].get("damage"):
                    damage_scores["normal"].append(ev["damage"])
                elif pile[i]["damage_face"] in checked:
                    damage_scores["damaged"].append(ev["damage"])
            if ev.get("kind") == "Stage 3" and "seconds" in ev:
                table["jobs"] += 1
                table["seconds"].append(ev["seconds"])
                table["picks_meanwhile"] += ev["picks"]
                table["scanned_meanwhile"] += ev["scanned"]
                table["iou"] += ev["ious"]
                table["iou_depth"] += ev["ious_depth"]
                table["wait"].append(ev["waited"])
            if ev.get("kind") == "재인식":
                hidden[ev["stage"]][0] += bool(ev["correct"])
                hidden[ev["stage"]][1] += 1
            if ev.get("kind") == "인지" and "found" in ev:
                perc["calls"] += 1
                perc["found"] += int(ev["found"])
                perc["visible"] += int(ev["visible"])
                perc["ghosts"] += int(ev["ghosts"])
                perc["time_s"].append(float(ev["time_s"]))
                if "render_s" in ev:
                    perc["render_s"].append(float(ev["render_s"]))
                if "infer_s" in ev:
                    perc["infer_s"].append(float(ev["infer_s"]))
                for info in (ev.get("boxes") or {}).values():
                    perc["all_boxes"] += 1
                    perc["all_pos"].append(float(info["pos_mm"]))
                    perc["all_yaw"].append(float(info["yaw_deg"]))
                    perc["all_type_ok"] += bool(info["type_ok"])
                    perc["all_layer_ok"] += bool(info["layer_ok"])
            if ev.get("kind") == "인지 계획":
                perc["planned"] += 1
                perc["plan_pos"].append(float(ev["pos_mm"]))
                perc["plan_yaw"].append(float(ev["yaw_deg"]))
                perc["plan_type_ok"] += bool(ev["type_ok"])
                perc["plan_layer_ok"] += bool(ev["layer_ok"])
                if not ev["type_ok"]:
                    key = f"{ev['gt_type']}->{ev['est_type']}"
                    perc["confusion"][key] = perc["confusion"].get(key, 0) + 1
        for k in work:
            work[k] += data["stats"].get(k, 0)
        inspect_s += float(data["stats"].get("inspect_s", 0.0))
        if "sim_s" in data["stats"]:
            sim_minutes.append(data["stats"]["sim_s"] / 60)
        totals["failed"] += data["stats"]["failed"]
        totals["dropped"] += data["stats"]["dropped"]
        boxes = []
        for i, e in enumerate(pile):
            name = f"pile{i}"
            want = expected(e, known, cfg["box_types"])
            got = last.get(name, {}).get("result", "처리 안 됨")
            ok = got == want
            totals["boxes"] += 1
            totals["ok"] += ok
            kind = ("신상품" if e["product"] not in known else "DB 상품") + (", 바코드 가림" if e["barcode"] == "none" else "") + \
                   (", 파손" if e.get("damage") else "") + (", 끝면 바코드" if e["barcode"] in ("front", "back") else "")
            by_kind.setdefault(kind, [0, 0])
            by_kind[kind][0] += ok
            by_kind[kind][1] += 1
            by_type.setdefault(e["type"], [0, 0])
            by_type[e["type"]][0] += ok
            by_type[e["type"]][1] += 1
            wet_unreadable = (e.get("damage") == "wet" and e.get("damage_face") == e["barcode"]
                              and not wet_barcode_readable(e["product"], tuple(cfg["box_types"][e["type"]]), e["barcode"]))
            if e.get("damage") and e["product"] in known and not wet_unreadable:
                key = "barcode_face" if e["damage_face"] == e["barcode"] else "other_face"
                damage_seen[key][0] += first_verdict.get(name) == "item_damage"
                damage_seen[key][1] += 1
                if e["damage_face"] in first_checked.get(name, ()):
                    damage_seen["seen_face"][0] += first_verdict.get(name) == "item_damage"
                    damage_seen["seen_face"][1] += 1
            fv = first_verdict.get(name)
            want_first = "new_product" if e["product"] not in known and e["barcode"] != "none" else want
            if e["barcode"] in ("front", "back"):
                want_first = None  # 턴테이블에서 정정하거나 스캔 지점에서 끝면을 읽어 첫 판정이 갈린다. 마지막 처리로만 본다
            if want_first in ("normal", "item_damage", "barcode_damage", "hold", "new_product") and fv is not None:
                verdict_hits.setdefault(want_first, [0, 0])
                verdict_hits[want_first][0] += fv == want_first
                verdict_hits[want_first][1] += 1
            boxes.append({"box": name, "type": e["type"], "product": e["product"], "barcode": e["barcode"], "damage": e.get("damage"),
                          "damage_face": e.get("damage_face"), "expected": want, "got": got, "ok": ok, "first_verdict": fv,
                          "note": last.get(name, {}).get("note", "")})
        rows.append({"seed": seed, "boxes": boxes, "stats": data["stats"]})
    def _summary(vals: list[float]) -> dict | None:
        if not vals:
            return None
        return {"median": round(float(np.median(vals)), 3), "p95": round(float(np.percentile(vals, 95)), 3), "sum": round(float(sum(vals)), 3)}

    perc_summary = None
    if perc["calls"]:
        perc_summary = {
            "mode": perception,
            "calls": perc["calls"],
            "found": perc["found"],
            "visible": perc["visible"],
            "ghosts": perc["ghosts"],
            "time_s": _summary(perc["time_s"]),
            "render_s": _summary(perc["render_s"]),
            "infer_s": _summary(perc["infer_s"]),
            "planned": perc["planned"],
            "plan_pos_mm": _summary(perc["plan_pos"]),
            "plan_yaw_deg": _summary(perc["plan_yaw"]),
            "plan_type_ok": [perc["plan_type_ok"], perc["planned"]],
            "plan_layer_ok": [perc["plan_layer_ok"], perc["planned"]],
            "confusion": perc["confusion"],
            "all_boxes": perc["all_boxes"],
            "all_pos_mm": _summary(perc["all_pos"]),
            "all_yaw_deg": _summary(perc["all_yaw"]),
            "all_type_ok": [perc["all_type_ok"], perc["all_boxes"]],
            "all_layer_ok": [perc["all_layer_ok"], perc["all_boxes"]],
        }
    result = {"perception_mode": perception, "totals": totals, "by_kind": by_kind, "by_type": by_type,
              "damage_seen": damage_seen, "verdict_hits": verdict_hits,
              "table": {k: (v if not isinstance(v, list) else [round(float(x), 3) for x in v]) for k, v in table.items()},
              "damage_scores": damage_scores, "hidden": hidden, "minutes": minutes, "sim_minutes": sim_minutes,
              "work": work, "perception": perc_summary, "rows": rows}
    name = "report"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    def pct(a, b):
        return f"{a}/{b} ({a / b:.0%})" if b else "-"

    mode_tag = f", 인지 {perception}" if perception != "gt" else ""
    lines = [f"# 반복 실행 결과 (시뮬레이션, 두 팔 모두 5축 SO-101{mode_tag}, seed {seeds[0]}~{seeds[-1]})", "",
             f"- 실행 {totals['runs']}번 (중간에 멈춘 실행 {totals['crashed']}번), 박스 {totals['boxes']}개",
             f"- 박스가 기대한 곳으로 간 비율: {pct(totals['ok'], totals['boxes'])}",
             f"- 처리 실패 {totals['failed']}번, 떨어뜨림 {totals['dropped']}번", ""]
    if minutes:
        lines.append(f"- 실행 시간(실제 시계): 중앙값 {np.median(minutes):.0f}분, 최대 {max(minutes):.0f}분")
    if sim_minutes:
        lines.append(f"- 셀이 일한 시간(시뮬레이션 시계): 합 {sum(sim_minutes):.0f}분, 실행당 중앙값 {np.median(sim_minutes):.1f}분")
    ins_text = (f", 검사 카메라 {work['inspect_boxes']}박스/{work['inspect_shots']}장 (박스당 평균 {inspect_s / work['inspect_boxes']:.1f}초)"
                if work["inspect_boxes"] else "")
    lines += [f"- Arm 2 동작: 굴리기 {work['rolls']}번 (실패 {work['roll_fails']}번), 굴릴 수 없어 건너뜀 {work['unrollable']}번, "
              f"끝면에서 바로 읽음 {work['end_reads']}번, 손목 카메라 촬영 {work['wrist_shots']}번{ins_text}, 턴테이블 {work['table_jobs']}번, "
              f"다시 올림 {work['reinducted']}번", ""]
    lines += ["## 박스 유형별", "", "| 유형 | 기대한 곳으로 감 |", "|---|---|"]
    lines += [f"| {k} | {pct(*v)} |" for k, v in sorted(by_kind.items())]
    lines += ["", "## 박스 크기별", "", "| 크기 | 기대한 곳으로 감 |", "|---|---|"]
    lines += [f"| {k} {cfg['box_types'][k]} | {pct(*v)} |" for k, v in sorted(by_type.items())]
    lines += ["", "## 첫 판정 정답률", "", "| 기대한 첫 판정 | 맞음 |", "|---|---|"]
    lines += [f"| {k} | {pct(*v)} |" for k, v in sorted(verdict_hits.items())]
    lines += ["", "## 파손 찾기", "",
              f"- 바코드 면의 파손: {pct(*damage_seen['barcode_face'])}을 첫 판정에서 item_damage로 찾음",
              f"- 다른 면의 파손: {pct(*damage_seen['other_face'])}",
              f"- 파손된 면을 카메라로 본 경우: {pct(*damage_seen['seen_face'])}"]
    if damage_scores["normal"]:
        lines.append(f"- 바뀐 자리 비율: 파손 없는 박스 최대 {max(damage_scores['normal']):.1%}, "
                     f"파손된 면을 본 박스 최소 {min(damage_scores['damaged'], default=float('nan')):.1%} (기준 1%)")
    if table["jobs"]:
        lines += ["", "## 턴테이블 고정 카메라", "",
                  f"- 촬영 {table['jobs']}번, 한 번에 중앙값 {np.median(table['seconds']):.0f}초 (시뮬레이션 시간)",
                  f"- 촬영하는 동안 팔이 한 일: 집기 {table['picks_meanwhile']}번, 판정 {table['scanned_meanwhile']}개",
                  f"- 팔이 화면을 가려 기다린 시간: 합 {sum(table['wait']):.0f}초",
                  f"- 자동 라벨 IoU (색 차이): 평균 {np.mean(table['iou']):.3f}, 최소 {min(table['iou']):.3f}. "
                  f"비교용 깊이 차이 {np.mean(table['iou_depth']):.3f}"]
    if hidden["처음 DB"][1]:
        lines += ["", "## 바코드를 가린 박스를 외관만으로 알아보기", "",
                  f"- 처음 DB: {pct(*hidden['처음 DB'])}, 흐름이 끝난 뒤 DB(신상품 등록 후): {pct(*hidden['끝난 뒤 DB'])}"]
    if perc_summary:
        ts = perc_summary["time_s"]
        lines += ["", f"## 상부 RGB-D 인지 ({perception})", "",
                  f"- 인지 호출 {perc_summary['calls']}회: 찾은 박스 / 보이는 박스 {pct(perc_summary['found'], perc_summary['visible'])}, 유령 {perc_summary['ghosts']}개",
                  f"- 렌더+추론 시간: 합 {ts['sum']:.1f}초, 1회 중앙값 {ts['median'] * 1000:.0f}ms / 95% {ts['p95'] * 1000:.0f}ms"]
        if perc_summary["planned"]:
            pp, py = perc_summary["plan_pos_mm"], perc_summary["plan_yaw_deg"]
            lines += [f"- 계획에 쓴 박스 ({perc_summary['planned']}회): 위치 오차 중앙값 {pp['median']:.2f}mm / 95% {pp['p95']:.2f}mm, "
                      f"방향 오차 중앙값 {py['median']:.2f}도 / 95% {py['p95']:.2f}도",
                      f"- 계획에 쓴 박스 정확도: 종류 맞음 {pct(*perc_summary['plan_type_ok'])}, 층 맞음 {pct(*perc_summary['plan_layer_ok'])}"]
            if perc_summary["confusion"]:
                conf = ", ".join(f"{k} {v}회" for k, v in sorted(perc_summary["confusion"].items(), key=lambda x: -x[1]))
                lines.append(f"- 계획에 쓴 박스 종류 혼동: {conf}")
        if perc_summary["all_boxes"]:
            ap, ay = perc_summary["all_pos_mm"], perc_summary["all_yaw_deg"]
            lines += [f"- 인지된 모든 박스 ({perc_summary['all_boxes']}개): 위치 오차 중앙값 {ap['median']:.2f}mm / 95% {ap['p95']:.2f}mm, "
                      f"방향 오차 중앙값 {ay['median']:.2f}도 / 95% {ay['p95']:.2f}도, "
                      f"종류 맞음 {pct(*perc_summary['all_type_ok'])}, 층 맞음 {pct(*perc_summary['all_layer_ok'])}"]
    lines += ["", "## 기대와 다른 박스", "", "| seed | 박스 | 상품 | 크기 | 바코드 | 파손 | 기대 | 결과 | 첫 판정 | 메모 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("crashed"):
            lines.append(f"| {r['seed']} | - | - | - | - | - | - | 실행이 멈춤 | - | - |")
            continue
        for b in r["boxes"]:
            if not b["ok"]:
                hurt = f"{b['damage']}({b['damage_face']})" if b["damage"] else "-"
                lines.append(f"| {r['seed']} | {b['box']} | {b['product']} | {b['type']} | {b['barcode']} | {hurt} | {b['expected']} | "
                             f"{b['got']} | {b['first_verdict']} | {b['note'][:60]} |")
    (root / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["make", "run", "report"])
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--perception", choices=("gt", "mask", "model"), default="gt",
                    help="Stage 1 인지 방식 (gt: out/trials, mask: out/trials_mask, model: out/trials_model)")
    ap.add_argument("--weights", default="", help="분할 모델 가중치 경로 (model 모드)")
    a = ap.parse_args()
    seeds = seeds_of(a.seeds)
    if a.what == "make":
        for seed in seeds:
            path = write_config(seed, a.perception)
            pile = yaml.safe_load(path.read_text(encoding="utf-8"))["pile"]
            print(path.name, [f"{e['type']}/p{e['product']}/{e['barcode']}" + (f"/{e['damage']}@{e['damage_face']}" if e.get("damage") else "")
                              + f"/L{e['layer']}" for e in pile])
    elif a.what == "run":
        run(seeds, a.jobs, a.perception, a.weights)
        report(seeds, a.perception)
    else:
        report(seeds, a.perception)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
