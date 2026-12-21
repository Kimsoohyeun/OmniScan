"""실물과 대조할 Isaac 작업 셀 두 구성. 준비와 집계에는 Isaac Sim이 필요 없다."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from incline import belt_center, geometry
from config import HERE, load_config
from trial_batch import digest, validate_end


def build_config(profile: str, case: str, with_pusher: bool = False, pile_from: Path | None = None,
                 workcell: str | Path = "workcell_line.yaml", *, with_side_camera: bool = False) -> dict:
    """입력 더미와 장비를 독립해서 고른다. 전체 구성의 원본 설정은 바꾸지 않는다."""
    cfg = load_config(workcell)
    if pile_from is not None:
        # 저장된 실험에서 장비 설정까지 따라오지 않게 한다.
        saved = yaml.safe_load(pile_from.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or not isinstance(saved.get("pile"), list) or not saved["pile"]:
            raise ValueError("박스가 있는 pile 목록이 필요합니다.")
        for b in saved["pile"]:
            if not isinstance(b, dict) or not {"product", "type", "barcode", "xy", "yaw", "layer"} <= b.keys():
                raise ValueError("일렬 배치용 박스 정보가 부족합니다.")
            if b["type"] != cfg["products"][b["product"]]["type"] or len(b["xy"]) != 2:
                raise ValueError("상품 종류 또는 초기 좌표를 확인하세요.")
        cfg["pile"] = saved["pile"]
    else:
        cfg["pile"] = cases(cfg)[case]

    if profile == "full":
        if with_pusher:
            raise ValueError("전체 구성에는 푸셔가 이미 포함됩니다.")
        return cfg
    if profile != "basic":
        raise ValueError(profile)
    cfg["equipment_profile"] = "basic"
    cfg["recovery_slot_margin_mm"] = 30
    cameras = cfg["cameras"]
    cfg["cameras"] = {"top": cameras["top"]}
    if with_side_camera and "support" in cameras:
        cfg["cameras"]["support"] = cameras["support"]
    for key in ("turntable", "flip_plate", "slot_box", "table_box"):
        cfg.pop(key, None)
    cfg["isolation"]["trays"] = []
    for key in ("jaw_wedge", "finger_trim", "finger_thickness"):
        cfg["grasp"].pop(key, None)
    if not with_pusher:
        cfg["arm1"].pop("pusher", None)
    return cfg


def cases(cfg: dict) -> dict:
    def box(x=0, y=0, yaw=15, product=0, face="top", z=0, layer=None, pitch=0.0):
        entry = dict(type=cfg["products"][product]["type"], product=product, barcode=face,
                     xy=[x, y], yaw=yaw, layer=int(z > 0) if layer is None else layer, z=z)
        if pitch:
            entry["pitch_deg"] = pitch
        return entry

    # 윗 상자의 앞쪽 아랫변은 벨트에, 뒤쪽 아랫면은 flat 박스의 앞 모서리에 닿게 한다.
    pitch = 25.0
    angle = math.radians(pitch)
    length, _, height = cfg["box_types"]["standard"]
    flat_length, _, flat_height = cfg["box_types"]["flat"]
    flat_x = -50.0
    edge = flat_x + flat_length / 2
    x = edge + flat_height / math.tan(angle) - length / 2 * math.cos(angle) + height / 2 * math.sin(angle)

    return {
        "single": [box()],
        "pair": [box(-5, -21, 0), box(5, 21, 0, product=2)],
        "stack": [box(yaw=0), box(10, 0, 0, product=2, face="side", z=40)],
        "stack-three": [box(-10, yaw=0), box(0, yaw=0, product=2, z=40),
                        box(8, yaw=0, product=7, z=80, layer=2)],
        "stack-leaning": [box(flat_x, yaw=0, product=5), box(x, yaw=0, layer=1, pitch=pitch)],
        "stack-overhang": [box(yaw=0, product=7), box(4, yaw=0, z=25)],
        "side": [box(face="side")],
        "bottom": [box(face="bottom")],
        "end": [box(x=10, yaw=0, product=1, face="front")],
        "new": [box(product=3)],
        "line": cfg["pile"],
    }


def configure_feeding(cfg: dict, feeding: str) -> None:
    """같은 더미를 벨트 위 또는 고정 투입대 위에 배치하는 Stage 1 시험."""
    cfg["advance_for_room"] = True
    if feeding != "staging":
        return
    stage = cfg["feed_stage_mm"] = 250
    belt = cfg["belt"]
    seam = belt_center(belt) - belt["length"] / 2
    cfg["pile_zone_xy"][0] = seam - stage / 2
    cfg["arm1"]["axis_xy"][0] = seam - 45
    cam = cfg["cameras"]["top"]
    cam["eye"] = [belt_center(belt) - stage / 2, 60, 760]
    cam["target"] = [cam["eye"][0], 60, 0]


def configure_stage1_guard(cfg: dict, guard: str, *, for_lift_camera: bool = False) -> None:
    side_planning = guard in ("side", "both")
    if side_planning or for_lift_camera:
        x = belt_center(cfg["belt"]) - cfg.get("feed_stage_mm", 0) / 2
        cfg["cameras"].setdefault("support", {
            "eye": [x, -660, 175], "target": [x, 0, 35], "hfov": 64, "resolution": [832, 480],
        })
    if for_lift_camera and not side_planning:
        cfg["side_support_planning"] = False
    cfg["guard_double_lift"] = guard in ("lift", "both") or for_lift_camera


def fingerprint(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare(root: Path, cfg: dict, case: str, perception: str, weights: Path | None) -> Path:
    profile = cfg.get("equipment_profile", "full")
    folder = root / profile / case
    folder.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=folder, prefix=perception + "-")).resolve()
    (run / "workcell.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    scene = {k: cfg[k] for k in ("pile", "pile_zone_xy", "box", "box_types", "content", "belt")}
    if "test_offset_y" in cfg:
        scene["test_offset_y"] = cfg["test_offset_y"]
    if "feed_stage_mm" in cfg:
        scene["feed_stage_mm"] = cfg["feed_stage_mm"]
    weights_hash = digest(weights) if weights else None
    manifest = {
        "profile": profile, "case": case, "perception": perception, "pusher": bool(cfg["arm1"].get("pusher")),
        "cameras": sorted(cfg["cameras"]), "stage1_only": profile == "basic",
        "scene_sha256": fingerprint(scene), "config_sha256": fingerprint(cfg),
        "weights_sha256": weights_hash,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))},
    }
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run


def measurements(name: str, summary: dict, events: list[dict]) -> dict:
    """마지막 놓기와 정렬을 구분한다. 들어 올린 뒤 놓기에 실패했으면 놓기 오차는 비워 둔다."""
    outcomes = [o for o in summary["outcomes"] if o["box"] == name]
    lined = name in summary["lined_up_ids"]
    result = outcomes[-1]["result"] if outcomes else "미처리"
    if not outcomes and lined and summary["stats"]["stage1_only"]:
        result = "lined_up"
    row = {"정렬": int(lined), "결과": result, "근거": "flow/log.jsonl"}
    for field, key in (("정렬 후 첫 촬영 판독", "first_pass_reads"), ("최종 판독", "final_barcode_reads")):
        if name in summary[key]:
            row[field] = int(summary[key][name])
    for e in events:
        if e.get("sim_box", e.get("box")) != name:
            continue
        if e["kind"] == "밀기":
            row.update({"밀기 명령_mm": e["planned"], "밀린 거리_mm": round(e["moved"], 2)})
        if e["kind"] == "Stage 1" and "slot" in e and result != "떨어뜨림":
            x, y = e["center"][:2]
            row.update({"놓기 목표_x_mm": e["slot"], "놓기_x_mm": x, "놓기_y_mm": y,
                        "놓기 오차_mm": round(math.hypot(x - e["slot"], y), 2), "놓기 각도_deg": e["yaw_deg"]})
    return row


def write_sheet(run: Path) -> None:
    """초기 배치와 실측 기록란을 남긴다. 실측값이 적힌 파일을 재생성하지 않는다."""
    cfg = load_config(run / "workcell.yaml")
    meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    summary_path = run / "flow/summary.json"
    summary = None
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        events = [json.loads(line) for line in (run / "flow/log.jsonl").read_text(encoding="utf-8").splitlines()]
        validate_end(events, summary["stats"])
        if "test_offset_y" in cfg and [e.get("offset") for e in events if e["kind"] == "시험"] != [cfg["test_offset_y"]]:
            raise ValueError("첫 놓기 횡변위 시험 누락 또는 중복")
        if meta["config_sha256"] != fingerprint(cfg) or summary["stats"]["perception"] != meta["perception"]:
            raise ValueError("실행 설정 또는 인지 방식 불일치")
        if summary["stats"]["input_boxes"] != len(cfg["pile"]) or summary["stats"]["stage1_only"] != meta["stage1_only"]:
            raise ValueError("실행 결과가 요청한 박스 수 또는 구성과 다릅니다.")
    fields = ["구성", "사례", "푸셔", "인지", "배치_SHA256", "박스", "상품", "크기_mm", "바코드 면",
              "초기_x_mm", "초기_y_mm", "바닥_z_mm", "초기_yaw_deg", "구분", "밀기 명령_mm", "밀린 거리_mm",
              "놓기 목표_x_mm", "놓기_x_mm", "놓기_y_mm", "놓기 오차_mm", "놓기 각도_deg", "정렬",
              "정렬 후 첫 촬영 판독", "최종 판독", "결과", "증상", "원인 가설", "변경 사항", "근거"]
    px, py = cfg["pile_zone_xy"]
    with (run / "compare.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for i, b in enumerate(cfg["pile"]):
            name = f"pile{i}"
            dims = cfg["box_types"][b["type"]]
            row = {"구성": meta["profile"], "사례": meta["case"], "푸셔": int(meta["pusher"]), "인지": meta["perception"],
                   "배치_SHA256": meta["scene_sha256"], "박스": name, "상품": b["product"],
                   "크기_mm": "×".join(map(str, dims)), "바코드 면": b["barcode"],
                   "초기_x_mm": px + b["xy"][0], "초기_y_mm": py + b["xy"][1], "초기_yaw_deg": b["yaw"],
                   "바닥_z_mm": b["z"] if "z" in b else b["layer"] * cfg["box"]["size"][2]}
            sim = measurements(name, summary, events) if summary is not None else {"결과": "미실행"}
            writer.writerow(row | {"구분": "시뮬레이션"} | sim)
            for phase in ("실물 최초", "실물 수정 후"):
                writer.writerow(row | {"구분": phase})


def command(run: Path, cfg: dict, perception: str, weights: Path | None) -> list[str]:
    cmd = [sys.executable, str(HERE / "flow_line.py"), "--config", str(run / "workcell.yaml"),
           "--out", str(run / "flow"), "--no-movie", "--perception", perception]
    if cfg.get("equipment_profile") == "basic":
        # 오프라인 재생(Replay)과 같은 밀기 규칙을 쓴다.
        cmd.extend(["--stage1-only", "--push-lookahead", "0"])
    if perception != "gt":
        cmd.append("--save-rgbd")
    if weights:
        cmd.extend(["--weights", str(weights.resolve())])
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("basic", "full"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", choices=cases(load_config("workcell_line.yaml")), default="single")
    inputs.add_argument("--pile-from", type=Path, help="과거 실험 YAML의 pile만 가져오기")
    parser.add_argument("--with-pusher", action="store_true", help="기본 구성의 Arm 1에 푸셔 추가")
    parser.add_argument("--perception", choices=("gt", "mask", "model"), default="gt")
    parser.add_argument("--weights", type=Path, help="분할 가중치 (기본 out/seg/model_v2.pt)")
    parser.add_argument("--workcell", type=Path, help="실측 배치와 카메라 보정값을 담은 작업 셀 YAML")
    parser.add_argument("--arm-riser-mm", type=float, help="팔 받침의 실측 높이. 적층 시험의 +20mm 대신 적용")
    parser.add_argument("--downhill-deg", type=float, help="진행 방향 내리막은 양수, 오르막은 음수")
    parser.add_argument("--test-offset-y", type=int, choices=(-40, 40),
                        help="basic pair 모델 시험 전용. 첫 놓기 후 y 변위(mm) 주입")
    parser.add_argument("--feeding", choices=("advance", "staging"),
                        help="Stage 1 자리 확보 이송 또는 후방 고정 투입대 시험")
    parser.add_argument("--stage1-guard", choices=("side", "lift", "both"),
                        help="측면 깊이 확인, 이중 들림 중단 또는 둘 다")
    parser.add_argument("--stack-recovery", action="store_true",
                        help="기본 model 구성에서 하류 방향 적층 밀기 시험. 실측 배치 미지정 시 팔 받침 +20mm")
    parser.add_argument("--rgbd-lift-guard", action="store_true",
                        help="측면 RGB-D 측정으로 이중 들림과 관측 불확실 시 운반 중단 시험")
    parser.add_argument("--prepare-only", action="store_true", help="Isaac을 켜지 않고 설정과 비교표 작성")
    args = parser.parse_args()
    if args.stack_recovery:
        if (args.profile, args.perception) != ("basic", "model") or args.feeding == "staging" or args.test_offset_y:
            parser.error("--stack-recovery는 기본 model 구성의 벨트 위 적층 시험에 사용합니다.")
        args.with_pusher, args.feeding, args.stage1_guard = True, "advance", "both"
    if args.rgbd_lift_guard:
        if (args.profile, args.perception) != ("basic", "model"):
            parser.error("--rgbd-lift-guard는 기본 model 구성에서 사용합니다.")
    if args.arm_riser_mm is not None and (not math.isfinite(args.arm_riser_mm) or args.arm_riser_mm < 0):
        parser.error("--arm-riser-mm에 음수가 아닌 유한한 실측 높이를 지정하세요.")
    if args.weights and args.perception != "model":
        parser.error("--weights는 --perception model에만 사용합니다.")
    weights = None
    if args.perception == "model":
        weights = args.weights or HERE / "out/seg/model_v2.pt"
        if not weights.is_file():
            parser.error("분할 가중치 파일을 --weights로 지정하세요.")
    try:
        cfg = build_config(args.profile, args.case, args.with_pusher, args.pile_from,
                           args.workcell.resolve() if args.workcell else "workcell_line.yaml",
                           with_side_camera=args.stage1_guard in ("side", "both") or args.rgbd_lift_guard)
        if args.downhill_deg is not None:
            cfg["belt"]["downhill_deg"] = args.downhill_deg
        if "downhill_deg" in cfg["belt"]:
            geometry(cfg["belt"], cfg["plane_height"])
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as e:
        parser.error(str(e))
    case = "replay" if args.pile_from else args.case
    if args.feeding:
        if (args.profile, args.perception) != ("basic", "model") or args.test_offset_y:
            parser.error("--feeding은 기본 구성 model 재검증에만 사용합니다.")
        configure_feeding(cfg, args.feeding)
        case += f"-{args.feeding}"
    if args.stage1_guard or args.rgbd_lift_guard:
        if (args.profile, args.perception) != ("basic", "model"):
            parser.error("--stage1-guard는 기본 구성 model에서 지원합니다.")
        guard = args.stage1_guard or "lift"
        configure_stage1_guard(cfg, guard, for_lift_camera=args.rgbd_lift_guard)
        case += f"-guard-{guard}"
    if args.stack_recovery:
        cfg["stack_recovery"] = True
        if args.workcell is None and args.arm_riser_mm is None:
            cfg["arm_riser"] += 20
        case += "-stack-recovery"
    if args.arm_riser_mm is not None:
        cfg["arm_riser"] = args.arm_riser_mm
    if args.rgbd_lift_guard:
        cfg["lift_guard_source"] = "rgbd"
        case += "-rgbd-lift"
    if args.test_offset_y:
        if (args.profile, case, args.perception, args.with_pusher) != ("basic", "pair", "model", True):
            parser.error("횡변위 시험은 basic --case pair --perception model --with-pusher 전용입니다.")
        cfg["test_offset_y"] = args.test_offset_y
        case = f"pair-offset-{args.test_offset_y:+d}"
    run = prepare(HERE / "out/sim2real", cfg, case, args.perception, weights)
    print(f"실행 폴더 {run}", flush=True)
    if args.perception == "gt":
        print("시뮬레이터 정답값 대조군입니다. RGB-D 인지 시험에는 --perception model을 쓰세요.", flush=True)
    if args.prepare_only:
        write_sheet(run)
        return 0
    result = subprocess.run(command(run, cfg, args.perception, weights), cwd=run)
    if result.returncode or not (run / "flow/summary.json").is_file():
        print("시뮬레이션이 완료되지 않았습니다. 실행 로그를 확인하세요.", file=sys.stderr)
        return 1
    write_sheet(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
