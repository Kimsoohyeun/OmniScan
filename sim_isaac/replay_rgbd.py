"""기본 구성의 상부 RGB-D 관측에서 Stage 1 판단을 재생한다. 모터를 구동하지 않는다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import perception
from cell_logic import Tray
from config import load_config
from lift_rgbd import verify_lift_log
from so101 import GRIP_DEPTH, OPEN_GAP, So101, finger_spec, grip_offset
from stage1_plan import Stage1Planning, Tracks
from sim2real import fingerprint
from trial_batch import digest, validate_end


class Replay(Stage1Planning):
    perception = "model"
    no_push = False

    def __init__(self, cfg, kin=None):
        if cfg.get("equipment_profile") != "basic":
            raise ValueError("basic 장비 설정이 필요합니다.")
        self.cfg = cfg
        self.z0 = cfg["plane_height"]
        self.size = tuple(cfg["box"]["size"])
        self.depth = cfg["grasp"]["depth"]
        self.grip_h = self.size[2] - self.depth + GRIP_DEPTH
        self.finger_trim, _ = finger_spec(cfg)
        arm = cfg["arm1"]
        self.blade = arm.get("pusher")
        self.kinematics = {"arm1": kin or So101(arm["axis_xy"], arm["facing"], self.z0 + cfg["arm_riser"],
                                               finger_trim=self.finger_trim)}
        self.scan_xy = cfg["scan_slot_xy"]
        self.belt_start = cfg["belt"]["center_x"] - cfg["belt"]["length"] / 2
        self.tray = Tray(1e4, self.z0, self.z0)
        self.slot_xs = self.slot_band()
        self._perc_cam = perception.camera(cfg)
        self.reset_history()

    def reset_history(self):
        self.tracks = Tracks()
        self.pick_fails = {}
        self._stage1_picks = {}
        self._prep_pushes = 0
        self._retry_depth = False
        self._stack_push_used = False

    def plan_log(self, *args, **kwargs):
        pass

    def grip_offset(self, width):
        return grip_offset(width, trim=self.finger_trim)

    def open_gap(self, width):
        return min(OPEN_GAP, width + 20.0)

    def step(self, depth, masks, side_depth=None):
        width, height = self.cfg["cameras"]["top"]["resolution"]
        if depth.shape != (height, width) or not np.isfinite(depth).all() or not np.any(depth > 0):
            raise ValueError("상부 카메라의 깊이(mm)와 해상도를 확인하세요.")
        # 상부 카메라와 벨트 사이의 거리로 단위를 확인한다. 0은 깊이 결측이다.
        camera_height = float(self._perc_cam["eye"][2] - self.z0)
        typical_depth = np.median(depth[depth > 0])
        if (depth < 0).any() or not 0.2 * camera_height <= typical_depth <= 5 * camera_height:
            raise ValueError("카메라 설치 높이와 맞지 않는 깊이입니다. 단위(mm)를 확인하세요.")
        if masks.ndim != 3 or masks.shape[1:] != depth.shape or masks.dtype != bool:
            raise ValueError("분할 마스크는 (개수, 높이, 너비) 모양의 bool 배열이어야 합니다.")
        _, boxes = self.observe(depth, masks, side_depth)
        if self.depth_decision:
            return {"tracks": {}, "decision": self.depth_decision}
        state = self.lined_up(boxes)
        todo = [b for b in boxes if not state[b.id]]
        decision = {"action": "aligned" if boxes else "empty"}
        if todo:
            decision, payload = next(self.basic_choices(boxes, todo))
            if decision["action"] in ("pick", "push", "split"):
                self.note_command(decision, boxes, push=payload if decision["action"] == "push" else None)
        return {"tracks": self.observations(boxes), "decision": decision}


def recorded_push_lookahead(log: Path) -> int:
    if log.is_file():
        with log.open(encoding="utf-8") as events:
            for line in events:
                event = json.loads(line)
                if event["kind"] == "시작" and "push_lookahead" in event:
                    return event["push_lookahead"]
    # 이 값을 기록하지 않은 예전 실행은 준비 밀기를 끈 규칙으로 재생한다.
    return 0


def replay(cfg, folder, *, reverse=False, predict=None, kin=None, independent=False):
    planner = Replay(cfg, kin)
    planner.push_lookahead = recorded_push_lookahead(folder.parent / "log.jsonl")
    frames = sorted(folder.glob("step_*.npz"), key=lambda p: int(p.stem[5:]))
    if not frames:
        raise ValueError("step_*.npz 관측 파일이 없습니다.")
    rows = []
    for number, path in enumerate(frames, 1):
        if int(path.stem[5:]) != number:
            raise ValueError(f"관측 순번 불일치 ({number}, {path.name})")
        with np.load(path, allow_pickle=False) as frame:
            depth = frame["depth_mm"]
            if predict is None:
                masks = frame["masks"]
            else:
                rgb = frame["rgb"]
                if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
                    raise ValueError("깊이에 정합한 RGB uint8 영상이 필요합니다.")
                masks = np.asarray([p["mask"] for p in predict(rgb)], bool).reshape(-1, *depth.shape)
            if independent:
                planner.reset_history()
            side = frame["side_depth_mm"] if "side_depth_mm" in frame else None
            rows.append({"frame": number, **planner.step(depth, masks[::-1] if reverse else masks, side)})
    return rows


def feedback(rows):
    """명령 목표에서 다음 RGB-D 관측까지의 평면 잔차. 정답 좌표는 쓰지 않는다."""
    results = []
    for i, row in enumerate(rows):
        cmd = row["decision"]
        action = cmd["action"]
        if action not in ("push", "pick"):
            continue
        track = cmd["track"]
        if i + 1 == len(rows) or rows[i + 1]["frame"] != row["frame"] + 1:
            raise ValueError(f"{row['frame']}번 동작 직후 관측 누락")
        after = rows[i + 1]
        if after["decision"]["action"] == "recapture":
            if i + 2 >= len(rows) or rows[i + 2]["frame"] != after["frame"] + 1:
                raise ValueError("재촬영 결과 누락")
            after = rows[i + 2]
        if after["decision"]["action"] == "stop":
            results.append({"frame": row["frame"], "action": action, "track": track,
                            "error_mm": None, "next_action": "stop", "reason": after["decision"].get("reason")})
            continue
        if action == "push" and "height" in cmd:
            # 밀기 전 한 트랙이 여러 상자일 수 있어 새 검출과의 위치 오차를 채점하지 않는다.
            results.append({"frame": row["frame"], "action": action, "track": track, "error_mm": None,
                            "next_action": after["decision"]["action"], "reason": "stack_push_reobserved"})
            continue
        if track not in after["tracks"]:
            raise ValueError(f"{after['frame']}번 관측에서 {track} 추적 소실")
        if action == "push":
            start = np.asarray(row["tracks"][track][:2])
            target = start + np.asarray(cmd["direction"]) * cmd["distance"]
        else:
            target = np.array([cmd["slot"], 0.0])
        observed = np.asarray(after["tracks"][track][:2])
        delta = observed - target
        if not np.isfinite(delta).all():
            raise ValueError("재관측 좌표 오류")
        nxt = after["decision"]
        results.append({"frame": row["frame"], "action": action, "track": track,
                        "target_xy_mm": target.round(2).tolist(), "observed_xy_mm": observed.tolist(),
                        "delta_xy_mm": delta.round(2).tolist(), "error_mm": round(float(np.linalg.norm(delta)), 2),
                        "next_action": nxt["action"], "next_track": nxt.get("track")})
    return results


def compare(rows, log):
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    validate_end(events)
    recorded = [(e["frame"], e["tracks"], e["decision"]) for e in events if e["kind"] == "관측 판단"]
    actual = [(row["frame"], row["tracks"], row["decision"]) for row in rows]
    if not actual or actual != recorded:
        raise ValueError(f"실행과 재생 판단 불일치. 실행 {recorded}, 재생 {actual}")
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, help="workcell.yaml과 flow/perception/이 있는 폴더")
    ap.add_argument("--feedback", action="store_true", help="밀기·놓기 목표 대비 다음 관측의 위치 차이를 출력")
    ap.add_argument("--reverse", action="store_true", help="프레임마다 마스크 순서를 뒤집는다")
    ap.add_argument("--check", action="store_true", help="재생이 끝난 뒤 실행 당시 판단과 대조한다")
    ap.add_argument("--weights", type=Path, help="저장 마스크 대신 RGB에서 분할을 다시 실행한다")
    ap.add_argument("--independent", action="store_true", help="모터 미구동 녹화에서 각 프레임을 독립 판단")
    args = ap.parse_args()
    if args.independent and (args.check or args.feedback):
        ap.error("--independent에서는 실제 동작 이력을 대조할 수 없습니다.")

    try:
        cfg = load_config((args.run / "workcell.yaml").resolve())
        manifest = args.run / "manifest.json"
        if manifest.is_file():
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if fingerprint(cfg) != meta["config_sha256"]:
                ap.error("실행 당시의 설정과 다릅니다.")
            if meta["perception"] != "model" and not args.weights:
                ap.error("model 관측 또는 RGB 재분할용 --weights가 필요합니다.")
            if args.weights and meta.get("weights_sha256") and digest(args.weights) != meta["weights_sha256"]:
                ap.error("실행 당시의 분할 가중치와 다릅니다.")
        elif not args.weights:
            ap.error("마스크 출처 확인용 manifest.json이 없습니다. RGB에서 다시 분할하려면 --weights를 지정하세요.")
        if args.weights:
            import seg_train
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = seg_train.load_model(args.weights, device=device)

            def predict(rgb):
                return seg_train.predict(model, rgb, device=device)
        else:
            predict = None
        rows = replay(cfg, args.run / "flow/perception", reverse=args.reverse, predict=predict, independent=args.independent)
        if args.check:
            events = compare(rows, args.run / "flow/log.jsonl")
            if cfg.get("lift_guard_source") == "rgbd":
                verify_lift_log(cfg, args.run / "flow/lift_rgbd", events, reverse=args.reverse)
        for row in feedback(rows) if args.feedback else rows:
            print(json.dumps(row, ensure_ascii=False))
    except (ValueError, OSError, KeyError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
