"""Isaac 반복 실험의 실행 단위 보관과 집계 전 검증."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from config import load_config


def check_seeds(seeds: list[int]) -> None:
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("서로 다른 0 이상의 seed를 한 개 이상 지정하세요.")


def new_folder(parent: Path, mode: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=parent, prefix=mode + "-")).resolve()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_trial(config: Path, folder: Path, *, expected: dict | None, stage1_only: bool, baseline: bool):
    """실행 자체의 결손과 정상 실행 중의 미처리 박스를 구분한다."""
    if expected is not None:
        if digest(config) != expected["config_sha256"]:
            raise ValueError("실행 당시의 설정과 다름")
        status = json.loads((config.parent / expected["exit"]).read_text(encoding="utf-8"))
        if type(status["returncode"]) is not int or status["returncode"] != 0:
            raise ValueError(f"실행 종료 코드 {status['returncode']}")
        if set(status.get("outputs", {})) != {"summary.json", "log.jsonl"}:
            raise ValueError("실행 결과 해시 누락")
        for name, sha in status["outputs"].items():
            if digest(folder / name) != sha:
                raise ValueError(f"{name} 실행 직후의 파일과 다름")
    cfg = load_config(config.resolve())
    pile = cfg["pile"]
    if not isinstance(pile, list) or not pile:
        raise ValueError("초기 더미 누락")
    data = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    stats = data["stats"]
    outcomes = data["outcomes"]
    if not isinstance(stats, dict) or not isinstance(outcomes, list):
        raise ValueError("summary.json 형식 오류")
    ids = {f"pile{i}" for i in range(len(pile))}
    if any(o["box"] not in ids or not o.get("result") for o in outcomes):
        raise ValueError("입력에 없는 박스 또는 처리 결과 누락")
    if stats.get("input_boxes", len(pile)) != len(pile):
        raise ValueError("입력 박스 수 불일치")
    if stats.get("baseline", False) != baseline or stats.get("stage1_only", False) != stage1_only:
        raise ValueError("실험 단계 불일치 (--stage1-only 여부 확인)")
    for key in ("failed", "dropped", "line_picks", "stage1_pick_successes", "stage1_pick_attempts",
                "human_removed", "lined_up_boxes", "first_pass_reads", "final_reads", "baseline_reads", "tray_emptied"):
        value = stats[key] if key in ("failed", "dropped") else stats.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} 집계 오류")
    for key in ("human_removed", "lined_up_boxes", "first_pass_reads", "final_reads", "baseline_reads", "tray_emptied"):
        if stats.get(key, 0) > len(ids):
            raise ValueError(f"{key} 입력 수 초과")
    if "tray_emptied_boxes" in stats:
        emptied = stats["tray_emptied_boxes"]
        if (not isinstance(emptied, list) or any(not isinstance(b, str) for b in emptied)
                or not set(emptied) <= ids or len(emptied) != len(set(emptied))
                or len(emptied) != stats.get("tray_emptied", 0)):
            raise ValueError("격리 트레이에서 비운 ID와 집계 불일치")
    if "stage1_pick_attempts" in stats and not 0 <= stats.get("line_picks", 0) <= stats["stage1_pick_successes"] <= stats["stage1_pick_attempts"]:
        raise ValueError("들어 올림과 놓기 횟수 불일치")
    if expected is not None:
        for key, value in expected["flags"].items():
            if stats[key] != value:
                raise ValueError(f"{key} 실행 조건 불일치")
        if stats["input_boxes"] != len(pile):
            raise ValueError("입력 박스 수 불일치")
        lined = data["lined_up_ids"]
        if not set(lined) <= ids or len(set(lined)) != len(lined) or stats["lined_up_boxes"] != len(lined):
            raise ValueError("정렬 ID와 집계 불일치")
        for key in ("stage1_pick_attempts", "stage1_pick_successes", "line_picks", "human_removed"):
            if key not in stats:
                raise ValueError(f"{key} 누락")
        removed = stats["human_removed_boxes"]
        if not set(removed) <= ids or len(removed) != len(set(removed)) or len(removed) != stats["human_removed"]:
            raise ValueError("사람이 치운 ID와 집계 불일치")
    events = [json.loads(line) for line in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_end(events, stats)
    return cfg, data, events


def validate_end(events, stats=None):
    if any(not isinstance(ev, dict) or not ev.get("kind") for ev in events):
        raise ValueError("log.jsonl 사건 형식 오류")
    end = [ev for ev in events if ev["kind"] == "끝"]
    if len(end) != 1 or events[-1]["kind"] not in ("끝", "영상"):
        raise ValueError("log.jsonl 종료 기록 누락 또는 중복")
    if stats is not None and any(k not in end[0] or end[0][k] != v for k, v in stats.items()):
        raise ValueError("log.jsonl 종료 기록과 summary.json 불일치")
