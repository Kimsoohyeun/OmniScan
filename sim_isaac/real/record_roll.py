"""검은 팔(Arm 2) 상자 굴리기 시연 녹화·필터·점검 도구 (LeRobot 0.7.1).

사용 예시 (`sim_isaac` 폴더에서 `lerobot` 환경 Python으로 실행):
  # 1) 장치 열지 않고 60회 순서표 확인 / CSV 저장
  python -m real.record_roll --dry-run
  python -m real.record_roll --dry-run --table out/roll_train_60.csv --eval-table out/roll_eval_30.csv

  # 2) 시작 전 점검만 (읽기 전용, 팔이 움직이지 않음)
  python -m real.record_roll --preflight-only \\
      --follower-port /dev/serial/by-id/<팔로워> \\
      --leader-port /dev/serial/by-id/<리더> \\
      --wrist-device /dev/v4l/by-path/<손목카메라>

  # 3) 시연 녹화 (중단 후 같은 경로에 --resume 추가해 이어서 하기)
  python -m real.record_roll \\
      --root out/roll_raw --repo-id local/omniscan_roll_raw \\
      --follower-port /dev/serial/by-id/<팔로워> \\
      --leader-port /dev/serial/by-id/<리더> \\
      --wrist-device /dev/v4l/by-path/<손목카메라>

  # 4) 녹화 데이터 점검 (프레임 수, 끊김, 카메라 밝기·흐림, 회차 길이)
  python -m real.record_roll check --root out/roll_raw --repo-id local/omniscan_roll_raw

  # 5) 성공한 에피소드만 모은 학습용 묶음 생성 (원본 유지)
  python -m real.record_roll filter-success \\
      --root out/roll_raw --repo-id local/omniscan_roll_raw \\
      --out-root out/roll_train_success --out-repo-id local/omniscan_roll_success
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import select
import shutil
import statistics
import sys
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

# ---- 계획 문서(sim_isaac/docs/실물/굴리기_시연_수집_계획.md) 기준 고정 상수 ----

ROLL_TASK = "Roll the box on the flip plate toward the belt by 90 degrees."

FPS = 30
MAX_RELATIVE_TARGET = 10.0
DISABLE_TORQUE_ON_DISCONNECT = False
PUSH_TO_HUB = False
DEFAULT_EPISODE_TIME_S = 15.0
FOLLOW_MAX_DEG_PER_S = 60.0  # 녹화하지 않는 동안 팔로워가 리더를 따라가는 속도 한계
FOLLOW_READY_DEG = 4.0  # 녹화를 시작해도 되는 리더와 팔로워 목표의 차이
MIN_REAL_FPS_RATIO = 0.95  # 실제로 걸린 시간으로 잰 프레임 수가 이보다 적으면 알린다
DEFAULT_FOLLOWER_ID = "follower_arm"
DEFAULT_LEADER_ID = "leader_arm"
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480

BY_ID_DIR = Path("/dev/serial/by-id")
JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
MOTOR_MODEL = "sts3215"

# 시작 전 점검 한계 (so101-arm 스킬 및 so101_preflight.py 기준)
MAX_STALE_GOAL_DEG = 10.0
MAX_STALE_GOAL_RAW = int(round(MAX_STALE_GOAL_DEG * 4096.0 / 360.0))  # 114 raw ≈ 10°
MAX_JOINT_DIFF_DEG = 15.0
MAX_GRIPPER_DIFF_PCT = 15.0
MAX_WRIST_ROLL_ABS_DEG = 60.0
MAX_TEMP_C = 45

LABELS_FILENAME = "labels.csv"
LABELS_FIELDS: tuple[str, ...] = (
    "episode_index",
    "trial_id",
    "attempt",
    "outcome",
    "failure_type",
    "box_id",
    "box_name",
    "size_mm",
    "weight",
    "pose_name",
    "dx_mm",
    "dy_mm",
    "dyaw_deg",
    "num_frames",
    "elapsed_s",
    "recorded_at",
)

FAILURE_TYPES: tuple[tuple[str, str, str], ...] = (
    ("1", "return_to_start", "제자리 복귀"),
    ("2", "escape", "이탈"),
    ("3", "miss_or_collision", "헛잡음·충돌"),
    ("4", "timeout", "시간 초과"),
)
FAILURE_LABEL_BY_CODE = {code: label for _, code, label in FAILURE_TYPES}

SCHEDULE_FIELDS: tuple[str, ...] = (
    "trial_id",
    "split",
    "box_id",
    "box_name",
    "size_mm",
    "weight",
    "pose_name",
    "dx_mm",
    "dy_mm",
    "dyaw_deg",
)


@dataclass(frozen=True)
class PoseSpec:
    name: str
    dx_mm: int
    dy_mm: int
    dyaw_deg: int

    def coords(self) -> tuple[int, int, int]:
        return (self.dx_mm, self.dy_mm, self.dyaw_deg)


@dataclass(frozen=True)
class TrialSpec:
    trial_id: int
    split: str
    box_id: str
    box_name: str
    size_mm: str
    weight: str
    pose_name: str
    dx_mm: int
    dy_mm: int
    dyaw_deg: int


# 학습용 5개 시작 자리 (굴리기_시연_수집_계획.md 6절)
TRAIN_POSES: tuple[PoseSpec, ...] = (
    PoseSpec("중앙", 0, 0, 0),
    PoseSpec("왼쪽 이동", -15, 0, 0),
    PoseSpec("오른쪽 이동", 15, 0, 0),
    PoseSpec("왼쪽 살짝 틀림", 0, 5, -8),
    PoseSpec("오른쪽 살짝 틀림", 0, -5, 8),
)

# 평가용 6개 시작 자리 (굴리기_시연_수집_계획.md 7절: Δx∈{-20,-8,+8,+20}, Δy∈{-6,+6}, Δyaw∈{-12,-5,+5,+12})
EVAL_POSES: tuple[PoseSpec, ...] = (
    PoseSpec("평가-1", -20, -6, -12),
    PoseSpec("평가-2", -8, 6, -5),
    PoseSpec("평가-3", 8, -6, 5),
    PoseSpec("평가-4", 20, 6, 12),
    PoseSpec("평가-5", -8, -6, 12),
    PoseSpec("평가-6", 8, 6, -12),
)

TRAIN_BOXES: dict[str, tuple[str, str]] = {
    "standard": ("표준", "80x40x40"),
    "small": ("작은 상자", "50x40x40"),
    "cube": ("정육면체", "40x40x40"),
    "flat": ("납작한 상자", "60x40x25"),
}


# ---- 고정 순서표 생성 (학습 60회 / 평가 30회) ----


def _interleave_trials(items: list[dict[str, Any]], *, seed: int, split: str) -> list[TrialSpec]:
    """상자·무게·자리가 번갈아 나오도록 결정적으로 섞어 번호를 붙인다."""
    rng = random.Random(seed)
    remaining = list(items)
    rng.shuffle(remaining)

    ordered: list[dict[str, Any]] = []
    while remaining:
        if not ordered:
            pick_idx = 0
        else:
            prev = ordered[-1]
            prev2 = ordered[-2] if len(ordered) >= 2 else None

            def penalty(idx: int) -> tuple[int, int]:
                cand = remaining[idx]
                score = 0
                if cand["box_id"] == prev["box_id"]:
                    score += 8
                if cand["pose_name"] == prev["pose_name"]:
                    score += 4
                if cand["weight"] == prev["weight"]:
                    score += 2
                if prev2 is not None and cand["box_id"] == prev2["box_id"]:
                    score += 1
                return (score, idx)

            pick_idx = min(range(len(remaining)), key=penalty)
        ordered.append(remaining.pop(pick_idx))

    return [TrialSpec(trial_id=i, split=split, **row) for i, row in enumerate(ordered, start=1)]


def build_train_schedule() -> list[TrialSpec]:
    """계획 문서 6절의 학습용 60회 고정 순서표를 만든다.

    문서의 4개 자리 지정(작은 상자 16, 정육면체 12, 납작한 상자 12)은 5개 격자 중
    어느 4개인지 명시하지 않으므로, 중앙(0,0,0)을 모든 상자에 포함하고 빠지는 자리 1개씩을
    분산한다. 홀수 회차(자리당 3회)는 자리별 가운데/편심을 2:1과 1:2로 나눠 총합 6:6을 맞춘다.
    """
    plan: list[tuple[str, tuple[int, ...], tuple[tuple[int, int], ...]]] = [
        # (box_id, pose_indices, 각 자리의 (가운데 횟수, 편심 횟수))
        ("standard", (0, 1, 2, 3, 4), ((2, 2), (2, 2), (2, 2), (2, 2), (2, 2))),
        ("small", (0, 1, 2, 3), ((2, 2), (2, 2), (2, 2), (2, 2))),
        ("cube", (0, 1, 2, 4), ((2, 1), (2, 1), (1, 2), (1, 2))),
        ("flat", (0, 1, 3, 4), ((2, 1), (1, 2), (2, 1), (1, 2))),
    ]
    pool: list[dict[str, Any]] = []
    for box_id, pose_indices, weight_counts in plan:
        box_name, size_mm = TRAIN_BOXES[box_id]
        for pose_idx, (n_center, n_ecc) in zip(pose_indices, weight_counts, strict=True):
            pose = TRAIN_POSES[pose_idx]
            for weight, count in (("가운데", n_center), ("편심", n_ecc)):
                for _ in range(count):
                    pool.append(
                        {
                            "box_id": box_id,
                            "box_name": box_name,
                            "size_mm": size_mm,
                            "weight": weight,
                            "pose_name": pose.name,
                            "dx_mm": pose.dx_mm,
                            "dy_mm": pose.dy_mm,
                            "dyaw_deg": pose.dyaw_deg,
                        }
                    )
    return _interleave_trials(pool, seed=20270102, split="train")


def build_eval_schedule() -> list[TrialSpec]:
    """계획 문서 7절의 평가용 30회 고정 조건표를 만든다 (동일 4종 24회 + 미학습 상자 6회)."""
    pool: list[dict[str, Any]] = []
    for box_idx, (box_id, (box_name, size_mm)) in enumerate(TRAIN_BOXES.items()):
        for pose_idx, pose in enumerate(EVAL_POSES):
            weight = "가운데" if (pose_idx + box_idx) % 2 == 0 else "편심"
            pool.append(
                {
                    "box_id": box_id,
                    "box_name": box_name,
                    "size_mm": size_mm,
                    "weight": weight,
                    "pose_name": pose.name,
                    "dx_mm": pose.dx_mm,
                    "dy_mm": pose.dy_mm,
                    "dyaw_deg": pose.dyaw_deg,
                }
            )

    unseen_rows: list[tuple[str, str, str, str, int]] = [
        ("unseen_mini", "미학습-미니", "45x30x30", "가운데", 0),
        ("unseen_mini", "미학습-미니", "45x30x30", "편심", 1),
        ("unseen_mini", "미학습-미니", "45x30x30", "가운데", 2),
        ("unseen_marble", "미학습-구슬", "구슬 내장", "이동(구슬)", 3),
        ("unseen_marble", "미학습-구슬", "구슬 내장", "이동(구슬)", 4),
        ("unseen_marble", "미학습-구슬", "구슬 내장", "이동(구슬)", 5),
    ]
    for box_id, box_name, size_mm, weight, pose_idx in unseen_rows:
        pose = EVAL_POSES[pose_idx]
        pool.append(
            {
                "box_id": box_id,
                "box_name": box_name,
                "size_mm": size_mm,
                "weight": weight,
                "pose_name": pose.name,
                "dx_mm": pose.dx_mm,
                "dy_mm": pose.dy_mm,
                "dyaw_deg": pose.dyaw_deg,
            }
        )
    return _interleave_trials(pool, seed=20270109, split="eval")


def write_schedule_csv(trials: Sequence[TrialSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        for trial in trials:
            writer.writerow(asdict(trial))


def format_trial_line(trial: TrialSpec, total: int) -> str:
    return (
        f"[{trial.trial_id:02d}/{total:02d}] "
        f"상자: {trial.box_name} ({trial.size_mm}mm) | "
        f"무게: {trial.weight} | "
        f"자리: {trial.pose_name} (Δx={trial.dx_mm:+d}mm, Δy={trial.dy_mm:+d}mm, Δyaw={trial.dyaw_deg:+d}°)"
    )


def print_schedule(trials: Sequence[TrialSpec], title: str) -> None:
    print(f"=== {title} (총 {len(trials)}회) ===")
    print(f"task: {ROLL_TASK}")
    for trial in trials:
        print(" ", format_trial_line(trial, len(trials)))


# ---- 시작 전 점검 (읽기 전용) ----


def validate_serial_ports(
    follower_port: str,
    leader_port: str,
    *,
    by_id_dir: Path = BY_ID_DIR,
    require_exists: bool = True,
) -> list[str]:
    """두 팔 포트가 `/dev/serial/by-id/` 심볼릭 링크이고 서로 다른 장치인지 확인한다."""
    problems: list[str] = []
    resolved: dict[str, Path] = {}
    for label, raw in (("팔로워", follower_port), ("리더", leader_port)):
        if not raw or not str(raw).strip():
            problems.append(f"{label} 포트가 비어 있습니다. {by_id_dir}/ 아래 경로를 지정하세요.")
            continue
        p = Path(raw)
        if p.parent != by_id_dir:
            problems.append(
                f"{label} 포트({raw})가 {by_id_dir}/ 경로가 아닙니다. "
                "ttyACM 번호는 재연결 때 바뀔 수 있으니 /dev/serial/by-id/... 경로를 쓰세요."
            )
            continue
        if require_exists:
            if not p.is_symlink():
                problems.append(f"{label} 포트({raw})가 연결된 심볼릭 링크가 아닙니다. USB 연결을 확인하세요.")
                continue
            try:
                resolved[label] = p.resolve(strict=True)
            except OSError as exc:
                problems.append(f"{label} 포트({raw})를 확인할 수 없습니다: {exc}")
        else:
            resolved[label] = p

    if len(resolved) == 2 and resolved["팔로워"] == resolved["리더"]:
        problems.append("팔로워와 리더가 같은 USB 포트를 가리킵니다. 두 팔 포트를 구분해 지정하세요.")
    return problems


def evaluate_arm_readings(
    leader: dict[str, float],
    follower: dict[str, float],
    follower_temps: dict[str, int],
    follower_goal_gap: dict[str, int],
    *,
    leader_calibrated: bool = True,
    follower_calibrated: bool = True,
) -> list[str]:
    """읽기 전용 서보 측정값을 안전 기준과 비교한다. 비어 있으면 통과."""
    problems: list[str] = []

    if not follower_calibrated:
        problems.append(
            "팔로워 보정 파일이 모터의 보정값과 다릅니다. "
            "절대 Enter를 누르지 말고 멈춘 뒤 /dev/serial/by-id/ 포트와 --follower-id를 확인하세요."
        )
    if not leader_calibrated:
        problems.append(
            "리더 보정 파일이 모터의 보정값과 다릅니다. "
            "절대 Enter를 누르지 말고 멈춘 뒤 /dev/serial/by-id/ 포트와 --leader-id를 확인하세요."
        )

    for name in JOINTS:
        gap = int(follower_goal_gap[name])
        if gap > MAX_STALE_GOAL_RAW:
            deg = gap * 360.0 / 4096.0
            problems.append(
                f"팔로워 {name}: 남은 목표와 현재 위치 차이 {deg:.1f}° (한계 {MAX_STALE_GOAL_DEG:.0f}°) "
                "-> 토크가 켜질 때 튈 수 있습니다. 팔로워 12V 전원을 뺐다 꽂고 다시 점검하세요."
            )

    for name in JOINTS:
        diff = float(leader[name]) - float(follower[name])
        limit = MAX_GRIPPER_DIFF_PCT if name == "gripper" else MAX_JOINT_DIFF_DEG
        unit = "%" if name == "gripper" else "°"
        if abs(diff) > limit:
            problems.append(
                f"{name}: 리더와 팔로워 차이 {diff:+.1f}{unit} (한계 ±{limit:.0f}{unit}) "
                "-> 두 팔 자세를 비슷하게 맞추세요."
            )

    for arm_label, angles in (("리더", leader), ("팔로워", follower)):
        roll = float(angles["wrist_roll"])
        if abs(roll) > MAX_WRIST_ROLL_ABS_DEG:
            problems.append(
                f"{arm_label} wrist_roll {roll:+.1f}° (한계 ±{MAX_WRIST_ROLL_ABS_DEG:.0f}°) "
                "-> 손목 경계 오동작을 막기 위해 0° 근처로 돌리세요."
            )

    for name in JOINTS:
        temp = int(follower_temps[name])
        if temp > MAX_TEMP_C:
            problems.append(
                f"팔로워 {name} 온도 {temp}°C (한계 {MAX_TEMP_C}°C) -> 식힌 뒤 다시 시작하세요."
            )

    return problems


def default_calibration_file(kind: str, arm_id: str) -> Path:
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

    if kind == "follower":
        return HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{arm_id}.json"
    if kind == "leader":
        return HF_LEROBOT_CALIBRATION / "teleoperators" / "so_leader" / f"{arm_id}.json"
    raise ValueError(f"알 수 없는 팔 종류: {kind}")


def read_arm_readonly(
    port: str,
    cal_file: Path,
) -> tuple[dict[str, float], dict[str, int], dict[str, int], bool]:
    """쓰기 없이(`handshake=False`, `_close()`) 현재 위치·온도·목표 차이·보정 일치를 읽는다."""
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

    if not cal_file.is_file():
        raise FileNotFoundError(f"보정 파일이 없습니다: {cal_file}")

    cal_raw = json.loads(cal_file.read_text(encoding="utf-8"))
    motors = {
        name: Motor(i + 1, MOTOR_MODEL, MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
        for i, name in enumerate(JOINTS)
    }
    calibration = {name: MotorCalibration(**cal_raw[name]) for name in JOINTS}
    bus = SerialMotorsBus(port=port, motors=motors, calibration=calibration)
    bus.connect(handshake=False)
    try:
        calibrated = bool(bus.is_calibrated)
        angles = {name: float(bus.read("Present_Position", name)) for name in JOINTS}
        temps = {name: int(bus.read("Present_Temperature", name, normalize=False)) for name in JOINTS}
        goal_gap = {
            name: abs(
                int(bus.read("Goal_Position", name, normalize=False))
                - int(bus.read("Present_Position", name, normalize=False))
            )
            for name in JOINTS
        }
    finally:
        bus._close()
    return angles, temps, goal_gap, calibrated


def build_camera_configs(
    *,
    wrist_device: str | int,
    astra_device: str | None = None,
    astra_redist: str | None = None,
    width: int = DEFAULT_CAMERA_WIDTH,
    height: int = DEFAULT_CAMERA_HEIGHT,
    fps: int = FPS,
    wrist_fourcc: str | None = "MJPG",
) -> dict[str, Any]:
    """위 카메라(`top`: Astra S)와 손목 카메라(`wrist`: OpenCV) 설정 딕셔너리를 만든다."""
    from lerobot.cameras.configs import ColorMode, Cv2Backends
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from real.astra_camera import AstraCameraConfig

    wrist_idx: int | Path = wrist_device if isinstance(wrist_device, int) else Path(wrist_device)
    return {
        "top": AstraCameraConfig(
            width=width,
            height=height,
            fps=fps,
            device=astra_device,
            redist_path=astra_redist,
            mirror=False,
            color_mode=ColorMode.RGB,
        ),
        "wrist": OpenCVCameraConfig(
            index_or_path=wrist_idx,
            width=width,
            height=height,
            fps=fps,
            color_mode=ColorMode.RGB,
            fourcc=wrist_fourcc,
            backend=Cv2Backends.V4L2,
        ),
    }


def check_cameras_fresh(
    cameras: dict[str, Any],
    *,
    timeout_ms: float = 2000.0,
) -> list[str]:
    """카메라 두 대에서 각각 새 프레임을 읽어 정상 수신·해상도·채널을 확인하고 닫는다."""
    problems: list[str] = []
    for name, cam in cameras.items():
        try:
            cam.connect(warmup=True)
            frame = cam.async_read(timeout_ms=timeout_ms)
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 3:
                problems.append(f"카메라 '{name}': 프레임 모양이 (H,W,3)이 아닙니다 ({arr.shape}).")
            elif (arr.shape[1], arr.shape[0]) != (cam.width, cam.height):
                problems.append(
                    f"카메라 '{name}': 해상도 불일치 (기대 {cam.width}x{cam.height}, 실제 {arr.shape[1]}x{arr.shape[0]})."
                )
        except Exception as exc:  # noqa: BLE001
            problems.append(f"카메라 '{name}' 새 프레임 확인 실패: {exc}")
        finally:
            try:
                if cam.is_connected:
                    cam.disconnect()
            except Exception:  # noqa: BLE001
                pass
    return problems


def run_preflight(
    *,
    follower_port: str,
    leader_port: str,
    follower_id: str,
    leader_id: str,
    camera_configs: dict[str, Any] | None = None,
    cameras_override: dict[str, Any] | None = None,
    arm_reader: Callable[[str, Path], tuple[dict[str, float], dict[str, int], dict[str, int], bool]] | None = None,
    follower_cal_file: Path | None = None,
    leader_cal_file: Path | None = None,
    by_id_dir: Path = BY_ID_DIR,
    require_port_exists: bool = True,
) -> list[str]:
    """녹화 시작 전 읽기 전용 안전 점검을 모두 실행한다."""
    problems = validate_serial_ports(
        follower_port,
        leader_port,
        by_id_dir=by_id_dir,
        require_exists=require_port_exists,
    )
    if problems:
        return problems

    reader = arm_reader or read_arm_readonly
    f_cal = follower_cal_file or default_calibration_file("follower", follower_id)
    l_cal = leader_cal_file or default_calibration_file("leader", leader_id)

    try:
        follower, f_temps, f_goal_gap, f_cal_ok = reader(follower_port, f_cal)
    except Exception as exc:  # noqa: BLE001
        return [f"팔로워 읽기 실패: {exc}"]

    try:
        leader, _, _, l_cal_ok = reader(leader_port, l_cal)
    except Exception as exc:  # noqa: BLE001
        return [f"리더 읽기 실패: {exc}"]

    print(f"{'관절':14s} {'리더':>8s} {'팔로워':>8s} {'차이':>7s}  {'남은목표':>8s}  {'온도':>5s}")
    for name in JOINTS:
        unit = "%" if name == "gripper" else "°"
        gap_deg = f_goal_gap[name] * 360.0 / 4096.0
        print(
            f"{name:14s} {leader[name]:7.1f}{unit} {follower[name]:7.1f}{unit} "
            f"{leader[name] - follower[name]:+6.1f}{unit}  {gap_deg:6.1f}°  {f_temps[name]:4d}°C"
        )

    problems.extend(
        evaluate_arm_readings(
            leader,
            follower,
            f_temps,
            f_goal_gap,
            leader_calibrated=l_cal_ok,
            follower_calibrated=f_cal_ok,
        )
    )

    cams = cameras_override
    if cams is None and camera_configs is not None:
        from lerobot.cameras import make_cameras_from_configs

        cams = make_cameras_from_configs(camera_configs)
    if cams is not None:
        problems.extend(check_cameras_fresh(cams))

    return problems


# ---- 터미널 전용 키 감시 (전역 리스너 금지) ----


class TerminalStopWatcher:
    """현재 터미널의 stdin에서만 키를 읽어 `events["exit_early"]`를 켠다.

    pynput 같은 전역 리스너를 쓰지 않으므로 다른 창에서 친 글자가 녹화에 영향을 주지 않는다.
    """

    def __init__(self, events: dict[str, bool], stream: Any = None) -> None:
        self._events = events
        self._stream = sys.stdin if stream is None else stream
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._saved_termios: Any = None
        self.last_key = ""

    def __enter__(self) -> TerminalStopWatcher:
        self.last_key = ""
        try:
            is_tty = bool(self._stream.isatty())
            fd = self._stream.fileno()
        except Exception:  # noqa: BLE001
            is_tty = False
            fd = -1

        if not is_tty or fd < 0:
            return self

        try:
            import termios
            import tty

            self._fd = fd
            self._saved_termios = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:  # noqa: BLE001
            self._fd = None
            self._saved_termios = None
            return self

        self._stop.clear()
        self._thread = threading.Thread(target=self._watch, name="terminal-stop-watcher", daemon=True)
        self._thread.start()
        return self

    def _watch(self) -> None:
        fd = self._fd
        if fd is None:
            return
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
            except (OSError, ValueError):
                break
            if not ready:
                continue
            try:
                ch = os.read(fd, 1)
            except OSError:
                break
            if not ch:
                break
            if ch in (b"\r", b"\n", b" ", b"s", b"S", b"q", b"Q"):
                self.last_key = ch.decode("ascii").lower()
                self._events["exit_early"] = True
                break

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        if self._fd is not None and self._saved_termios is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_termios)
                termios.tcflush(self._fd, termios.TCIFLUSH)
            except Exception:  # noqa: BLE001
                pass
        self._fd = None
        self._saved_termios = None


# ---- 라벨 CSV 입출력 ----


def read_labels(root: Path) -> list[dict[str, str]]:
    path = root / LABELS_FILENAME
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def append_label(root: Path, row: dict[str, Any]) -> None:
    path = root / LABELS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABELS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LABELS_FIELDS})
        fh.flush()
        os.fsync(fh.fileno())


def write_labels(root: Path, rows: Sequence[dict[str, Any]]) -> None:
    path = root / LABELS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABELS_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in LABELS_FIELDS})
        fh.flush()
        os.fsync(fh.fileno())


def completed_trial_ids(rows: Sequence[dict[str, str]]) -> set[int]:
    """성공(`outcome == 'success'`)으로 기록된 회차 번호 집합."""
    done: set[int] = set()
    for row in rows:
        if row.get("outcome") == "success":
            try:
                done.add(int(row["trial_id"]))
            except (KeyError, ValueError):
                pass
    return done


# ---- 보정 파일 불일치 안전 연결 (자동 Enter 금지) ----


def connect_device_safely(device: Any, label: str) -> None:
    """보정 파일이 없거나 모터와 다르면 자동 Enter 없이 즉시 멈추고 포트 확인을 안내한다."""
    if not getattr(device, "calibration", None):
        raise RuntimeError(
            f"{label}의 보정 파일이 없습니다. 보정 파일 위치와 ID를 확인하세요."
        )

    # SOFollower/SOLeader는 bus.connect() 후 is_calibrated를 먼저 검사해
    # 보정이 어긋났을 때 configure() 쓰기조차 실행되지 않게 막는다.
    bus = getattr(device, "bus", None)
    if bus is not None and hasattr(device, "configure"):
        bus.connect()
        try:
            if not device.is_calibrated:
                raise RuntimeError(
                    f"{label}의 보정 파일이 모터와 맞지 않습니다. "
                    "자동으로 Enter를 치지 않고 멈춥니다. "
                    "/dev/serial/by-id/ 포트가 리더·팔로워 서로 바뀌지 않았는지 확인하세요."
                )
            for cam in getattr(device, "cameras", {}).values():
                cam.connect()
            device.configure()
        except BaseException:
            for cam in getattr(device, "cameras", {}).values():
                try:
                    if cam.is_connected:
                        cam.disconnect()
                except Exception:  # noqa: BLE001
                    pass
            try:
                if bus.is_connected:
                    bus.disconnect(disable_torque=False)
            except Exception:  # noqa: BLE001
                pass
            raise
        return

    device.connect(calibrate=False)
    if hasattr(device, "is_calibrated") and not device.is_calibrated:
        try:
            if device.is_connected:
                device.disconnect()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"{label}의 보정 파일이 모터와 맞지 않습니다. "
            "자동으로 Enter를 치지 않고 멈춥니다. "
            "/dev/serial/by-id/ 포트가 서로 바뀌지 않았는지 확인하세요."
        )


# ---- 녹화하지 않는 동안 천천히 따라가기 ----


def _follow_start_command(robot: Any, joints: Sequence[str]) -> dict[str, float]:
    """따라가기를 시작할 목표. 지금 서보 목표를 이어 쓰고, 현재 각도와 많이 다르면 현재 각도를 쓴다."""
    observation = robot.get_observation()
    present = {k: float(observation[k]) for k in joints}
    sync_read = getattr(getattr(robot, "bus", None), "sync_read", None)
    if sync_read is None:
        return present
    goal_raw = sync_read("Goal_Position")
    goal = {k: float(goal_raw.get(k.removesuffix(".pos"), present[k])) for k in joints}
    if any(abs(goal[k] - present[k]) > MAX_STALE_GOAL_DEG for k in joints):
        return present
    return goal


def follow_leader(
    robot: Any,
    teleop: Any,
    ready: Callable[[], bool],
    *,
    stop: Callable[[], bool] = lambda: False,
    fps: int = FPS,
    max_deg_per_s: float = FOLLOW_MAX_DEG_PER_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_waiting: Callable[[float], None] | None = None,
) -> int:
    """녹화하지 않고 리더를 따라가다가, `ready()`이고 두 팔이 맞으면 끝낸다. 보낸 명령 수를 돌려준다.

    회차 사이에는 사람이 키보드를 누르느라 리더가 움직인다. 그대로 녹화 루프를 켜면 팔로워가 벌어진
    만큼 한 번에 달려가므로, 한 주기에 움직이는 양을 `max_deg_per_s / fps`로 자르며 맞춘다.
    """
    action = teleop.get_action()
    joints = [k for k in action if k.endswith(".pos")]
    command = _follow_start_command(robot, joints)
    max_step = float(max_deg_per_s) / float(fps)
    sent = 0
    warned = False
    while not stop():
        started = time.perf_counter()
        action = teleop.get_action()
        for key in joints:
            gap = float(action[key]) - command[key]
            command[key] += min(max(gap, -max_step), max_step)
        robot.send_action(dict(command))
        sent += 1
        gap_left = max(abs(float(action[key]) - command[key]) for key in joints)
        if ready():
            if gap_left <= FOLLOW_READY_DEG:
                return sent
            if not warned and on_waiting is not None:
                on_waiting(gap_left)
                warned = True
        sleep_fn(max(0.0, 1.0 / fps - (time.perf_counter() - started)))
    return sent


def _wait_ready_following(robot: Any, teleop: Any, prompt: str, input_fn: Callable[[str], str]) -> str:
    """상자를 놓고 시작 자세를 잡는 동안 팔로워가 리더를 따라가게 하고, 누른 키를 돌려준다."""

    def _notice(gap: float) -> None:
        print(f"리더와 팔로워가 {gap:.0f}도 벌어져 있습니다. 리더를 잠깐 멈추면 맞춘 뒤 녹화합니다.")

    if input_fn is not input or not sys.stdin.isatty():
        answer = input_fn(prompt).strip().lower()
        if answer not in ("q", "quit"):
            follow_leader(robot, teleop, lambda: True, on_waiting=_notice)
        return answer

    print(prompt, flush=True)
    events = {"exit_early": False}
    with TerminalStopWatcher(events) as watcher:
        follow_leader(
            robot,
            teleop,
            lambda: events["exit_early"],
            stop=lambda: watcher.last_key == "q",
            on_waiting=_notice,
        )
        return watcher.last_key.strip()


# ---- 녹화 실행 (LeRobot record_loop 재사용) ----


def _ask_outcome(input_fn: Callable[[str], str]) -> tuple[str, str]:
    """녹화 1회 종료 후 성공/실패/버리기/중단과 실패 유형을 묻는다."""
    while True:
        ans = input_fn("결과 [1: 성공 / 2: 실패 / 3: 버리고 다시 찍기 / q: 중단]: ").strip().lower()
        if ans in ("1", "s", "성공"):
            return ("success", "")
        if ans in ("2", "f", "실패"):
            menu = " / ".join(f"{key}: {label}" for key, _, label in FAILURE_TYPES)
            while True:
                f_ans = input_fn(f"실패 유형 [{menu}]: ").strip()
                for key, code, label in FAILURE_TYPES:
                    if f_ans in (key, code, label):
                        return ("failure", code)
                print("1~4 중 하나를 입력해 주세요.")
        if ans in ("3", "d", "r", "버리기"):
            return ("discard", "")
        if ans in ("q", "quit", "중단"):
            return ("quit", "")
        print("1, 2, 3, q 중 하나를 입력해 주세요.")


def _normalize_feature_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in spec.items():
        if k == "info":
            continue
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def _check_resume_compatibility(dataset: Any, robot: Any, fps: int, features: dict[str, Any]) -> None:
    from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
    from lerobot.utils.constants import DEFAULT_FEATURES

    try:
        sanity_check_dataset_robot_compatibility(dataset, robot, fps, features)
        return
    except ImportError:
        pass

    expected_features = {k: _normalize_feature_spec(v) for k, v in {**features, **DEFAULT_FEATURES}.items()}
    actual_features = {k: _normalize_feature_spec(v) for k, v in dataset.features.items()}
    mismatches: list[str] = []
    if dataset.meta.robot_type != robot.robot_type:
        mismatches.append(f"robot_type: 기대 {robot.robot_type}, 실제 {dataset.meta.robot_type}")
    if dataset.fps != fps:
        mismatches.append(f"fps: 기대 {fps}, 실제 {dataset.fps}")
    if actual_features != expected_features:
        mismatches.append(f"features 불일치: 기대 키 {sorted(expected_features)}, 실제 키 {sorted(actual_features)}")
    if mismatches:
        raise ValueError("이어서 녹화할 데이터셋과 현재 장치 설정이 맞지 않습니다:\n" + "\n".join(mismatches))


def record_roll_session(
    *,
    root: Path,
    repo_id: str,
    robot: Any,
    teleop: Any,
    trials: Sequence[TrialSpec] | None = None,
    episode_time_s: float = DEFAULT_EPISODE_TIME_S,
    resume: bool = False,
    streaming_encoding: bool = True,
    encoder_threads: int = 2,
    input_fn: Callable[[str], str] = input,
    record_loop_fn: Callable[..., None] | None = None,
) -> dict[str, int]:
    """LeRobot `record_loop`를 그대로 호출해 순서표대로 시연을 녹화한다."""
    from lerobot.datasets import (
        LeRobotDataset,
        VideoEncodingManager,
        aggregate_pipeline_dataset_features,
        create_initial_features,
    )
    from lerobot.processor import make_default_processors, make_default_teleop_action_processor
    from lerobot.robots.utils import start_episode
    from lerobot.scripts.lerobot_record import record_loop as lerobot_record_loop
    from lerobot.utils.cycle_timer import CycleTimer
    from lerobot.utils.feature_utils import combine_feature_dicts

    schedule = list(trials) if trials is not None else build_train_schedule()
    loop_fn = record_loop_fn or lerobot_record_loop

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    teleop_action_processor = make_default_teleop_action_processor(teleop, robot, teleop_action_processor)

    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        ),
    )

    num_cameras = len(getattr(robot, "cameras", {}))
    existing_labels: list[dict[str, str]] = []
    if resume:
        if not (root / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"이어서 녹화할 기존 데이터셋이 없습니다: {root}")
        existing_labels = read_labels(root)
        dataset = LeRobotDataset.resume(
            repo_id,
            root=root,
            encoder_threads=encoder_threads,
            streaming_encoding=streaming_encoding,
            image_writer_processes=0,
            image_writer_threads=4 * num_cameras if num_cameras > 0 else 0,
        )
        _check_resume_compatibility(dataset, robot, FPS, dataset_features)
        if len(existing_labels) != dataset.num_episodes:
            raise RuntimeError(
                f"기존 데이터셋 에피소드 수({dataset.num_episodes})와 "
                f"labels.csv 기록 수({len(existing_labels)})가 다릅니다. 먼저 확인해 주세요."
            )
    else:
        if (root / "meta" / "info.json").exists():
            raise FileExistsError(
                f"대상 폴더에 이미 데이터셋이 있습니다: {root}. 이어서 찍으려면 --resume을 붙이세요."
            )
        dataset = LeRobotDataset.create(
            repo_id,
            FPS,
            root=root,
            robot_type=robot.robot_type,
            features=dataset_features,
            use_videos=True,
            image_writer_processes=0,
            image_writer_threads=4 * num_cameras if num_cameras > 0 else 0,
            encoder_threads=encoder_threads,
            streaming_encoding=streaming_encoding,
        )

    done_ids = completed_trial_ids(existing_labels)
    attempts_by_trial: Counter[int] = Counter(int(r["trial_id"]) for r in existing_labels if r.get("trial_id"))
    saved_success = 0
    saved_failure = 0
    discarded = 0

    timer = CycleTimer(FPS)
    events: dict[str, bool] = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
    }

    try:
        connect_device_safely(teleop, "리더")
        connect_device_safely(robot, "팔로워")

        pending = [t for t in schedule if t.trial_id not in done_ids]
        print(
            f"\n녹화 준비 완료: 전체 {len(schedule)}회 중 완료(성공) {len(done_ids)}회, "
            f"남은 회차 {len(pending)}회 (원본 에피소드 {dataset.num_episodes}개)"
        )

        with VideoEncodingManager(dataset):
            for trial in pending:
                while True:
                    print("\n" + format_trial_line(trial, len(schedule)))
                    ready = _wait_ready_following(
                        robot,
                        teleop,
                        "팔로워가 리더를 천천히 따라갑니다(녹화 아님). "
                        "상자를 놓고 시작 자세를 잡은 뒤 Enter를 누르세요 (중단: q): ",
                        input_fn,
                    )
                    if ready in ("q", "quit"):
                        events["stop_recording"] = True
                        break

                    events["exit_early"] = False
                    episode_index = dataset.num_episodes
                    start_episode(robot)
                    print(
                        f"녹화 시작 (에피소드 #{episode_index}, 최대 {episode_time_s:g}초) "
                        "— 끝나면 이 터미널에서 Enter를 누르세요."
                    )
                    timer.restart()
                    loop_started = time.perf_counter()
                    with TerminalStopWatcher(events):
                        loop_fn(
                            robot=robot,
                            events=events,
                            fps=FPS,
                            teleop_action_processor=teleop_action_processor,
                            robot_action_processor=robot_action_processor,
                            robot_observation_processor=robot_observation_processor,
                            teleop=teleop,
                            dataset=dataset,
                            control_time_s=episode_time_s,
                            single_task=ROLL_TASK,
                            display_data=False,
                            timer=timer,
                        )

                    buf = dataset.writer.episode_buffer if getattr(dataset, "writer", None) is not None else None
                    num_frames = int(buf.get("size", 0)) if buf else 0
                    elapsed_s = time.perf_counter() - loop_started
                    real_fps = num_frames / elapsed_s if elapsed_s > 0 else 0.0
                    print(f"녹화 종료: {num_frames}프레임, 실제 {elapsed_s:.1f}초 (초당 {real_fps:.1f}프레임)")
                    if num_frames >= FPS and real_fps < FPS * MIN_REAL_FPS_RATIO:
                        print(
                            f"[주의] 초당 {FPS}프레임을 못 채웠습니다. 데이터에는 {FPS}프레임으로 적히므로 "
                            "실제보다 빠른 동작으로 학습됩니다. 이 회차는 버리고(3) 컴퓨터 부하와 USB를 확인하세요."
                        )
                    if num_frames == 0:
                        print("저장된 프레임이 0장입니다. 이 시도는 버리고 다시 찍습니다.")
                        dataset.clear_episode_buffer()
                        discarded += 1
                        timer.restart()
                        continue

                    outcome, failure_type = _ask_outcome(input_fn)
                    if outcome == "quit":
                        dataset.clear_episode_buffer()
                        events["stop_recording"] = True
                        break
                    if outcome == "discard":
                        dataset.clear_episode_buffer()
                        discarded += 1
                        timer.log_episode_summary("discarded episode")
                        timer.restart()
                        print("이번 시도를 버렸습니다. 같은 조건으로 다시 찍습니다.")
                        continue

                    dataset.save_episode()
                    attempts_by_trial[trial.trial_id] += 1
                    append_label(
                        root,
                        {
                            "episode_index": episode_index,
                            "trial_id": trial.trial_id,
                            "attempt": attempts_by_trial[trial.trial_id],
                            "outcome": outcome,
                            "failure_type": failure_type,
                            "box_id": trial.box_id,
                            "box_name": trial.box_name,
                            "size_mm": trial.size_mm,
                            "weight": trial.weight,
                            "pose_name": trial.pose_name,
                            "dx_mm": trial.dx_mm,
                            "dy_mm": trial.dy_mm,
                            "dyaw_deg": trial.dyaw_deg,
                            "num_frames": num_frames,
                            "elapsed_s": round(elapsed_s, 2),
                            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        },
                    )
                    timer.log_episode_summary(f"episode {episode_index}")
                    timer.restart()

                    if outcome == "success":
                        saved_success += 1
                        print(f"저장 완료: 에피소드 #{episode_index} [성공]")
                        break

                    saved_failure += 1
                    label_kr = FAILURE_LABEL_BY_CODE.get(failure_type, failure_type)
                    print(
                        f"저장 완료: 에피소드 #{episode_index} [실패: {label_kr}] "
                        "— 원본에 남겼으며, 학습용 60회를 채우기 위해 같은 조건을 다시 시도합니다."
                    )

                if events["stop_recording"]:
                    break
    finally:
        timer.log_run_summary()
        try:
            dataset.finalize()
        except Exception as exc:  # noqa: BLE001
            print(f"[주의] 데이터셋을 마무리하지 못했습니다: {exc}. 이어서 찍기 전에 check로 확인하세요.")
        if getattr(robot, "is_connected", False):
            robot.disconnect()
        if getattr(teleop, "is_connected", False):
            teleop.disconnect()

    return {
        "total_episodes": int(dataset.num_episodes),
        "saved_success": saved_success,
        "saved_failure": saved_failure,
        "discarded": discarded,
    }


# ---- 성공만 모은 학습용 묶음 생성 ----


def filter_success_dataset(
    *,
    root: Path,
    repo_id: str,
    out_root: Path,
    out_repo_id: str,
) -> dict[str, Any]:
    """원본 데이터셋을 유지한 채 `outcome == 'success'` 에피소드만 모아 새 묶음을 만든다."""
    from lerobot.datasets import LeRobotDataset, delete_episodes

    if out_root.exists():
        raise FileExistsError(f"출력 폴더가 이미 있습니다: {out_root}")

    labels = read_labels(root)
    if not labels:
        raise FileNotFoundError(f"성공·실패 표시 파일이 없습니다: {root / LABELS_FILENAME}")

    src_ds = LeRobotDataset(repo_id, root=root)
    total = int(src_ds.meta.total_episodes)
    if len(labels) != total:
        raise ValueError(f"데이터셋 에피소드 수({total})와 labels.csv 행 수({len(labels)})가 다릅니다.")

    by_ep = {int(r["episode_index"]): r for r in labels}
    if set(by_ep) != set(range(total)):
        raise ValueError("labels.csv의 episode_index가 0..N-1과 일치하지 않습니다.")

    keep_indices = [ep for ep in range(total) if by_ep[ep]["outcome"] == "success"]
    drop_indices = [ep for ep in range(total) if by_ep[ep]["outcome"] != "success"]
    if not keep_indices:
        raise ValueError("성공으로 표시된 에피소드가 하나도 없습니다.")

    if drop_indices:
        delete_episodes(
            src_ds,
            episode_indices=drop_indices,
            output_dir=out_root,
            repo_id=out_repo_id,
        )
    else:
        shutil.copytree(root, out_root)
        # repo_id를 새 이름으로 열 수 있도록 확인만 한다 (meta/info.json은 원본 구조 유지)
        LeRobotDataset(out_repo_id, root=out_root)

    remapped = []
    for new_idx, old_idx in enumerate(keep_indices):
        row = dict(by_ep[old_idx])
        row["episode_index"] = str(new_idx)
        remapped.append(row)
    write_labels(out_root, remapped)

    return {
        "source_episodes": total,
        "kept_success": len(keep_indices),
        "dropped_failure": len(drop_indices),
        "out_root": str(out_root),
        "out_repo_id": out_repo_id,
    }


# ---- 녹화 데이터 품질 점검 ----


def _tensor_to_uint8_hwc(img: Any) -> np.ndarray:
    arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(arr)) <= 1.0 + 1e-3 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _image_metrics(hwc: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(hwc, cv2.COLOR_RGB2GRAY) if hwc.ndim == 3 and hwc.shape[2] >= 3 else hwc
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return brightness, sharpness


def inspect_recorded_dataset(
    *,
    root: Path,
    repo_id: str,
    samples_per_episode: int = 5,
    blur_threshold: float = 20.0,
) -> dict[str, Any]:
    """녹화된 LeRobot 데이터셋의 프레임 수, 끊김, 카메라 밝기·흐림, 회차별 길이를 요약한다."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    fps = float(ds.meta.fps)
    dt_expected = 1.0 / fps
    total_episodes = int(ds.meta.total_episodes)
    camera_keys = list(ds.meta.camera_keys)

    # parquet 전체를 한 번 읽어 타임스탬프·결측·에피소드 경계를 빠르게 검사한다
    hf_ds = ds.hf_dataset
    ep_col = np.asarray(hf_ds["episode_index"], dtype=np.int64)
    ts_col = np.asarray(hf_ds["timestamp"], dtype=np.float64)
    act_col = np.asarray(hf_ds["action"], dtype=np.float64)
    state_col = np.asarray(hf_ds["observation.state"], dtype=np.float64)

    nan_counts = {
        "timestamp": int(np.sum(~np.isfinite(ts_col))),
        "action": int(np.sum(~np.isfinite(act_col))),
        "observation.state": int(np.sum(~np.isfinite(state_col))),
    }

    episode_summaries: list[dict[str, Any]] = []
    cam_brightness: dict[str, list[float]] = {k: [] for k in camera_keys}
    cam_sharpness: dict[str, list[float]] = {k: [] for k in camera_keys}
    cam_frozen: dict[str, int] = {k: 0 for k in camera_keys}
    cam_pairs: dict[str, int] = {k: 0 for k in camera_keys}
    warnings_list: list[str] = []

    for ep in range(total_episodes):
        idxs = np.flatnonzero(ep_col == ep)
        n_frames = int(idxs.size)
        dur_s = n_frames / fps
        ep_ts = ts_col[idxs]
        if n_frames >= 2:
            dts = np.diff(ep_ts)
            non_mono = int(np.sum(dts <= 0.0))
            gaps = int(np.sum(dts > dt_expected * 2.0))
            max_dt_ms = float(np.max(dts) * 1000.0)
        else:
            non_mono = 0
            gaps = 0
            max_dt_ms = 0.0

        if n_frames < int(fps):
            warnings_list.append(f"에피소드 #{ep}: 길이가 1초 미만입니다 ({n_frames}프레임).")
        if non_mono > 0:
            warnings_list.append(f"에피소드 #{ep}: 타임스탬프 역행/중복 {non_mono}건.")
        if gaps > 0:
            warnings_list.append(f"에피소드 #{ep}: 프레임 끊김(dt > {2000.0 / fps:.0f}ms) {gaps}건 (최대 {max_dt_ms:.0f}ms).")

        episode_summaries.append(
            {
                "episode_index": ep,
                "frames": n_frames,
                "duration_s": round(dur_s, 2),
                "non_monotonic": non_mono,
                "gaps": gaps,
                "max_dt_ms": round(max_dt_ms, 1),
            }
        )

        if camera_keys and n_frames > 0:
            k_samples = min(samples_per_episode, n_frames)
            sample_positions = np.unique(np.linspace(0, n_frames - 1, num=k_samples, dtype=int))
            prev_imgs: dict[str, np.ndarray] = {}
            for pos in sample_positions:
                global_idx = int(idxs[int(pos)])
                item = ds[global_idx]
                for cam_key in camera_keys:
                    hwc = _tensor_to_uint8_hwc(item[cam_key])
                    b, s = _image_metrics(hwc)
                    cam_brightness[cam_key].append(b)
                    cam_sharpness[cam_key].append(s)
                    if cam_key in prev_imgs:
                        cam_pairs[cam_key] += 1
                        diff = float(np.mean(np.abs(hwc.astype(np.float32) - prev_imgs[cam_key].astype(np.float32))))
                        if diff < 0.5:
                            cam_frozen[cam_key] += 1
                    prev_imgs[cam_key] = hwc

    lengths = [e["frames"] for e in episode_summaries]
    cam_report: dict[str, dict[str, Any]] = {}
    for cam_key in camera_keys:
        b_vals = cam_brightness[cam_key]
        s_vals = cam_sharpness[cam_key]
        mean_b = float(statistics.mean(b_vals)) if b_vals else 0.0
        mean_s = float(statistics.mean(s_vals)) if s_vals else 0.0
        min_s = float(min(s_vals)) if s_vals else 0.0
        frozen_ratio = cam_frozen[cam_key] / cam_pairs[cam_key] if cam_pairs[cam_key] else 0.0
        cam_report[cam_key] = {
            "samples": len(b_vals),
            "brightness_mean": round(mean_b, 1),
            "brightness_min": round(float(min(b_vals)), 1) if b_vals else 0.0,
            "brightness_max": round(float(max(b_vals)), 1) if b_vals else 0.0,
            "sharpness_mean": round(mean_s, 1),
            "sharpness_min": round(min_s, 1),
            "frozen_pair_ratio": round(frozen_ratio, 3),
        }
        if b_vals and mean_b < 20.0:
            warnings_list.append(f"카메라 {cam_key}: 평균 밝기가 매우 어둡습니다 ({mean_b:.1f}/255).")
        if b_vals and mean_b > 245.0:
            warnings_list.append(f"카메라 {cam_key}: 평균 밝기가 과노출에 가깝습니다 ({mean_b:.1f}/255).")
        if s_vals and mean_s < blur_threshold:
            warnings_list.append(f"카메라 {cam_key}: 평균 선명도가 낮습니다 ({mean_s:.1f} < {blur_threshold}).")
        if frozen_ratio > 0.5:
            warnings_list.append(f"카메라 {cam_key}: 정지/중복 샘플 프레임 비율이 높습니다 ({frozen_ratio * 100:.0f}%).")

    if any(v > 0 for v in nan_counts.values()):
        warnings_list.append(f"NaN/Inf 발견: {nan_counts}")

    labels = read_labels(root)
    label_summary: dict[str, Any] | None = None
    if labels:
        outcomes = Counter(r.get("outcome", "") for r in labels)
        fail_types = Counter(r.get("failure_type", "") for r in labels if r.get("outcome") == "failure")
        label_summary = {
            "total_labeled": len(labels),
            "success": outcomes.get("success", 0),
            "failure": outcomes.get("failure", 0),
            "failure_types": dict(fail_types),
        }
        # LeRobot은 timestamp를 프레임 번호 / fps로 적어 실제 끊김이 보이지 않는다. 걸린 시간으로 따로 잰다.
        real_fps: dict[int, float] = {}
        for row in labels:
            try:
                elapsed = float(row.get("elapsed_s") or 0.0)
                if elapsed > 0:
                    real_fps[int(row["episode_index"])] = int(row["num_frames"]) / elapsed
            except (KeyError, ValueError):
                continue
        if real_fps:
            label_summary["real_fps_min"] = round(min(real_fps.values()), 2)
            label_summary["real_fps_median"] = round(float(statistics.median(real_fps.values())), 2)
        for ep, value in sorted(real_fps.items()):
            if value < fps * MIN_REAL_FPS_RATIO:
                warnings_list.append(
                    f"에피소드 #{ep}: 실제로는 초당 {value:.1f}프레임만 찍혔습니다 (기대 {fps:g})."
                )

    tasks_list: list[str] = []
    if getattr(ds.meta, "tasks", None) is not None:
        tasks_list = [str(t) for t in ds.meta.tasks.index.tolist()]

    return {
        "repo_id": repo_id,
        "root": str(root),
        "fps": fps,
        "total_episodes": total_episodes,
        "total_frames": int(len(ds)),
        "action_dim": int(act_col.shape[1]) if act_col.ndim == 2 else 0,
        "state_dim": int(state_col.shape[1]) if state_col.ndim == 2 else 0,
        "camera_keys": camera_keys,
        "tasks": tasks_list,
        "length_frames": {
            "min": min(lengths) if lengths else 0,
            "median": float(statistics.median(lengths)) if lengths else 0.0,
            "max": max(lengths) if lengths else 0,
        },
        "total_gaps": sum(e["gaps"] for e in episode_summaries),
        "total_non_monotonic": sum(e["non_monotonic"] for e in episode_summaries),
        "nan_counts": nan_counts,
        "cameras": cam_report,
        "labels": label_summary,
        "episodes": episode_summaries,
        "warnings": warnings_list,
    }


def print_check_report(report: dict[str, Any]) -> None:
    print(f"=== 데이터셋 점검: {report['repo_id']} ===")
    print(f"경로: {report['root']}")
    print(
        f"에피소드: {report['total_episodes']}개 | 총 프레임: {report['total_frames']}장 | "
        f"FPS: {report['fps']:g} | 상태/행동 차원: {report['state_dim']}/{report['action_dim']}"
    )
    print(f"task: {', '.join(report['tasks']) or '(없음)'}")
    lf = report["length_frames"]
    fps = report["fps"] or 1.0
    print(
        f"회차별 길이: 최소 {lf['min']}장({lf['min'] / fps:.1f}초) / "
        f"중앙 {lf['median']:.1f}장({lf['median'] / fps:.1f}초) / "
        f"최대 {lf['max']}장({lf['max'] / fps:.1f}초)"
    )
    print(
        f"끊김(2프레임 초과): {report['total_gaps']}건 | "
        f"역행·중복 시각: {report['total_non_monotonic']}건 | "
        f"NaN/Inf: {report['nan_counts']}"
    )
    if report["labels"] is not None:
        lb = report["labels"]
        print(
            f"표시(labels.csv): 성공 {lb['success']}회 / 실패 {lb['failure']}회 "
            f"(실패 유형: {lb['failure_types']})"
        )
        if "real_fps_min" in lb:
            print(f"실제 초당 프레임: 중앙 {lb['real_fps_median']:.1f}, 최소 {lb['real_fps_min']:.1f}")
    print("\n카메라별 밝기·흐림(샘플 프레임):")
    for cam_key, stat in report["cameras"].items():
        print(
            f"  - {cam_key}: 밝기 평균 {stat['brightness_mean']:.1f} "
            f"({stat['brightness_min']:.1f}~{stat['brightness_max']:.1f}), "
            f"선명도(Laplacian) 평균 {stat['sharpness_mean']:.1f} (최소 {stat['sharpness_min']:.1f}), "
            f"정지 비율 {stat['frozen_pair_ratio'] * 100:.1f}%"
        )
    print("\n회차별 요약:")
    for ep in report["episodes"]:
        print(
            f"  ep {ep['episode_index']:02d}: {ep['frames']:4d}장 ({ep['duration_s']:4.1f}초), "
            f"끊김 {ep['gaps']}건, 최대 간격 {ep['max_dt_ms']:.1f}ms"
        )
    if report["warnings"]:
        print("\n[주의] 확인할 항목:")
        for w in report["warnings"]:
            print(f"  - {w}")
    else:
        print("\n[OK] 이상 항목 없음.")


# ---- CLI ----


def _build_record_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m real.record_roll",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="장치를 열지 않고 60회 순서표만 출력한다")
    parser.add_argument("--table", type=Path, default=None, help="학습용 60회 순서표를 CSV로 저장할 경로")
    parser.add_argument("--eval-table", type=Path, default=None, help="평가용 30회 조건표를 CSV로 저장할 경로")
    parser.add_argument("--preflight-only", action="store_true", help="읽기 전용 시작 전 점검만 실행하고 종료한다")
    parser.add_argument("--root", type=Path, default=None, help="원본 데이터셋을 저장할 폴더")
    parser.add_argument("--repo-id", type=str, default="local/omniscan_roll_raw", help="데이터셋 식별 이름")
    parser.add_argument("--resume", action="store_true", help="기존 데이터셋과 labels.csv를 이어서 녹화한다")
    parser.add_argument("--follower-port", type=str, default="", help="팔로워 /dev/serial/by-id/... 경로")
    parser.add_argument("--leader-port", type=str, default="", help="리더 /dev/serial/by-id/... 경로")
    parser.add_argument("--follower-id", type=str, default=DEFAULT_FOLLOWER_ID, help="팔로워 보정 ID")
    parser.add_argument("--leader-id", type=str, default=DEFAULT_LEADER_ID, help="리더 보정 ID")
    parser.add_argument("--wrist-device", type=str, default="", help="손목 카메라 /dev/v4l/by-path/... 경로")
    parser.add_argument("--astra-device", type=str, default=None, help="Astra S OpenNI2 URI (비우면 첫 장치)")
    parser.add_argument("--astra-redist", type=str, default=None, help="OpenNI2 Redist 경로 (비우면 OPENNI2_REDIST)")
    parser.add_argument("--wrist-fourcc", type=str, default="MJPG", help="손목 카메라 FOURCC (기본 MJPG)")
    parser.add_argument("--episode-time", type=float, default=DEFAULT_EPISODE_TIME_S, help="회차당 최대 녹화 시간(초)")
    parser.add_argument("--no-streaming-encoding", action="store_true", help="실시간 비디오 인코딩 끄기")
    parser.add_argument("--encoder-threads", type=int, default=2, help="비디오 인코더 스레드 수")
    return parser


def _run_filter_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m real.record_roll filter-success",
        description="원본은 그대로 두고 성공한 에피소드만 모은 학습용 묶음을 만든다.",
    )
    parser.add_argument("--root", type=Path, required=True, help="원본 데이터셋 폴더")
    parser.add_argument("--repo-id", type=str, required=True, help="원본 데이터셋 repo_id")
    parser.add_argument("--out-root", type=Path, required=True, help="성공만 저장할 새 폴더")
    parser.add_argument("--out-repo-id", type=str, required=True, help="새 학습용 데이터셋 repo_id")
    args = parser.parse_args(argv)
    res = filter_success_dataset(
        root=args.root,
        repo_id=args.repo_id,
        out_root=args.out_root,
        out_repo_id=args.out_repo_id,
    )
    print(
        f"완료: 원본 {res['source_episodes']}개 중 성공 {res['kept_success']}개만 추출 "
        f"(실패 {res['dropped_failure']}개 제외) -> {res['out_root']}"
    )
    return 0


def _run_check_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m real.record_roll check",
        description="녹화된 데이터셋의 프레임 수, 끊김, 카메라 밝기·흐림, 회차별 길이를 요약한다.",
    )
    parser.add_argument("--root", type=Path, required=True, help="점검할 데이터셋 폴더")
    parser.add_argument("--repo-id", type=str, required=True, help="데이터셋 repo_id")
    parser.add_argument("--samples", type=int, default=5, help="에피소드당 영상 점검 샘플 프레임 수")
    parser.add_argument("--out", type=Path, default=None, help="요약 JSON 저장 경로")
    args = parser.parse_args(argv)
    report = inspect_recorded_dataset(
        root=args.root,
        repo_id=args.repo_id,
        samples_per_episode=args.samples,
    )
    print_check_report(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"점검 JSON 저장: {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "filter-success":
        return _run_filter_cli(args_list[1:])
    if args_list and args_list[0] == "check":
        return _run_check_cli(args_list[1:])

    parser = _build_record_parser()
    args = parser.parse_args(args_list)

    train_trials = build_train_schedule()
    eval_trials = build_eval_schedule()

    if args.table is not None:
        write_schedule_csv(train_trials, args.table)
        print(f"학습용 60회 순서표 저장: {args.table}")
    if args.eval_table is not None:
        write_schedule_csv(eval_trials, args.eval_table)
        print(f"평가용 30회 조건표 저장: {args.eval_table}")
    if args.dry_run:
        print_schedule(train_trials, "학습용 굴리기 순서표")
        if args.eval_table is not None:
            print()
            print_schedule(eval_trials, "평가용 굴리기 조건표")
        return 0
    if args.table is not None and not args.preflight_only and args.root is None and not args.follower_port:
        return 0

    if not args.wrist_device:
        parser.error("실행하려면 --wrist-device(/dev/v4l/by-path/...)가 필요합니다.")

    cam_configs = build_camera_configs(
        wrist_device=args.wrist_device,
        astra_device=args.astra_device,
        astra_redist=args.astra_redist,
        wrist_fourcc=args.wrist_fourcc or None,
    )

    problems = run_preflight(
        follower_port=args.follower_port,
        leader_port=args.leader_port,
        follower_id=args.follower_id,
        leader_id=args.leader_id,
        camera_configs=cam_configs,
    )
    if problems:
        print("\n[NG] 시작 전 점검에서 문제가 발견되었습니다. 시작하지 마세요:")
        for item in problems:
            print(f"  - {item}")
        return 1
    print("\n[OK] 시작 전 점검 통과.")
    if args.preflight_only:
        return 0

    if args.root is None:
        parser.error("녹화를 시작하려면 --root <저장 폴더>를 지정하세요.")

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    robot = SO101Follower(
        SO101FollowerConfig(
            port=args.follower_port,
            id=args.follower_id,
            cameras=cam_configs,
            use_degrees=True,
            max_relative_target=MAX_RELATIVE_TARGET,
            disable_torque_on_disconnect=DISABLE_TORQUE_ON_DISCONNECT,
        )
    )
    teleop = SO101Leader(
        SO101LeaderConfig(
            port=args.leader_port,
            id=args.leader_id,
            use_degrees=True,
        )
    )

    summary = record_roll_session(
        root=args.root,
        repo_id=args.repo_id,
        robot=robot,
        teleop=teleop,
        trials=train_trials,
        episode_time_s=args.episode_time,
        resume=args.resume,
        streaming_encoding=not args.no_streaming_encoding,
        encoder_threads=args.encoder_threads,
    )
    print(
        f"\n세션 종료: 누적 에피소드 {summary['total_episodes']}개 "
        f"(이번 세션 성공 {summary['saved_success']}, 실패 {summary['saved_failure']}, 버림 {summary['discarded']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
