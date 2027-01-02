"""실물 실행 설정(run.yaml)을 읽고, 여러 설정 파일을 흐름이 쓰는 설정 하나로 합친다."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from config import HERE, load_config
from real.cameras import compute_ideal_camera, has_complete_intrinsics
from real.segment import DEVICES

NEEDED_CAMERAS = ("top", "wrist", "inspect", "table")  # 하나라도 없으면 공정을 시작하지 않는다
DEPTH_CAMERAS = ("top",)
DEFAULT_SLOW = 0.3
CONNECTIONS = ("local", "jetson")


class ConfigError(ValueError):
    """설정이 비었거나 잘못됐다. 글은 사람에게 그대로 보여 준다."""


@dataclass(frozen=True)
class RunConfig:
    path: Path
    workcell: str
    connection: str
    files: dict[str, Path]  # arms, link, cameras, motion
    segment: dict = field(default_factory=dict)
    slow: float = DEFAULT_SLOW


def resolve(path: str | Path) -> Path:
    """설정에 적은 상대 경로는 sim_isaac 폴더 기준이다. 어느 폴더에서 실행해도 같은 파일을 가리킨다."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else HERE / p


def read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        raise ConfigError(f"{path}의 형식이 잘못됐습니다" + (f" ({mark.line + 1}번째 줄 근처)." if mark else ".")) from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}가 비어 있거나 '이름: 값' 모양이 아닙니다.")
    return data


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path)
    raw = read_yaml(path)
    if raw.get("connection") not in CONNECTIONS:
        raise ConfigError(f"{path}의 connection에 local(모두 이 컴퓨터에 꽂음) 또는 jetson(카메라와 벨트를 Jetson에 꽂음)을 적으세요.")
    if not isinstance(raw.get("workcell"), str):
        raise ConfigError(f"{path}의 workcell에 작업 셀 설정 파일 이름을 적으세요.")
    needed = ["arms", "cameras", "motion"] + (["link"] if raw["connection"] == "jetson" else [])
    if empty := [k for k in needed if not isinstance(raw.get(k), str)]:
        raise ConfigError(f"{path}의 {', '.join(empty)}에 설정 파일 경로를 적으세요.")
    segment = dict(raw.get("segment") or {})
    if not isinstance(segment.get("weights"), str):
        raise ConfigError(f"{path}의 segment.weights에 상자 찾기 모델 파일 경로를 적으세요.")
    if segment.setdefault("device", "auto") not in DEVICES:
        raise ConfigError(f"{path}의 segment.device는 {', '.join(DEVICES)} 가운데 하나로 적으세요.")
    segment.setdefault("score", 0.6)
    if type(segment["score"]) not in (int, float) or not 0 < segment["score"] < 1:
        raise ConfigError(f"{path}의 segment.score는 0과 1 사이로 적으세요.")
    segment["weights"] = resolve(segment["weights"])
    slow = raw.get("slow", DEFAULT_SLOW)
    if type(slow) not in (int, float) or not 0.05 <= slow <= 1:
        raise ConfigError(f"{path}의 slow는 0.05에서 1 사이로 적으세요. 0.3이면 평소의 30% 속도입니다.")
    return RunConfig(path, raw["workcell"], raw["connection"], {k: resolve(raw[k]) for k in needed}, segment, float(slow))


def camera_problems(name: str, cam: dict | None, *, mount: str | None = None) -> list[str]:
    """이 카메라를 흐름에 쓰기에 모자란 것. 비어 있으면 쓸 수 있다."""
    if not cam:
        return ["설정이 없습니다"]
    problems = []
    if cam.get("kind") == "uvc" and not cam.get("device"):
        problems.append("device(장치 경로)가 비었습니다")
    res = cam.get("resolution")
    if not (isinstance(res, (list, tuple)) and len(res) == 2 and all(isinstance(v, int) and v > 0 for v in res)):
        problems.append("resolution(사진 크기)이 비었습니다")
    if not has_complete_intrinsics(cam.get("intrinsics")):
        problems.append("intrinsics(렌즈 보정값)가 비었습니다")
    pose = cam.get("pose") or {}
    if any(not _vector3(pose.get(k)) for k in ("eye", "target", "up")):
        problems.append("pose(카메라 자리)가 비었습니다")
    elif (cam.get("mount") or None) != mount:
        problems.append(f"mount(달린 팔)가 {cam.get('mount') or '없음'}인데 작업 셀 설정은 {mount or '없음'}입니다")
    return problems


def _vector3(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(type(x) in (int, float) for x in v)


def merge_cameras(cfg: dict, cameras: dict) -> dict:
    """보정한 카메라 값을 작업 셀 설정에 합친 새 설정.

    흐름은 카메라 자리를 두 길로 읽는다(cfg["cameras"]와 device.camera_model). 두 값이 같도록 여기 한 곳에서만 합친다.
    사진은 드라이버가 왜곡 없는 이상적인 카메라로 펴서 주므로 화각도 그 카메라의 값으로 바꾼다.
    보정하지 않은 카메라는 뺀다. 설계값이 남으면 잰 값처럼 쓰인다.
    """
    out = copy.deepcopy(cfg)
    measured = cameras.get("cameras") or {}
    for name in list(out["cameras"]):
        old, cam = out["cameras"][name], measured.get(name)
        if camera_problems(name, cam, mount=old.get("mount")):
            del out["cameras"][name]
            continue
        res = [int(v) for v in cam["resolution"]]
        new = {k: v for k, v in old.items() if k != "intrinsics"}
        new |= {k: [float(v) for v in cam["pose"][k]] for k in ("eye", "target", "up")}
        new |= {"resolution": res, "hfov": float(compute_ideal_camera(cam["intrinsics"], res)[4])}
        if cam.get("mono"):
            new["color_mode"] = "mono"
        out["cameras"][name] = new
    return out


def load_workcell(name: str) -> dict:
    try:
        return load_config(name)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"작업 셀 설정 {name}을 읽지 못했습니다. {exc}") from exc
