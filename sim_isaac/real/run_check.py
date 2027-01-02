"""실물을 켜기 전 점검. 빠진 것마다 무엇을 하면 되는지 알려 준다. 아무것도 움직이지 않는다."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from arm_motion import PARK_GRIPPER_DEG, park_q
from config import HERE
from real import arms as real_arms
from real.arms import ARM_NAMES, Limits, MOTORS, load_mapping, mapping_path
from real.cameras import is_stable_device_path, load_camera_config, missing_fields
from real.device import belt_command, belt_distance_error
from real.link import is_loopback_host, load_link_config, load_token
from real.motion import BeltCalibration, MotionConfig
from real.run_config import (ConfigError, DEPTH_CAMERAS, NEEDED_CAMERAS, RunConfig, camera_problems, load_run_config,
                             load_workcell, merge_cameras, read_yaml)
from real.wrist_mask import load_wrist_mask
from so101 import So101, finger_spec
from surface_check import is_unusable_image

PYTHON = "python -m"
CAMERA_WORDS = {"top": "위 카메라", "wrist": "손목 카메라", "inspect": "아래 검사 카메라", "table": "턴테이블 카메라", "assist": "보조 카메라"}
DEFAULT_BELT_ERROR_MM = 5.0  # tracked_cell의 기본값과 같다
BELT_RUN_NEEDED_S = 10.5  # 흐름이 벨트를 한 번에 가장 오래 돌리는 시간. 아두이노의 한 번 제한이 이보다 짧으면 도중에 선다
CAMERA_MOVED_MM = 80.0  # 보정한 카메라 자리가 설계와 이만큼 다르면 잘못 쟀는지 묻는다
# 모의 셀에서 더미를 여럿 돌렸을 때 흐름이 쓴 관절 각(도). 기준 자세가 이보다 좁으면 그 자세가 나올 때 멈춘다.
FLOW_RANGE_DEG = {
    "arm1": ((-107, -100, -58, 21, -150, -10), (90, 66, 92, 95, 161, 49)),
    "arm2": ((-109, -100, -57, -95, -148, -10), (107, 61, 94, 95, 110, 49)),
}
BOARDS = {"top": "large", "assist": "large"}  # 나머지는 작은 판 (docs/실물/카메라_보정.md의 표)
COPY_FROM_JETSON = "이 일은 Jetson에서 하고, 끝나면 Jetson의 real/{file}을 이 컴퓨터의 같은 자리로 복사하세요."
CONNECT_TODO = {  # 카메라나 벨트에 연결하지 못했을 때 볼 곳. 어느 컴퓨터에 꽂았느냐에 따라 다르다
    "local": "아두이노와 카메라의 USB 케이블, USB 허브 전원을 확인하세요. 이 장치를 쓰는 다른 프로그램이 켜져 있으면 끄세요. (docs/실물/벨트_턴테이블_연결.md 8번, 카메라_연결.md 7번)",
    "jetson": "Jetson에서 python -m real.link serve --config real/link.yaml 이 떠 있는지, 랜선과 아두이노 USB가 꽂혔는지 확인하세요. (docs/실물/Jetson_연결.md)",
}
RESNET = "resnet18-f37072fd.pth"


@dataclass
class Item:
    state: str  # 정상, 할 일(이대로는 돌릴 수 없다), 살펴보기(돌릴 수는 있다), 건너뜀
    what: str
    todo: str = ""


@dataclass
class Report:
    items: list[Item] = field(default_factory=list)

    def good(self, what: str) -> None:
        self.items.append(Item("정상", what))

    def bad(self, what: str, todo: str) -> None:
        self.items.append(Item("할 일", what, todo))

    def look(self, what: str, todo: str = "") -> None:
        self.items.append(Item("살펴보기", what, todo))

    def skip(self, what: str) -> None:
        self.items.append(Item("건너뜀", what))

    @property
    def ready(self) -> bool:
        return not any(i.state == "할 일" for i in self.items)

    def lines(self, start: int = 0) -> list[str]:
        out = []
        for item in self.items[start:]:
            out.append(f"[{item.state}] {item.what}")
            out += [f"         -> {line}" for line in item.todo.splitlines()]
        return out


@dataclass
class Prepared:
    """점검에서 읽은 것. 빠진 것은 None이다."""

    run: RunConfig | None = None
    workcell: dict | None = None
    cfg: dict | None = None  # 카메라 보정값을 합친 실행 설정
    arms: dict | None = None
    belt: BeltCalibration | None = None
    motion: MotionConfig | None = None
    cameras: dict | None = None
    photos: Path | None = None
    mask: Path | None = None


def installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def shown(path: Path) -> str:
    """sim_isaac 폴더 기준으로 짧게 적은 경로."""
    try:
        return str(path.relative_to(HERE))
    except ValueError:
        return str(path)


def check_files(path: str | Path, *, need_arms: bool = True, need_motion: bool = True,
                need_photos: bool = True) -> tuple[Report, Prepared]:
    """설정 파일만 본다. 장치는 열지 않는다. need_*를 끄면 위 카메라로 상자만 찾거나 등록 사진을 만들 때 필요한 것만 본다."""
    report, got = Report(), Prepared()
    try:
        got.run = load_run_config(path)
    except FileNotFoundError:
        report.bad(f"실행 설정 {shown(Path(path))} 파일이 없습니다.", "cp real/run.example.yaml real/run.yaml 로 복사하고 안의 값을 확인하세요.")
        return report, got
    except (ConfigError, OSError) as exc:
        report.bad(str(exc), "real/run.example.yaml을 보고 고치세요.")
        return report, got
    report.good(f"실행 설정 {shown(Path(path))}")
    try:
        got.workcell = load_workcell(got.run.workcell)
    except ConfigError as exc:
        report.bad(str(exc), f"{shown(Path(path))}의 workcell에 sim_isaac 폴더에 있는 작업 셀 설정 이름을 적으세요. 예: workcell_real_setup.yaml")
        return report, got
    report.good(f"작업 셀 설정 {got.run.workcell}")
    if spot := got.workcell.get("normal_spot"):
        report.look(f"정상 상자를 놓을 자리: {spot_words(spot)}", "책상에 테이프로 표시하고 그 안을 비워 두세요. (docs/실물/실행.md 1번)")
    _cameras(report, got, NEEDED_CAMERAS if need_arms else DEPTH_CAMERAS)
    if need_arms:
        _arms(report, got)
    if need_motion:
        _motion(report, got)
    if got.run.connection == "jetson":
        _link(report, got)
    if need_arms and got.cfg is not None:
        _photos(report, got, need_photos=need_photos)
    elif need_arms:
        report.skip("상품 등록 사진과 손가락 가림 파일. 파일 이름이 카메라 보정값으로 정해져 보정이 끝난 뒤에 봅니다.")
    _segment(report, got, features=need_arms)
    return report, got


def spot_words(spot: dict) -> str:
    """정상 자리의 크기와 위치를 셀 앞에 선 사람이 자로 잴 수 있는 말로 바꾼다."""
    (x0, x1), (y0, y1) = spot["area_x"], spot["area_y"]
    house = next(k for k in spot["keep_out"] if k["name"] == "검사 카메라 집")
    return (f"검사 카메라 집 앞면에서 사람 쪽으로 {house['y'][0] - y1:g}mm부터 {house['y'][0] - y0:g}mm까지, "
            f"집 왼쪽 면보다 {house['x'][0] - x0:g}mm 왼쪽부터 오른쪽으로 {x1 - x0:g}mm")


def _missing_file(report: Report, path: Path, word: str, example: str, guide: str) -> bool:
    if path.is_file():
        return False
    report.bad(f"{word} {shown(path)} 파일이 없습니다.", f"cp real/{example} {shown(path)} 로 복사하고 docs/실물/{guide}를 따라 채우세요.")
    return True


# ---- 카메라 ----
def _cameras(report: Report, got: Prepared, needed) -> None:
    path = got.run.files["cameras"]
    if _missing_file(report, path, "카메라 설정", "cameras.example.yaml", "카메라_연결.md"):
        return
    try:
        got.cameras = load_camera_config(path)
    except Exception as exc:  # noqa: BLE001 - YAML 오류도 같은 안내를 한다
        report.bad(f"카메라 설정 {shown(path)}를 읽지 못했습니다. {exc}", "real/cameras.example.yaml을 보고 모양을 고치세요.")
        return
    planned, measured, ok = got.workcell["cameras"], got.cameras["cameras"], True
    for name in (*needed, *(("assist",) if "assist" in planned and len(needed) > 1 else ())):
        word = f"{CAMERA_WORDS[name]}({name})"
        if name not in planned:
            ok = False
            report.bad(f"{word}가 작업 셀 설정 {got.run.workcell}의 cameras에 없습니다.", "카메라 4대(top, wrist, inspect, table)가 있는 작업 셀 설정을 쓰세요.")
            continue
        mount = planned[name].get("mount")
        problems = camera_problems(name, measured.get(name), mount=mount)
        if problems and name not in needed:
            report.look(f"{word}는 쓰지 않습니다. {', '.join(problems)}.", "없어도 됩니다. 기록 사진만 빠집니다.")
            continue
        if problems:
            ok = False
            report.bad(f"{word}를 쓸 준비가 안 됐습니다. {', '.join(problems)}.", _camera_todo(name, path, problems, mount, got.run.connection))
            continue
        _camera_details(report, got, name, word)
    if ok:
        got.cfg = merge_cameras(got.workcell, got.cameras)
        got.cfg["pile"] = []  # 설정에 적힌 더미는 시뮬레이션의 정답이다


def _camera_todo(name: str, path: Path, problems: list[str], mount: str | None, connection: str) -> str:
    tool, config = f"{PYTHON} real.calibrate_cameras", f"--config {shown(path)}"
    text = " ".join(problems)
    todo = []
    if "설정이" in text or "resolution" in text or "device" in text:
        todo.append(f"{shown(path)}의 {name}에 장치와 사진 크기를 적으세요. (docs/실물/카메라_연결.md)")
    if "intrinsics" in text or "설정이" in text:
        todo.append(f"렌즈 보정: {tool} lens {name} {config} --board {BOARDS.get(name, 'small')}")
    if "pose" in text or "설정이" in text or "mount" in text:
        todo.append(f"자리 보정: {tool} {'wrist' if mount else 'pose'} {name} {config} ... (나머지 값은 docs/실물/카메라_보정.md)")
    if connection == "jetson":
        todo.append(COPY_FROM_JETSON.format(file=path.name))
    return "\n".join(todo)


def _camera_details(report: Report, got: Prepared, name: str, word: str) -> None:
    cam, plan = got.cameras["cameras"][name], got.workcell["cameras"][name]
    away = float(np.linalg.norm(np.asarray(cam["pose"]["eye"], float) - np.asarray(plan["eye"], float)))
    if away > CAMERA_MOVED_MM:
        report.look(f"{word}의 잰 자리가 설계한 자리와 {away:.0f}mm 다릅니다.",
                    "실제로 그렇게 달았으면 괜찮습니다. 아니면 자리 보정을 다시 하세요. 자리의 단위는 mm입니다.")
    else:
        report.good(f"{word} 보정값, 사진 크기 {cam['resolution'][0]}x{cam['resolution'][1]}")
    if cam["resolution"][0] * plan["resolution"][1] != cam["resolution"][1] * plan["resolution"][0]:
        report.look(f"{word}의 사진 가로세로 비율이 작업 셀 설정({plan['resolution'][0]}x{plan['resolution'][1]})과 다릅니다.",
                    "보정한 값을 씁니다. 보이는 넓이가 달라지니 찍은 사진에서 필요한 곳이 다 보이는지 확인하세요.")
    if name == "top" and cam.get("kind") != "astra":
        report.bad(f"{word}의 kind가 {cam.get('kind')}입니다. 상자 높이를 재려면 깊이 카메라여야 합니다.", "kind를 astra로 적고 Astra S를 연결하세요.")
    if cam.get("kind") == "uvc" and not is_stable_device_path(cam.get("device")):
        report.bad(f"{word}의 device가 꽂는 순서에 따라 바뀌는 이름입니다.", "ls -l /dev/v4l/by-path/ 에 나온 이름을 device에 적으세요.")
    rest = [m for m in missing_fields(got.cameras, name)[name] if not m.startswith(("intrinsics", "resolution", "device"))]
    if rest:
        report.look(f"{word}에 아직 비어 있는 값: {', '.join(rest)}", "노출과 초점을 고정하지 않으면 파손 비교가 흔들립니다. (docs/실물/카메라_연결.md)")


# ---- 팔 ----
def _arms(report: Report, got: Prepared) -> None:
    path = got.run.files["arms"]
    try:
        finger = finger_spec(got.workcell)
        So101((0, 0), 0, 0, finger_trim=finger[0])
    except FileNotFoundError:
        report.bad("SO-101 팔의 모양 파일(URDF)이 없습니다.",
                   "저장소 맨 위 폴더에서 python sim/setup_assets.py 를 실행하거나, 이미 받은 폴더를 환경 변수 SO101_DIR에 적으세요.")
        return
    if not installed("lerobot"):
        report.bad("LeRobot이 설치되지 않아 팔과 통신할 수 없습니다.", "docs/실물/팔_연결.md의 2번을 따라 LeRobot 0.7.1을 설치한 파이썬으로 실행하세요.")
    if _missing_file(report, path, "팔 설정", "arms.example.yaml", "팔_연결.md"):
        return
    try:
        raw = read_yaml(path)
        settings = raw["arms"]
        if set(settings) != set(ARM_NAMES):
            raise ConfigError(f"{shown(path)}의 arms에는 arm1과 arm2가 있어야 합니다.")
    except (ConfigError, KeyError, TypeError) as exc:
        report.bad(f"팔 설정을 읽지 못했습니다. {exc}", "real/arms.example.yaml을 보고 모양을 고치세요.")
        return
    if raw.get("workcell") != got.run.workcell:
        report.bad(f"팔 설정의 workcell({raw.get('workcell')})이 실행 설정의 workcell({got.run.workcell})과 다릅니다.",
                   f"{shown(path)}와 {shown(got.run.path)}에 같은 파일 이름을 적으세요. 다르면 팔의 자리를 서로 다르게 압니다.")
    before = len(report.items)
    ports, ids = {}, {}
    for name in ARM_NAMES:
        _arm(report, got, name, settings[name] or {}, path.parent, ports, ids)
    if not any(i.state == "할 일" for i in report.items[before:]):
        got.arms = settings
        report.good("두 팔의 포트, 각도 대응 파일, 한도")


def _arm(report: Report, got: Prepared, name: str, cfg: dict, folder: Path, ports: dict, ids: dict) -> None:
    port = Path(cfg.get("port") or "")
    if port.parent != real_arms.BY_ID:
        report.bad(f"{name}의 port가 비었거나 고정된 이름이 아닙니다.", "ls -l /dev/serial/by-id/ 에 나온 이름을 앞의 폴더까지 통째로 적으세요.")
    elif not port.is_symlink():
        report.bad(f"{name}의 포트가 보이지 않습니다. ({port.name})", "팔의 USB 케이블과 어댑터 전원을 확인하세요.")
    elif (real := port.resolve()) in ports:
        report.bad(f"{name}과 {ports[real]}에 같은 포트가 적혀 있습니다.", "팔마다 자기 어댑터의 이름을 적으세요.")
    else:
        ports[real] = name
    robot = cfg.get("robot_id")
    if not isinstance(robot, str) or not robot.strip():
        report.bad(f"{name}의 robot_id가 비었습니다.", "lerobot-calibrate에서 쓴 이름을 적으세요. (docs/실물/팔_연결.md의 2번)")
        return
    if robot in ids:
        report.bad(f"{name}과 {ids[robot]}의 robot_id가 같습니다.", "팔마다 다른 이름으로 lerobot-calibrate를 하세요.")
    ids[robot] = name
    try:
        Limits.from_config(cfg["limits"])
    except (KeyError, TypeError, ValueError) as exc:
        report.bad(f"{name}의 limits(멈추는 한도)가 잘못됐습니다. {exc}", "real/arms.example.yaml의 limits를 그대로 옮겨 시작하세요.")
    make_map = (f"{shown(got.run.files['arms'])}의 {name}에 model_reference_deg를 적고 "
                f"{PYTHON} real.arms --config {shown(got.run.files['arms'])} map {name}\n(docs/실물/팔_연결.md의 5번)")
    try:
        file = mapping_path(cfg, folder)
        mapping = load_mapping(file)
    except FileNotFoundError:
        report.bad(f"{name}의 각도 대응 파일이 없습니다. ({shown(file)})", make_map)
        return
    except (OSError, KeyError, TypeError, ValueError) as exc:
        report.bad(f"{name}의 각도 대응 파일을 읽지 못했습니다. {exc}", make_map)
        return
    if mapping.robot_id != robot:
        report.bad(f"{name}의 각도 대응 파일은 다른 팔({mapping.robot_id})의 것입니다.", f"mapping에 {robot}의 파일을 적거나 map을 다시 하세요.")
    low, high = mapping.model_deg.min(axis=0), mapping.model_deg.max(axis=0)
    kin = So101((0, 0), 0, 0)
    fold = np.degrees([*park_q(kin, got.workcell[name]["park_pan"]), math.radians(PARK_GRIPPER_DEG)])
    if short := _outside(fold, fold, low, high):
        report.bad(f"{name}의 기준 자세 두 개 사이에 접은 자세가 들어 있지 않습니다. ({short})",
                   "이 관절은 접은 각도이거나 그보다 바깥인 기준 자세를 골라 map을 다시 하세요.")
    elif short := _outside(*map(np.array, FLOW_RANGE_DEG[name]), low, high):
        report.look(f"{name}의 기준 자세가 공정이 쓰는 범위보다 좁습니다. ({short})",
                    "그 각도가 필요해지면 도중에 안전하게 멈춥니다. 걸리지 않는 데까지 기준 자세를 넓게 잡아 map을 다시 하세요.")


def _outside(want_low, want_high, low, high) -> str:
    return ", ".join(f"{motor} {a:.0f}~{b:.0f}도 필요, 지금 {lo:.0f}~{hi:.0f}도" if a != b else f"{motor} {a:.0f}도 필요, 지금 {lo:.0f}~{hi:.0f}도"
                     for motor, a, b, lo, hi in zip(MOTORS, want_low, want_high, low, high) if a < lo - 1e-6 or b > hi + 1e-6)


# ---- 벨트와 턴테이블 ----
def _motion(report: Report, got: Prepared) -> None:
    path = got.run.files["motion"]
    if _missing_file(report, path, "벨트·턴테이블 설정", "motion.example.yaml", "벨트_턴테이블_연결.md"):
        return
    try:
        got.motion = MotionConfig.from_yaml(path)
    except (OSError, TypeError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        report.bad(f"벨트·턴테이블 설정을 읽지 못했습니다. {exc}", "real/motion.example.yaml을 보고 고치세요.")
        return
    if got.run.connection == "local":
        if not (got.motion.port or "").startswith("/dev/serial/by-id/"):
            report.bad("벨트 아두이노의 port가 비었거나 고정된 이름이 아닙니다.", "ls -l /dev/serial/by-id/ 에 나온 이름을 적으세요.")
        elif not Path(got.motion.port).exists():
            report.bad("벨트 아두이노가 보이지 않습니다.", "아두이노의 USB 케이블을 확인하세요.")
        if not installed("serial"):
            report.bad("pyserial이 설치되지 않아 아두이노와 통신할 수 없습니다.", "python -m pip install pyserial")
    belt, speed, ok = got.motion.belt, float(got.workcell["belt"]["speed"]), True
    for direction, word, measured in ((1, "forward", belt.forward), (-1, "reverse", belt.reverse)):
        try:
            belt_command(belt, direction, speed)
        except ValueError as exc:
            ok = False
            measure = f"{PYTHON} real.motion --config {shown(path)} calibrate-belt --dir {word} --cmd 50 (docs/실물/벨트_턴테이블_연결.md)"
            if got.run.connection == "jetson":
                measure += "\n" + COPY_FROM_JETSON.format(file=path.name)
            if measured and direction > 0:
                near = min((p.speed_mm_s for p in measured.values()), key=lambda v: abs(v - speed))
                report.bad(str(exc), f"{got.run.workcell}의 belt.speed를 잰 값 {near:.1f}로 고치세요. 고치면 등록 사진 파일 이름도 바뀝니다.")
            elif measured:
                report.bad(str(exc), f"--cmd를 바꿔 가며 {speed:g}mm/s에 가까운 명령을 찾아 재세요.\n{measure}")
            else:
                report.bad(str(exc), f"벨트 속도 재기: {measure}")
    if not ok:
        return
    got.belt = belt
    error = max(belt_distance_error(belt, d, speed) for d in (1, -1))
    allowed = float(got.workcell["belt"].get("error_mm", DEFAULT_BELT_ERROR_MM))
    if error > allowed:
        report.bad(f"벨트가 간 거리를 최대 {error:.1f}mm 틀리게 알 수 있는데 셀은 {allowed:g}mm까지만 봐줍니다.",
                   f"{got.run.workcell}의 belt에 error_mm: {math.ceil(error)} 을 적으세요.")
    else:
        report.good(f"벨트 속도 {speed:g}mm/s, 거리 오차 어림 {error:.1f}mm (허용 {allowed:g}mm)")


def _link(report: Report, got: Prepared) -> None:
    path = got.run.files["link"]
    if _missing_file(report, path, "Jetson 연결 설정", "link.example.yaml", "Jetson_연결.md"):
        return
    try:
        cfg = load_link_config(path)
        host = str(cfg.get("host") or "127.0.0.1")
        if is_loopback_host(host):
            report.look(f"Jetson 주소가 이 컴퓨터({host})로 되어 있습니다.", f"Jetson이 따로 있으면 {shown(path)}의 host에 그 주소를 적으세요.")
            return
        if not cfg.get("token_file"):
            raise ConfigError("token_file이 비었습니다.")
        cfg_token = Path(cfg["token_file"])
        load_token(cfg_token)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        report.bad(f"Jetson 연결 설정을 쓸 수 없습니다. {exc}",
                   f"{PYTHON} real.link make-token --out real/link.token 으로 만들고 두 컴퓨터에 같은 파일을 두세요. sim_isaac 폴더에서 실행해야 합니다.\n(docs/실물/Jetson_연결.md)")
        return
    report.good(f"Jetson 연결 설정 (주소 {host})")


# ---- 사진과 모델 ----
def _photos(report: Report, got: Prepared, *, need_photos: bool = True) -> None:
    import flow_line

    trim, thick = finger_spec(got.cfg)
    view = SimpleNamespace(cfg=got.cfg, wrist=got.cfg["cameras"]["wrist"], finger_trim=trim, finger_thickness=thick)
    got.photos = Path(flow_line.LineFlow.db_cache_path(view))
    got.mask = Path(flow_line.LineFlow.wrist_mask_path(view))
    if got.photos.is_file():
        report.good(f"상품 등록 사진 {shown(got.photos)}")
    elif need_photos:
        report.bad(f"상품 등록 사진 파일이 없습니다. ({shown(got.photos)})",
                   f"먼저 목록 보기: {PYTHON} real.register_photos --dry-run\n"
                   f"등록 사진 만들기: {PYTHON} real.register_photos --slow (docs/실물/실행.md의 1번)\n"
                   "카메라 보정값이나 벨트 속도를 바꾸면 파일 이름이 바뀌어 새로 만들어야 합니다.")
    else:
        report.look(f"상품 등록 사진 파일이 아직 없습니다. ({shown(got.photos)})", "지금 이 파일을 새로 만듭니다.")
    if not got.mask.is_file():
        report.bad(f"손목 카메라에서 손가락이 가리는 자리 파일이 없습니다. ({shown(got.mask)})",
                   f"Arm 2의 집게를 닫고 팔 자세를 바꿔 가며 여섯 장 넘게 찍은 뒤 (docs/실물/실행.md의 1번)\n{PYTHON} real.wrist_mask <사진들> --out {shown(got.mask)}")
        return
    try:
        mask = load_wrist_mask(got.mask)
        (h, w), want = mask.shape, got.cfg["cameras"]["wrist"]["resolution"]
        if abs(w / h - want[0] / want[1]) > 0.01:
            raise ValueError(f"크기가 {w}x{h}라 손목 카메라 사진({want[0]}x{want[1]})과 모양이 다릅니다.")
        if not 0.002 < mask.mean() < 0.6:  # flow_line.hidden이 받아들이는 범위
            raise ValueError(f"가린 자리가 화면의 {mask.mean():.0%}라 이상합니다.")
    except (OSError, ValueError, RuntimeError) as exc:
        report.bad(f"손가락 가림 파일을 쓸 수 없습니다. {exc}", f"파일을 지우고 {PYTHON} real.wrist_mask 로 다시 만드세요.")
        return
    report.good(f"손가락 가림 파일 {shown(got.mask)}")


def _segment(report: Report, got: Prepared, *, features: bool) -> None:
    weights, device = got.run.segment["weights"], got.run.segment["device"]
    if weights.is_file():
        report.good(f"상자 찾기 모델 {shown(weights)}")
    else:
        report.bad(f"상자 찾기 모델 {shown(weights)} 파일이 없습니다.",
                   f"학습한 파일을 그 자리에 복사하거나 {shown(got.run.path)}의 segment.weights를 고치세요. 새로 만들려면 seg_train.py로 학습합니다.")
    if not (installed("torch") and installed("torchvision")):
        report.bad("상자 찾기에 쓰는 torch와 torchvision이 없습니다.", "torch를 설치한 파이썬으로 실행하세요.")
        return
    if device != "cpu":
        import torch

        if not torch.cuda.is_available():
            if device == "cuda":
                report.bad("이 컴퓨터에서 그래픽카드(cuda)를 쓸 수 없습니다.", f"{shown(got.run.path)}의 segment.device를 cpu로 바꾸세요.")
            else:
                report.look("그래픽카드를 쓸 수 없어 상자 찾기가 느립니다.")
    if features:
        home = Path(os.environ.get("TORCH_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch")
        if not (home / "hub" / "checkpoints" / RESNET).is_file():
            report.look("상품 모습을 견주는 모델(ResNet18)을 아직 받지 않았습니다.", "처음 실행할 때 인터넷에서 자동으로 받습니다. 팔이 움직이기 전입니다.")


# ---- 연결한 뒤 ----
def check_arms(report: Report, pair) -> dict:
    """두 팔을 읽기만 한다. 시작할 때 견줄 지금 자세(원본 눈금)를 돌려준다."""
    poses = {}
    for name, arm in pair.arms.items():
        try:
            raw = arm.drive.read_raw()
            hot = float(np.max(arm.drive.read_temperature()))
            arm.drive.read_load()
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            report.bad(f"{name}의 값을 읽지 못했습니다. {exc}", f"전원과 케이블을 보고 {PYTHON} real.arms --config <팔 설정> read 로 확인하세요.")
            continue
        poses[name] = raw
        try:
            pose = arm.control.joint_map.decode(arm.drive.observation(raw))
            off = np.degrees(np.abs(arm.control.joint_map.nearest(pose) - pose))
            if off.max() > real_arms.START_OUTSIDE_DEG:
                raise ValueError(f"{MOTORS[int(off.argmax())]}이 {off.max():.1f}도 벗어남")
        except ValueError as exc:
            report.bad(f"{name}이 기준 자세 바깥에 있습니다. ({exc})", "팔을 손으로 받쳐 접은 자세 가까이 옮기고 다시 하세요.")
            continue
        if hot >= arm.limits.temperature_c - 5:
            report.bad(f"{name}의 모터가 뜨겁습니다. ({hot:.0f}도)", "전원을 끄고 식힌 뒤 다시 하세요.")
        else:
            report.good(f"{name} 연결, 가장 뜨거운 모터 {hot:.0f}도")
    return poses


def check_motion(report: Report, motion, speed: float, connection: str) -> None:
    try:
        firmware, status = motion.firmware, motion.status()
    except Exception as exc:  # noqa: BLE001 - 연결, 인증, 시리얼 오류를 모두 같은 자리에서 알린다
        report.bad(f"벨트·턴테이블에 연결하지 못했습니다. {exc}", CONNECT_TODO[connection])
        return
    if firmware.belt_max_run_ms / 1000 < BELT_RUN_NEEDED_S:
        report.bad(f"아두이노가 벨트를 한 번에 {firmware.belt_max_run_ms / 1000:.0f}초까지만 돌립니다. {BELT_RUN_NEEDED_S:g}초가 필요합니다.",
                   "아두이노 프로그램의 BELT_MAX_RUN_MS를 12000으로 하고 다시 올리세요.")
        return
    if status.belt_cmd or status.belt_cur or status.tt_state != "IDLE":
        report.bad("벨트나 턴테이블이 이미 돌고 있습니다.", "다른 프로그램을 끄고, 그래도 돌면 벨트 전원을 껐다 켜세요.")
        return
    report.good(f"벨트·턴테이블 연결, 신호가 끊기면 {firmware.watchdog_ms / 1000:g}초 안에 벨트가 섬")


def check_cameras(report: Report, cameras, cfg: dict, names, connection: str) -> dict:
    """한 장씩 찍어 본다. 찍은 사진을 돌려준다."""
    shots = {}
    at_jetson = connection == "jetson"
    for name in names:
        word = f"{CAMERA_WORDS[name]}({name})"
        want = cfg["cameras"][name]
        try:
            model = cameras.camera_model(name)
            if model.get("hfov") is None or abs(model["hfov"] - want["hfov"]) > 0.05 or tuple(model["res"]) != tuple(want["resolution"]) \
                    or model.get("eye") is None or np.abs(np.asarray(model["eye"], float) - want["eye"]).max() > 0.05:
                if at_jetson:
                    report.bad(f"{word}의 보정값이 Jetson과 이 컴퓨터에서 다릅니다.", "Jetson의 cameras.yaml을 이 컴퓨터로 복사하고 Jetson의 프로그램을 다시 켜세요.")
                else:
                    report.bad(f"{word}가 쓰는 보정값이 설정과 다릅니다.", f"real/cameras.yaml의 {name}에 적힌 사진 크기와 보정값을 확인하고 프로그램을 다시 켜세요.")
                continue
            shot = cameras.shoot(name, depth=name in DEPTH_CAMERAS, res=tuple(want["resolution"]))
        except Exception as exc:  # noqa: BLE001
            report.bad(f"{word} 사진을 찍지 못했습니다. {exc}", f"카메라 케이블을 다시 꽂고 {PYTHON} real.cameras snap {name} --config real/cameras.yaml 로 이 카메라만 확인하세요. (docs/실물/카메라_연결.md)")
            continue
        if not shot.get("rectified", True):
            report.bad(f"{word}에 렌즈 보정값이 적용되지 않습니다.", f"{'Jetson의 ' if at_jetson else 'real/'}cameras.yaml에 보정값이 들어 있는지 확인하세요.")
        elif is_unusable_image(shot["rgb"]):
            report.bad(f"{word} 사진이 까맣거나 한 가지 색입니다.", "렌즈 덮개, 조명, 노출을 확인하세요.")
        elif "depth" in shot and np.isfinite(shot["depth"]).mean() < 0.3:
            report.bad(f"{word}의 깊이가 거의 비어 있습니다.", "카메라와 벨트 사이가 40cm보다 먼지, 햇빛이 들지 않는지 확인하세요.")
        else:
            shots[name] = shot
            report.good(f"{word} 사진")
    return shots


def fingerprint(path: Path) -> str:
    """어떤 설정으로 돌렸는지 나중에 견줄 짧은 표시. 내용은 남기지 않는다."""
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12] if path.is_file() else ""
