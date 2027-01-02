"""SO-101 기구학과 단순 충돌 모양. Isaac Sim 없이 쓸 수 있는 순수 계산 모듈 (numpy만 사용).

길이는 mm, 각도는 rad. 좌표는 작업 셀 좌표(workcell.yaml)를 그대로 쓴다.

역기구학은 반복 계산 없이 식으로 푼다. SO-101은 어깨 들기, 팔꿈치, 손목 굽히기의 세 축이 평행하고
손목 회전축이 팔의 평면에서 0.2mm밖에 벗어나지 않아서, 아래 순서로 정확히 풀린다.
  1) 손끝이 팔 평면에서 옆으로 벗어난 만큼을 빼고 어깨 회전각을 구한다
  2) 손목 굽힘축의 위치를 구한다
  3) 두 마디 삼각형으로 어깨와 팔꿈치를 구한다
치수는 공식 URDF에서 읽으므로 숫자를 옮겨 적다가 틀릴 일이 없다.

자세를 나타내는 말
  pitch: 그리퍼가 수평에서 아래로 숙인 각. 90도면 수직으로 아래를 본다
  spin : 그리퍼 축 둘레의 회전. 수직 자세에서 0이면 고정 손가락에서 움직이는 손가락으로 가는 방향이 팔 바깥쪽이다
  잡는 점: 두 손가락 사이의 가운데. 손가락 끝에서 깊이 GRIP_DEPTH만큼 안쪽
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

FIXED_GAP = 6.0  # 내려갈 때 고정 손가락과 박스 면 사이
OPEN_GAP = 56.0  # 내려갈 때 두 손가락 사이
PUSHER_X = -25.0  # 푸셔 판의 안쪽 면 (gripper_link의 x). 고정 손가락 바깥쪽이다

HERE = Path(__file__).resolve().parent
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER = "gripper"
CHAIN = ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link")
BASE_BOTTOM = 2.4  # base_link 원점에서 바닥판 아랫면까지 (메시에서 잼)
FIXED_FINGER_X = -7.9  # gripper_link에서 고정 손가락 안쪽 면의 x (메시에서 잼)
FINGER_TIP_Z = -104.4  # gripper_link에서 고정 손가락 끝의 z (메시에서 잼)
GRIP_DEPTH = 14.3  # 손가락 끝에서 잡는 점까지. 40mm 박스를 잡을 때 턱 안쪽 면이 닿는 높이에 맞췄다

# 그리퍼 관절각에 따른 두 손가락 사이 간격 (mm). 메시에서 잰 값으로, 끝에서 24mm 깊이까지 중 가장 좁은 곳이다
JAW_ANGLE_DEG = (-10, 0, 10, 20, 30, 40)
JAW_CLEAR_MM = (1.9, 15.8, 28.5, 37.8, 47.8, 59.8)
_JAW_TABLE_CACHE: dict[float, tuple[np.ndarray, np.ndarray]] = {}
JAW_CLOSED = math.radians(-10)  # 그리퍼를 끝까지 닫는 목표각 (관절 하한)
# gripper_link에서 본 움직이는 턱 관절의 자리 (공식 URDF의 값, mm와 rad). 턱 링크를 뺀 모델(CI의 시험용 URDF)에서 쓴다
JAW_ORIGIN_XYZ = (20.2, 18.8, -23.4)
JAW_ORIGIN_RPY = (1.5708, -5.24284e-08, -1.41553e-15)


def finger_spec(cfg: dict) -> tuple[float, float | None]:
    """설정의 grasp 항목에서 (줄인 손가락 길이, 고정 손가락 두께) mm를 읽는다. 없으면 기본 손가락 (0.0, None)."""
    g = cfg.get("grasp") or {}
    trim = float(g.get("finger_trim") or 0.0)
    thick = g.get("finger_thickness")
    return trim, (None if thick is None else float(thick))


def finger_tip_z(trim: float = 0.0) -> float:
    """gripper_link에서 고정 손가락 끝의 z (mm). trim만큼 짧게 만든 손가락은 손목 쪽(+z)으로 올라온다."""
    return FINGER_TIP_Z + trim


def model_dir() -> Path:
    """공식 SO-101 URDF와 메시가 있는 폴더. 환경 변수 SO101_DIR, 없으면 sim/setup_assets.py가 받는 자리."""
    candidates = [HERE.parent / "sim" / "third_party" / "so_arm100" / "Simulation" / "SO101"]
    if os.environ.get("SO101_DIR"):
        candidates.insert(0, Path(os.environ["SO101_DIR"]).expanduser())
    for path in candidates:
        if (path / "so101_new_calib.urdf").exists():
            return path
    raise FileNotFoundError(
        "SO-101 모델이 없다. 레포 루트에서 `python sim/setup_assets.py`로 받거나, "
        "이미 받은 폴더를 환경 변수 SO101_DIR로 알려 준다"
    )


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return rot_z(yaw) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def wrap(a: float) -> float:
    """각도를 (-pi, pi]로 접는다."""
    return math.pi - (math.pi - a) % (2 * math.pi)


def jaw_origin() -> np.ndarray:
    """gripper_link에서 본 움직이는 턱 관절의 자세 (4, 4). 모델에 턱이 있으면 그 값, 없으면 위 상수."""
    try:
        joint = load_joints(model_dir() / "so101_new_calib.urdf").get("moving_jaw_so101_v1_link")
    except FileNotFoundError:
        joint = None
    if joint is not None:
        return joint.origin
    origin = np.eye(4)
    origin[:3, :3] = rpy_matrix(*JAW_ORIGIN_RPY)
    origin[:3, 3] = JAW_ORIGIN_XYZ
    return origin


def _jaw_table(trim: float) -> tuple[np.ndarray, np.ndarray]:
    """움직이는 턱을 trim만큼 줄였을 때 관절각(도) -> 두 손가락 사이 간격(mm) 표."""
    key = round(float(trim), 3)
    if key not in _JAW_TABLE_CACHE:
        origin = jaw_origin()
        _, center, size, _ = next(b for b in collision_boxes(trim)["moving_jaw_so101_v1_link"] if b[0] == "jaw_pad")
        corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * size + center
        degs = np.arange(-10.0, 81.0, 2.0)
        clears = []
        for deg in degs:
            turn = np.eye(4)
            turn[:3, :3] = rot_z(math.radians(float(deg)))
            jaw = origin @ turn
            g = corners @ jaw[:3, :3].T + jaw[:3, 3]
            clears.append(float(g[:, 0].min() - FIXED_FINGER_X))
        _JAW_TABLE_CACHE[key] = (degs, np.array(clears))
    return _JAW_TABLE_CACHE[key]


def jaw_angle(gap: float, trim: float = 0.0) -> float:
    """두 손가락 사이 간격(mm)이 되는 그리퍼 관절각(rad)."""
    if trim == 0.0:
        if not JAW_CLEAR_MM[0] <= gap <= JAW_CLEAR_MM[-1]:
            raise ValueError(f"그리퍼로 만들 수 없는 간격: {gap}mm")
        return math.radians(float(np.interp(gap, JAW_CLEAR_MM, JAW_ANGLE_DEG)))
    degs, clears = _jaw_table(trim)
    if not clears[0] <= gap <= clears[-1]:
        raise ValueError(f"그리퍼로 만들 수 없는 간격: {gap}mm (trim {trim}mm)")
    return math.radians(float(np.interp(gap, clears, degs)))


def jaw_gap_limits(trim: float = 0.0) -> tuple[float, float]:
    """Isaac용 SO-101 손가락이 만들 수 있는 벌림 범위."""
    gaps = JAW_CLEAR_MM if trim == 0.0 else _jaw_table(trim)[1]
    return float(gaps[0]), float(gaps[-1])


def end_open_gap(width: float, trim: float = 0.0) -> float:
    """끝면 집기에서 내려갈 때와 놓을 때 벌리는 간격 (mm)."""
    return min(width + 2 * FIXED_GAP, jaw_gap_limits(trim)[1])


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    parent: str
    origin: np.ndarray  # (4, 4), 길이 mm
    lower: float
    upper: float


def load_joints(urdf: Path) -> dict[str, UrdfJoint]:
    """자식 링크 이름 -> 관절. 회전 관절의 축은 이 URDF에서 모두 z다."""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):  # transmission 안의 joint는 걸리지 않는다
        o, limit = j.find("origin"), j.find("limit")
        t = np.eye(4)
        t[:3, :3] = rpy_matrix(*map(float, o.get("rpy").split()))
        t[:3, 3] = np.array(list(map(float, o.get("xyz").split()))) * 1000
        if j.get("type") == "revolute" and j.find("axis").get("xyz") != "0 0 1":
            raise ValueError(f"{j.get('name')}: 축이 z가 아니다")
        lo, hi = (float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else (0.0, 0.0)
        out[j.find("child").get("link")] = UrdfJoint(j.get("name"), j.find("parent").get("link"), t, lo, hi)
    return out


class So101:
    """작업 셀에 놓인 팔 한 대. axis_xy는 어깨 회전축의 위치, base_z는 받침 윗면의 높이."""

    n = 5  # 관절 수 (그리퍼 빼고)
    joint_names = JOINTS
    chain = CHAIN

    def __init__(self, axis_xy, facing_deg: float, base_z: float, urdf: Path | None = None, finger_trim: float = 0.0) -> None:
        self.joints = self._load(urdf)
        self.finger_trim = float(finger_trim)
        self.facing = math.radians(facing_deg)
        self.axis = np.array([*axis_xy, base_z + BASE_BOTTOM], float)
        self.lower = np.array([self.joints[link].lower for link in self.chain])
        self.upper = np.array([self.joints[link].upper for link in self.chain])
        self.lower5 = np.array([self.joints[link].lower for link in CHAIN])  # 식으로 푸는 SO-101 관절 다섯
        self.upper5 = np.array([self.joints[link].upper for link in CHAIN])
        pan = self.joints["shoulder_link"].origin[:3, 3]
        self.base = np.eye(4)  # 작업 셀에서 본 base_link의 자세
        self.base[:3, :3] = rot_z(self.facing)
        self.base[:3, 3] = self.axis - rot_z(self.facing) @ np.array([pan[0], pan[1], 0])
        self._measure()

    def _load(self, urdf: Path | None) -> dict[str, "UrdfJoint"]:
        return load_joints(urdf or model_dir() / "so101_new_calib.urdf")

    def expand(self, q5) -> np.ndarray:
        """SO-101 관절각 다섯을 이 팔의 관절각으로. SO-101은 그대로다."""
        return np.asarray(q5, float)

    def _measure(self) -> None:
        """관절각이 모두 0인 자세에서 식에 쓸 치수를 잰다. 이때 팔은 x 방향으로 뻗고 그리퍼는 수평이다."""
        t = self._links(np.zeros(self.n))
        pan = t["shoulder_link"][:3, 3]
        s, e, w, g = (t[n][:3, 3] - [pan[0], pan[1], 0] for n in CHAIN[1:])
        self.shoulder = np.array([s[0], s[2]])  # 어깨 들기 축의 (반지름, 높이), base_link 기준
        upper, fore = (e - s)[[0, 2]], (w - e)[[0, 2]]
        self.l1, self.l2 = float(np.hypot(*upper)), float(np.hypot(*fore))
        self.a1, self.a2 = math.atan2(upper[1], upper[0]), math.atan2(fore[1], fore[0])
        self.wrist_to_gripper = float((g - w)[0])
        self.lateral = float(g[1])  # 손목 회전축이 팔 평면에서 옆으로 벗어난 양
        finger = t["gripper_link"][:3, 0]  # 고정 손가락 -> 움직이는 손가락
        self.roll0 = -math.atan2(finger[1], finger[2])  # 이 손목 회전각에서 움직이는 손가락이 바로 위로 온다

    def _links(self, q) -> dict[str, np.ndarray]:
        poses = {"base_link": np.eye(4)}
        for link, angle in zip(self.chain, q):
            j = self.joints[link]
            motion = np.eye(4)
            motion[:3, :3] = rot_z(float(angle))
            poses[link] = poses[j.parent] @ j.origin @ motion
        return poses

    # ---- 순기구학 ----
    def links(self, q) -> dict[str, np.ndarray]:
        """링크 이름 -> 작업 셀에서 본 자세 (4, 4)."""
        return {name: self.base @ t for name, t in self._links(q).items()}

    def link_path(self, qs: np.ndarray) -> dict[str, np.ndarray]:
        """관절 경로 표본 여러 개의 작업 셀 좌표 순기구학."""
        poses = {"base_link": self.base}
        motion = np.broadcast_to(np.eye(4), (len(qs), 4, 4)).copy()
        for link, angles in zip(self.chain, qs.T):
            joint = self.joints[link]
            c, s = np.cos(angles), np.sin(angles)
            motion[:, 0, 0] = motion[:, 1, 1] = c
            motion[:, 1, 0], motion[:, 0, 1] = s, -s
            poses[link] = poses[joint.parent] @ joint.origin @ motion
        return poses

    def grip(self, q, tcp) -> np.ndarray:
        """그리퍼 위 한 점의 자세 (4, 4). tcp는 gripper_link에서 본 점이거나, 숫자면 그 폭의 물건을 잡는 점이다.

        x축: 고정 손가락 -> 움직이는 손가락, z축: 그리퍼가 뻗은 방향의 반대 (수직 자세에서 위)
        """
        t = self.links(q)["gripper_link"].copy()
        t[:3, 3] += t[:3, :3] @ as_tcp(tcp, self.finger_trim)
        return t

    def within_limits(self, q, margin: float = 0.0) -> bool:
        return bool(np.all(q >= self.lower + margin) and np.all(q <= self.upper - margin))

    # ---- 역기구학 ----
    def solve(self, point, pitch: float, spin: float, tcp, yaw: float = 0.0) -> np.ndarray | None:
        """tcp(grip과 같은 뜻)를 point에, 그리퍼를 pitch, spin으로 두는 관절각. 닿지 않거나 관절 한계를 넘으면 None.
        yaw: 그리퍼를 팔 평면 밖으로 돌리는 각. 5축은 팔 평면 밖으로 돌릴 수 없어 0이 아니면 None이다."""
        if abs(yaw) > 1e-9:
            return None
        return self._solve5(point, pitch, spin, tcp)

    def _solve5(self, point, pitch: float, spin: float, tcp) -> np.ndarray | None:
        ox, oy, oz = as_tcp(tcp, self.finger_trim)
        tool = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
        normal = np.array([math.sin(pitch), 0.0, math.cos(pitch)])
        finger = math.cos(spin) * normal + math.sin(spin) * np.array([0, 1.0, 0])
        offset = ox * finger + oy * np.cross(-tool, finger) + (self.wrist_to_gripper - oz) * tool
        rel = np.asarray(point, float) - self.axis
        lateral = self.lateral + offset[1]
        reach2 = rel[0] ** 2 + rel[1] ** 2 - lateral**2
        if reach2 <= 0:
            return None
        radius = math.sqrt(reach2)
        pan = wrap(math.atan2(rel[1], rel[0]) - math.atan2(lateral, radius) - self.facing)
        return self._planar(pan, radius - offset[0], rel[2] - offset[2], pitch, spin)

    def solve_down(self, point, finger_yaw: float, tcp) -> np.ndarray | None:
        """수직으로 내려다보며 손가락을 잇는 방향(고정 -> 움직이는 손가락)을 작업 셀의 finger_yaw로 맞춘다."""
        offset = rot_z(finger_yaw) @ (as_tcp(tcp, self.finger_trim) * [1, 1, 0])
        rel = np.asarray(point, float) - self.axis - offset  # 손목 회전축이 지나는 곳
        reach2 = rel[0] ** 2 + rel[1] ** 2 - self.lateral**2
        if reach2 <= 0:
            return None
        pan = wrap(math.atan2(rel[1], rel[0]) - math.atan2(self.lateral, math.sqrt(reach2)) - self.facing)
        q = self._solve5(point, math.pi / 2, wrap(finger_yaw - self.facing - pan), tcp)
        return None if q is None else self.expand(q)

    def _planar(self, pan: float, r: float, z: float, pitch: float, spin: float) -> np.ndarray | None:
        dr, dz = r - self.shoulder[0], z - self.shoulder[1]
        dist = math.hypot(dr, dz)
        if not abs(self.l1 - self.l2) < dist < self.l1 + self.l2:
            return None
        bend = math.acos((self.l1**2 + dist**2 - self.l2**2) / (2 * self.l1 * dist))
        t1 = math.atan2(dz, dr) + bend  # 팔꿈치가 위로 오는 해
        t2 = math.atan2(dz - self.l1 * math.sin(t1), dr - self.l1 * math.cos(t1))
        lift, fore = self.a1 - t1, self.a2 - t2
        # 어깨 회전축은 아래를 보므로 부호가 반대다
        roll = spin + self.roll0
        for turn in (0, 2 * math.pi, -2 * math.pi):
            if self.lower5[4] <= roll + turn <= self.upper5[4]:
                roll += turn
                break
        q = np.array([-pan, lift, wrap(fore - lift), wrap(pitch - fore), roll])
        return q if np.all(q >= self.lower5) and np.all(q <= self.upper5) else None


def pusher_tcp(pusher, trim: float = 0.0) -> np.ndarray:
    """푸셔 판 바깥 면의 가운데에서 아래 끝으로 4mm 위인 점 (gripper_link 좌표). 미는 방향은 gripper_link의 -x다."""
    return np.array([PUSHER_X - pusher[1], 0.0, finger_tip_z(trim) + 4.0])

def grip_offset(width: float, depth: float = GRIP_DEPTH, trim: float = 0.0) -> np.ndarray:
    """gripper_link에서 본 잡는 점: 폭 width인 물건을 고정 손가락에 붙여 잡았을 때 물건의 가운데."""
    return np.array([FIXED_FINGER_X + width / 2, -0.2, finger_tip_z(trim) + depth])


def as_tcp(tcp, trim: float = 0.0) -> np.ndarray:
    return grip_offset(float(tcp), trim=trim) if np.isscalar(tcp) else np.asarray(tcp, float)


# ---- 단순 충돌 모양 ----
# 링크 -> [(이름, 중심, 크기, 패드인가)], 링크 좌표, mm. 메시의 꼭짓점 범위를 재서 정했다.
# 손가락은 메시의 볼록 껍질을 쓰면 두 손가락 사이가 메워져 물건이 들어가지 않으므로 나눠서 만든다.
COLLISION_BOXES: dict[str, list[tuple[str, tuple, tuple, bool]]] = {
    "base_link": [("base", (21, 0, 33.6), (87, 111, 72), False)],
    "shoulder_link": [("shoulder", (-20, 0, -10), (62, 46, 108), False)],
    "upper_arm_link": [("upper", (-59, 0, 20), (142, 25, 66), False)],
    "lower_arm_link": [("fore", (-67, 2, 20), (156, 28, 62), False)],
    "wrist_link": [("wrist", (-2, -27, 22), (36, 78, 62), False)],
    "gripper_link": [
        ("palm", (-2.5, 0, -24), (65, 48, 48), False),
        ("finger_root", (-24, 0, -52), (21, 26, 12), False),
        ("finger", (-18, 0, -74), (13, 17, 34), False),
        ("pad", (-11.4, 0, -96.2), (7, 13, 16.4), True),
    ],
    "moving_jaw_so101_v1_link": [
        ("jaw_root", (0, -10, 19), (19, 40, 46), False),
        ("jaw", (-1, -48, 19), (14.6, 36, 17), False),
        ("jaw_pad", (-8.3, -74, 19), (8, 16, 13), True),
    ],
}


def collision_boxes(trim: float = 0.0, thickness: float | None = None) -> dict[str, list[tuple[str, tuple, tuple, bool]]]:
    """링크별 단순 충돌 상자. trim이나 thickness가 있으면 고정 손가락을 짧고 얇은 직선 부품으로, 움직이는 턱도 trim만큼 줄인다."""
    if trim == 0.0 and thickness is None:
        return COLLISION_BOXES
    out = {k: list(v) for k, v in COLLISION_BOXES.items()}
    tip_z = finger_tip_z(trim)
    thick = 7.0 if thickness is None else float(thickness)
    pad_h = 16.4
    fin_top, fin_bot = -48.0, tip_z + pad_h - 2.0  # 손바닥 아랫면(-48)에서 패드 위까지 2mm 겹쳐 잇는다
    fin_h = max(4.0, fin_top - fin_bot)
    out["gripper_link"] = [
        COLLISION_BOXES["gripper_link"][0],  # palm
        ("finger", (FIXED_FINGER_X - thick / 2, 0.0, (fin_top + fin_bot) / 2), (thick, 15.0, fin_h), False),
        ("pad", (FIXED_FINGER_X - thick / 2, 0.0, tip_z + pad_h / 2), (thick, 13.0, pad_h), True),
    ]
    if trim != 0.0:
        out["moving_jaw_so101_v1_link"] = [
            COLLISION_BOXES["moving_jaw_so101_v1_link"][0],  # jaw_root
            ("jaw", (-1.0, -48.0 + trim / 2, 19.0), (14.6, max(6.0, 36.0 - trim), 17.0), False),
            ("jaw_pad", (-8.3, -74.0 + trim, 19.0), (8.0, 16.0, 13.0), True),
        ]
    return out


@lru_cache(maxsize=256)
def hand_parts(jaw: float, trim: float = 0.0, thickness: float | None = None) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """그리퍼 관절각이 jaw일 때 손을 이루는 충돌 상자 [(이름, 중심, 회전, 반 크기)]. gripper_link 좌표, mm.
    손끝 쐐기 패드(wedge_pad)는 두 손가락 사이에 있어 넣지 않는다."""
    turn = np.eye(4)
    turn[:3, :3] = rot_z(jaw)
    boxes = collision_boxes(trim, thickness)
    return [(name, pose[:3, :3] @ np.array(center) + pose[:3, 3], pose[:3, :3], np.array(size) / 2)
            for link, pose in (("gripper_link", np.eye(4)), ("moving_jaw_so101_v1_link", jaw_origin() @ turn))
            for name, center, size, _ in boxes[link]]


def wedge_pad(width: float, thick: float = 8.0, trim: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """폭 width인 물건을 잡았을 때 움직이는 턱의 패드 면이 고정 손가락과 나란해지게 붙이는 쐐기 (턱 링크 좌표, mm).

    기본 턱은 40mm를 잡으면 약 20도 기울어 패드 모서리만 닿고, 박스가 그 모서리를 축으로 쉽게 돈다.
    쐐기는 그 각도에서 박스 면에 닿는 판으로, 3D 프린팅으로 덧붙일 수 있는 부품을 가정한다. 반환: 가운데, 회전, 크기
    """
    joint = load_joints(model_dir() / "so101_new_calib.urdf")["moving_jaw_so101_v1_link"]
    turn = np.eye(4)
    turn[:3, :3] = rot_z(jaw_angle(width, trim))
    jaw = joint.origin @ turn  # 그리퍼 링크에서 본 턱 링크
    _, center, size, _ = next(b for b in collision_boxes(trim)["moving_jaw_so101_v1_link"] if b[0] == "jaw_pad")
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2 + center
    g = corners @ jaw[:3, :3].T + jaw[:3, 3]
    lo, hi = g.min(axis=0), g.max(axis=0)
    mid = np.array([FIXED_FINGER_X + width + thick / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
    inv = np.linalg.inv(jaw)
    return inv[:3, :3] @ mid + inv[:3, 3], inv[:3, :3], np.array([thick, hi[1] - lo[1], hi[2] - lo[2]])


def load_stl(path: Path) -> np.ndarray:
    """이진 STL의 삼각형 (n, 3, 3). 단위는 파일 그대로."""
    data = path.read_bytes()
    n = int.from_bytes(data[80:84], "little")
    return np.frombuffer(data[84:84 + 50 * n], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(float)


def wrist_camera_mount() -> np.ndarray | None:
    """공식 손목 카메라 받침(32x32mm UVC 모듈용, 3D 프린팅)의 삼각형 (n, 3, 3), gripper_link 좌표 mm. 모델 폴더에 없으면 None."""
    urdf, stl = model_dir() / "so101_new_calib_camera.urdf", model_dir() / "assets" / "wrist_camera_mount_so101_v1.stl"
    if not (urdf.exists() and stl.exists()):
        return None
    t = load_joints(urdf)["wrist_camera_mount_link"].origin
    return load_stl(stl) @ t[:3, :3].T + t[:3, 3]  # 이 파일은 단위가 mm다 (URDF에서 0.001배로 쓴다)


def save_stl(path: Path, tris: np.ndarray) -> None:
    """삼각형 (n, 3, 3)을 이진 STL로 저장한다."""
    tris = np.asarray(tris, np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, np.maximum(norm, 1e-12))
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tris
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 80 + len(tris).to_bytes(4, "little") + rec.tobytes())


def _box_tris(center, size) -> np.ndarray:
    """직육면체 하나의 삼각형 12개 (m 단위, center와 size는 mm)."""
    cx, cy, cz = np.asarray(center, float) / 1000.0
    hx, hy, hz = np.asarray(size, float) / 2000.0
    v = np.array([[cx + sx * hx, cy + sy * hy, cz + sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    faces = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    return np.array([[v[a], v[b], v[c]] for f in faces for a, b, c in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])


def _make_short_meshes(src: Path, out_dir: Path, name: str, root: ET.Element, trim: float, thickness: float | None) -> dict[str, Path]:
    """줄이고 얇게 만든 고정 손가락과 움직이는 턱의 보이는 메시(STL)를 충돌 상자에 맞춰 새로 쓴다."""
    made = {}
    boxes = collision_boxes(trim, thickness)
    for link in root.findall("link"):
        lname = link.get("name")
        if lname not in ("gripper_link", "moving_jaw_so101_v1_link"):
            continue
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            fn = mesh.get("filename") if mesh is not None else ""
            if "wrist_roll_follower" not in fn and "moving_jaw" not in fn:
                continue
            o = vis.find("origin")
            xyz = np.array(list(map(float, o.get("xyz").split())))
            r = rpy_matrix(*map(float, o.get("rpy").split()))
            tris = load_stl(src / fn)  # m 단위
            link_pts = tris @ r.T + xyz  # 링크 좌표 (m)
            if "wrist_roll_follower" in fn:
                # 손바닥(z >= -48mm)만 남기고, 고정 손가락은 충돌 상자 크기의 직선 부품으로 바꾼다
                keep = link_pts[:, :, 2].mean(axis=1) >= -0.048
                added = np.vstack([_box_tris(c, sz) for n, c, sz, _ in boxes["gripper_link"] if n != "palm"])
                new_link = np.vstack([link_pts[keep], added])
                out = out_dir / f"{name}_follower.stl"
            else:
                # 움직이는 턱: 뿌리(y >= -30mm)는 두고 그 아래(y < -30mm)를 trim만큼 줄여 손끝을 -82+trim mm에 맞춘다
                scale = (52.0 - trim) / 52.0
                new_link = link_pts.copy()
                below = new_link[:, :, 1] < -0.030
                new_link[:, :, 1] = np.where(below, -0.030 + (new_link[:, :, 1] + 0.030) * scale, new_link[:, :, 1])
                out = out_dir / f"{name}_jaw.stl"
            save_stl(out, (new_link - xyz) @ r)
            made[fn] = out
    return made


def write_simple_urdf(path: Path, name: str, color=None, trim: float = 0.0, thickness: float | None = None) -> Path:
    """공식 URDF에서 충돌 모양만 빼고 메시를 절대 경로로 바꾼 사본을 쓴다. 충돌 상자는 USD에서 붙인다.

    color를 주면 3D 프린팅 부품의 색을 바꿔 두 팔을 구분하기 쉽게 한다.
    trim이나 thickness를 주면 손가락과 움직이는 턱의 보이는 메시도 충돌 모양에 맞춰 줄여 쓴다.
    """
    src = model_dir()
    tree = ET.parse(src / "so101_new_calib.urdf")
    root = tree.getroot()
    root.set("name", name)
    for link in root.findall("link"):
        for col in link.findall("collision"):
            link.remove(col)
    for material in root.findall("material"):
        if color and material.get("name") == "3d_printed":
            material.find("color").set("rgba", " ".join(map(str, (*color, 1.0))))
    replaced = _make_short_meshes(src, path.parent, name, root, trim, thickness) if (trim != 0.0 or thickness is not None) else {}
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename")
        mesh.set("filename", (replaced[fn] if fn in replaced else src / fn).resolve().as_posix())
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def self_test() -> None:
    """식으로 푼 관절각을 순기구학에 다시 넣어 원래 위치와 방향이 나오는지 확인한다."""
    arm = So101((0, 160), -90, 60)
    rng = np.random.default_rng(0)
    solved, worst_mm, worst_deg = 0, 0.0, 0.0
    for _ in range(20000):
        q = rng.uniform(arm.lower, arm.upper)
        target = arm.grip(q, 40)
        # 목표 자세에서 pitch와 spin을 뽑아 다시 푼다
        tool = -target[:3, 2]
        pitch = float(q[1] + q[2] + q[3])
        spin = float(q[4]) - arm.roll0
        got = arm.solve(target[:3, 3], pitch, spin, 40)
        ahead = rot_z(arm.facing - float(q[0])) @ np.array([1.0, 0, 0])
        if got is None or (target[:3, 3] - arm.axis) @ ahead < 20:
            continue  # 손끝이 어깨축 뒤로 넘어간 자세는 어깨를 반대로 돌린 다른 해가 나오므로 비교하지 않는다
        back = arm.grip(got, 40)
        solved += 1
        worst_mm = max(worst_mm, float(np.linalg.norm(back[:3, 3] - target[:3, 3])))
        worst_deg = max(worst_deg, math.degrees(math.acos(np.clip(-back[:3, 2] @ tool, -1, 1))))
    for yaw in np.linspace(-math.pi, math.pi, 25):
        q = arm.solve_down((20, 10, 80), yaw, 40)
        if q is None:
            continue
        t = arm.grip(q, 40)
        worst_mm = max(worst_mm, float(np.linalg.norm(t[:3, 3] - [20, 10, 80])))
        assert abs(wrap(math.atan2(t[1, 0], t[0, 0]) - yaw)) < 1e-4 and t[2, 2] > 1 - 1e-6
    # URDF의 숫자가 반올림돼 있어 축이 완전히 평행하지는 않다. 그래서 0이 되지는 않는다
    print(f"역기구학: 무작위 자세 20000개 중 {solved}개를 풀었고 되돌린 오차는 최대 {worst_mm:.1e}mm, {worst_deg:.1e}도")
    assert solved > 3000 and worst_mm < 0.01 and worst_deg < 0.01
    # 짧고 얇은 손가락 계산 확인 (기본값은 그대로, trim/thickness를 줄 때만 바뀐다)
    assert collision_boxes() is COLLISION_BOXES
    short = collision_boxes(18.0, 5.0)
    pad = next(b for b in short["gripper_link"] if b[0] == "pad")
    assert abs((pad[1][0] + pad[2][0] / 2) - FIXED_FINGER_X) < 1e-6 and abs((pad[1][2] - pad[2][2] / 2) - finger_tip_z(18.0)) < 1e-6
    assert abs(grip_offset(40, trim=18.0)[2] - (grip_offset(40)[2] + 18.0)) < 1e-6
    assert jaw_angle(40, trim=18.0) > jaw_angle(40) and wedge_pad(40, trim=18.0)[2][0] == 8.0
    print(f"짧은 손가락(18mm, 두께 5mm): 손끝 z {finger_tip_z(18.0):.1f}mm, 40mm 턱 각도 {math.degrees(jaw_angle(40, 18.0)):.1f}도 (기본 {math.degrees(jaw_angle(40)):.1f}도)")


if __name__ == "__main__":
    self_test()
