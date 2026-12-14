"""가상 6축 팔: SO-101의 아래팔에 회전 관절(forearm_roll) 하나를 넣은 모델. Isaac Sim 없이 쓸 수 있는 순수 계산 모듈.

실제 기종이 아니다. 5축과 6축을 같은 길이, 같은 그리퍼, 같은 서보로 비교하려고 만든 모델이다.
5축 팔에 아래팔 회전을 더해 6축으로 만드는 방식은 소형 팔에서 흔하다(예: 같은 회사 팔의 5축과 6축 모델).
아래팔 회전축은 팔꿈치에서 손목 굽힘축으로 가는 아래팔의 축과 같고, 손목 굽힘축과 만나는 점(손목 중심)을 지난다.
관절각 0에서는 SO-101과 자세가 같다.

가정 (실물과 다를 수 있는 것)
  - 아래팔 회전 관절이 길이를 늘리지 않는다 (서보가 아래팔 안에 들어간다고 본다). 실물은 30~40mm 길어지는 일이 많다
  - 회전 범위 ±170도, 서보와 무게는 다른 관절과 같은 STS3215 (55g)를 손목 중심에 더한다

역기구학은 식으로 푼다. 손목 굽힘축과 손목 회전축이 거의 만나므로(0.9mm 어긋남)
  1) 손목 중심의 위치로 어깨 회전, 어깨 들기, 팔꿈치를 구하고 (5축과 같은 두 마디 삼각형)
  2) 남은 방향을 아래팔 회전, 손목 굽힘, 손목 회전으로 나눈다
어긋난 0.9mm는 손목 중심을 고쳐 가며 몇 번 되풀이해 없앤다.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from so101 import CHAIN, GRIPPER, JOINTS, So101, UrdfJoint, as_tcp, load_joints, model_dir, rot_z, wrap

FOREARM = "forearm_roll"
FOREARM_LINK = "forearm_roll_link"
JOINTS6 = (*JOINTS[:3], FOREARM, *JOINTS[3:])
CHAIN6 = (*CHAIN[:3], FOREARM_LINK, *CHAIN[3:])
FOREARM_LIMIT = math.radians(170.0)
FOREARM_MASS = 0.055  # kg, STS3215 한 개


def _frame(z_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    z = z_axis / np.linalg.norm(z_axis)
    x = x_hint - (x_hint @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def six_joints(urdf: Path) -> dict[str, UrdfJoint]:
    """SO-101 관절표에 아래팔 회전 관절을 넣는다. 자식 링크 이름 -> 관절 (so101.load_joints와 같은 꼴)."""
    joints = dict(load_joints(urdf))
    arm = So101((0, 0), 0, 0, urdf)
    t = arm._links(np.zeros(5))
    la, wr, gr = t["lower_arm_link"], t["wrist_link"], t["gripper_link"]
    # 손목 중심: 손목 굽힘축(wrist_link의 z) 위에서 손목 회전축(gripper_link의 z)에 가장 가까운 점
    p1, d1, p2, d2 = wr[:3, 3], wr[:3, 2], gr[:3, 3], gr[:3, 2]
    w0 = p1 - p2
    b, d, e = d1 @ d2, d1 @ w0, d2 @ w0
    s = (b * e - d) / (1 - b * b)
    center = p1 + s * d1
    elbow = la[:3, 3].copy()
    elbow[1] = center[1]  # 팔 평면 위로 옮긴 팔꿈치
    axis = center - elbow
    roll = np.eye(4)  # base 좌표에서 본 아래팔 회전 관절의 자세: z가 아래팔 축, x는 위쪽
    roll[:3, :3] = _frame(axis, np.array([0.0, 0.0, 1.0]))
    roll[:3, 3] = center
    origin = np.linalg.inv(la) @ roll  # lower_arm_link에서 본 관절
    flex = joints["wrist_link"]
    joints[FOREARM_LINK] = UrdfJoint(FOREARM, "lower_arm_link", origin, -FOREARM_LIMIT, FOREARM_LIMIT)
    joints["wrist_link"] = UrdfJoint(flex.name, FOREARM_LINK, np.linalg.inv(origin) @ flex.origin, flex.lower, flex.upper)
    return joints


class Arm6(So101):
    """가상 6축 팔 한 대. So101과 같은 인터페이스에 임의 방향 역기구학(solve_pose)을 더했다."""

    n = 6
    joint_names = JOINTS6
    chain = CHAIN6

    def _load(self, urdf: Path | None) -> dict[str, UrdfJoint]:
        return six_joints(urdf or model_dir() / "so101_new_calib.urdf")

    def _measure(self) -> None:
        super()._measure()
        t = self._links(np.zeros(6))
        r = t[FOREARM_LINK]
        self.center_base = r[:3, 3].copy()  # 관절각 0에서 손목 중심 (base 좌표)
        wr = t["wrist_link"]
        self.center_in_wrist = (np.linalg.inv(wr) @ [*r[:3, 3], 1.0])[:3]
        self.flex_origin = self.joints["wrist_link"].origin
        self.roll_origin = self.joints["gripper_link"].origin
        self.forearm_origin = self.joints[FOREARM_LINK].origin
        pan = t["shoulder_link"][:3, 3]
        self.center_lateral = float(r[1, 3] - pan[1])
        # 손목 중심의 (반지름, 높이)는 손목 굽힘축 원점과 같다 (굽힘축을 따라 옆으로만 다르다)

    def expand(self, q5) -> np.ndarray:
        """5축 관절각을 이 팔의 관절각으로 (아래팔 회전 0)."""
        q5 = np.asarray(q5, float)
        return np.array([*q5[:3], 0.0, *q5[3:]])

    # ---- 역기구학 ----
    def solve(self, point, pitch: float, spin: float, tcp, yaw: float = 0.0) -> np.ndarray | None:
        """So101.solve와 같은 뜻. yaw만큼 팔 평면 밖으로 그리퍼를 돌릴 수 있다. 5축으로 풀리면 그 해(아래팔 회전 0)를 쓴다."""
        if abs(yaw) < 1e-9:
            q5 = self._solve5(point, pitch, spin, tcp)
            if q5 is not None:
                return self.expand(q5)
        rel = np.asarray(point, float) - self.axis
        az = math.atan2(rel[1], rel[0])
        return self.solve_pose(point, frame_from(az + yaw, pitch, spin), tcp)

    def solve_down(self, point, finger_yaw: float, tcp) -> np.ndarray | None:
        q = So101.solve_down(self, point, finger_yaw, tcp)  # 5축으로 풀리면 아래팔 회전 0인 해
        if q is not None:
            return q
        c, s = math.cos(finger_yaw), math.sin(finger_yaw)
        rot = np.column_stack([[c, s, 0], np.cross([0, 0, 1.0], [c, s, 0]), [0, 0, 1.0]])
        return self.solve_pose(point, rot, tcp)

    def solve_pose(self, point, rot, tcp, ref=None) -> np.ndarray | None:
        """tcp를 point에, gripper_link의 방향을 rot(작업 셀 좌표 3x3)으로 두는 관절각. 해가 둘이면 아래팔 회전이 ref(없으면 0)에 가까운 쪽."""
        rot = np.asarray(rot, float)
        p_g = np.asarray(point, float) - rot @ as_tcp(tcp)
        best = None
        for branch in (0, 1):
            q = self._solve_branch(p_g, rot, branch)
            if q is None:
                continue
            key = abs(wrap(q[3] - (0.0 if ref is None else ref[3])))
            if best is None or key < best[0]:
                best = (key, q)
        return None if best is None else best[1]

    def _solve_branch(self, p_g: np.ndarray, rot: np.ndarray, branch: int) -> np.ndarray | None:
        base_inv = np.linalg.inv(self.base)
        p_b = base_inv[:3, :3] @ p_g + base_inv[:3, 3]
        r_b = base_inv[:3, :3] @ rot
        c_g = self._center_in_gripper(0.0)
        q = None
        for _ in range(4):
            center = p_b + r_b @ c_g
            q3 = self._arm3(center)
            if q3 is None:
                return None
            wrist = self._wrist3(q3, r_b, branch)
            if wrist is None:
                return None
            q = np.array([*q3, *wrist])
            c_new = self._center_in_gripper(wrist[2])
            if np.linalg.norm(c_new - c_g) < 1e-6:
                break
            c_g = c_new
        return q if q is not None and self.within_limits(q) else None

    def _center_in_gripper(self, roll: float) -> np.ndarray:
        """손목 중심을 gripper_link 좌표로. 손목 회전각에 따라 0.9mm 안에서 바뀐다."""
        motion = np.eye(4)
        motion[:3, :3] = rot_z(roll)
        t = np.linalg.inv(self.roll_origin @ motion)
        return t[:3, :3] @ self.center_in_wrist + t[:3, 3]

    def _arm3(self, center: np.ndarray) -> np.ndarray | None:
        """손목 중심(base 좌표)에 닿는 어깨 회전, 어깨 들기, 팔꿈치 (팔꿈치가 위로 오는 해)."""
        pan0 = self.joints["shoulder_link"].origin[:3, 3]
        rel = center - [pan0[0], pan0[1], 0.0]
        reach2 = rel[0] ** 2 + rel[1] ** 2 - self.center_lateral**2
        if reach2 <= 0:
            return None
        radius = math.sqrt(reach2)
        pan = wrap(math.atan2(rel[1], rel[0]) - math.atan2(self.center_lateral, radius))
        dr, dz = radius - self.shoulder[0], center[2] - self.shoulder[1]
        dist = math.hypot(dr, dz)
        if not abs(self.l1 - self.l2) < dist < self.l1 + self.l2:
            return None
        bend = math.acos((self.l1**2 + dist**2 - self.l2**2) / (2 * self.l1 * dist))
        t1 = math.atan2(dz, dr) + bend
        t2 = math.atan2(dz - self.l1 * math.sin(t1), dr - self.l1 * math.cos(t1))
        lift, fore = self.a1 - t1, self.a2 - t2
        return np.array([-pan, lift, wrap(fore - lift)])

    def _wrist3(self, q3: np.ndarray, r_b: np.ndarray, branch: int):
        """남은 방향을 아래팔 회전 a, 손목 굽힘 b, 손목 회전 c로 나눈다: R_r0 Rz(a) B Rz(b) C Rz(c) = r_b."""
        poses = {"base_link": np.eye(4)}
        for link, angle in zip(CHAIN[:3], q3):
            j = self.joints[link]
            motion = np.eye(4)
            motion[:3, :3] = rot_z(float(angle))
            poses[link] = poses[j.parent] @ j.origin @ motion
        r0 = (poses["lower_arm_link"] @ self.forearm_origin)[:3, :3]
        rem = r0.T @ r_b
        big_b, big_c = self.flex_origin[:3, :3], self.roll_origin[:3, :3]
        t = rem[:, 2]  # 그리퍼 z축 (손목 회전과 상관없다)
        u = big_c[:, 2]
        k = big_b.T @ np.array([0.0, 0.0, 1.0])
        p_ = k[0] * u[0] + k[1] * u[1]
        q_ = k[1] * u[0] - k[0] * u[1]
        amp = math.hypot(p_, q_)
        rhs = t[2] - k[2] * u[2]
        if amp < 1e-9 or abs(rhs) > amp:
            return None
        base_b = math.atan2(q_, p_)
        half = math.acos(np.clip(rhs / amp, -1, 1))
        b = wrap(base_b + (half if branch == 0 else -half))
        v = big_b @ rot_z(b) @ u
        a = wrap(math.atan2(t[1], t[0]) - math.atan2(v[1], v[0]))
        m = (rot_z(a) @ big_b @ rot_z(b) @ big_c).T @ rem
        c = math.atan2(m[1, 0], m[0, 0])
        lo, hi = self.lower[5], self.upper[5]
        for turn in (0, 2 * math.pi, -2 * math.pi):
            if lo <= c + turn <= hi:
                c += turn
                break
        return a, b, c


def frame_from(azimuth: float, pitch: float, spin: float) -> np.ndarray:
    """So101.solve의 pitch, spin을 azimuth(작업 셀에서 팔 평면의 방향)에 둔 gripper_link 방향 (3x3)."""
    tool = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    normal = np.array([math.sin(pitch), 0.0, math.cos(pitch)])
    finger = math.cos(spin) * normal + math.sin(spin) * np.array([0, 1.0, 0])
    z = -tool
    return rot_z(azimuth) @ np.column_stack([finger, np.cross(z, finger), z])


def make_kin(cfg: dict, name: str, base_z: float | None = None) -> So101:
    """설정에서 팔 한 대의 기구학. arm2_dof: 6이면 Arm 2를 가상 6축으로."""
    arm = cfg[name]
    z = cfg["plane_height"] + cfg["arm_riser"] if base_z is None else base_z
    six = name == "arm2" and int(cfg.get("arm2_dof", 5)) == 6
    return (Arm6 if six else So101)(arm["axis_xy"], arm["facing"], z)


def write_simple_urdf6(path: Path, name: str, color=None) -> Path:
    """so101.write_simple_urdf의 사본에 아래팔 회전 관절과 링크를 넣는다."""
    import xml.etree.ElementTree as ET

    from so101 import write_simple_urdf

    write_simple_urdf(path, name, color)
    tree = ET.parse(path)
    root = tree.getroot()
    joint = six_joints(model_dir() / "so101_new_calib.urdf")[FOREARM_LINK]
    flex = next(j for j in root.findall("joint") if j.get("name") == "wrist_flex")
    link = ET.SubElement(root, "link", name=FOREARM_LINK)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(FOREARM_MASS))
    i = 1e-5
    ET.SubElement(inertial, "inertia", ixx=str(i), ixy="0", ixz="0", iyy=str(i), iyz="0", izz=str(i))
    new = ET.SubElement(root, "joint", name=FOREARM, type="revolute")
    ET.SubElement(new, "origin", xyz=_xyz(joint.origin), rpy=_rpy(joint.origin))
    ET.SubElement(new, "parent", link="lower_arm_link")
    ET.SubElement(new, "child", link=FOREARM_LINK)
    ET.SubElement(new, "axis", xyz="0 0 1")
    ET.SubElement(new, "limit", effort="10", velocity="10", lower=str(-FOREARM_LIMIT), upper=str(FOREARM_LIMIT))
    flex_new = np.linalg.inv(joint.origin) @ load_joints(model_dir() / "so101_new_calib.urdf")["wrist_link"].origin
    flex.find("parent").set("link", FOREARM_LINK)
    flex.find("origin").set("xyz", _xyz(flex_new))
    flex.find("origin").set("rpy", _rpy(flex_new))
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def _xyz(t: np.ndarray) -> str:
    return " ".join(f"{v / 1000:.9f}" for v in t[:3, 3])


def _rpy(t: np.ndarray) -> str:
    r = t[:3, :3]
    pitch = math.asin(-np.clip(r[2, 0], -1, 1))
    roll = math.atan2(r[2, 1], r[2, 2])
    yaw = math.atan2(r[1, 0], r[0, 0])
    return f"{roll:.12f} {pitch:.12f} {yaw:.12f}"


def self_test() -> None:
    import time

    arm = Arm6((125, 150), -90, 60)
    five = So101((125, 150), -90, 60)
    rng = np.random.default_rng(0)
    # 1) 관절각 0이면 SO-101과 같은 자세
    q5 = rng.uniform(five.lower, five.upper)
    assert np.allclose(arm.grip(arm.expand(q5), 40), five.grip(q5, 40), atol=1e-9)
    # 2) 무작위 6축 자세를 순기구학으로 만들고 다시 푼다
    solved, worst_mm, worst_deg, n = 0, 0.0, 0.0, 4000
    start = time.perf_counter()
    for _ in range(n):
        q = rng.uniform(arm.lower * 0.95, arm.upper * 0.95)
        target = arm.grip(q, 40)
        got = arm.solve_pose(target[:3, 3], target[:3, :3], 40, ref=q)
        if got is None:
            continue
        back = arm.grip(got, 40)
        solved += 1
        worst_mm = max(worst_mm, float(np.linalg.norm(back[:3, 3] - target[:3, 3])))
        worst_deg = max(worst_deg, math.degrees(math.acos(np.clip((np.trace(back[:3, :3].T @ target[:3, :3]) - 1) / 2, -1, 1))))
    per = (time.perf_counter() - start) / n * 1000
    print(f"6축 역기구학: 무작위 자세 {n}개 중 {solved}개를 풀었고 되돌린 오차는 최대 {worst_mm:.1e}mm, {worst_deg:.1e}도 (한 번 {per:.2f}ms)")
    assert solved > n * 0.3 and worst_mm < 0.01 and worst_deg < 0.01
    # 3) 5축 인터페이스: 5축이 푸는 자세는 같은 해
    for _ in range(200):
        q5 = rng.uniform(five.lower, five.upper)
        t = five.grip(q5, 40)
        pitch = float(q5[1] + q5[2] + q5[3])
        got5 = five.solve(t[:3, 3], pitch, float(q5[4]) - five.roll0, 40)
        if got5 is None:
            continue
        got6 = arm.solve(t[:3, 3], pitch, float(q5[4]) - five.roll0, 40)
        assert got6 is not None and np.allclose(got6, arm.expand(got5))
    # 4) 그리퍼를 팔 평면 밖으로 기울인 자세: 5축은 못 풀고 6축은 푼다
    point = np.array([200.0, 0.0, 100.0])
    yawed = arm.solve(point, math.radians(45), 0.0, 40, yaw=math.radians(40))
    assert yawed is not None and five.solve(point, math.radians(45), 0.0, 40, yaw=math.radians(40)) is None
    t = arm.grip(yawed, 40)
    assert np.linalg.norm(t[:3, 3] - point) < 0.01
    print("5축 해는 그대로 쓰고, 팔 평면 밖으로 40도 돌린 자세도 푼다")


if __name__ == "__main__":
    self_test()
