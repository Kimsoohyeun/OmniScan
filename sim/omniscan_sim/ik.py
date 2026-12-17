"""SO-101의 기구학과 역기구학.

팔 하나의 모델만 따로 불러 계산한다. 장면(시뮬레이션)과 분리돼 있어서 실제 Arm 1(URDF 보유)의
관절 목표를 계산할 때도 그대로 쓸 수 있다. 좌표는 모두 팔의 베이스 좌표계 기준이다.

SO-101은 팔 5자유도 + 그리퍼 1이다. 자세 전체(6자유도)를 맞출 수 없으므로
"그리퍼 끝 위치 + 도구 축이 아래를 향함 + 수직축 둘레의 회전각"만 맞춘다.
도구 축을 아래로 두면 이 다섯 조건이 팔의 다섯 관절과 일대일로 대응한다.

`gripperframe` 좌표계 (모델에서 확인):
  x축 = 도구 축 (손목에서 그리퍼 끝을 향함)
  z축 = 고정 손가락에서 움직이는 손가락(jaw)을 향하는 방향. 집는 방향이다.
  원점 = 고정 손가락 끝, 안쪽 면 위
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .paths import require_so101

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
EE_SITE = "gripperframe"
DOWN = np.array([0.0, 0.0, -1.0])


def wrap_angle(angle: float) -> float:
    """각도를 (-pi, pi] 범위로 접는다."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float, period: float = 2.0 * math.pi) -> float:
    """a - b를 주기 `period`로 접어 가장 작은 크기로 돌려준다."""
    return (a - b + period / 2.0) % period - period / 2.0


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray  # 팔 관절 5개 (rad)
    success: bool
    pos_error: float  # m
    tilt_error: float  # 도구 축이 수직에서 벗어난 각 (rad)
    yaw_error: float  # 회전각 오차 (rad). 회전각을 지정하지 않았으면 0
    iterations: int


class ArmKinematics:
    """팔 하나의 순기구학·야코비안·역기구학."""

    def __init__(self, xml_path: str | Path | None = None):
        path = Path(xml_path) if xml_path else require_so101()
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site(EE_SITE).id
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.dadr = np.array([self.model.joint(n).dofadr[0] for n in ARM_JOINTS])
        self.lower = np.array([self.model.joint(n).range[0] for n in ARM_JOINTS])
        self.upper = np.array([self.model.joint(n).range[1] for n in ARM_JOINTS])
        gripper = self.model.joint(GRIPPER_JOINT)
        self.gripper_qadr = int(gripper.qposadr[0])
        self.gripper_range = (float(gripper.range[0]), float(gripper.range[1]))
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))
        # 어깨 회전축의 위치와 방향(양의 관절각이 어느 쪽으로 도는지)을 모델에서 읽는다.
        self._set_q(np.zeros(5))
        pan = self.model.joint("shoulder_pan").id
        self.pan_origin = self.data.xanchor[pan][:2].copy()
        self.pan_sign = 1.0 if self.data.xaxis[pan][2] > 0 else -1.0

    # ---- 순기구학 ----
    def _set_q(self, q: np.ndarray, gripper: float = 0.0) -> None:
        self.data.qpos[self.qadr] = q
        self.data.qpos[self.gripper_qadr] = gripper
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """그리퍼 끝의 위치(3)와 회전 행렬(3x3)."""
        self._set_q(np.asarray(q, dtype=float))
        pos = self.data.site_xpos[self.site_id].copy()
        rot = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        return pos, rot

    def jacobian(self) -> tuple[np.ndarray, np.ndarray]:
        """마지막 `_set_q` 자세에서의 위치·회전 야코비안 (각 3x5)."""
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
        return self._jacp[:, self.dadr].copy(), self._jacr[:, self.dadr].copy()

    def within_limits(self, q: np.ndarray, margin: float = 0.0) -> bool:
        return bool(np.all(q >= self.lower + margin - 1e-9) and np.all(q <= self.upper - margin + 1e-9))

    @staticmethod
    def tool_yaw(rot: np.ndarray) -> float:
        """집는 방향(z축)을 수평면에 내린 방향각."""
        return math.atan2(rot[1, 2], rot[0, 2])

    # ---- 역기구학 ----
    def _seeds(self, target: np.ndarray, q_init: np.ndarray | None) -> list[np.ndarray]:
        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=float).copy())
        rel = target[:2] - self.pan_origin
        pan = self.pan_sign * math.atan2(rel[1], rel[0])
        pan = float(np.clip(pan, self.lower[0], self.upper[0]))
        # 팔꿈치를 위로 접고 손목을 아래로 꺾은 자세들. 가까운 곳·먼 곳을 함께 덮는다.
        for lift, elbow, flex in ((0.0, 0.3, 1.2), (-0.8, 1.2, 1.1), (0.6, -0.4, 1.3), (-1.2, 1.5, 1.2)):
            seeds.append(np.array([pan, lift, elbow, flex, 0.0]))
        return seeds

    def solve(
        self,
        target_pos: np.ndarray,
        yaw: float | None = None,
        q_init: np.ndarray | None = None,
        *,
        yaw_symmetric: bool = True,
        pos_tol: float = 5e-4,
        rot_tol: float = math.radians(1.0),
        max_iter: int = 200,
        damping: float = 0.03,
        rot_weight: float = 0.15,
        limit_margin: float = 0.0,
    ) -> IKResult:
        """그리퍼 끝을 `target_pos`에 두고 도구 축을 아래로 향하게 하는 관절각을 찾는다.

        yaw를 주면 집는 방향(z축)의 방향각도 맞춘다. 평행 그리퍼는 180도 돌려도 같으므로
        `yaw_symmetric`이면 yaw와 yaw+180도 중 관절 한계 안에서 풀리는 쪽을 고른다.
        감쇠 최소제곱법(야코비안)을 쓰고, 매 반복에서 관절 한계로 잘라 낸다.
        """
        target = np.asarray(target_pos, dtype=float)
        yaw_options: list[float | None]
        if yaw is None:
            yaw_options = [None]
        elif yaw_symmetric:
            yaw_options = [yaw, wrap_angle(yaw + math.pi)]
        else:
            yaw_options = [yaw]

        best: IKResult | None = None
        best_cost = math.inf
        for seed in self._seeds(target, q_init):
            for yaw_target in yaw_options:
                result = self._solve_from(
                    target, yaw_target, seed, pos_tol, rot_tol, max_iter, damping, rot_weight, limit_margin
                )
                if result.success:
                    # 처음 자세가 주어졌으면 그 자세에서 가장 덜 움직이는 해를 고른다.
                    ref = seed if q_init is None else np.asarray(q_init, dtype=float)
                    cost = float(np.abs(result.q - ref).max())
                else:
                    cost = 1e3 + result.pos_error * 1e3 + result.tilt_error + result.yaw_error
                if cost < best_cost:
                    best, best_cost = result, cost
            if best is not None and best.success and q_init is not None:
                break  # 이어지는 동작에서는 처음 자세에서 풀린 해를 그대로 쓴다
        assert best is not None
        return best

    def _solve_from(
        self,
        target: np.ndarray,
        yaw: float | None,
        seed: np.ndarray,
        pos_tol: float,
        rot_tol: float,
        max_iter: int,
        damping: float,
        rot_weight: float,
        limit_margin: float,
    ) -> IKResult:
        lower = self.lower + limit_margin
        upper = self.upper - limit_margin
        q = np.clip(seed, lower, upper)
        pos_err = tilt = yaw_err = math.inf
        iteration = 0
        for iteration in range(1, max_iter + 1):
            self._set_q(q)
            pos = self.data.site_xpos[self.site_id]
            rot = self.data.site_xmat[self.site_id].reshape(3, 3)
            jacp, jacr = self.jacobian()

            e_pos = target - pos
            tool = rot[:, 0]
            if yaw is None:
                # 도구 축만 아래로. 수직축 둘레 회전은 자유로 둔다.
                e_rot = np.cross(tool, DOWN)
                project = np.eye(3) - np.outer(DOWN, DOWN)
                jac_rot = project @ jacr
                e_rot = project @ e_rot
                yaw_err = 0.0
            else:
                z_des = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                y_des = np.cross(z_des, DOWN)
                desired = np.column_stack([DOWN, y_des, z_des])
                e_rot = 0.5 * sum(np.cross(rot[:, i], desired[:, i]) for i in range(3))
                jac_rot = jacr
                yaw_err = abs(angle_diff(self.tool_yaw(rot), yaw))
            pos_err = float(np.linalg.norm(e_pos))
            tilt = float(math.acos(float(np.clip(tool @ DOWN, -1.0, 1.0))))
            if pos_err < pos_tol and tilt < rot_tol and yaw_err < rot_tol:
                break

            jac = np.vstack([jacp, rot_weight * jac_rot])
            err = np.concatenate([e_pos, rot_weight * e_rot])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), err)
            step = float(np.abs(dq).max())
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, lower, upper)

        success = pos_err < pos_tol and tilt < rot_tol and yaw_err < rot_tol
        return IKResult(q.copy(), bool(success), pos_err, tilt, float(yaw_err), iteration)

    def solve_tilted(
        self,
        target_pos: np.ndarray,
        tilt: float,
        roll: float = 0.0,
        q_init: np.ndarray | None = None,
        *,
        pos_tol: float = 5e-4,
        rot_tol: float = math.radians(1.0),
        max_iter: int = 200,
        damping: float = 0.03,
        rot_weight: float = 0.15,
    ) -> IKResult:
        """그리퍼 끝을 `target_pos`에 두고 도구 축을 수직에서 `tilt`(rad)만큼 바깥쪽으로 기울인 관절각을 찾는다.

        5자유도 팔은 도구 축을 팔이 뻗은 수직 평면 안에서만 기울일 수 있다. 그래서 기울이는 방향은 따로 받지 않는다.
        양의 `tilt`는 그리퍼 끝이 손목보다 어깨에서 먼 쪽으로 나가는 방향이다(든 박스의 윗면이 팔 쪽으로 눕는다).
        `roll`은 도구 축 둘레의 회전이다. 0이면 집는 방향(고정 손가락에서 움직이는 손가락 쪽)이 그 평면 안에서
        바깥·위쪽을 향한다(고정 손가락이 팔 쪽, 아래에 온다). pi면 반대다. +pi/2면 집는 방향이 평면과 직각이고
        바깥쪽을 볼 때 왼쪽(위에서 보아 바깥 방향을 반시계로 90° 돌린 쪽)을 향한다. 기울이지 않았을 때(`tilt`=0)는
        위에서 내려 집는 자세이고, 집는 방향의 방향각이 "바깥 방향의 방향각 + `roll`"이다.
        결과의 `tilt_error`는 도구 축이 목표 방향에서 벗어난 각, `yaw_error`는 집는 방향이 벗어난 각이다.
        """
        target = np.asarray(target_pos, dtype=float)
        lift = self.model.joint("shoulder_lift").id
        best: IKResult | None = None
        best_cost = math.inf
        for seed in self._seeds(target, q_init):
            q = np.clip(seed, self.lower, self.upper)
            pos_err = axis_err = jaw_err = math.inf
            iteration = 0
            for iteration in range(1, max_iter + 1):
                self._set_q(q)
                pos = self.data.site_xpos[self.site_id]
                rot = self.data.site_xmat[self.site_id].reshape(3, 3)
                jacp, jacr = self.jacobian()
                normal = self.data.xaxis[lift].copy()  # 팔이 뻗은 평면의 법선(수평)
                normal[2] = 0.0
                normal /= np.linalg.norm(normal)
                out = np.cross(normal, -DOWN)  # 그 평면 안의 수평 방향
                if out[:2] @ (pos[:2] - self.pan_origin) < 0.0:
                    out, normal = -out, -normal
                tool_des = math.sin(tilt) * out + math.cos(tilt) * DOWN
                up_out = math.cos(tilt) * out - math.sin(tilt) * DOWN  # 도구 축과 직각이고 평면 안에 있다
                z_des = math.cos(roll) * up_out + math.sin(roll) * normal
                desired = np.column_stack([tool_des, np.cross(z_des, tool_des), z_des])
                e_pos = target - pos
                e_rot = 0.5 * sum(np.cross(rot[:, i], desired[:, i]) for i in range(3))
                pos_err = float(np.linalg.norm(e_pos))
                axis_err = float(math.acos(float(np.clip(rot[:, 0] @ tool_des, -1.0, 1.0))))
                jaw_err = float(math.acos(float(np.clip(rot[:, 2] @ z_des, -1.0, 1.0))))
                if pos_err < pos_tol and axis_err < rot_tol and jaw_err < rot_tol:
                    break
                jac = np.vstack([jacp, rot_weight * jacr])
                err = np.concatenate([e_pos, rot_weight * e_rot])
                dq = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), err)
                step = float(np.abs(dq).max())
                if step > 0.3:
                    dq *= 0.3 / step
                q = np.clip(q + dq, self.lower, self.upper)
            success = pos_err < pos_tol and axis_err < rot_tol and jaw_err < rot_tol
            result = IKResult(q.copy(), bool(success), pos_err, axis_err, jaw_err, iteration)
            if success:
                ref = seed if q_init is None else np.asarray(q_init, dtype=float)
                cost = float(np.abs(result.q - ref).max())
            else:
                cost = 1e3 + pos_err * 1e3 + axis_err + jaw_err
            if cost < best_cost:
                best, best_cost = result, cost
            if best is not None and best.success and q_init is not None:
                break
        assert best is not None
        return best

    # ---- 그리퍼 ----
    def _jaw_tip_point(self) -> tuple[int, np.ndarray]:
        """움직이는 손가락 끝 안쪽의 한 점(손가락 몸체 좌표). 닫은 자세의 메시에서 찾는다."""
        if getattr(self, "_jaw_tip", None) is None:
            self._set_q(np.zeros(5), self.gripper_range[0])
            rot = self.data.site_xmat[self.site_id].reshape(3, 3)
            origin = self.data.site_xpos[self.site_id]
            body = self.model.body("moving_jaw_so101_v1").id
            best = None
            for geom in range(self.model.ngeom):
                if self.model.geom_bodyid[geom] != body or self.model.geom_dataid[geom] < 0:
                    continue
                mesh = self.model.geom_dataid[geom]
                start = self.model.mesh_vertadr[mesh]
                verts = self.model.mesh_vert[start : start + self.model.mesh_vertnum[mesh]]
                world = verts @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]
                local = (world - origin) @ rot
                near_tip = np.nonzero(local[:, 0] > local[:, 0].max() - 0.012)[0]
                index = near_tip[np.argmin(local[near_tip, 2])]
                if best is None or local[index, 2] < best[0]:
                    body_rot = self.data.xmat[body].reshape(3, 3)
                    best = (local[index, 2], body_rot.T @ (world[index] - self.data.xpos[body]))
            self._jaw_tip = (body, best[1])
        return self._jaw_tip

    def jaw_tip(self, gripper_q: float) -> np.ndarray:
        """움직이는 손가락 끝 안쪽 점의 위치(gripperframe 좌표). x는 도구 축, z는 집는 방향."""
        body, point = self._jaw_tip_point()
        self._set_q(np.zeros(5), gripper_q)
        world = self.data.xmat[body].reshape(3, 3) @ point + self.data.xpos[body]
        rot = self.data.site_xmat[self.site_id].reshape(3, 3)
        return (world - self.data.site_xpos[self.site_id]) @ rot

    def jaw_tip_gap(self, gripper_q: float) -> float:
        """그리퍼 관절각에서 두 손가락 끝 사이의 간격(m).

        움직이는 손가락 끝 안쪽의 한 점이 고정 손가락 안쪽 면(gripperframe의 z=0)에서 떨어진 거리다.
        """
        return float(self.jaw_tip(gripper_q)[2])


class GripperGeometry:
    """그리퍼 관절각과 손가락 사이 간격의 대응. 모델의 메시에서 잰다.

    움직이는 손가락은 위쪽의 축을 중심으로 돌며 벌어진다. 그래서 벌릴수록 안쪽 면이 비스듬해져,
    손가락 끝의 간격보다 박스 윗면 높이에서의 간격이 좁다. 박스를 감싸려면 깊이까지 따져야 한다.
    """

    def __init__(self, kin: ArmKinematics, samples: int = 160):
        self.kin = kin
        self.angles = np.linspace(kin.gripper_range[0], kin.gripper_range[1], samples)
        self.gaps = np.array([kin.jaw_tip_gap(float(a)) for a in self.angles])  # 손가락 끝의 간격
        # 끝 간격은 손가락이 옆으로 누울 때까지만 늘어난다. 그 뒤의 각도는 쓰지 않는다.
        peak = int(np.argmax(self.gaps))
        self.angles, self.gaps = self.angles[: peak + 1], self.gaps[: peak + 1]
        model, data = kin.model, kin.data
        body = model.body("moving_jaw_so101_v1").id
        geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_dataid[g] >= 0)
        mesh = model.geom_dataid[geom]
        verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        kin._set_q(np.zeros(5), 0.0)
        world = verts @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        self._jaw_body = body
        self._jaw_verts = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)  # 손가락 몸체 좌표
        self._clear_cache: dict[int, np.ndarray] = {}

    @property
    def closed_angle(self) -> float:
        return float(self.angles[0])

    def gap_for_angle(self, angle: float) -> float:
        """손가락 끝의 간격."""
        return float(np.interp(angle, self.angles, self.gaps))

    def _clear_gaps(self, depth: float) -> np.ndarray:
        """각도별로, 손가락 끝에서 `depth`만큼 위까지의 구간에서 가장 좁은 간격."""
        key = int(round(depth * 1000))
        depth = key / 1000.0  # mm 단위로 맞춘 깊이로 계산한다. 그래야 앞서 무엇을 계산했는지와 상관없이 같은 값이 나온다
        if key not in self._clear_cache:
            kin, data = self.kin, self.kin.data
            out = []
            for angle in self.angles:
                kin._set_q(np.zeros(5), float(angle))
                world = self._jaw_verts @ data.xmat[self._jaw_body].reshape(3, 3).T + data.xpos[self._jaw_body]
                local = (world - data.site_xpos[kin.site_id]) @ data.site_xmat[kin.site_id].reshape(3, 3)
                beside = local[local[:, 0] >= -depth - 0.002]  # 박스 옆면과 마주 보는 부분
                out.append(float(beside[:, 2].min()) if len(beside) else float("inf"))
            self._clear_cache[key] = np.array(out)
        return self._clear_cache[key]

    def angle_to_clear(self, width: float, depth: float) -> float | None:
        """폭 `width`인 물체를 깊이 `depth`까지 감쌀 수 있는 가장 작은 관절각. 못 감싸면 None."""
        gaps = self._clear_gaps(depth)
        # 손가락이 박스 윗면보다 위로 완전히 돌아 올라간 각도(inf)는 감싼 것이 아니므로 뺀다.
        enough = np.nonzero((gaps >= width) & np.isfinite(gaps))[0]
        return float(self.angles[enough[0]]) if len(enough) else None

    def max_clear_width(self, depth: float) -> float:
        gaps = self._clear_gaps(depth)
        return float(gaps[np.isfinite(gaps)].max())


@dataclass(frozen=True)
class ArmMount:
    """팔 베이스가 작업면 좌표계에서 놓인 자리. 작업면 좌표와 베이스 좌표를 서로 바꾼다."""

    position: tuple[float, float, float]
    yaw: float

    def to_base(self, point) -> np.ndarray:
        delta = np.asarray(point, dtype=float) - np.asarray(self.position, dtype=float)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1], delta[2]])

    def to_world(self, point) -> np.ndarray:
        p = np.asarray(point, dtype=float)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]) + np.asarray(self.position, dtype=float)

    def yaw_to_base(self, yaw: float) -> float:
        return wrap_angle(yaw - self.yaw)

    def yaw_to_world(self, yaw: float) -> float:
        return wrap_angle(yaw + self.yaw)
