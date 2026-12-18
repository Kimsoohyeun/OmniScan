"""SO-101 두 대를 장면에 넣고 움직이는 모듈. SimulationApp을 만든 뒤에 불러와야 한다 (workcell_scene.py가 불러온다).

- 공식 URDF를 USD로 바꿔 sim_isaac/out/so101 에 두고 다시 쓴다.
- 충돌 모양은 so101.py의 상자 몇 개로 단순하게 한다. 같은 팔의 링크끼리는 충돌을 보지 않는다.
- 동작은 관절 보간으로 만든다. 직선으로 움직여야 하면 짧게 나눈 점마다 식으로 역기구학을 푼다.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation
from so101 import GRIPPER, PUSHER_X, So101, collision_boxes, finger_spec, finger_tip_z, wedge_pad, write_simple_urdf

# 서보를 흉내 낸 값. 실물에서 잰 값이 아니다
ARM_STIFFNESS, ARM_DAMPING = 1000.0, 40.0  # Nm/rad, Nm·s/rad
GRIPPER_STIFFNESS, GRIPPER_DAMPING = 20.0, 0.6
JOINT_SPEED = 1.6  # 빈 곳을 움직일 때 관절의 최고 속도 (rad/s)
LINE_STEP = 5.0  # 직선 이동을 나누는 간격 (mm)
PARK_DEG = (0, -100, 92, 70, 0)  # 대기 자세: 팔을 어깨 위로 접는다. 어깨 회전은 설정에서 정한다
PARK_GRIPPER_DEG = -10
COLORS = {"arm1": (0.95, 0.75, 0.1), "arm2": (0.9, 0.35, 0.2)}


def ensure_usd(out: Path, name: str, trim: float = 0.0, thickness: float | None = None) -> Path:
    """공식 URDF를 USD로 바꾼다. 이미 있으면 그대로 쓴다."""
    model = name if (trim == 0.0 and thickness is None) else f"{name}_f{trim:g}_{thickness or 0:g}"
    top = out / "so101" / model / f"{model}.usda"
    if top.exists():
        return top
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    urdf = write_simple_urdf(out / "so101" / f"{model}.urdf", model, COLORS[name], trim=trim, thickness=thickness)
    shutil.rmtree(top.parent, ignore_errors=True)  # 남아 있으면 변환기가 이름에 _1을 붙인다
    made = Path(URDFImporter(URDFImporterConfig(
        urdf_path=str(urdf), usd_path=str(out / "so101"), merge_fixed_joints=False, fix_base=True,
        joint_drive_type="force", joint_target_type="position",
        override_joint_stiffness=ARM_STIFFNESS, override_joint_damping=ARM_DAMPING,
    )).import_urdf())
    if made.resolve() != top.resolve():
        raise RuntimeError(f"변환 결과가 예상한 자리에 없다: {made}")
    return top


def add_arm(stage: Usd.Stage, usd: Path, path: str, arm: So101, surface, pad, park_pan: float,
            pusher=None, wedge=None, trim: float = 0.0, thickness: float | None = None) -> dict[str, str]:
    """USD를 장면에 놓고 충돌 상자를 붙인다. 링크 이름 -> 프림 경로를 돌려준다."""
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(usd))
    prim.GetVariantSet("Physics").SetVariantSelection("physx")  # 고르지 않으면 관절이 없는 모델이 된다
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*(arm.base[:3, 3] / 1000)))
    api.SetRotate((0, 0, math.degrees(arm.facing)))
    while instanced := [p for p in Usd.PrimRange(prim) if p.IsInstance()]:  # 인스턴스 안에는 충돌 상자를 붙일 수 없다
        for p in instanced:
            p.SetInstanceable(False)
    links = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    # URDFImporter가 단일 메시의 visual origin을 링크 좌표에 합치면(moving_jaw: z +18.9mm)
    # 관절의 localPos1에 그 반대 이동(-18.9mm)이 남는다. so101.py의 충돌 상자는 URDF 링크 기준이므로 localPos1을 더해 맞춘다
    link_offset: dict[str, np.ndarray] = {}
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            targets = j.GetBody1Rel().GetTargets()
            pos1 = j.GetLocalPos1Attr().Get()
            if targets and pos1 is not None:
                link_offset[targets[0].name] = np.array(pos1, float) * 1000.0
    for link, boxes in collision_boxes(trim, thickness).items():
        off = link_offset.get(link, np.zeros(3))
        for name, center, size, is_pad in boxes:
            cube = UsdGeom.Cube.Define(stage, f"{links[link]}/col_{name}")
            cube.CreateSizeAttr(1.0)
            cube.CreatePurposeAttr("guide")
            shape = UsdGeom.XformCommonAPI(cube)
            shape.SetTranslate(Gf.Vec3d(*((np.asarray(center, float) + off) / 1000)))
            shape.SetScale(Gf.Vec3f(*(s / 1000 for s in size)))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                pad if is_pad else surface, UsdShade.Tokens.weakerThanDescendants, "physics")
    if wedge:  # 움직이는 턱의 쐐기 패드 (so101.wedge_pad)
        center, rot, size = wedge_pad(float(wedge), trim=trim)
        off = link_offset.get("moving_jaw_so101_v1_link", np.zeros(3))
        cube = UsdGeom.Cube.Define(stage, f"{links['moving_jaw_so101_v1_link']}/col_wedge")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.15, 0.15)])
        x, y, z, w = Rotation.from_matrix(rot).as_quat()
        xf = UsdGeom.Xformable(cube)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*((np.asarray(center, float) + off) / 1000)))
        xf.AddOrientOp().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
        xf.AddScaleOp().Set(Gf.Vec3f(*(size / 1000)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(pad, UsdShade.Tokens.weakerThanDescendants, "physics")
    if pusher:  # 화면에도 보이게 그린다
        width, thick, height = pusher
        cube = UsdGeom.Cube.Define(stage, f"{links['gripper_link']}/pusher")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.3, 0.3, 0.32)])
        shape = UsdGeom.XformCommonAPI(cube)
        shape.SetTranslate(Gf.Vec3d((PUSHER_X - thick / 2) / 1000, 0, (finger_tip_z(trim) + height / 2) / 1000))
        shape.SetScale(Gf.Vec3f(thick / 1000, width / 1000, height / 1000))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(surface, UsdShade.Tokens.weakerThanDescendants, "physics")
    for p in Usd.PrimRange(prim):
        # 팔은 그림자를 드리우지 않는다: 스캔 지점과 턴테이블은 확산 조명이라고 본다. 장면의 직사광(각 4도)이 만드는 팔의 진한 그림자가
        # 박스 면에 걸리면 렌더러의 톤 매핑 때문에 색까지 바뀌어(노랑이 주황으로) 파손 검사가 그림자를 파손으로 읽었다
        if p.IsA(UsdGeom.Gprim):
            UsdGeom.PrimvarsAPI(p).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    start = dict(zip((*arm.joint_names, GRIPPER), (*np.degrees(park_q(arm, park_pan)), PARK_GRIPPER_DEG)))
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdPhysics.RevoluteJoint):  # 관절각 0에서 시작하면 두 팔이 뻗어 서로 겹치므로 대기 자세에서 시작한다
            PhysxSchema.JointStateAPI.Apply(p, "angular").CreatePositionAttr(start[p.GetName()])
            UsdPhysics.DriveAPI.Apply(p, "angular").CreateTargetPositionAttr(start[p.GetName()])
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            root = PhysxSchema.PhysxArticulationAPI.Apply(p)
            root.CreateEnabledSelfCollisionsAttr(False)
            root.CreateSolverPositionIterationCountAttr(32)
            root.CreateSolverVelocityIterationCountAttr(4)
            root.CreateSleepThresholdAttr(0)
    return links


def park_q(kin: So101, pan_deg: float) -> np.ndarray:
    """대기 자세의 관절각 (rad)."""
    return kin.expand(np.radians([pan_deg, *PARK_DEG[1:]]))


def smooth(u: float) -> float:
    """0에서 1까지 부드럽게 출발하고 멈추는 비율."""
    return u * u * (3 - 2 * u)


class ArmDriver:
    """팔 한 대를 움직인다. tick은 시뮬레이션을 한 번(1/60초) 진행시키는 함수다."""

    def __init__(self, name: str, cfg: dict, path: str, tick) -> None:
        from isaacsim.core.experimental.prims import Articulation

        arm = cfg[name]
        trim, _ = finger_spec(cfg)
        self.name, self.tick = name, tick
        self.kin = So101(arm["axis_xy"], arm["facing"], cfg["plane_height"] + cfg["arm_riser"], finger_trim=trim)
        self.n = self.kin.n
        self.body = Articulation(path)
        names = list(self.body.dof_names)
        self.order = [names.index(n) for n in (*self.kin.joint_names, GRIPPER)]
        stiff, damp = np.full(self.n + 1, ARM_STIFFNESS), np.full(self.n + 1, ARM_DAMPING)
        effort = np.full(self.n + 1, cfg["servo"]["arm_torque"])
        stiff[-1], damp[-1], effort[-1] = GRIPPER_STIFFNESS, GRIPPER_DAMPING, cfg["servo"]["gripper_torque"]
        self.body.set_dof_gains([self._spread(stiff)], [self._spread(damp)])
        self.body.set_dof_max_efforts([self._spread(effort)])
        self.park_q = park_q(self.kin, arm["park_pan"])
        self.target = np.array([*self.park_q, math.radians(PARK_GRIPPER_DEG)])
        self.play = None
        if "joint_error" in arm:
            from calibration import JointPlay
            self.play = JointPlay(self.park_q, **arm["joint_error"])
        self.body.set_dof_positions([self._spread(self.target)])
        self._send()

    def _spread(self, values) -> list[float]:
        """(관절 n개, 그리퍼) 순서의 값을 USD의 관절 순서로 바꾼다."""
        out = [0.0] * len(self.body.dof_names)
        for i, v in zip(self.order, values):
            out[i] = float(v)
        return out

    def _send(self) -> None:
        sent = self.target.copy()
        if self.play is not None:
            sent[:-1] = self.play.step(sent[:-1], self.kin.lower, self.kin.upper)
        self.body.set_dof_position_targets([self._spread(sent)])

    def joints(self) -> np.ndarray:
        """지금 관절각 (관절 n개, 그리퍼), rad."""
        return np.asarray(self.body.get_dof_positions().numpy(), float).reshape(-1)[self.order]

    # ---- 동작 ----
    def wait(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * 60))):
            self.tick()

    def move(self, q, speed: float = 1.0) -> None:
        """관절 보간으로 q까지 간다. 가장 많이 도는 관절이 JOINT_SPEED*speed를 넘지 않게 시간을 정한다."""
        start, goal = self.target[:-1].copy(), np.asarray(q, float)
        seconds = max(0.2, 1.5 * float(np.abs(goal - start).max()) / (JOINT_SPEED * speed))
        n = max(1, round(seconds * 60))
        for i in range(1, n + 1):
            self.target[:-1] = start + (goal - start) * smooth(i / n)
            self._send()
            self.tick()

    def follow(self, path: list[np.ndarray], mm_per_s: float, length_mm: float, *, on_tick=None) -> None:
        """촘촘한 관절각 목록을 일정한 손끝 속도로 따라간다."""
        path = [self.target[:-1].copy(), *path]
        n = max(len(path), round(length_mm / mm_per_s * 60))
        for i in range(1, n + 1):
            u = smooth(i / n) * (len(path) - 1)
            k = min(int(u), len(path) - 2)
            self.target[:-1] = path[k] + (path[k + 1] - path[k]) * (u - k)
            self._send()
            self.tick()
            if on_tick is not None:
                on_tick(i, n)

    def line(self, solve, start, end, mm_per_s: float = 80.0, *, on_tick=None) -> None:
        """start에서 end까지 직선으로 간다. solve(점) -> 관절각. 도중에 못 가는 점이 있으면 움직이지 않고 오류를 낸다."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = float(np.linalg.norm(end - start))
        n = max(1, math.ceil(length / LINE_STEP))
        path = []
        for i in range(1, n + 1):
            point = start + (end - start) * i / n
            q = solve(point)
            if q is None:
                raise Unreachable(f"{self.name}이 {np.round(point).tolist()}에 닿지 않는다")
            path.append(q)
        self.follow(path, mm_per_s, length, on_tick=on_tick)

    def through(self, solve, points, mm_per_s: float = 80.0) -> None:
        """점 목록을 차례로 지난다. 도중에 못 가는 점이 있으면 움직이지 않고 오류를 낸다."""
        points = [np.asarray(p, float) for p in points]
        path = []
        for point in points:
            q = solve(point)
            if q is None:
                raise Unreachable(f"{self.name}이 {np.round(point).tolist()}에 닿지 않는다")
            path.append(q)
        length = float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))
        self.follow(path, mm_per_s, length)

    def hold(self, q, grip: float | None = None) -> None:
        """관절 목표를 바로 정하고 한 번(1/60초) 진행한다. 정해진 속도로 따라가야 하는 동작(굴리며 놓기)에서 쓴다."""
        self.target[:-1] = np.asarray(q, float)
        if grip is not None:
            self.target[-1] = grip
        self._send()
        self.tick()

    def gripper(self, angle: float, seconds: float = 0.5) -> None:
        start, n = float(self.target[-1]), max(1, round(seconds * 60))
        for i in range(1, n + 1):
            self.target[-1] = start + (angle - start) * smooth(i / n)
            self._send()
            self.tick()

    def park(self) -> None:
        self.move(self.park_q)


class Unreachable(RuntimeError):
    """팔이 닿지 않는 자리로 가라는 요청."""
