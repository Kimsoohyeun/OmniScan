"""인터페이스의 MuJoCo 구현: 물리 세계, 로봇암, 상단 카메라.

`mujoco`를 직접 쓰는 곳은 이 파일과 `scene.py`, `perception_gt.py`, `ik.py`뿐이다.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .config import Config
from .ik import ARM_JOINTS, GRIPPER_JOINT
from .ik import angle_diff
from .interfaces import Camera, CameraFrame, Clock, GraspMonitor, IsolationStation, PlacementJudgement, RobotArm, ScanStation
from .scene import BARCODE_AXES
from .scene import BELT_JOINT, BELT_MARKS, LAYOUT_CONVEYOR, LAYOUT_TRAY, PARKING_X, BoxSpec, SceneInfo, arm_names, build_model, generate_pile, layout_of


_SOLO_GROUP = 5  # 박스 하나만 그릴 때 잠깐 쓰는 geom 그룹
HIDDEN_GROUP = 4  # 그리지 않는 geom 그룹(파손이 없는 박스의 파손 자국을 여기에 둔다)


class SimArm(RobotArm):
    """위치 제어 구동기로 움직이는 시뮬레이션 팔."""

    def __init__(self, world: "SimWorld", name: str):
        self.world = world
        self.name = name
        model, prefix = world.model, world.info.arm_prefix[name]
        self.act = np.array([model.actuator(prefix + j).id for j in ARM_JOINTS])
        self.gripper_act = model.actuator(prefix + GRIPPER_JOINT).id
        self.qadr = np.array([model.joint(prefix + j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([model.joint(prefix + j).dofadr[0] for j in ARM_JOINTS])
        self.gripper_qadr = int(model.joint(prefix + GRIPPER_JOINT).qposadr[0])
        self.site = model.site(prefix + "gripperframe").id
        cfg = world.cfg.arms[name]
        self.base_pos = np.array(cfg.base_pos, dtype=float)
        self.base_yaw = math.radians(float(cfg.base_yaw))
        self.home = np.radians(np.array(cfg.home, dtype=float))
        self.home_gripper = math.radians(float(cfg.home_gripper))

    def reset_to(self, q: np.ndarray, gripper: float) -> None:
        """물리를 거치지 않고 자세를 바로 놓는다(처음 배치용)."""
        data = self.world.data
        data.qpos[self.qadr] = q
        data.qpos[self.gripper_qadr] = gripper
        data.qvel[self.dadr] = 0.0
        data.ctrl[self.act] = q
        data.ctrl[self.gripper_act] = gripper

    def joint_positions(self) -> np.ndarray:
        return self.world.data.qpos[self.qadr].copy()

    def joint_targets(self) -> np.ndarray:
        return self.world.data.ctrl[self.act].copy()

    def gripper_position(self) -> float:
        return float(self.world.data.qpos[self.gripper_qadr])

    def tip_position(self) -> np.ndarray:
        """그리퍼 끝의 위치(작업면 좌표계). 확인용."""
        return self.world.data.site_xpos[self.site].copy()

    def move_joints(self, target: np.ndarray, duration: float) -> None:
        data = self.world.data
        start = data.ctrl[self.act].copy()
        target = np.asarray(target, dtype=float)
        steps = max(1, int(round(duration / self.world.model.opt.timestep)))
        for index in range(1, steps + 1):
            data.ctrl[self.act] = start + (target - start) * (index / steps)
            self.world.step()

    def set_gripper(self, target: float, duration: float) -> None:
        self.world.data.ctrl[self.gripper_act] = target
        self.wait(duration)

    def wait(self, duration: float) -> None:
        self.world.step(max(1, int(round(duration / self.world.model.opt.timestep))))


class SimClock(Clock):
    def __init__(self, world: "SimWorld"):
        self.world = world

    def now(self) -> float:
        return float(self.world.data.time)


class SimCamera(Camera):
    """상단 카메라. 컬러·뎁스와 함께 정답 세그멘테이션을 준다."""

    def __init__(self, world: "SimWorld"):
        self.world = world
        cfg = world.cfg.camera
        self.name = str(cfg.name)
        self.width, self.height = int(cfg.width), int(cfg.height)
        cam_id = world.model.camera(self.name).id
        fovy = math.radians(float(world.model.cam_fovy[cam_id]))
        self.fy = (self.height / 2.0) / math.tan(fovy / 2.0)
        self.fx = self.fy
        self.position = tuple(float(v) for v in cfg.position)

    def capture(self) -> CameraFrame:
        return self.capture_with_geoms()[0]

    def capture_with_geoms(self) -> tuple[CameraFrame, np.ndarray]:
        """장면과 함께 픽셀별 geom id(정답)를 준다. 바코드 판처럼 박스의 일부를 구분할 때 쓴다."""
        world = self.world
        rgb = world.render(self.name, "rgb")
        depth = world.render(self.name, "depth")
        geom_ids = world.render_geom_ids(self.name)
        seg = np.full(geom_ids.shape, -1, dtype=int)
        valid = geom_ids >= 0
        seg[valid] = world.geom_to_box[geom_ids[valid]]
        frame = CameraFrame(
            rgb=rgb,
            depth=depth,
            fx=self.fx,
            fy=self.fy,
            cx=self.width / 2.0,
            cy=self.height / 2.0,
            position=self.position,
            segmentation=seg,
        )
        return frame, geom_ids


class SimGraspMonitor(GraspMonitor):
    """박스의 정답 높이로 무엇이 들려 올라갔는지 본다."""

    def __init__(self, world: "SimWorld"):
        self.world = world
        self._heights: dict[int, float] = {}

    def mark(self) -> None:
        self._heights = {i: float(self.world.box_pos(i)[2]) for i in self.world.active_boxes()}

    def raised(self, min_rise: float) -> tuple[int, ...]:
        world = self.world
        return tuple(
            i for i, before in self._heights.items() if i not in world.removed and world.box_pos(i)[2] - before > min_rise
        )


class SimScanStation(ScanStation):
    """스캔 슬롯. 박스의 정답 자세로 "읽을 수 있는 상태인가"를 판정한다. 디코딩은 하지 않는다."""

    def __init__(self, world: "SimWorld"):
        self.world = world
        cfg = world.cfg.scan_slot
        self.center = np.array(cfg.center, dtype=float)
        self.yaw = math.radians(float(cfg.yaw))
        self.period = math.radians(float(cfg.yaw_period))
        self.max_normal = math.radians(float(cfg.tolerance.normal))
        self.max_position = float(cfg.tolerance.position)
        self.max_yaw = math.radians(float(cfg.tolerance.yaw))

    def judge(self, box_id: int) -> PlacementJudgement:
        world = self.world
        pos, rot = world.box_pos(box_id), world.box_rot(box_id)
        normal = rot @ np.array(BARCODE_AXES[world.specs[box_id].barcode_face])
        normal_error = math.acos(float(np.clip(normal[2], -1.0, 1.0)))
        position_error = float(np.linalg.norm(pos[:2] - self.center))
        yaw_error = abs(angle_diff(math.atan2(rot[1, 0], rot[0, 0]), self.yaw, self.period))
        problems = []
        if normal_error > self.max_normal:
            problems.append("normal")
        if position_error > self.max_position:
            problems.append("position")
        if yaw_error > self.max_yaw:
            problems.append("yaw")
        return PlacementJudgement(not problems, normal_error, position_error, yaw_error, ",".join(problems))

    def discharge(self, box_id: int) -> None:
        self.world.remove_box(box_id)


class SimIsolationStation(IsolationStation):
    """격리 트레이. 넘긴 박스는 장면에서 치운다(사람이 가져간 것으로 본다)."""

    def __init__(self, world: "SimWorld"):
        self.world = world
        tray = world.cfg.get("isolation_tray")  # 없으면 사람에게 넘기기만 한다
        self.center = None if not tray else np.array(tray.center, dtype=float)
        self.half = None if not tray else np.array(tray.size, dtype=float) / 2.0

    def contains(self, box_id: int) -> bool:
        if self.center is None or box_id in self.world.removed:
            return False
        pos = self.world.box_pos(box_id)
        return bool(np.all(np.abs(pos[:2] - self.center) <= self.half) and pos[2] > -0.005)

    def hand_over(self, box_id: int) -> None:
        if box_id not in self.world.removed:
            self.world.remove_box(box_id)


class SimWorld:
    """워크셀의 물리 세계. 박스의 정답 상태를 읽는 함수도 여기 둔다."""

    def __init__(self, cfg: Config, boxes: list[BoxSpec]):
        self.cfg = cfg
        self.model, self.info = build_model(cfg, boxes)
        self.data = mujoco.MjData(self.model)
        self.specs = {box.id: box for box in boxes}
        self.box_ids = [box.id for box in boxes]
        model = self.model
        self.box_body = {i: model.body(n).id for i, n in self.info.box_body.items()}
        self.box_geom = {i: model.geom(n).id for i, n in self.info.box_geom.items()}
        self.barcode_geom = {i: model.geom(n).id for i, n in self.info.barcode_geom.items()}
        self.damage_geom = {i: model.geom(n).id for i, n in self.info.damage_geom.items()}  # 파손 자국(있는 박스만)
        self.box_qadr = {i: int(model.jnt_qposadr[model.body_jntadr[b]]) for i, b in self.box_body.items()}
        self.box_dadr = {i: int(model.jnt_dofadr[model.body_jntadr[b]]) for i, b in self.box_body.items()}
        self.geom_to_box = np.full(model.ngeom, -1, dtype=int)
        for box_id in self.box_ids:
            self.geom_to_box[self.box_geom[box_id]] = box_id
            self.geom_to_box[self.barcode_geom[box_id]] = box_id
            if box_id in self.damage_geom:
                self.geom_to_box[self.damage_geom[box_id]] = box_id
        self.removed: set[int] = set()
        self.arms = {name: SimArm(self, name) for name in arm_names(cfg)}
        # 박스가 "아직 처리 대상"인 곳. 벨트 구조는 벨트 윗면, 트레이 구조는 트레이 안쪽과 벨트 윗면이다.
        self.play_areas = [(tuple(cfg.surface.x_range), tuple(cfg.surface.y_range))]
        if layout_of(cfg) == LAYOUT_TRAY:
            self.play_areas.insert(0, (tuple(cfg.work_zone.x_range), tuple(cfg.work_zone.y_range)))
        for arm in self.arms.values():
            arm.reset_to(arm.home, arm.home_gripper)
        # 움직이는 벨트: 관절 속도를 매 걸음 정해 주고 위치는 제자리로 되돌린다. 벨트 윗면이 고르므로
        # 위치를 되돌려도 접촉은 그대로이고, 박스는 벨트 속도로 끌려간다.
        self.belt_speed = 0.0
        self._belt: tuple[int, int] | None = None
        if layout_of(cfg) == LAYOUT_CONVEYOR:
            joint = model.joint(BELT_JOINT)
            self._belt = (int(joint.qposadr[0]), int(joint.dofadr[0]))
            self._marks = int(model.body(BELT_MARKS).mocapid[0])
            self._mark_pitch = float(cfg.conveyor.stripe_pitch)
            self._mark_phase = 0.0  # 줄무늬가 간 거리. 벨트 속도가 바뀌어도 이어지게 쌓아 둔다
            self.belt_speed = float(cfg.conveyor.speed)
            self._drive_belt()
        mujoco.mj_forward(self.model, self.data)
        self.clock = SimClock(self)
        self.camera = SimCamera(self)
        self._renderer: mujoco.Renderer | None = None
        self._solo_option = mujoco.MjvOption()
        self._solo_option.geomgroup[:] = 0
        self._solo_option.geomgroup[_SOLO_GROUP] = 1
        self.step_hooks: list = []

    @classmethod
    def from_density(cls, cfg: Config, density: str, seed: int) -> "SimWorld":
        return cls(cfg, generate_pile(cfg, density, seed))

    # ---- 물리 ----
    def step(self, count: int = 1) -> None:
        for _ in range(count):
            mujoco.mj_step(self.model, self.data)
            if self._belt is not None:
                self._drive_belt()
            for hook in self.step_hooks:
                hook(self)

    def _drive_belt(self) -> None:
        qadr, dadr = self._belt
        self.data.qpos[qadr] = 0.0
        self.data.qvel[dadr] = self.belt_speed
        self._mark_phase = (self._mark_phase + self.belt_speed * self.model.opt.timestep) % self._mark_pitch
        self.data.mocap_pos[self._marks, 0] = self._mark_phase

    def settle(self) -> float:
        """박스가 멈출 때까지 물리를 돌린다. 걸린 시뮬레이션 시간을 돌려준다(멈추지 않으면 -1).

        쌓인 박스는 접촉 계산 때문에 제자리에서 미세하게 떨 수 있어, 속도가 아니라
        한 구간 동안의 자세 변화로 판단한다.
        """
        cfg = self.cfg.sim.settle
        window = max(1, int(round(float(cfg.window) / self.model.opt.timestep)))
        start = self.data.time
        while self.data.time - start < float(cfg.max_time):
            before = {i: (self.box_pos(i), self.box_rot(i)) for i in self.active_boxes()}
            self.step(window)
            if self._unchanged(before, float(cfg.pos_tol), math.radians(float(cfg.ang_tol))):
                return float(self.data.time - start)
        return -1.0

    def _unchanged(self, before: dict, pos_tol: float, ang_tol: float) -> bool:
        for box_id, (pos, rot) in before.items():
            if np.linalg.norm(self.box_pos(box_id) - pos) > pos_tol:
                return False
            cos_angle = (np.trace(rot.T @ self.box_rot(box_id)) - 1.0) / 2.0
            if math.acos(float(np.clip(cos_angle, -1.0, 1.0))) > ang_tol:
                return False
        return True

    # ---- 박스의 정답 상태 ----
    def active_boxes(self) -> list[int]:
        return [i for i in self.box_ids if i not in self.removed]

    def box_pos(self, box_id: int) -> np.ndarray:
        return self.data.xpos[self.box_body[box_id]].copy()

    def box_rot(self, box_id: int) -> np.ndarray:
        return self.data.xmat[self.box_body[box_id]].reshape(3, 3).copy()

    def box_qpos(self, box_id: int) -> np.ndarray:
        adr = self.box_qadr[box_id]
        return self.data.qpos[adr : adr + 7].copy()

    def all_box_qpos(self) -> np.ndarray:
        return np.array([self.box_qpos(i) for i in self.box_ids])

    def on_surface(self, box_id: int) -> bool:
        """박스 중심이 작업면(트레이 구조에서는 트레이 안쪽이나 벨트) 위에 있는가."""
        pos = self.box_pos(box_id)
        if pos[2] <= -0.005:
            return False
        return any(sx[0] <= pos[0] <= sx[1] and sy[0] <= pos[1] <= sy[1] for sx, sy in self.play_areas)

    def view_bounds(self, margin: float = 0.05) -> tuple[float, float, float, float]:
        """처리 대상이 있을 수 있는 범위 (x 최소, x 최대, y 최소, y 최대). 높이 지도를 이 범위로 자른다."""
        xs = [v for sx, _ in self.play_areas for v in sx]
        ys = [v for _, sy in self.play_areas for v in sy]
        return min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin

    def boxes_off_surface(self) -> list[int]:
        return [i for i in self.active_boxes() if not self.on_surface(i)]

    def box_contacts(self) -> set[tuple[int, int]]:
        """서로 닿아 있는 박스 쌍."""
        pairs = set()
        for contact in self.data.contact[: self.data.ncon]:
            a, b = self.geom_to_box[contact.geom1], self.geom_to_box[contact.geom2]
            if a >= 0 and b >= 0 and a != b:
                pairs.add((min(a, b), max(a, b)))
        return pairs

    def put_box(self, box_id: int, pos, quat, velocity=(0.0, 0.0, 0.0)) -> None:
        """치워 둔 박스를 정한 자세와 속도로 내놓는다(상류에서 박스가 들어오는 것에 해당)."""
        adr, dadr = self.box_qadr[box_id], self.box_dadr[box_id]
        self.data.qpos[adr : adr + 3] = pos
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.qvel[dadr : dadr + 6] = [*velocity, 0.0, 0.0, 0.0]
        self.removed.discard(box_id)
        mujoco.mj_forward(self.model, self.data)

    def remove_box(self, box_id: int) -> None:
        """박스를 시야 밖으로 옮긴다(배출·수거에 해당)."""
        adr, dadr = self.box_qadr[box_id], self.box_dadr[box_id]
        table_z = -float(self.cfg.surface.height_above_table)
        self.data.qpos[adr : adr + 3] = [PARKING_X + 0.2 * box_id, 0.0, table_z + self.specs[box_id].size[2] / 2.0 + 0.001]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[dadr : dadr + 6] = 0.0
        self.removed.add(box_id)
        mujoco.mj_forward(self.model, self.data)

    # ---- 렌더링 ----
    @property
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=int(self.cfg.camera.height), width=int(self.cfg.camera.width))
        return self._renderer

    def render(self, camera: str, mode: str = "rgb", scene_option: mujoco.MjvOption | None = None) -> np.ndarray:
        """mode: rgb, depth, segmentation."""
        renderer = self.renderer
        if mode == "depth":
            renderer.enable_depth_rendering()
        elif mode == "segmentation":
            renderer.enable_segmentation_rendering()
        try:
            if scene_option is None:
                renderer.update_scene(self.data, camera=camera)
            else:
                renderer.update_scene(self.data, camera=camera, scene_option=scene_option)
            return renderer.render().copy()
        finally:
            if mode == "depth":
                renderer.disable_depth_rendering()
            elif mode == "segmentation":
                renderer.disable_segmentation_rendering()

    def render_geom_ids(self, camera: str, scene_option: mujoco.MjvOption | None = None) -> np.ndarray:
        """픽셀마다 보이는 geom의 id. geom이 아니면 -1."""
        seg = self.render(camera, "segmentation", scene_option)
        ids = seg[:, :, 0].astype(int)
        ids[seg[:, :, 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
        return ids

    def render_box_ids(self, camera: str) -> np.ndarray:
        """픽셀마다 보이는 박스의 id. 박스가 아니면 -1."""
        geom_ids = self.render_geom_ids(camera)
        out = np.full(geom_ids.shape, -1, dtype=int)
        valid = geom_ids >= 0
        out[valid] = self.geom_to_box[geom_ids[valid]]
        return out

    def render_solo_geom_ids(self, camera: str, box_id: int) -> np.ndarray:
        """그 박스만 있을 때 픽셀마다 보이는 geom의 id. 가려짐 비율의 분모를 구하는 데 쓴다."""
        geoms = [self.box_geom[box_id], self.barcode_geom[box_id]]
        if box_id in self.damage_geom and self.model.geom_group[self.damage_geom[box_id]] != HIDDEN_GROUP:
            geoms.append(self.damage_geom[box_id])
        saved = self.model.geom_group[geoms].copy()
        self.model.geom_group[geoms] = _SOLO_GROUP
        try:
            return self.render_geom_ids(camera, self._solo_option)
        finally:
            self.model.geom_group[geoms] = saved

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> "SimWorld":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
