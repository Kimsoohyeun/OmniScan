"""Isaac Sim에서 셀 장비를 구현한다. 불러오면 SimulationApp이 시작된다."""

from __future__ import annotations

import contextlib
import math
import sys

if "--headless" not in sys.argv:
    sys.argv.append("--headless")
import workcell_scene as ws

import numpy as np
import omni.replicator.core as rep
from arms import ArmDriver
from box_model import barcode_scale, matrix_to_wxyz, sample_content, wxyz_to_matrix
from ground_truth_cell import GroundTruthConfirmation
from cell_logic import Box
from cell_port import ArmPort, TickListener
from config import known_products
from incline import input_area, resting_z, table_z
from isaacsim.core.experimental.prims import RigidPrim
from pxr import Gf, PhysxSchema, UsdPhysics


class Cell(GroundTruthConfirmation):
    """장면, 팔 두 대, 카메라, 벨트, 턴테이블."""

    recorder: TickListener | None
    arms: dict[str, ArmPort]

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.z0 = cfg["plane_height"]
        self.size = tuple(cfg["box"]["size"])
        cfg = dict(cfg, slot_box=None, table_box=None)
        self.scene, self.cams, paths = ws.build_workcell(cfg)
        self.meta = {p.split("/")[-1]: dict(product=b["product"], barcode=b["barcode"], size=tuple(ws.box_size(cfg, b)),
                                            damage=b.get("damage"), damage_face=b.get("damage_face"))
                     for p, b in zip(paths, cfg["pile"])}
        for b in cfg["pile"]:
            if tuple(ws.box_size(cfg, b)) != tuple(ws.product_size(cfg, b["product"])):
                raise ValueError(f"상품 {b['product']}의 박스 크기가 products 표와 다르다: {b}")
        known = known_products(cfg)
        new = sorted({b["product"] for b in cfg["pile"]} - set(known))
        rng = np.random.default_rng(99)
        # 흐름에 쓰는 추가 박스는 책상 구석에 둔다: DB 정상 사진용(폭과 높이가 다른 상품은 옆면에 바코드가 있는 것도), 바코드를 가린 재투입용
        extras = self.extra_boxes(cfg, known, new)
        self.hidden_names = [name for name, _, barcode in extras if barcode == "none"]
        for k, (name, product, barcode) in enumerate(extras):
            size = tuple(ws.product_size(cfg, product))
            path = self.scene.box(f"/World/Boxes/{name}", product, self.parking(k), self.parking_yaw, barcode,
                                  sample_content(rng, dict(cfg["box"], size=list(size)), cfg["content"]), size=size)
            paths.append(path)
            self.meta[name] = dict(product=product, barcode=barcode, size=size)
        self.park_slot = {name: k for k, (name, *_rest) in enumerate(extras)}
        if cfg.get("turntable"):
            self._turntable()
        self.belt = PhysxSchema.PhysxSurfaceVelocityAPI(self.scene.stage.GetPrimAtPath("/World/Belt"))
        self._belt_velocity = None
        ws.app_utils.play()
        ws.step(2)
        self.recorder = None
        self.arms = {n: ArmDriver(n, self.cfg, f"/World/{n}", self.tick) for n in ("arm1", "arm2")}
        self.bodies = {p.split("/")[-1]: RigidPrim(p) for p in paths}
        if cfg.get("turntable"):
            self.turn_joint = UsdPhysics.DriveAPI(self.scene.stage.GetPrimAtPath("/World/TurntableJoint"), "angular")
        self.turn_angle = 0.0
        self.done_count = 0
        self.wait(1.0)

    parking_yaw = 0.0  # 책상 구석에 둘 때 박스 길이 방향 (도)

    def extra_boxes(self, cfg: dict, known, new) -> list[tuple[str, int, str]]:
        extras = [(f"ref{p}", p, "top") for p in known]
        extras += [(f"ref{p}s", p, "side") for p in known if ws.product_size(cfg, p)[1] != ws.product_size(cfg, p)[2]]
        extras += [(f"hidden{p}", p, "none") for p in [*new, 0]]
        return extras

    def parking(self, k: int) -> tuple[float, float, float]:
        return (300 + 70 * (k % 6), -330 + 75 * (k // 6), self.size[2] / 2 + 1)  # 책상 끝(x 720) 안에 여섯 개씩

    def _turntable(self) -> None:
        """턴테이블을 바닥에 관절로 묶고 각도 목표로 돌린다. 위에 놓인 박스는 마찰로 함께 돈다."""
        stage = self.scene.stage
        prim = stage.GetPrimAtPath("/World/Turntable")
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.5)
        tx, ty = self.cfg["turntable"]["center_xy"]
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/TurntableJoint")
        joint.CreateBody1Rel().SetTargets([prim.GetPath()])
        joint.CreateAxisAttr("Z")
        joint.CreateLocalPos0Attr(Gf.Vec3f(tx / 1000, ty / 1000, (table_z(self.cfg) - self.cfg["turntable"]["height"] / 2) / 1000))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateStiffnessAttr(50.0)
        drive.CreateDampingAttr(5.0)
        drive.CreateTargetPositionAttr(0.0)
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget("/World/TurntableStand")

    # ---- 시간 ----
    def tick(self) -> None:
        ws.step(1)
        if self.recorder is not None:
            self.recorder.on_tick()

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds * 60)):
            self.tick()

    # ---- 박스 ----
    def box(self, name: str) -> Box:
        p, q = (np.asarray(a.numpy(), float).reshape(-1) for a in self.bodies[name].get_world_poses())
        m = self.meta[name]
        return Box(name, m["product"], p * 1000, wxyz_to_matrix(q), m["size"], m["barcode"])

    def pile(self) -> list[Box]:
        half = self.cfg["tray"]["size"][0] / 2
        out = []
        for name in self.meta:
            b = self.box(name)
            if abs(b.center[0]) < half + 10 and abs(b.center[1]) < half + 10 and b.center[2] < self.z0 + 200:
                out.append(b)
        return out

    def teleport(self, name: str, xyz, yaw: float = 0.0, roll: float = 0.0) -> None:
        """yaw: 수직축 둘레 회전. roll: 그 전에 박스 x축 둘레로 돌리는 각 (90도면 옆면 side가 위로 온다)."""
        cy, sy, cr, sr = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(roll / 2), math.sin(roll / 2)
        q = [cy * cr, cy * sr, sy * sr, sy * cr]  # Rz(yaw) Rx(roll)
        self.bodies[name].set_world_poses(positions=[list(np.asarray(xyz, float) / 1000)], orientations=[q])
        self.bodies[name].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    def put_away(self, name: str) -> None:
        """처리가 끝난 박스를 책상 구석으로 치운다 (벨트 끝에서 사람이 가져간 것에 해당)."""
        self.teleport(name, (300 + 70 * self.done_count, 330, self.size[2] / 2 + 1))
        self.done_count += 1

    # ---- 카메라 ----
    def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
        """카메라 영상을 찍는다. 렌더 제품은 카메라와 해상도마다 한 번만 만들고 찍을 때만 켠다.
        찍을 때마다 만들고 지우면 영상(GIF)처럼 수천 장을 찍을 때 GPU 메모리가 새어 렌더가 멈춘다."""
        path, full = self.cams[cam]
        res = tuple(res or full)
        products = self.__dict__.setdefault("_products", {})
        if (cam, res) not in products:
            rp = rep.create.render_product(path, res)
            rp.hydra_texture.set_updates_enabled(False)
            products[(cam, res)] = (rp, {})
        rp, attached = products[(cam, res)]
        kinds = ["rgb"] + (["depth"] if depth else []) + (["seg"] if segment else [])
        for kind in kinds:
            if kind not in attached:
                a = (rep.AnnotatorRegistry.get_annotator("rgb") if kind == "rgb" else
                     rep.AnnotatorRegistry.get_annotator("distance_to_image_plane") if kind == "depth" else
                     rep.AnnotatorRegistry.get_annotator("instance_id_segmentation", init_params={"colorize": False}))
                a.attach(rp)
                attached[kind] = a
        rp.hydra_texture.set_updates_enabled(True)
        rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
        out = {}
        for kind in kinds:
            data = attached[kind].get_data()
            if kind == "rgb":
                out["rgb"] = np.asarray(data)[..., :3].copy()
            elif kind == "depth":
                out["depth"] = np.asarray(data, np.float32).copy()
            else:
                ids, labels = np.asarray(data["data"]).copy(), data["info"]["idToLabels"]
                out["seg"] = (ids, {int(k): v for k, v in labels.items()})
        rp.hydra_texture.set_updates_enabled(False)
        return out

    def camera_model(self, cam: str) -> dict:
        """카메라의 위치, 보는 방향, 화각. workcell_scene.build_workcell과 같은 식."""
        c = self.cfg["cameras"][cam]
        box_h = self.size[2]
        if cam == "inspect":
            tx, ty = self.cfg["turntable"]["center_xy"]
            target = np.array([tx, ty, self.z0 + box_h / 2])
            e = math.radians(c["elevation"])
            eye = target + c["distance"] * np.array([-math.cos(e), 0, math.sin(e)])
            up = (0, 0, 1.0)
        elif cam == "top":
            target, eye, up = np.array([0, 0, self.z0]), np.array([0, 0, self.z0 + c["distance"]]), (0, 1.0, 0)
        else:
            raise ValueError(cam)
        look = (target - eye) / np.linalg.norm(target - eye)
        return {"eye": eye, "look": look, "up": np.asarray(up), "hfov": c["hfov"], "res": c["resolution"]}

    def has_camera(self, name: str) -> bool:
        return name in self.cams

    def belt_run(self, direction: int) -> None:
        enabled = self.belt.GetSurfaceVelocityEnabledAttr()
        velocity = self.belt.GetSurfaceVelocityAttr() if direction < 0 else None
        self._belt_velocity = velocity.Get() if velocity is not None else None
        if velocity is not None:
            velocity.Set(-self._belt_velocity)
        enabled.Set(True)

    def belt_stop(self) -> None:
        self.belt.GetSurfaceVelocityEnabledAttr().Set(False)
        if self._belt_velocity is not None:
            self.belt.GetSurfaceVelocityAttr().Set(self._belt_velocity)
            self._belt_velocity = None

    def turn_to(self, deg: float) -> None:
        self.turn_joint.GetTargetPositionAttr().Set(deg)

    def attach(self, arm: ArmPort, name: str) -> None:
        """집기가 계속 미끄러질 때 쓰는 임시 방편: 박스를 그리퍼에 관절로 붙인다. 반드시 기록에 남긴다."""
        stage = self.scene.stage
        gripper = next(str(p.GetPath()) for p in stage.Traverse()
                       if str(p.GetPath()).startswith(f"/World/{arm.name}/") and p.GetName() == "gripper_link")
        joint = UsdPhysics.FixedJoint.Define(stage, f"/World/Attach_{name}")
        joint.CreateBody0Rel().SetTargets([gripper])
        joint.CreateBody1Rel().SetTargets([f"/World/Boxes/{name}"])
        t_g = arm.kin.links(arm.joints()[:-1])["gripper_link"]
        b = self.box(name)
        rel = np.linalg.inv(t_g) @ np.block([[b.rot, b.center[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(rel[:3, 3] / 1000)))
        from box_model import matrix_to_wxyz

        w, x, y, z = matrix_to_wxyz(rel[:3, :3])
        joint.CreateLocalRot0Attr(Gf.Quatf(float(w), float(x), float(y), float(z)))

    def release(self, name: str) -> None:
        self.scene.stage.RemovePrim(f"/World/Attach_{name}")

    @staticmethod
    def close(exit_code: int = 0) -> None:
        ws.simulation_app.close(exit_code=exit_code)


class LineCell(Cell):
    ticks: int
    movies: list[TickListener]
    jobs: list[TickListener]
    observed: dict[str, Box]
    track_bodies: dict[str, str]

    def box(self, name: str) -> Box:
        # 물리 응답 측정용이다. 물체가 확인되기 전에는 관측값을 반환한다.
        if name in getattr(self, "observed", {}) and name not in self.track_bodies:
            return self.observed[name]
        return super().box(getattr(self, "track_bodies", {}).get(name, name))

    parking_yaw = 90.0  # 긴 박스(150mm)도 폭 방향으로 늘어놓아 책상 구석에 둔다

    def parking(self, k: int) -> tuple[float, float, float]:
        # parking_yaw=90이라 긴 박스(150mm)가 y로 150mm를 차지한다. 기본 75mm 줄 간격에서는 ref1·ref5s와 ref7·ref1e가 겹쳐
        # 시작 직후 PhysX가 ref5s를 뒤집기 받침으로 튕겨 냈다. 7열(x 55mm)·줄 간격 170mm로 띄워 겹치지 않게 한다
        x = 360 + 55 * (k % 7)
        return (x, -365 + 170 * (k // 7), resting_z(self.cfg, x, self.size[2]))

    def extra_boxes(self, cfg: dict, known, new) -> list[tuple[str, int, str]]:
        if cfg.get("equipment_profile") == "basic":
            return []
        extras = super().extra_boxes(cfg, known, new)
        if "inspect" in cfg["cameras"]:
            for p in known:
                size = ws.product_size(cfg, p)
                if not (size[0] == size[1] == size[2]) and barcode_scale(size[1], size[2]) is not None:
                    extras.append((f"ref{p}e", p, "front"))  # 끝면 바코드가 있는 정상 등록 사진용
        return extras

    def teleport_pose(self, name: str, xyz, rot: np.ndarray) -> None:
        """박스를 지정한 위치(mm)와 회전 행렬로 옮기고 속도를 0으로 만든다."""
        q = list(map(float, matrix_to_wxyz(rot)))
        self.bodies[name].set_world_poses(positions=[list(np.asarray(xyz, float) / 1000)], orientations=[q])
        self.bodies[name].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    @contextlib.contextmanager
    def clear_pile_for_reference_photos(self):
        """등록 사진 촬영 중 더미를 셀 밖에 두고, 끝나면 쌓인 자세 그대로 복원한다."""
        poses = {name: self.box(name) for name in self.meta if name.startswith("pile")}
        gravities = {name: self.bodies[name].get_enabled_gravities().numpy().item() for name in poses}
        try:
            for name, box in poses.items():
                self.bodies[name].set_enabled_gravities(False)
                # 눈에 띄지 않고 팔과도 닿지 않도록 상판 아래 셀 밖으로 옮긴다.
                self.teleport_pose(name, box.center + np.array([2000.0, 0.0, -1000.0]), box.rot)
            yield
        finally:
            # 중간에 물리를 진행하지 않고 위층까지 한꺼번에 되돌린다.
            for name, box in poses.items():
                self.teleport_pose(name, box.center, box.rot)
                self.bodies[name].set_enabled_gravities(gravities[name])
            self.wait(1.0)

    def tick(self) -> None:
        super().tick()
        self.ticks = getattr(self, "ticks", 0) + 1  # 시뮬레이션 시간 (60틱이 1초)
        for job in list(getattr(self, "movies", ())) + list(getattr(self, "jobs", ())):
            job.on_tick()

    def put_away(self, name: str) -> None:
        n = self.done_count
        x = 300 + 70 * (n % 6)
        self.teleport(name, (x, 330 + 60 * (n // 6), resting_z(self.cfg, x, self.meta[name]["size"][2])), math.pi / 2)  # 책상 끝(x 720) 안에 여섯 개씩
        self.done_count += 1

    def pile(self) -> list[Box]:
        """벨트 위의 박스 (더미에서 온 것만)."""
        belt = input_area(self.cfg)
        out = []
        for name in self.meta:
            if not name.startswith("pile"):
                continue
            b = self.box(name)
            if abs(b.center[0] - belt["center_x"]) < belt["length"] / 2 + 10 and abs(b.center[1]) < belt["width"] / 2 + 10 \
                    and b.center[2] < self.z0 + 200:
                out.append(b)
        return out

    def camera_model(self, cam: str) -> dict:
        """eye와 target을 적은 카메라 (높이는 벨트 윗면 기준). workcell_scene.line_cameras와 같은 식.
        팔에 단 카메라는 지금 관절값으로 gripper_link 자세를 계산해 옮긴다."""
        c = self.cfg["cameras"][cam]
        if "mount" in c:
            arm = self.arms[c["mount"]]
            g = arm.kin.links(arm.joints()[:-1])["gripper_link"]
            eye_l, target_l = np.array(c["eye"], float), np.array(c["target"], float)
            look = g[:3, :3] @ ((target_l - eye_l) / np.linalg.norm(target_l - eye_l))
            return {"eye": g[:3, :3] @ eye_l + g[:3, 3], "look": look, "up": g[:3, :3] @ np.array(c["up"], float),
                    "hfov": c["hfov"], "res": c["resolution"]}
        eye = np.array(c["eye"], float) + [0, 0, self.z0]
        target = np.array(c["target"], float) + [0, 0, self.z0]
        look = (target - eye) / np.linalg.norm(target - eye)
        return {"eye": eye, "look": look, "up": np.asarray(c.get("up", (0, 0, 1)), float), "hfov": c["hfov"], "res": c["resolution"]}

    def settle_box(self, name: str) -> None:
        """PhysX에서 잠든 박스에 아래쪽 1mm/s 속도를 주어 깨운다."""
        self.bodies[name].set_velocities(np.array([[0.0, 0.0, -1e-3]]), np.zeros((1, 3)))

    def add_fixed_camera(self, name: str, eye, target, hfov: float, resolution, *, up) -> None:
        cam_path = self.scene.camera(name, eye, target, hfov, resolution, up=up)
        self.cams[name] = (cam_path, resolution)

    def belt_slope(self) -> dict:
        return self.scene.slope
