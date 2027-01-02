"""OmniScan-Flow 작업 셀 배치 확인용 장면 (Isaac Sim 6.2).

실행 (Windows):  C:\\isaacsim\\python.bat sim_isaac\\workcell_scene.py --headless --capture
실행 (Ubuntu) :  ~/isaacsim/python.sh sim_isaac/workcell_scene.py

옵션
  --headless   창 없이 실행
  --capture    카메라 4대와 전체 모습을 sim_isaac/out 에 저장
  --xray       박스 겉면 대신 테두리만 그려 속 물건을 보이게 함
  --config F   배치 설정 파일 (기본 workcell.yaml). workcell_line.yaml은 두 팔을 벨트를 따라 세운 일렬 배치다
옵션 없이 실행하면 창이 열리고, 창을 닫을 때까지 시뮬레이션이 돈다.
속 물건의 종류, 무게, 고정 여부는 workcell.yaml의 content에서 정한다.
밀기·뒤집기 시험은 box_motion_test.py에 있다.

로봇팔은 공식 SO-101 모델이다. 모델이 있는 폴더를 환경 변수 SO101_DIR로 알려 주거나 sim/setup_assets.py로 받아 둔다.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--capture", action="store_true")
parser.add_argument("--xray", action="store_true")
parser.add_argument("--config", default="workcell.yaml")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

# Omniverse 모듈은 SimulationApp을 만든 뒤에만 불러올 수 있다
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.experimental.prims import RigidPrim
from PIL import Image
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_stands import stand_blocks
from arms import add_arm, ensure_usd
from config import HERE, OUT, box_size, load_config, product_size
from incline import belt_center, desk_z, flip_edge_y, geometry, side_guides, side_rails, table_z, tray_walls, tray_z
from box_model import Content, box_mass_properties, box_mesh, content_inertia, make_atlas, sample_content
from so101 import GRIP_DEPTH, So101, collision_boxes, finger_spec, wrist_camera_mount

PHYSICS_HZ = 480  # 240보다 박스 안에서 속 물건이 떨리는 폭이 대체로 작았다
SETTLE_STEPS = 120
COLLIDER_GRID = (8, 4)  # 박스 충돌 모양을 길이, 폭 방향으로 나누는 칸 수 (80mm 박스 기준. 길이가 다르면 칸이 약 10mm가 되게 나눈다)


def mm(*v: float) -> tuple[float, ...]:
    return tuple(x / 1000.0 for x in v)



class Scene:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.z0 = cfg["plane_height"]
        stage_utils.create_new_stage()
        self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        physics = UsdPhysics.Scene.Define(self.stage, "/World/Physics")
        self.slope = geometry(cfg["belt"], self.z0)
        if self.slope["downhill_deg"]:
            physics.CreateGravityDirectionAttr(Gf.Vec3f(*self.slope["gravity"]))
            physics.CreateGravityMagnitudeAttr(9.81)
        px = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
        px.CreateTimeStepsPerSecondAttr(PHYSICS_HZ)
        # 얇은 벽을 뚫고 나가지 않게 하는 CCD는 CPU 물리에서만 동작한다
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("MBP")
        px.CreateEnableCCDAttr(True)
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Dome")
        dome.CreateIntensityAttr(450)
        key = UsdLux.DistantLight.Define(self.stage, "/World/Key")
        key.CreateIntensityAttr(900)
        key.CreateAngleAttr(4)
        UsdGeom.XformCommonAPI(key).SetRotate((35, 20, 0))
        b, c = cfg["box"], cfg["content"]
        self.friction = self._physics_material("surface", b["friction_static"], b["friction_dynamic"], 0.0)
        self.content_friction = self._physics_material("content", c["friction"], c["friction"], c["restitution"])
        # 손가락 패드가 무엇에 닿든 패드의 마찰계수를 쓴다 (기본은 두 재질의 평균)
        self.pad_friction = self._physics_material("pad", cfg["grasp"]["pad_friction"], cfg["grasp"]["pad_friction"], 0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(self.pad_friction.GetPrim()).CreateFrictionCombineModeAttr("max")

    def _physics_material(self, name: str, static: float, dynamic: float, restitution: float) -> UsdShade.Material:
        mat = UsdShade.Material.Define(self.stage, f"/World/Materials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(restitution)
        return mat

    def _bind_friction(self, prim, material: UsdShade.Material | None = None) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material or self.friction, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    def block(self, path: str, center_mm, size_mm, color, yaw: float = 0.0, collide: bool = True):
        cube = UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        api = UsdGeom.XformCommonAPI(cube)
        api.SetTranslate(mm(*center_mm))
        api.SetRotate((0, 0, yaw))
        api.SetScale(mm(*size_mm))
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            self._bind_friction(cube.GetPrim())
        return cube

    def cylinder(self, path: str, center_mm, radius: float, height: float, color, collide: bool = True):
        c = UsdGeom.Cylinder.Define(self.stage, path)
        c.CreateRadiusAttr(radius / 1000)
        c.CreateHeightAttr(height / 1000)
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdGeom.XformCommonAPI(c).SetTranslate(mm(*center_mm))
        if collide:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            self._bind_friction(c.GetPrim())

    def box(self, path: str, product: int, center_mm, yaw: float, barcode: str, content: Content | None,
            loose: bool = False, xray: bool = False, size=None, damage: str | None = None,
            damage_face: str | None = None, *, pitch: float = 0.0) -> str:
        """박스 하나. loose면 속이 빈 껍데기와 속 물건을 따로 만들어 속에서 실제로 움직이게 한다.
        size를 주면 설정의 박스 크기 대신 쓰고, 빈 박스 무게는 겉넓이에 비례해 바꾼다.
        damage를 주면 damage_face에 겉면 파손(찢김, 눌림, 얼룩)을 그린다. 모양은 그대로다 (겉면만)."""
        if loose and pitch:
            raise ValueError("기울어진 초기 박스는 고정 내용물로 시험합니다.")
        b = self.cfg["box"]
        size = list(size or b["size"])
        shell = b["shell_mass"] * surface_area(size) / surface_area(b["size"])
        root = UsdGeom.Xform.Define(self.stage, path)
        api = UsdGeom.XformCommonAPI(root)
        api.SetTranslate(mm(*center_mm))
        api.SetRotate((0, pitch, yaw))
        if xray:
            self._box_edges(path, size)
        else:
            self._box_surface(path, product, barcode, size, damage, damage_face)

        if loose and content:
            self._shell_colliders(path, size)
            self._rigid_body(root.GetPrim(), box_mass_properties(size, b["wall"], shell, None))
            self._loose_content(f"{path}_content", content, center_mm, yaw)
        else:
            self._solid_colliders(path, size)
            self._rigid_body(root.GetPrim(), box_mass_properties(size, b["wall"], shell, content))
            if content and xray:
                self._content_shape(f"{path}/content", content, content.offset_mm)
        return path

    def _rigid_body(self, prim, p) -> None:
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(p.mass_kg)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, p.com_m)))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, p.inertia_kgm2)))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, p.axes_wxyz)))
        self._contact_solver(prim)

    def _contact_solver(self, prim) -> None:
        # 가벼운 껍데기 안에 무거운 물건이 든 조합이라 반복 계산을 늘린다
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSolverPositionIterationCountAttr(32)
        body.CreateSolverVelocityIterationCountAttr(8)
        body.CreateEnableCCDAttr(True)

    def _content_shape(self, path: str, content: Content, center_mm, yaw: float = 0.0):
        if content.shape == "ball":
            geom = UsdGeom.Sphere.Define(self.stage, path)
            geom.CreateRadiusAttr(content.size_mm[0] / 2000)
        else:
            geom = UsdGeom.Cube.Define(self.stage, path)
            geom.CreateSizeAttr(1.0)
        api = UsdGeom.XformCommonAPI(geom)
        api.SetTranslate(mm(*center_mm))
        api.SetRotate((0, 0, yaw))
        if content.shape == "box":
            api.SetScale(mm(*content.size_mm))
        geom.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.45, 0.85)])
        return geom

    def _loose_content(self, path: str, content: Content, box_center_mm, yaw: float) -> None:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ox, oy, oz = content.offset_mm
        world = (box_center_mm[0] + c * ox - s * oy, box_center_mm[1] + s * ox + c * oy, box_center_mm[2] + oz)
        prim = self._content_shape(path, content, world, yaw).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        self._bind_friction(prim, self.content_friction)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(content.mass_g / 1000)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, np.diag(content_inertia(content)))))
        self._contact_solver(prim)
        if content.shape == "ball":
            PhysxSchema.PhysxRigidBodyAPI(prim).CreateAngularDampingAttr(self.cfg["content"]["ball_damping"])

    def _box_surface(self, path: str, product: int, barcode: str, size, damage: str | None = None, damage_face: str | None = None) -> None:
        atlas, uv = make_atlas(product, size, barcode, damage, damage_face)
        hurt = f"_{damage}_{damage_face}" if damage else ""
        tex = OUT / "textures" / f"product{product}_{barcode}_{size[0]:.0f}x{size[1]:.0f}x{size[2]:.0f}{hurt}.png"
        tex.parent.mkdir(parents=True, exist_ok=True)
        # 같은 PNG면 덮어쓰지 않는다. 병렬 실행(--jobs 3)에서 os.replace로 기존 텍스처를 갈아치우면
        # 다른 Isaac Sim 프로세스의 Hydra가 텍스처를 다시 불러오는 사이 박스 면이 까맣게 찍힌다 (seed 7 pile2)
        buf = io.BytesIO()
        atlas.save(buf, format="PNG")
        data = buf.getvalue()
        if not tex.exists() or tex.read_bytes() != data:
            tmp = tex.with_name(f"{tex.stem}.{os.getpid()}.tmp.png")
            tmp.write_bytes(data)
            try:
                os.link(tmp, tex)
            except FileExistsError:
                if tex.read_bytes() != data:
                    os.replace(tmp, tex)
            finally:
                tmp.unlink(missing_ok=True)
        pts, sts = box_mesh(size, uv)
        mesh = UsdGeom.Mesh.Define(self.stage, f"{path}/visual")
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(list(range(24)))
        mesh.CreateSubdivisionSchemeAttr("none")
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(*s) for s in sts])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._print_material(tex))

    def _box_edges(self, path: str, size) -> None:
        half = np.asarray(size, float) / 2000
        pts = []
        for axis in range(3):
            for a in (-1, 1):
                for b in (-1, 1):
                    for end in (-1, 1):
                        corner = np.array([a, b], float)
                        pts.append(Gf.Vec3f(*map(float, np.insert(corner, axis, end) * half)))
        curve = UsdGeom.BasisCurves.Define(self.stage, f"{path}/edges")
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([2] * 12)
        curve.CreatePointsAttr(pts)
        curve.CreateWidthsAttr([0.0015])
        curve.SetWidthsInterpolation("constant")
        curve.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.1, 0.1)])

    def _collider(self, path: str, center_mm, size_mm) -> None:
        col = UsdGeom.Cube.Define(self.stage, path)
        col.CreateSizeAttr(1.0)
        col.CreatePurposeAttr("guide")  # 화면에는 보이지 않게
        api = UsdGeom.XformCommonAPI(col)
        api.SetTranslate(mm(*center_mm))
        api.SetScale(mm(*size_mm))
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        self._bind_friction(col.GetPrim())

    def _tiles(self, path: str, name: str, z_mm: float, thickness: float, size) -> None:
        """충돌 모양을 여러 칸의 직육면체로 나눈다.

        PhysX는 접촉면 하나의 마찰을 뭉뚱그려 계산한다. 직육면체 하나로 두면 속 물건이 쏠려도
        밀 때 박스가 돌지 않아서, 칸마다 자기가 받는 무게만큼 마찰을 받게 한다.
        """
        length, width, _ = size
        nx, ny = max(2, round(COLLIDER_GRID[0] * length / 80)), COLLIDER_GRID[1]
        for i in range(nx):
            for j in range(ny):
                center = (length * ((i + 0.5) / nx - 0.5), width * ((j + 0.5) / ny - 0.5), z_mm)
                self._collider(f"{path}/{name}_{i}_{j}", center, (length / nx, width / ny, thickness))

    def _solid_colliders(self, path: str, size) -> None:
        self._tiles(path, "collider", 0.0, size[2], size)

    def _shell_colliders(self, path: str, size) -> None:
        """속이 빈 껍데기. 위아래 면은 칸으로 나누고 옆면 넷은 한 장씩 둔다."""
        (length, width, height), wall = size, self.cfg["box"]["wall"]
        z = (height - wall) / 2
        self._tiles(path, "bottom", -z, wall, size)
        self._tiles(path, "top", z, wall, size)
        for k, sign in enumerate((-1, 1)):
            self._collider(f"{path}/end{k}", (sign * (length - wall) / 2, 0, 0), (wall, width, height - 2 * wall))
            self._collider(f"{path}/side{k}", (0, sign * (width - wall) / 2, 0), (length - 2 * wall, wall, height - 2 * wall))

    def _print_material(self, tex: Path) -> UsdShade.Material:
        path = f"/World/Materials/{tex.stem}"
        if self.stage.GetPrimAtPath(path):
            return UsdShade.Material(self.stage.GetPrimAtPath(path))
        mat = UsdShade.Material.Define(self.stage, path)
        surf = UsdShade.Shader.Define(self.stage, f"{path}/surface")
        surf.CreateIdAttr("UsdPreviewSurface")
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)  # 무광 라벨
        img = UsdShade.Shader.Define(self.stage, f"{path}/texture")
        img.CreateIdAttr("UsdUVTexture")
        img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex.as_posix())
        img.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        reader = UsdShade.Shader.Define(self.stage, f"{path}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        img.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            img.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        return mat

    def camera(self, name: str, eye_mm, target_mm, hfov: float, res, up=(0, 0, 1), parent: str = "/World/Cameras",
               clip_near: float = 0.01) -> str:
        """eye와 target은 parent 좌표 (mm). parent가 팔의 링크면 카메라가 그 링크를 따라 움직인다."""
        path = f"{parent}/{name}"
        cam = UsdGeom.Camera.Define(self.stage, path)
        aperture = 20.955
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(aperture * res[1] / res[0])
        cam.CreateFocalLengthAttr(aperture / (2 * math.tan(math.radians(hfov / 2))))
        cam.CreateClippingRangeAttr(Gf.Vec2f(float(clip_near), 20))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*mm(*eye_mm)), Gf.Vec3d(*mm(*target_mm)), Gf.Vec3d(*up))
        UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())
        return path


def surface_area(size) -> float:
    x, y, z = size
    return 2 * (x * y + x * z + y * z)


def build_workcell(cfg: dict) -> tuple[Scene, dict[str, tuple[str, list]], list[str]]:
    if "intrinsics" in cfg["cameras"]["top"]:
        raise ValueError("실측 상부 카메라 intrinsics는 RGB-D 재생에서 사용하세요.")
    trim, thickness = finger_spec(cfg)
    arm_usd = {name: ensure_usd(OUT, name, trim=trim, thickness=thickness) for name in ("arm1", "arm2")}  # 변환기가 장면을 바꾸므로 먼저 끝낸다
    s = Scene(cfg)
    z0, box_h = cfg["plane_height"], cfg["box"]["size"][2]
    gray, dark, blue = (0.75, 0.75, 0.73), (0.12, 0.12, 0.13), (0.25, 0.4, 0.6)
    angle = s.slope["downhill_deg"]
    desk_x = 120
    desk = s.block("/World/Desk", (desk_x, 0, -10), (1200, 900, 20), gray)
    if angle:
        api = UsdGeom.XformCommonAPI(desk)
        api.SetRotate((0, -angle, 0))
        gx, _, gz = s.slope["gravity"]
        api.SetTranslate(mm(desk_x + 10 * gx, 0, desk_z(cfg, desk_x) + 10 * gz))

    if cfg.get("tray"):
        tw, td = cfg["tray"]["size"]
        wh, wt = cfg["tray"]["wall_height"], cfg["tray"]["wall_thickness"]
        s.block("/World/Tray/floor", (0, 0, z0 / 2), (tw + 2 * wt, td + 2 * wt, z0), (0.88, 0.88, 0.86))
        for i, (x, y, sx, sy) in enumerate(
            [(0, td / 2 + wt / 2, tw + 2 * wt, wt), (0, -td / 2 - wt / 2, tw + 2 * wt, wt),
             (tw / 2 + wt / 2, 0, wt, td), (-tw / 2 - wt / 2, 0, wt, td)]
        ):
            s.block(f"/World/Tray/wall{i}", (x, y, z0 + wh / 2), (sx, sy, wh), blue)

    belt = cfg["belt"]
    belt_x = belt_center(belt)
    belt_thickness = s.slope["thickness_mm"]
    cube = s.block("/World/Belt", (belt_x, 0, z0 - belt_thickness / 2), (belt["length"], belt["width"], belt_thickness), dark)
    if length := cfg.get("feed_stage_mm"):
        upstream_x = belt_x - belt["length"] / 2
        s.block("/World/FeedStage", (upstream_x - length / 2, 0, z0 - 10),
                (length, belt["width"], 20), gray)
    if "friction_scale" in belt:
        scale = float(belt["friction_scale"])
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("belt.friction_scale은 유한한 0 이상의 값이어야 한다")
        b = cfg["box"]
        mat = s._physics_material("belt", b["friction_static"] * scale, b["friction_dynamic"] * scale, 0.0)
        s._bind_friction(cube.GetPrim(), mat)
    rb = UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    rb.CreateKinematicEnabledAttr(True)
    vel = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(cube.GetPrim())
    vel.CreateSurfaceVelocityEnabledAttr(False)  # 배치 확인에서는 벨트를 멈춰 둔다
    vel.CreateSurfaceVelocityLocalSpaceAttr(False)
    vel.CreateSurfaceVelocityAttr(Gf.Vec3f(belt["speed"] / 1000, 0, 0))
    for i, (center, size) in enumerate(side_rails(belt, z0)):  # 고무면 옆 강재 턱과 옆 가이드 (설정에 있을 때만)
        s.block(f"/World/BeltRail{i}", center, size, (0.6, 0.61, 0.62))
    for i, (center, size) in enumerate(side_guides(belt, z0)):
        s.block(f"/World/BeltGuide{i}", center, size, (0.43, 0.51, 0.59))
    iso = cfg["isolation"]
    for tray in iso["trays"]:
        floor = tray_z(cfg)
        s.block(f"/World/Isolation/{tray['name']}", (*tray["xy"], floor / 2), (*iso["size"], floor), (0.8, 0.55, 0.5))
        for i, (center, size) in enumerate(tray_walls(cfg, tray["xy"])):
            s.block(f"/World/Isolation/{tray['name']}_wall{i}", center, size, (0.8, 0.55, 0.5))

    links = {}
    for name, usd in arm_usd.items():
        arm = So101(cfg[name]["axis_xy"], cfg[name]["facing"], z0 + cfg["arm_riser"], finger_trim=trim)
        path = f"/World/Riser/{name}"
        blocks = stand_blocks(cfg, name, arm.base)
        for i, block in enumerate(blocks):
            s.block(path if cfg.get("arm_stands") is None else f"{path}/Block{i}", block.center, block.size, gray)
        links[name] = add_arm(s.stage, usd, f"/World/{name}", arm, s.friction, s.pad_friction, cfg[name]["park_pan"],
                              cfg[name].get("pusher"), cfg["grasp"].get("jaw_wedge"), trim=trim, thickness=thickness)
        # 계획기에 쓰는 손가락 치수와 실제 USD 충돌체가 같은지 장면 생성 시 확인한다.
        for part, _, size, _ in collision_boxes(*finger_spec(cfg))["gripper_link"]:
            path = f"{links[name]['gripper_link']}/col_{part}"
            scale = s.stage.GetPrimAtPath(path).GetAttribute("xformOp:scale").Get()
            if scale is None or not np.allclose(np.asarray(scale) * 1000, size, atol=1e-4):
                raise ValueError(f"{path} 충돌체 치수와 손가락 설정 불일치")
    if cfg.get("flip_plate"):  # 뒤집기 받침: 벨트와 같은 높이의 고정 판
        fp = cfg["flip_plate"]
        s.block("/World/FlipPlate", (*fp["center_xy"], z0 / 2), (*fp["size"], z0), (0.55, 0.57, 0.6))
        if fp.get("incline"):  # 그 위에 얹은 경사판: flip_edge_y까지는 벨트와 같은 높이로 평평하고, 거기서 먼 쪽으로 갈수록 높다
            beta = math.radians(fp["incline"])
            edge, far = flip_edge_y(cfg), fp["center_xy"][1] - fp["size"][1] / 2
            run, thick = edge - far, 10.0
            normal = np.array([0.0, math.sin(beta), math.cos(beta)])
            top_mid = np.array([fp["center_xy"][0], (edge + far) / 2, z0 + run / 2 * math.tan(beta)])
            slope = s.block("/World/FlipPlateSlope", tuple(top_mid - normal * thick / 2), (fp["size"][0], run / math.cos(beta), thick),
                            (0.55, 0.57, 0.6))
            UsdGeom.XformCommonAPI(slope).SetRotate((-fp["incline"], 0, 0))

    if tt := cfg.get("turntable"):
        tx, ty = tt["center_xy"]
        stand, top = tt["diameter"] + 10, table_z(cfg)
        s.block("/World/TurntableStand", (tx, ty, top / 2 - tt["height"] / 2), (stand, stand, top - tt["height"]), gray)
        s.cylinder("/World/Turntable", (tx, ty, top - tt["height"] / 2), tt["diameter"] / 2, tt["height"], tuple(tt.get("color", (0.95, 0.95, 0.95))))

    motion = cfg["content"]["motion"]
    if motion not in ("fixed", "loose"):
        raise ValueError(f"content.motion은 fixed 또는 loose여야 한다: {motion}")
    rng = np.random.default_rng(cfg["content"]["seed"])
    sb, tb = cfg.get("slot_box"), cfg.get("table_box")
    sx, sy = cfg["scan_slot_xy"]
    px, py = cfg.get("pile_zone_xy", (0, 0))  # 더미 배치의 기준점. 트레이 배치에서는 트레이 중심
    z_rest = z0 + box_h / 2 + 1
    placed = []
    for i, b in enumerate(cfg["pile"]):
        length, _, height = box_size(cfg, b)
        pitch = math.radians(b.get("pitch_deg", 0.0))
        # z는 기울인 박스의 가장 낮은 점을 기준으로 한다.
        half_z = (abs(length * math.sin(pitch)) + abs(height * math.cos(pitch))) / 2
        center_z = z0 + b["z"] + half_z + 1 if "z" in b else z_rest + b["layer"] * box_h
        placed.append((f"pile{i}", b, (b["xy"][0] + px, b["xy"][1] + py, center_z)))
    if sb:
        placed.append(("slot", sb, (sx, sy, z_rest)))
    if tb:
        placed.append(("table", tb, (*cfg["turntable"]["center_xy"], z_rest + table_z(cfg) - z0)))
    boxes = []
    for name, b, center in placed:
        size = box_size(cfg, b)
        content = sample_content(rng, dict(cfg["box"], size=size), cfg["content"])
        boxes.append(s.box(f"/World/Boxes/{name}", b["product"], center, b["yaw"], b["barcode"], content, motion == "loose", args.xray, size,
                           b.get("damage"), b.get("damage_face"), pitch=b.get("pitch_deg", 0.0)))
        shape = "공" if content.shape == "ball" else "네모"
        size = "x".join(f"{v:.0f}" for v in content.size_mm[: 1 if content.shape == "ball" else 3])
        print(f"[내용물] {name}: {shape} {size}mm {content.mass_g:.0f}g ({motion})", flush=True)

    c = cfg["cameras"]
    if "eye" in c["top"]:
        return s, line_cameras(s, cfg, links), boxes
    cams = {}
    top, side, scan, ins = c["top"], c["side"], c["scan"], c["inspect"]
    cams["top"] = (s.camera("top", (0, 0, z0 + top["distance"]), (0, 0, z0), top["hfov"], top["resolution"], (0, 1, 0)), top["resolution"])
    e = math.radians(side["elevation"])
    cams["side"] = (
        s.camera("side", (-side["distance"] * math.cos(e), 0, z0 + side["distance"] * math.sin(e)), (0, 0, z0), side["hfov"], side["resolution"]),
        side["resolution"],
    )
    e = math.radians(scan["elevation"])
    face = z0 + box_h  # 박스 윗면
    cams["scan"] = (
        s.camera("scan", (sx + scan["distance"] * math.cos(e), sy, face + scan["distance"] * math.sin(e)), (sx, sy, face), scan["hfov"], scan["resolution"]),
        scan["resolution"],
    )
    e = math.radians(ins["elevation"])
    mid = z0 + box_h / 2
    cams["inspect"] = (
        s.camera("inspect", (tx - ins["distance"] * math.cos(e), ty, mid + ins["distance"] * math.sin(e)), (tx, ty, mid), ins["hfov"], ins["resolution"]),
        ins["resolution"],
    )
    cams["overview"] = (s.camera("overview", (330, -820, 700), (110, 0, 40), 50, (1280, 720)), [1280, 720])
    return s, cams, boxes


def line_cameras(s: Scene, cfg: dict, links: dict) -> dict[str, tuple[str, list]]:
    """eye와 target을 직접 적은 카메라. 거치대(기둥과 팔)와 카메라 몸체도 그린다. 높이는 벨트 윗면 기준.
    mount가 있는 카메라는 그 팔의 gripper_link에 붙이고 eye와 target을 링크 좌표로 읽는다."""
    z0 = cfg["plane_height"]
    cams = {}
    for name, c in cfg["cameras"].items():
        if name == "top":
            c = c | cfg.get("test_top_mount", {})
        if "mount" in c:
            link = links[c["mount"]]["gripper_link"]
            cams[name] = (s.camera(name, c["eye"], c["target"], c["hfov"], c["resolution"], tuple(c["up"]), parent=link), c["resolution"])
            wrist_body(s, link, np.array(c["eye"], float), np.array(c["target"], float))
            continue
        eye = np.array(c["eye"], float) + [0, 0, z0]
        target = np.array(c["target"], float) + [0, 0, z0]
        cams[name] = (
            s.camera(
                name, eye, target, c["hfov"], c["resolution"], tuple(c.get("up", (0, 0, 1))),
                clip_near=float(c.get("clip_near", 0.01)),
            ),
            c["resolution"],
        )
        if "mount_xy" in c:
            camera_mount(s, name, eye, (target - eye) / np.linalg.norm(target - eye), c["mount_xy"])
        elif "plate_size" in c:
            inspect_stand(s, name, eye, c, z0)
    v = cfg["view"]
    eye, target = np.array(v["eye"], float) + [0, 0, z0], np.array(v["target"], float) + [0, 0, z0]
    cams["overview"] = (s.camera("overview", eye, target, 50, (1280, 720)), [1280, 720])
    if s.slope["downhill_deg"]:
        up = tuple(-v for v in s.slope["gravity"])
        x = belt_center(cfg["belt"])
        cams["belt_side"] = (s.camera("belt_side", (x, -900, z0), (x, 0, z0), 34, (1280, 480), up), [1280, 480])
    if cfg.get("advance_for_room"):
        x, y = cfg["pile_zone_xy"]
        res = (960, 640)
        cams["pile_side"] = (s.camera("pile_side", (x - 110, y - 390, z0 + 135),
                                      (x, y, z0 + 45), 39, res), res)
    for name, m in cfg.get("movie_views", {}).items():
        eye, target = np.array(m["eye"], float) + [0, 0, z0], np.array(m["target"], float) + [0, 0, z0]
        cams[f"movie_{name}"] = (s.camera(f"movie_{name}", eye, target, m["hfov"], (1280, 720)), [1280, 720])
    return cams


def _no_shadow(prim) -> None:
    """직사광 그림자가 박스 면에 걸려 파손 검사를 오판하게 만들지 않도록 그림자를 끈다 (팔과 같은 확산 조명 가정)."""
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


def wrist_body(s: Scene, link: str, eye: np.ndarray, target: np.ndarray) -> None:
    """손목 카메라 모듈과 받침을 그린다 (화면에만 보임, 링크 좌표 mm). 렌즈가 몸체 앞면에 오게 뒤로 뺀다.
    받침은 SO-101 공식 부품 메시를 쓰고, 모델 폴더에 없으면 판으로 대신한다."""
    look = (target - eye) / np.linalg.norm(target - eye)
    body = eye - look * 9
    tilt = math.degrees(math.atan2(look[1], -look[2]))  # 링크 x축 둘레로 기운 각
    cube = s.block(f"{link}/wrist_cam_body", body, (32, 32, 16), (0.08, 0.08, 0.09), collide=False)
    UsdGeom.XformCommonAPI(cube).SetRotate((tilt, 0, 0))
    _no_shadow(cube.GetPrim())
    mount = wrist_camera_mount()
    if mount is None:
        br = s.block(f"{link}/wrist_cam_bracket", (body[0], (body[1] + 22) / 2, body[2] - 10), (24, max(4.0, body[1] - 22), 4),
                     (0.95, 0.35, 0.1), collide=False)
        _no_shadow(br.GetPrim())
        return
    mesh = UsdGeom.Mesh.Define(s.stage, f"{link}/wrist_cam_mount")
    pts = mount.reshape(-1, 3) / 1000
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in pts])
    mesh.CreateFaceVertexCountsAttr([3] * len(mount))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(pts))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.35, 0.1)])
    _no_shadow(mesh.GetPrim())


def camera_mount(s: Scene, name: str, eye: np.ndarray, look: np.ndarray, mount_xy) -> None:
    """화면에만 보이는 거치대. 책상에서 올라온 20mm 각 프로파일 기둥과, 기둥 꼭대기에서 카메라까지 뻗은 팔."""
    alu, black = (0.72, 0.73, 0.75), (0.08, 0.08, 0.09)
    size = (165, 40, 30) if name == "top" else (32, 32, 28)  # Astra S는 가로로 긴 몸체
    body = eye - look * (size[2] / 2 + 12)  # 렌즈가 몸체 앞면에 오게, 카메라가 몸체 안에 갇히지 않게 뒤로 뺀다
    yaw = 0.0 if name == "top" else math.degrees(math.atan2(look[1], look[0])) + 90
    _no_shadow(s.block(f"/World/Mounts/{name}_body", body, size, black, yaw=yaw, collide=False).GetPrim())
    mx, my = mount_xy
    top = body[2] + 25
    _no_shadow(s.block(f"/World/Mounts/{name}_post", (mx, my, top / 2), (20, 20, top), alu, collide=False).GetPrim())
    reach = np.array([body[0] - mx, body[1] - my])
    length = float(np.linalg.norm(reach))
    if length > 1:
        mid = (mx + reach[0] / 2, my + reach[1] / 2, top - 10)
        _no_shadow(s.block(f"/World/Mounts/{name}_arm", mid, (length + 20, 20, 20), alu,
                           yaw=math.degrees(math.atan2(reach[1], reach[0])), collide=False).GetPrim())


def inspect_stand(s: Scene, name: str, eye: np.ndarray, c: dict, z0: float) -> None:
    """위를 보는 고정 검사 카메라의 3D 프린팅 받침, 투명 아크릴 보호판, 상향 보조 조명."""
    px, py, pt = map(float, c["plate_size"])
    plate_top = z0 + float(c.get("plate_z", 0.0))
    wall, dark = 4.0, (0.2, 0.21, 0.23)
    # 카메라 몸체 (렌즈가 윗면 eye에 오도록 아래로)
    body = s.block(f"/World/Mounts/{name}_body", (eye[0], eye[1], max(8.0, eye[2] - 8.0)), (32, 32, 16), (0.08, 0.08, 0.09), collide=False)
    UsdGeom.PrimvarsAPI(body.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    # 3D 프린팅 속 빈 받침 (네 벽). 상향 조명에 모서리 그림자가 생기지 않게 그림자는 드리우지 않는다 (실물은 아크릴 테두리 링 조명)
    wh = max(4.0, plate_top - pt)
    for k, (dx, dy, sx, sy) in enumerate([
        (0, py / 2 - wall / 2, px, wall), (0, -py / 2 + wall / 2, px, wall),
        (px / 2 - wall / 2, 0, wall, py - 2 * wall), (-px / 2 + wall / 2, 0, wall, py - 2 * wall),
    ]):
        w = s.block(f"/World/Mounts/{name}_wall{k}", (eye[0] + dx, eye[1] + dy, wh / 2), (sx, sy, wh), dark, collide=True)
        UsdGeom.PrimvarsAPI(w.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    # 투명 아크릴 보호판 (저반사 코팅 광학 아크릴 가정: ior 1.0으로 아랫면 거울 반사로 카메라 몸체가 비치는 현상을 막는다)
    plate = s.block(f"/World/Mounts/{name}_acrylic", (eye[0], eye[1], plate_top - pt / 2), (px, py, pt), (0.85, 0.92, 1.0), collide=True)
    UsdGeom.PrimvarsAPI(plate.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    mat_path = f"/World/Materials/{name}_acrylic"
    mat = UsdShade.Material.Define(s.stage, mat_path)
    surf = UsdShade.Shader.Define(s.stage, f"{mat_path}/surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.15, 0.22, 0.3))
    surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.03)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.2)
    surf.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(mat)
    # 아래를 보는 바닥면·끝면을 고르게 비추는 상향 조명 (렌즈 뒤쪽에 두어 카메라 화면에 직접 비치지 않게)
    light = UsdLux.DiskLight.Define(s.stage, f"/World/Mounts/{name}_light")
    light.CreateRadiusAttr(0.08)
    light.CreateIntensityAttr(1500)
    UsdGeom.XformCommonAPI(light).SetTranslate(mm(eye[0], eye[1], eye[2] - 2.0))
    UsdGeom.XformCommonAPI(light).SetRotate((180, 0, 0))  # 기본 DiskLight는 -z를 향하므로 뒤집어 +z(위)를 비춘다


def print_reach(cfg: dict) -> None:
    """작업 위치에 박스를 수직으로 놓고 얼마나 들어 올릴 수 있는지 출력한다. 충돌은 보지 않는다."""
    pile = "트레이 중심" if cfg.get("tray") else "더미 자리"
    common = {pile: cfg.get("pile_zone_xy", (0, 0)), "스캔 슬롯": cfg["scan_slot_xy"], "턴테이블": cfg["turntable"]["center_xy"]}
    isolation = {f"격리 {t['name']}": t["xy"] for t in cfg["isolation"]["trays"]}
    _, width, height = cfg["box"]["size"]
    low = cfg["plane_height"] + height - cfg["grasp"]["depth"] + GRIP_DEPTH  # 바닥에 놓인 박스를 잡는 높이
    trim, _ = finger_spec(cfg)
    for name, targets in (("arm1", common if cfg.get("tray") else common | isolation), ("arm2", common | isolation)):
        arm = So101(cfg[name]["axis_xy"], cfg[name]["facing"], cfg["plane_height"] + cfg["arm_riser"], finger_trim=trim)
        for place, (x, y) in targets.items():
            lifts = [up for up in range(0, 200, 2)
                     if any(arm.solve_down((x, y, low + up), yaw, width) is not None for yaw in (0, math.pi / 2, math.pi, -math.pi / 2))]
            text = f"{lifts[0]}~{lifts[-1]}mm 들 수 있음" if lifts else "닿지 않음"
            print(f"[도달] {name} → {place}: {math.hypot(x - arm.axis[0], y - arm.axis[1]):.0f}mm, {text}", flush=True)


def step(n: int) -> None:
    for _ in range(n):
        simulation_app.update()


def capture(cams: dict[str, tuple[str, list]], out: Path = OUT) -> None:
    """VRAM을 아끼려고 카메라를 한 대씩 켜서 저장한다."""
    out.mkdir(parents=True, exist_ok=True)
    for name, (path, res) in cams.items():
        rp = rep.create.render_product(path, tuple(res))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(rp)
        depth = None
        if name == "top":
            depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            depth.attach(rp)
        rep.orchestrator.step(rt_subframes=32, delta_time=0.0)
        data = np.asarray(rgb.get_data())
        if data.size == 0:
            raise RuntimeError(f"{name} 카메라 영상이 비어 있다")
        Image.fromarray(data[..., :3]).save(out / f"{name}.png")
        if depth is not None:
            d = np.asarray(depth.get_data(), dtype=np.float32)  # m, 잡음 없는 이상적인 깊이
            np.save(out / "top_depth_m.npy", d)
            valid = d[np.isfinite(d)]
            lo, hi = np.percentile(valid, [0.5, 99.5])
            Image.fromarray((255 * (1 - np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1))).astype(np.uint8)).save(out / "top_depth.png")
            depth.detach()
        rgb.detach()
        rp.destroy()
        print(f"[저장] {name}.png {res[0]}x{res[1]}", flush=True)


def look_through(camera_path: str) -> None:
    """열린 창의 시점을 장면 카메라로 맞춘다. 창이 있을 때만 쓸 수 있다."""
    from omni.kit.viewport.utility import get_active_viewport

    get_active_viewport().camera_path = camera_path


def main() -> None:
    cfg = load_config(args.config)
    _, cams, boxes = build_workcell(cfg)
    print_reach(cfg)
    app_utils.play()
    step(SETTLE_STEPS)
    pos = np.asarray(RigidPrim(paths=boxes).get_world_poses()[0].numpy()) * 1000
    for path, p in zip(boxes, pos):
        print(f"[박스] {path.split('/')[-1]}: x{p[0]:.0f} y{p[1]:.0f} 바닥에서 중심 높이 {p[2] - cfg['plane_height']:.0f}mm", flush=True)
    if args.capture:
        capture(cams, OUT if args.config == "workcell.yaml" else OUT / Path(args.config).stem)
    if not args.headless:
        look_through(cams["overview"][0])
        while simulation_app.is_running():
            simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
