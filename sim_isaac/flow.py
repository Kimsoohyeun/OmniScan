"""Stage 1~3을 Isaac Sim에서 처음부터 끝까지 이어 보는 흐름 (창 없이 실행).

실행: python sim_isaac/flow.py            (트레이 배치, 약 15~30분. 일렬 배치는 flow_line.py)
      python sim_isaac/flow.py --boxes 1  (위에 얹힌 박스 하나만 처리하고 끝내기)
결과: sim_isaac/out/flow/ 에 사건 기록(log.jsonl), 카메라 영상, 자동 라벨, 학습 데이터(dataset/)

순서 (계획서 3장)
  Stage 1  트레이를 보고 집을 수 있는 박스가 있으면 Arm 2가 집고, 없으면 Arm 1이 밀고 다시 본다
  Stage 2  Arm 2가 든 채로 바닥면과 양 끝면을 검사 카메라에 보여 주며 바코드를 찾는다
  Core     스캔 슬롯에 놓고 스캔 카메라로 윗면 바코드와 외관을 본 뒤 판정한다. 정상이면 벨트로 내보낸다
  Stage 3  예외면 Arm 1이 턴테이블로 옮겨 12방향을 찍고, 자동 라벨을 만들고, 신상품이면 등록한다.
           바코드를 가린 같은 상품을 다시 넣어 외관만으로 알아보는지 본다. 끝나면 Arm 2가 유형별 트레이로 격리한다

가정 (실물과 다른 점)
  - 박스의 위치와 자세는 시뮬레이션 정답값을 쓴다. 인지 모델은 들어 있지 않다
  - 자동 라벨은 빈 턴테이블과의 차이로 만든다. Grounding DINO와 SAM 2는 쓰지 않았다 (모델을 받지 않음)
  - 외관 비교는 ImageNet으로 학습한 ResNet18의 특징을 쓴다. 계획서의 DINOv2가 아니다
  - DB에 있는 상품(0, 1, 2)의 정상 사진은 흐름을 시작하기 전에 스캔 슬롯에서 한 장씩 찍어 둔다
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

if "--headless" not in sys.argv:
    sys.argv.append("--headless")  # workcell_scene을 불러오는 순간 Isaac Sim이 켜진다
import workcell_scene as ws
import cv2
import numpy as np
import omni.replicator.core as rep
from arms import ArmDriver, Unreachable
from box_model import ean13, sample_content, wxyz_to_matrix
from cell_logic import WALL_MARGIN, Box, Gallery, Tray, _blocked, decide, face_frame, grasps, grip_depth, judge, project, rect, show_pose
from config import load_config
from isaacsim.core.experimental.prims import RigidPrim
from pxr import Gf, PhysxSchema, UsdPhysics
from scan_test import flatten_top
from so101 import FIXED_GAP, GRIP_DEPTH, OPEN_GAP, collision_boxes, finger_spec, grip_offset, jaw_angle, pusher_tcp, rot_z

parser = argparse.ArgumentParser()
parser.add_argument("--boxes", type=int, default=99, help="이 개수만큼 집으면 멈춘다")
parser.add_argument("--no-record", action="store_true", help="학습 데이터를 저장하지 않는다")
parser.add_argument("--config", default="workcell.yaml", help="작업 셀 설정. 일렬 배치는 flow_line.py로 실행한다")
parser.add_argument("--out", default="", help="결과 폴더 (비우면 설정 이름으로 정한다)")
args, _ = parser.parse_known_args()

OUT = Path(args.out) if args.out else ws.OUT / ("flow" if args.config == "workcell.yaml" else "flow_" + Path(args.config).stem.removeprefix("workcell_"))
KNOWN = (0, 1, 2)  # DB에 등록된 상품 (설정에 products 표가 없을 때)
CLOSED = math.radians(-10)  # 그리퍼를 끝까지 닫는 목표. 토크 제한에 걸려 박스를 쥔 채 멈춘다
SHOW_HUB_XY = (-80.0, 40.0)  # Stage 2를 시작하고 마치는 자리 (트레이 위, 운반 높이). 검사 카메라 쪽 자세와 가깝다
LIFT_OK = 15.0  # 30mm 들었을 때 박스가 이만큼 따라 올라오면 집은 것으로 본다
CLEAR_ABOVE = 15.0  # 든 박스 아랫면과 그 아래 물건 사이 여유
MATCH_THRESHOLD = 0.7  # 외관 유사도가 이 값 이상이면 같은 상품으로 본다. 임시값: 같은 상품 0.86, 다른 상품 0.52 이하의 가운데쯤
RECORD_HZ = 5


def known_products(cfg: dict) -> tuple[int, ...]:
    """처음부터 DB에 있는 상품. 설정의 products 표에서 db가 참인 것, 표가 없으면 KNOWN."""
    table = cfg.get("products")
    return tuple(p for p, v in table.items() if v.get("db")) if table else KNOWN
TRAYS = {"new_product": "new_product", "barcode_damage": "barcode_damage", "item_damage": "item_damage", "hold": "new_product"}


class Log:
    def __init__(self) -> None:
        global OUT
        try:
            OUT.mkdir(parents=True)
        except FileExistsError:
            OUT = Path(tempfile.mkdtemp(prefix=OUT.name + "-", dir=OUT.parent))
            print(f"기존 결과를 보존하고 새 폴더에 저장합니다. {OUT}", flush=True)
        self.file = (OUT / "log.jsonl").open("w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, kind: str, text: str, **data) -> None:
        print(f"[{kind}] {text}", flush=True)
        row = {"kind": kind, "text": text, "wall_s": round(time.time() - self.t0, 1)} | data
        self.file.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + "\n")
        self.file.flush()


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return np.round(v, 2).tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return str(v)


log = Log()


class Cell:
    """장면, 팔 두 대, 카메라, 벨트, 턴테이블."""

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
        joint.CreateLocalPos0Attr(Gf.Vec3f(tx / 1000, ty / 1000, (self.z0 - self.cfg["turntable"]["height"] / 2) / 1000))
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


def arc_points(kin, start, end, step: float = 5.0) -> list[np.ndarray]:
    """팔 어깨 축을 중심으로 각도, 반지름, 높이를 고르게 바꾸며 가는 경로. 직선이 어깨 근처를 지나 닿지 않을 때 쓴다.
    어깨는 뒤로 돌지 못하므로(±110도) 더 멀어도 늘 팔 앞쪽으로 돈다."""
    axis = np.asarray(kin.axis, float)[:2]
    start, end = np.asarray(start, float), np.asarray(end, float)
    a0, a1 = (kin.facing + math.remainder(math.atan2(*(p[:2] - axis)[::-1]) - kin.facing, 2 * math.pi) for p in (start, end))
    r0, r1 = (float(np.linalg.norm(p[:2] - axis)) for p in (start, end))
    turn = a1 - a0
    length = math.hypot((r0 + r1) / 2 * abs(turn), r1 - r0, end[2] - start[2])
    n = max(1, math.ceil(length / step))
    out = []
    for i in range(1, n + 1):
        u = i / n
        a, r = a0 + turn * u, r0 + (r1 - r0) * u
        out.append(np.array([axis[0] + r * math.cos(a), axis[1] + r * math.sin(a), start[2] + (end[2] - start[2]) * u]))
    return out


# ---- 바코드와 외관 ----
DETECTOR = cv2.barcode.BarcodeDetector()


def valid_ean13(text: str) -> bool:
    return len(text) == 13 and text.isdigit() and \
        (10 - sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(text[:12])) % 10) % 10 == int(text[12])


def decode(images: list[np.ndarray]) -> str | None:
    """EAN-13만 받는다 (체크 숫자 확인). 막대가 좁으면 같은 영상을 EAN-8이나 UPC-A로 잘못 읽는 일이 있어
    (막대당 약 3px인 윗면에서 '00448000'으로 읽음) 그런 결과는 버리고 두 배로 키운 영상도 본다. 실물 스캐너도 받을 형식을 정해 둔다.
    막대가 픽셀 간격에 가까우면 렌더 영상의 막대가 픽셀과 겹쳐 무늬가 지므로 반으로 줄인(평균 낸) 영상도 본다 (턴테이블 카메라에서
    원본은 못 읽고 반으로 줄여 저장한 영상은 읽은 정육면체 옆면, seed 1)."""
    for im in images:
        for scale in (1, 2, 0.5):
            x = im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
            _, texts, kinds, _ = DETECTOR.detectAndDecodeWithType(cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
            for text, kind in zip(texts or (), kinds or ()):
                if kind == "EAN_13" and valid_ean13(text):
                    return text
    return None


def back_project(depth_m: np.ndarray, cam: dict) -> np.ndarray:
    """깊이 영상(카메라 면까지의 거리, m)을 작업 셀 좌표의 점 (H, W, 3) mm로 바꾼다. project와 같은 카메라 모델."""
    h, w = depth_m.shape[:2]
    eye, look = np.asarray(cam["eye"], float), np.asarray(cam["look"], float)
    right = np.cross(look, cam["up"])
    right /= np.linalg.norm(right)
    down = np.cross(look, right)
    focal = w / 2 / math.tan(math.radians(cam["hfov"] / 2))
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = look + ((u - w / 2) / focal)[..., None] * right + ((v - h / 2) / focal)[..., None] * down
    return eye + (np.nan_to_num(depth_m, posinf=0.0)[..., None] * 1000.0) * rays


def flatten_face(rgb: np.ndarray, cam: dict, center, u, v, size_uv, px_per_mm: int = 8) -> np.ndarray:
    """알고 있는 면의 자세로 카메라 영상의 그 면을 정면에서 본 모양으로 편다."""
    w, h = size_uv[0] / 2 + 6, size_uv[1] / 2 + 6  # 바코드 여백이 잘리지 않게 조금 넓게
    corners = np.array([center - u * w - v * h, center + u * w - v * h, center + u * w + v * h, center - u * w + v * h])
    src = project(cam["eye"], cam["look"], cam["up"], corners, cam["hfov"], cam["res"]).astype(np.float32)
    W, H = int(2 * w * px_per_mm), int(2 * h * px_per_mm)
    dst = np.float32([[0, H], [W, H], [W, 0], [0, 0]])  # v가 위쪽
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_CUBIC)


class Features:
    """외관 특징: 박스 영역만 잘라 낸 ResNet18 특징(ImageNet 가중치, 512차원)과 색 히스토그램(HSV 192칸)을 같은 무게로 잇는다.

    계획서의 DINOv2가 아니다 (받지 않음). ResNet18만 쓰면 줄무늬끼리 비슷하게 나와 상품 0과 3을 못 가렸다
    (같은 상품 0.86, 다른 상품 0.86~0.87). 색을 더하면 같은 상품 0.86~0.87, 다른 상품 0.52 이하로 벌어졌다.
    상품 4종의 시뮬레이션 영상에서 본 값이라, 실물 상품에서 같은 차이가 나는지는 확인하지 않았다.
    """

    def __init__(self) -> None:
        import torch
        import torchvision

        self.torch = torch
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        self.model = torchvision.models.resnet18(weights=weights).eval()
        self.model.fc = torch.nn.Identity()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            mask = np.ones(rgb.shape[:2], bool)
            ys, xs = np.nonzero(mask)
        box = rgb[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].copy()
        inside = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        box[~inside] = 128  # 박스가 아닌 곳은 회색으로 지운다
        im = cv2.resize(box, (224, 224), interpolation=cv2.INTER_AREA)
        x = (self.torch.from_numpy(im).permute(2, 0, 1).float() / 255 - self.mean) / self.std
        with self.torch.no_grad():
            deep = self.model(x[None])[0].numpy()
        hsv = cv2.cvtColor(box, cv2.COLOR_RGB2HSV)
        color = cv2.calcHist([hsv], [0, 1, 2], inside.astype(np.uint8), [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        color = np.sqrt(color / max(1.0, color.sum()))
        return np.concatenate([deep / np.linalg.norm(deep), color / max(1e-9, np.linalg.norm(color))]) / math.sqrt(2)


def slot_crop(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    scan = cfg["cameras"]["scan"]
    return flatten_top(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), scan["distance"], scan["elevation"], scan["hfov"])[..., ::-1].copy()


def save(name: str, rgb: np.ndarray) -> str:
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return str(path.relative_to(ws.HERE))


# ---- 학습 데이터 (계획서 6.2: 손목·상부 카메라, 관절값, 집을 박스를 색으로 표시한 상부 영상) ----
class Recorder:
    def __init__(self, cell: Cell, arm: ArmDriver, box: str, index: int) -> None:
        self.cell, self.arm, self.box, self.index = cell, arm, box, index
        self.ticks, self.q, self.target, self.frames, self.frame_ticks = 0, [], [], [], []

    def on_tick(self) -> None:
        self.ticks += 1
        if self.ticks % 2 == 0:  # 30Hz
            self.q.append(self.arm.joints())
            self.target.append(self.arm.target.copy())
        if self.ticks % (60 // RECORD_HZ) == 0:
            self.frames.append(self.cell.shoot("top", subframes=4)["rgb"])
            self.frame_ticks.append(self.ticks)

    def marked_top(self) -> np.ndarray:
        """집을 박스를 색으로 칠한 상부 영상. 상부 카메라의 인스턴스 분할 정답으로 칠한다."""
        shot = self.cell.shoot("top", segment=True)
        ids, labels = shot["seg"]
        mask = np.isin(ids, [k for k, v in labels.items() if f"/Boxes/{self.box}/" in v])
        out = shot["rgb"].copy()
        out[mask] = (0.45 * out[mask] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
        return out

    def save(self, success: bool, task: str) -> None:
        folder = OUT / "dataset"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / f"episode_{self.index:03d}.npz",
            joints=np.array(self.q), targets=np.array(self.target), frames=np.array(self.frames),
            frame_ticks=np.array(self.frame_ticks), success=success, task=task, box=self.box, fps_joints=30, fps_frames=RECORD_HZ,
        )


# ---- 동작 ----
class Flow:
    cell_class = Cell

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.cell = self.cell_class(cfg)
        self.z0 = cfg["plane_height"]
        self.size = tuple(cfg["box"]["size"])
        g = cfg["grasp"]
        self.depth = g["depth"]
        self.finger_trim, self.finger_thickness = finger_spec(cfg)
        self.col_boxes = collision_boxes(self.finger_trim, self.finger_thickness)
        self.grip_h = self.size[2] - self.depth + GRIP_DEPTH  # 기본 크기 박스의 바닥에서 잡는 점까지
        self.held: dict[str, tuple[float, float]] = {}  # 든 박스 -> (두 손가락 사이 폭, 박스 바닥에서 잡는 점까지). 집을 때 잰다
        self.tray = Tray(cfg["tray"]["size"][0] / 2, self.z0, self.z0 + cfg["tray"]["wall_height"]) if cfg.get("tray") else None
        self.scan_yaw = math.pi / 2  # 스캔 슬롯에 놓을 때 박스 길이 방향
        self.slot_name = "스캔 슬롯"
        self.show_hub = SHOW_HUB_XY
        self.show_grid = None  # Stage 2 자세를 찾을 잡는 점 격자 (None이면 cell_logic.show_pose의 기본값)
        self.show_keep_above = self.z0 + 15.0
        self.show_pose_kw: dict = {}
        self.last_show_code_face: str | None = None
        self.table_cam = "inspect"  # 턴테이블을 찍는 카메라
        self.blade = cfg["arm1"].get("pusher")
        self.features = None if cfg.get("equipment_profile") == "basic" else Features()
        self.known = known_products(cfg)
        self.db = {ean13(p)[0]: p for p in self.known}
        self.gallery = Gallery()
        self.show_cache: dict = {}
        self.episodes = 0
        self.attached: dict[str, str] = {}
        self.stats = {"picks": 0, "pick_retries": 0, "pushes": 0, "attached": 0, "dropped": 0, "failed": 0}
        self.outcomes: list[dict] = []
        self.no_show: set[str] = set()
        self.holds: list[dict] = []
        self.backgrounds: list[dict] = []
        self.slot_bg: np.ndarray | None = None
        self._plan_boxes: list[Box] | None = None  # Stage 1 인지 계획 중일 때만 채운다 (gt와 Arm 2/Stage 3에서는 None)
        self._plan_box: dict[str, Box] = {}

    # -- 집기와 놓기 --
    def held_dims(self, name: str) -> tuple[float, float]:
        """든 박스의 (두 손가락 사이 폭, 박스 바닥에서 잡는 점까지). 아직 들지 않았으면 지금 놓인 자세로 계산한다."""
        if name in self.held:
            return self.held[name]
        b = self._plan_box[name] if name in self._plan_box else self.cell.box(name)
        return float(b.dims[1]), float(b.dims[2] - grip_depth(b, self.depth) + GRIP_DEPTH)

    def grip_offset(self, width: float, depth: float = GRIP_DEPTH) -> np.ndarray:
        return grip_offset(width, depth, trim=self.finger_trim)

    def jaw_angle(self, gap: float) -> float:
        return jaw_angle(gap, trim=self.finger_trim)

    def open_gap(self, width: float) -> float:
        """집으러 내려갈 때 벌리는 간격. 트레이 배치는 늘 OPEN_GAP을 쓰고, 일렬 배치는 좁은 박스 크기에 맞춘다."""
        return OPEN_GAP

    def tcp_of(self, name: str) -> np.ndarray:
        return self.grip_offset(self.held_dims(name)[0])

    def let_go(self, name: str) -> None:
        self.held.pop(name, None)

    def lift_rise(self, name: str, z_before: float) -> float:
        return float(self.cell.box(name).center[2] - z_before)

    def before_test_lift(self, arm, name: str) -> None:
        """시험 들림 전 관측을 추가할 때만 재정의한다."""

    def test_lift_rise(self, arm, name: str, z_before: float) -> float | None:
        """들림 높이 또는 이미 운반을 중단한 경우 None."""
        return self.lift_rise(name, z_before)

    def grasp_box(self, arm: ArmDriver, name: str, options, record: bool, refresh=None, *, attempts: int = 4) -> np.ndarray | None:
        """박스를 집어 30mm 든다. 성공하면 잡는 점 좌표계에서 본 박스 자세 (4, 4). 네 번까지 해 본다.

        refresh: 실패한 뒤 박스 자세를 다시 보고 집기 후보를 새로 내는 함수. 내려가다 막히면 닫지 않고 다음 후보로 간다.
        """
        self.let_go(name)
        tried: set = set()
        options = list(options)
        for attempt in range(attempts):
            width = self.held_dims(name)[0]  # 지금 놓인 자세에서 수평으로 짧은 쪽 (박스의 폭 축이 아닐 수 있다)
            tcp_open, tcp_hold = self.grip_offset(width + 2 * FIXED_GAP), self.grip_offset(width)
            options = [o for o in options if (o.shift, round(o.finger_yaw, 1)) not in tried]
            g = next((o for o in options if all(arm.kin.solve_down(p, o.finger_yaw, tcp) is not None for p, tcp in (
                (o.point + [0, 0, 60], tcp_open), (o.point, tcp_open), (o.point + [0, 0, 30], tcp_hold)))), None)
            if g is None:
                break
            tried.add((g.shift, round(g.finger_yaw, 1)))
            f = np.array([math.cos(g.finger_yaw), math.sin(g.finger_yaw), 0])
            above, at = g.point + [0, 0, 60], g.point.copy()
            recorder = None
            if record and not args.no_record:
                recorder = Recorder(self.cell, arm, name, self.episodes)
                save(f"dataset/episode_{self.episodes:03d}_target.png", recorder.marked_top())
                self.cell.recorder = recorder
            before = self.cell.box(name)
            z_before, bottom_before = before.center[2], before.bottom
            arm.gripper(self.jaw_angle(self.open_gap(width)), 0.4)
            arm.move(arm.kin.solve_down(above, g.finger_yaw, tcp_open))
            arm.line(lambda p: arm.kin.solve_down(p, g.finger_yaw, tcp_open), above, at, 60)
            reached = arm.kin.grip(arm.joints()[:-1], tcp_open)[:3, 3]
            blocked = reached[2] - at[2] > 6 or np.linalg.norm((reached - at)[:2]) > 8
            if blocked:  # 손가락이 무언가에 걸렸다: 닫지 않고 올라간다
                ok, rise = False, 0.0
                log("집기", f"{arm.name}가 {name}로 내려가다 막힘: 목표보다 {reached[2] - at[2]:.0f}mm 위, "
                           f"옆으로 {np.linalg.norm((reached - at)[:2]):.0f}mm. 닫지 않고 다른 자리를 본다",
                    box=name, success=False, blocked=True, attempt=attempt)
            else:
                hold = lambda p: arm.kin.solve_down(p, g.finger_yaw, tcp_hold)  # noqa: E731
                arm.line(hold, at - f * FIXED_GAP, at, 20)  # 고정 손가락을 박스 면에 붙인다
                arm.gripper(CLOSED, 0.6)
                arm.wait(0.3)
                self.last_grasp_point = at.copy()
                self.before_test_lift(arm, name)
                arm.line(hold, at, at + [0, 0, 30], 40)
                rise = self.test_lift_rise(arm, name, z_before)
                if rise is None:
                    if recorder:
                        self.cell.recorder = None
                        recorder.save(False, f"pick {name}")
                        self.episodes += 1
                    return None
                ok = bool(rise > LIFT_OK)
                log("집기", f"{arm.name}가 {name} 집기 {'성공' if ok else '실패'}: {rise:.0f}mm 따라 올라옴, "
                           f"그리퍼 {math.degrees(arm.joints()[5]):.1f}도, 가운데에서 {g.shift:+.0f}mm",
                    box=name, success=ok, rise=rise, attempt=attempt)
            if recorder:
                self.cell.recorder = None
                recorder.save(ok, f"pick {name}")
                self.episodes += 1
            if ok:
                self.stats["picks"] += 1
                if name in self._plan_box:
                    b_est = self._plan_box[name]
                    self.held[name] = (width, float(at[2] - b_est.bottom))
                    q_at = arm.kin.solve_down(at, g.finger_yaw, tcp_hold)
                    t_box = np.block([[b_est.rot, b_est.center[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
                    box_in_grip = np.linalg.inv(arm.kin.grip(q_at, tcp_hold)) @ t_box
                else:
                    self.held[name] = (width, float(at[2] - bottom_before))
                    box_in_grip = self.measure_grip(arm, name)
                log("쥠", f"{name}을 잡은 자세: 잡는 점에서 박스 가운데까지 {np.round(box_in_grip[:3, 3], 1).tolist()}mm, "
                         f"박스가 기운 각 {math.degrees(math.acos(np.clip(box_in_grip[2, 2], -1, 1))):.1f}도", box=name)
                return box_in_grip
            self.stats["pick_retries"] += 1
            arm.gripper(self.jaw_angle(self.open_gap(width)), 0.4)
            now = arm.kin.grip(arm.target[:-1], tcp_open)[:3, 3]
            arm.line(lambda p: arm.kin.solve_down(p, g.finger_yaw, tcp_open), now, above, 60)
            self.cell.wait(0.5)
            if refresh is not None and attempt + 1 < attempts:
                options = refresh()
        return None

    def measure_grip(self, arm: ArmDriver, name: str) -> np.ndarray:
        """손 안의 박스 자세를 정답값으로 잰다 (잡는 점 좌표계, 4x4). 실물에서는 손목 카메라로 재는 단계에 해당."""
        b = self.cell.box(name)
        t_box = np.block([[b.rot, b.center[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        return np.linalg.inv(arm.kin.grip(arm.joints()[:-1], self.tcp_of(name))) @ t_box

    def check_hold(self, arm: ArmDriver, name: str, box_in_grip: np.ndarray, phase: str) -> float:
        """박스가 손 안에서 얼마나 밀렸는지 (정답 자세와 팔 관절값으로 계산한 자세의 차이). 위치 차이(mm)를 돌려준다."""
        t = arm.kin.grip(arm.joints()[:-1], self.tcp_of(name)) @ box_in_grip
        b = self.cell.box(name)
        dp = float(np.linalg.norm(b.center - t[:3, 3]))
        dr = math.degrees(math.acos(np.clip((np.trace(t[:3, :3].T @ b.rot) - 1) / 2, -1, 1)))
        self.holds.append({"box": name, "phase": phase, "mm": round(dp, 1), "deg": round(dr, 1)})
        if dp > 5 or dr > 5:
            err = b.rot @ t[:3, :3].T  # 작업 셀에서 본 어긋남
            vec = np.array([err[2, 1] - err[1, 2], err[0, 2] - err[2, 0], err[1, 0] - err[0, 1]])
            axis = t[:3, :3].T @ vec / max(1e-9, np.linalg.norm(vec))  # 잡는 점 좌표계에서 본 회전축
            log("쥠", f"{name}이 {phase}에 손 안에서 {dp:.0f}mm, {dr:.0f}도 밀림 (회전축, 잡는 점 기준 {np.round(axis, 2).tolist()})"
                + (" (떨어뜨림)" if dp > 40 else ""), box=name, phase=phase, mm=dp, deg=dr, axis=axis)
        return dp

    def attach(self, arm: ArmDriver, name: str) -> None:
        """집기가 계속 미끄러질 때 쓰는 임시 방편: 박스를 그리퍼에 관절로 붙인다. 반드시 기록에 남긴다."""
        stage = self.cell.scene.stage
        gripper = next(str(p.GetPath()) for p in stage.Traverse()
                       if str(p.GetPath()).startswith(f"/World/{arm.name}/") and p.GetName() == "gripper_link")
        joint = UsdPhysics.FixedJoint.Define(stage, f"/World/Attach_{name}")
        joint.CreateBody0Rel().SetTargets([gripper])
        joint.CreateBody1Rel().SetTargets([f"/World/Boxes/{name}"])
        t_g = arm.kin.links(arm.joints()[:-1])["gripper_link"]
        b = self.cell.box(name)
        rel = np.linalg.inv(t_g) @ np.block([[b.rot, b.center[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(rel[:3, 3] / 1000)))
        from box_model import matrix_to_wxyz

        w, x, y, z = matrix_to_wxyz(rel[:3, :3])
        joint.CreateLocalRot0Attr(Gf.Quatf(float(w), float(x), float(y), float(z)))
        self.attached[name] = str(joint.GetPath())
        self.stats["attached"] += 1
        log("임시 고정", f"{name}이 계속 미끄러져 {arm.name} 그리퍼에 관절로 붙였다. 이 집기는 성공으로 세지 않는다", box=name)

    def release_attach(self, name: str) -> None:
        if name in self.attached:
            self.cell.scene.stage.RemovePrim(self.attached.pop(name))

    def carry_height(self, keep_above: float, exclude: str = "") -> float:
        """들고 지나갈 잡는 점의 높이: 트레이 벽과 트레이에 남은 박스보다 CLEAR_ABOVE 위.
        (벽을 빼먹었을 때 트레이가 비면 운반 높이가 낮아져, 마지막 박스가 벽에 걸려 손 안에서 돌았다)"""
        pile = [b.top for b in self.cell.pile() if b.id != exclude]
        return max([keep_above, self.tray.wall_top, *pile]) + CLEAR_ABOVE + (self.held_dims(exclude)[1] if exclude else self.grip_h)

    def release_tcp(self, arm: ArmDriver, point, finger_yaw: float, width: float) -> np.ndarray | None:
        """놓은 뒤 손을 뺄 때의 잡는 점. 고정 손가락을 박스 면에서 FIXED_GAP만큼 떼고 위로 25mm 뺀다.
        쥔 채로는 닿아도 그만큼 떼면 닿지 않는 자리가 있어 (일렬 배치의 바코드 훼손 트레이, 손가락 -90도) 닿을 때까지 덜 뗀다. 끝내 안 되면 None."""
        for gap in (FIXED_GAP, FIXED_GAP * 2 / 3, FIXED_GAP / 3):
            candidate = self.grip_offset(width + 2 * gap)
            if all(arm.kin.solve_down(np.asarray(point, float) + [0, 0, up], finger_yaw, candidate) is not None for up in range(0, 30, 5)):
                return candidate
        return None

    def place(self, arm: ArmDriver, name: str, box_in_grip: np.ndarray, center_xy, yaw: float, surface: float,
              turns=None, prefer_high: bool = False) -> None:
        """든 박스를 center_xy에 길이 방향 yaw로 내려놓고 팔을 뺀다. turns: 받아들이는 추가 회전 (기본은 180도, 끝면으로 선 박스는 90도마다).
        prefer_high: True면 호 경로 전체가 풀리며 운반 높이가 가장 높은 손가락 방향을 먼저 고른다 (Stage 1 벨트 위 2층 더미 넘기기)."""
        tcp = self.tcp_of(name)
        box = self._plan_box[name] if name in self._plan_box else self.cell.box(name)
        if turns is None:
            turns = [k * math.pi / 2 for k in range(4)] if box.dims[0] - box.dims[1] < 1 else (0.0, math.pi)
        axis = box.lying[0]  # 지금 자세에서 수평으로 긴 쪽 (끝면으로 선 박스는 박스의 x축이 아니다)
        held = math.atan2(box_in_grip[1, axis], box_in_grip[0, axis])  # 잡는 점 좌표계에서 본 길이 방향
        goal = np.array([*center_xy, surface + box.dims[2] / 2 + 1.0])
        current = arm.kin.grip(arm.target[:-1], tcp)
        start, cur_yaw = current[:3, 3], math.atan2(current[1, 0], current[0, 0])
        want = self.carry_height(surface, exclude=name)
        candidates = []
        if prefer_high:
            min_z = min(float(start[2]), float(goal[2]))
            for turn in turns:
                finger_yaw = math.remainder(yaw - held + turn, 2 * math.pi)
                point = goal - rot_z(finger_yaw) @ box_in_grip[:3, 3]
                release_tcp = self.release_tcp(arm, point, finger_yaw, self.held_dims(name)[0])
                if release_tcp is None:
                    continue
                solve = lambda p, fy=finger_yaw: arm.kin.solve_down(p, fy, tcp)  # noqa: E731
                if solve(point) is None:
                    continue
                c_start, c_end = want, want
                floor_start = min(float(start[2]), float(point[2]) + 10.0)
                while c_start > floor_start and solve([*start[:2], c_start]) is None:
                    c_start -= 5
                while c_end > point[2] + 10 and solve([*point[:2], c_end]) is None:
                    c_end -= 5
                lift, above = np.array([*start[:2], c_start]), np.array([*point[:2], c_end])
                while (solve(lift) is None or solve(above) is None
                       or any(solve(p) is None for p in arc_points(arm.kin, lift, above))):
                    if c_end > point[2] + 10 and c_end >= c_start:
                        c_end -= 5
                    elif c_start > min_z + 5:
                        c_start -= 5
                    elif c_end > point[2] + 10:
                        c_end -= 5
                    else:
                        lift = None
                        break
                    lift, above = np.array([*start[:2], c_start]), np.array([*point[:2], c_end])
                if lift is None:
                    continue
                dyaw = abs(math.remainder(finger_yaw - cur_yaw, 2 * math.pi))
                candidates.append((finger_yaw, point, release_tcp, solve, lift, above, dyaw))
            # 벨트 위 다른 박스를 건드리지 않도록 충분히 높게 지나갈 수 있는 손가락 방향을 먼저 고르고, 높이가 같으면 덜 돌리는 방향을 쓴다
            # (예: x=105에서 fy=+90도는 z=105mm까지만 닿아 2층 더미를 밀어 버리지만 fy=-90도/0도는 z=160~170mm까지 올라간다)
            candidates.sort(key=lambda c: (-round(min(c[4][2], c[5][2]) / 5), -round(c[4][2] / 5), c[6]))
        else:
            options = []
            for turn in turns:
                finger_yaw = math.remainder(yaw - held + turn, 2 * math.pi)
                options.append((finger_yaw, goal - rot_z(finger_yaw) @ box_in_grip[:3, 3]))
            for finger_yaw, point in sorted(options, key=lambda o: abs(math.remainder(o[0] - cur_yaw, 2 * math.pi))):
                solve = lambda p, fy=finger_yaw: arm.kin.solve_down(p, fy, tcp)  # noqa: E731
                release_tcp = self.release_tcp(arm, point, finger_yaw, self.held_dims(name)[0])
                if release_tcp is None:
                    continue
                carry = want
                while carry > point[2] + 10 and (solve([*point[:2], carry]) is None or solve([*start[:2], carry]) is None):
                    carry -= 5
                lift, above = np.array([*start[:2], carry]), np.array([*point[:2], carry])
                if solve(lift) is None or solve(above) is None or solve(point) is None:
                    continue
                candidates.append((finger_yaw, point, release_tcp, solve, lift, above, 0.0))
        for finger_yaw, point, release_tcp, solve, lift, above, _ in candidates:
            carry = float(above[2])
            try:
                arm.move(solve(lift), 0.6)
                arm.through(solve, arc_points(arm.kin, lift, above), 120)
                if name not in self._plan_box and self.check_hold(arm, name, box_in_grip, "놓기 직전") > 2:
                    # 옮기는 동안 손 안에서 밀렸다: 다시 잰 자세로 놓을 자리와 손가락 방향을 고친다
                    now = self.measure_grip(arm, name)
                    held_now = math.atan2(now[1, axis], now[0, axis])
                    fy = min((math.remainder(yaw - held_now + turn, 2 * math.pi) for turn in turns),
                             key=lambda v: abs(math.remainder(v - finger_yaw, 2 * math.pi)))
                    fixed = goal - rot_z(fy) @ now[:3, 3]
                    fix = lambda p, fy=fy: arm.kin.solve_down(p, fy, tcp)  # noqa: E731
                    if fix([*fixed[:2], carry]) is not None and fix(fixed) is not None:
                        arm.move(fix([*fixed[:2], carry]), 0.4)
                        finger_yaw, point, solve, above = fy, fixed, fix, np.array([*fixed[:2], carry])
                arm.line(solve, above, point, 50)
            except Unreachable as error:
                log("경로", f"{arm.name} {error}. 다른 손가락 방향으로 다시 계산", box=name)
                continue
            self.release_attach(name)
            arm.gripper(self.jaw_angle(OPEN_GAP), 0.4)
            release = lambda p, tcp_r=release_tcp: arm.kin.solve_down(p, finger_yaw, tcp_r)  # noqa: E731
            # 손가락이 박스 윗면 위로 빠져나오면 된다. 먼 자리에 키 큰 박스를 놓으면 50mm가 닿지 않아 닿는 만큼만 뺀다
            rise = next((up for up in range(50, 24, -5) if release(point + [0, 0, up]) is not None), 25)
            self.let_go(name)
            arm.line(release, point, point + [0, 0, rise], 60)
            arm.park()
            arm.gripper(math.radians(-10), 0.3)
            return
        raise Unreachable(f"{arm.name}가 {name}을 {np.round(center_xy).tolist()}에 놓을 자세가 없다")

    def lift_to_carry(self, arm: ArmDriver, keep_above: float, exclude: str, box_in_grip: np.ndarray | None = None) -> None:
        tcp = self.tcp_of(exclude)
        now = arm.kin.grip(arm.target[:-1], tcp)
        yaw = math.atan2(now[1, 0], now[0, 0])
        goal = now[:3, 3].copy()
        goal[2] = max(self.carry_height(keep_above, exclude), now[2, 3])
        while arm.kin.solve_down(goal, yaw, tcp) is None and goal[2] > now[2, 3]:
            goal[2] -= 5
        arm.line(lambda p: arm.kin.solve_down(p, yaw, tcp), now[:3, 3], goal, 80)
        if box_in_grip is not None:
            self.check_hold(arm, exclude, box_in_grip, "운반 높이로 들어 올린 뒤")

    # -- Stage 1 --
    def _push_back_poly(self, p) -> np.ndarray:
        """밀 때 푸셔 앞면 뒤쪽(미는 반대 방향)으로 손가락·닫은 턱 끝이 차지하는 영역 (15~38mm, 반폭 10mm)."""
        d = p.direction
        side = np.array([-d[1], d[0]])
        span = float(np.linalg.norm(p.end - p.start))
        b0, b1 = 15.0, 38.0
        return rect(p.start + d * ((span - b0 - b1) / 2), d, side, (span - b0 + b1) / 2, 10.0)

    def choose_push(self, options, pile):
        """Arm 1이 닿고, 낮은 밀기에서 푸셔 뒤쪽 손가락·턱이 트레이 벽에 걸리지 않는 첫 밀기 후보."""
        arm, tcp = self.cell.arms["arm1"].kin, pusher_tcp(self.blade, self.finger_trim)
        ok = []
        for p in options:
            low = p.height if p.height > 0 else self.z0 + 10.0
            yaw = math.atan2(-p.direction[1], -p.direction[0])
            start, end = np.array([*p.start, low]), np.array([*p.end, low])
            back = end - np.array([*p.direction, 0.0]) * 8.0
            if not all(arm.solve_down(q, yaw, tcp) is not None for q in (start + [0, 0, 70], start, end, back, back + [0, 0, 70])):
                continue
            back_poly = self._push_back_poly(p)
            if self.tray is not None and low - 4.0 < self.tray.wall_top and (np.abs(back_poly) > self.tray.half - WALL_MARGIN).any():
                continue
            free = self.tray is None or not _blocked(back_poly, low - 4.0, pile, p.box_id, self.tray)
            ok.append((not free, p))
        ok.sort(key=lambda x: x[0])
        return ok[0][1] if ok else None

    def push(self, p) -> None:
        arm = self.cell.arms["arm1"]
        tcp = pusher_tcp(self.blade, self.finger_trim)
        yaw = math.atan2(-p.direction[1], -p.direction[0])  # 푸셔 면은 gripper_link의 -x를 본다
        low = p.height if p.height > 0 else self.z0 + 10.0
        start, end = np.array([*p.start, low]), np.array([*p.end, low])
        solve = lambda q: arm.kin.solve_down(q, yaw, tcp)  # noqa: E731
        before = self.cell.box(p.box_id).center
        stack_push = self.cfg.get("stack_recovery") and p.height > self.z0 + 10.5 and "pile_side" in self.cell.cams
        if stack_push:
            save("stack_push_before.png", self.cell.shoot("pile_side")["rgb"])

        def capture_contact(tick, total):
            if tick == max(1, round(total * 0.35)):
                save("stack_push_contact.png", self.cell.shoot("pile_side")["rgb"])

        arm.gripper(math.radians(-10), 0.2)
        arm.move(solve(start + [0, 0, 70]))
        arm.line(solve, start + [0, 0, 70], start, 80)
        arm.line(solve, start, end, 40, on_tick=capture_contact if stack_push else None)
        back = end - np.array([*p.direction, 0]) * 8
        arm.line(solve, end, back, 40)
        arm.line(solve, back, back + [0, 0, 70], 80)
        arm.park()
        if stack_push:
            save("stack_push_after.png", self.cell.shoot("pile_side")["rgb"])
        after = self.cell.box(p.box_id).center
        self.stats["pushes"] += 1
        over = f" (벽 위 z {low:.0f}mm)" if low > self.z0 + 10.5 else ""
        log("밀기", f"Arm 1이 {p.box_id}를 {np.round(p.direction, 2).tolist()} 방향으로 {p.distance:.0f}mm 밀기{over}: "
                   f"실제로 {np.linalg.norm((after - before)[:2]):.0f}mm 움직임", box=p.box_id, sim_box=getattr(self.cell, "track_bodies", {}).get(p.box_id, p.box_id), planned=p.distance,
            height=low, moved=float(np.linalg.norm((after - before)[:2])))

    # -- Stage 2 --
    def on_inspect_flat(self, name: str, face: str, flat: np.ndarray) -> None:
        """검사 카메라로 면을 편 뒤 호출된다. 일렬 배치에서는 파손 검사용 기록에 넣는다."""

    def show_faces(self, name: str, box_in_grip: np.ndarray, only_faces=None, stop_on_code: bool = True,
                   should_stop=None) -> tuple[str | None, list, bool, np.ndarray]:
        """집게가 닿지 않는 면을 검사 카메라에 하나씩 보여 주며 바코드를 찾는다.

        반환: 읽은 바코드, 면마다의 결과, 놓쳤는가, 끝난 뒤 다시 잰 손 안의 박스 자세
        (손 안에서 밀릴 수 있어 정답 자세로 다시 잰다. 실물에서는 손목 카메라로 다시 재는 단계에 해당)
        """
        arm = self.cell.arms["arm2"]
        tcp = self.tcp_of(name)
        size = self.cell.box(name).size
        cam = self.cell.camera_model("inspect")
        shown = []
        faces = []
        only = set(only_faces) if only_faces is not None else None
        for face in ("bottom", "front", "back", "side", "side2", "top"):
            if only is not None and face not in only:
                continue
            _, n, _, _ = face_frame(face, size)
            n_grip = box_in_grip[:3, :3] @ n
            if abs(n_grip[0]) > 0.7:
                shown.append({"face": face, "result": "집게가 닿아 가려짐"})
                continue
            if n_grip[2] > 0.7:
                shown.append({"face": face, "result": "그리퍼 쪽이라 보여 줄 수 없음"})
                continue
            faces.append((0 if n_grip[2] < -0.7 else 1, face))
        faces = [f for _, f in sorted(faces, key=lambda x: x[0])]  # 지금 바닥을 보는 면(수직 자세)부터
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        # 어디서 집었든 먼저 트레이 위의 정해진 자리로 수직 자세 그대로 옮긴다. 슬롯에서 검사 카메라 쪽 자세로 바로 가면
        # 어깨가 110도 넘게 돌며 박스가 대기 중인 Arm 1 근처를 낮게 지나가 떨어졌다
        now = arm.kin.grip(arm.target[:-1], tcp)
        yaw = math.atan2(now[1, 0], now[0, 0])
        hub = np.array([*self.show_hub, now[2, 3]])
        try:
            arm.through(lambda p: arm.kin.solve_down(p, yaw, tcp), arc_points(arm.kin, now[:3, 3], hub), 100)
        except Unreachable as error:
            log("경로", f"Stage 2 시작 자리로 못 감 ({error}). 집은 자리에서 바로 보인다", box=name)
        hub_q = arm.target[:-1].copy()
        found, dropped = None, False
        self.last_show_code_face = None
        for face in faces:
            key = (face, size, tuple(np.round(box_in_grip[:3, :3], 1).ravel()), tuple(np.round(box_in_grip[:3, 3] / 5)))
            if key not in self.show_cache:
                self.show_cache[key] = show_pose(
                    arm.kin, tcp, box_in_grip, size, face, cam, keep_above=self.show_keep_above,
                    keep_out=self.show_keep_out(name), grid=self.show_grid, **self.show_pose_kw)
            pose = self.show_cache[key]
            if pose is None:
                shown.append({"face": face, "result": "보여 줄 자세 없음"})
                continue
            # 수직일 때 손목을 먼저 돌려 두 손가락을 잇는 선을 팔 평면에 두고, 손목 회전은 그대로 둔 채 기울인다.
            # 그러면 옮기는 내내 박스 무게가 손가락 선을 축으로 박스를 돌리지 않는다
            rolled = hub_q.copy()
            rolled[-1] = pose.q[-1]
            arm.move(rolled, 0.5)
            arm.move(pose.q, 0.4)
            arm.wait(0.5)
            if self.check_hold(arm, name, box_in_grip, f"Stage 2 {face}면") > 40:
                dropped = True
                shown.append({"face": face, "result": "떨어뜨림"})
                break
            rgb = self.cell.shoot("inspect", subframes=24)["rgb"]
            b = self.cell.box(name)  # 손 안에서 밀렸을 수 있어 면을 펼 때는 정답 자세를 쓴다 (인지는 정답값이라는 가정)
            t_box = np.block([[b.rot, b.center[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            c, n, u, size_uv = face_frame(face, size)
            v = np.cross(n, u)
            flat = flatten_face(rgb, cam, t_box[:3, :3] @ c + t_box[:3, 3], t_box[:3, :3] @ u, t_box[:3, :3] @ v, size_uv)
            self.on_inspect_flat(name, face, flat)
            code = decode([flat])  # 전체 영상에서 읽으면 뒤쪽 트레이의 다른 박스 바코드를 읽는다
            save(f"stage2/{name}_{face}.png", rgb)
            save(f"stage2/{name}_{face}_flat.png", flat)
            shown.append({"face": face, "result": code or "못 읽음", "angle": round(pose.angle), "px_per_bar": round(pose.px_per_bar, 1)})
            log("Stage 2", f"{name} {face}면을 검사 카메라에 보임 (비스듬한 각 {pose.angle:.0f}도, 막대당 {pose.px_per_bar:.1f}px): "
                          f"{'읽음 ' + code if code else '못 읽음'}", box=name, face=face, code=code)
            arm.move(rolled, 0.4)
            if code and found is None:
                found = code
                self.last_show_code_face = face
                if stop_on_code:
                    break
            if should_stop is not None and should_stop(face, code, flat):
                break
        if dropped:
            return None, shown, True, box_in_grip
        arm.move(hub_q, 0.5)
        lost = self.check_hold(arm, name, box_in_grip, "Stage 2 끝") > 40
        return found, shown, lost, self.measure_grip(arm, name)

    def show_keep_out(self, name: str) -> list:
        """Stage 2에서 든 박스가 들어가면 안 되는 원기둥 (가운데, 반지름, 윗면): 턴테이블과 트레이"""
        tt = np.array(self.cfg["turntable"]["center_xy"], float)
        return [(tt, self.cfg["turntable"]["diameter"] / 2 + 10, self.z0 + 10),
                (np.zeros(2), 150, self.carry_height(0, name) - self.grip_h)]

    # -- Core --
    def scan(self, name: str) -> tuple[str | None, np.ndarray]:
        """스캔 카메라로 슬롯의 박스를 찍어 바코드를 읽고 외관 특징을 낸다. 박스 영역은 빈 슬롯과의 깊이 차이로 정한다."""
        shot = self.cell.shoot("scan", depth=True, subframes=24)
        rgb = shot["rgb"]
        flat = slot_crop(rgb, self.cfg)
        code = decode([flat])
        mask = self.largest(((self.slot_bg - shot["depth"]) > 0.003) & np.isfinite(shot["depth"]))
        flat_mask = slot_crop(np.repeat(mask[..., None].astype(np.uint8) * 255, 3, axis=2), self.cfg)[..., 0] > 127
        save(f"scan/{name}.png", rgb)
        save(f"scan/{name}_flat.png", flat)
        return code, self.features(flat, flat_mask)

    def setup_db(self) -> None:
        """DB 상품의 정상 사진을 스캔 슬롯에서 한 장씩 찍어 외관 목록에 넣는다 (등록된 정상 사진)."""
        sx, sy = self.cfg["scan_slot_xy"]
        self.slot_bg = self.cell.shoot("scan", depth=True)["depth"]  # 빈 슬롯
        for p in self.known:
            name = f"ref{p}"
            self.cell.teleport(name, (sx, sy, self.z0 + self.size[2] / 2 + 1), math.pi / 2)
            self.cell.wait(0.4)
            _, feature = self.scan(name)
            self.gallery.add(feature, p)
            self.cell.teleport(name, self.cell.parking(self.cell.park_slot[name]), math.radians(self.cell.parking_yaw))
        self.cell.wait(0.3)
        log("DB", f"정상 사진 등록: 상품 {list(self.known)}", products=list(self.known))

    def discharge(self, name: str) -> None:
        """벨트를 움직여 박스를 내보낸다."""
        self.cell.belt.GetSurfaceVelocityEnabledAttr().Set(True)
        x0 = self.cell.box(name).center[0]
        self.cell.wait(3.0)
        self.cell.belt.GetSurfaceVelocityEnabledAttr().Set(False)
        moved = self.cell.box(name).center[0] - x0
        log("벨트", f"{name}을 벨트로 내보냄 ({moved:.0f}mm 이동)", box=name, moved=moved)
        self.cell.put_away(name)

    # -- Stage 3 --
    def to_turntable(self, name: str) -> None:
        arm = self.cell.arms["arm1"]
        b = self.cell.box(name)
        options = grasps(b, [b], Tray(1e4, -1e4, -1e4), self.depth, GRIP_DEPTH)
        box_in_grip = self.grasp_box(arm, name, options, record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 1이 스캔 슬롯의 {name}을 집지 못했다")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, self.cfg["turntable"]["center_xy"], 0.0, self.z0)
        log("Stage 3", f"Arm 1이 {name}을 턴테이블로 옮김", box=name)

    def rotate_turntable(self, degrees: float) -> None:
        start, n = self.cell.turn_angle, 60
        for i in range(1, n + 1):
            self.cell.turn_joint.GetTargetPositionAttr().Set(start + degrees * (i / n) ** 2 * (3 - 2 * i / n))
            self.cell.tick()
        self.cell.turn_angle = start + degrees
        self.cell.wait(0.5)

    def empty_turntable(self) -> None:
        """빈 턴테이블을 12각도에서 찍어 둔다 (자동 라벨의 배경). 실물에서는 셀을 켤 때 한 번 찍는다."""
        if self.backgrounds:
            return
        for k in range(12):
            if k:
                self.rotate_turntable(30)
            self.backgrounds.append(self.cell.shoot(self.table_cam, depth=True))
        self.rotate_turntable(-self.cell.turn_angle)
        save("stage3/background.png", self.backgrounds[0]["rgb"])

    @staticmethod
    def largest(mask: np.ndarray) -> np.ndarray:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        return lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))) if n > 1 else np.zeros(mask.shape, bool)

    def capture_views(self, name: str) -> list[dict]:
        """30도씩 12방향을 찍고, 같은 각도의 빈 턴테이블과의 깊이 차이로 자동 라벨을 만든다.
        정답 분할과의 IoU를 함께 재고, 비교용으로 색 차이로 만든 라벨의 IoU도 남긴다."""
        views = []
        cam = self.cell.camera_model(self.table_cam)
        tt = np.array(self.cfg["turntable"]["center_xy"], float)
        radius = self.cfg["turntable"]["diameter"] / 2 + 15
        for k in range(12):
            if k:
                self.rotate_turntable(30)
            shot = self.cell.shoot(self.table_cam, depth=True, segment=True)
            bg = self.backgrounds[k]
            rgb = shot["rgb"]
            with np.errstate(invalid="ignore"):  # 둘 다 무한대(배경 없음)인 곳은 nan이 되고 False로 친다
                closer = (bg["depth"] - shot["depth"]) > 0.003  # 배경보다 3mm 이상 가까운 곳
            # 턴테이블 위 공간만 본다. 트레이나 격리 트레이처럼 배경을 찍은 뒤 바뀐 곳을 물건으로 잡지 않게 한다
            pts = back_project(shot["depth"], cam)
            above = (np.hypot(pts[..., 0] - tt[0], pts[..., 1] - tt[1]) < radius) & (pts[..., 2] > self.z0 + 1.5) & (pts[..., 2] < self.z0 + 150)
            mask = self.largest(closer & above & np.isfinite(shot["depth"]))
            by_color = self.largest((np.abs(rgb.astype(int) - bg["rgb"].astype(int)).sum(axis=2) > 45) & self.color_roi(cam, rgb.shape))
            ids, labels = shot["seg"]
            truth = np.isin(ids, [i for i, v in labels.items() if f"/Boxes/{name}/" in v])

            def iou(m):
                return float((m & truth).sum() / max(1, (m | truth).sum()))

            ys, xs = np.nonzero(mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
            code = None
            if bbox:  # 박스 영역만 잘라 두 배로 키워 읽는다 (뒤쪽 트레이의 다른 박스를 읽지 않게)
                x0, y0, x1, y1 = bbox
                part = rgb[max(0, y0 - 20): y1 + 20, max(0, x0 - 20): x1 + 20]
                code = decode([cv2.resize(part, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), part])
            img = save(f"stage3/{name}/view{k:02d}.png", rgb)
            cv2.imwrite(str(OUT / f"stage3/{name}/view{k:02d}_mask.png"), mask.astype(np.uint8) * 255)
            views.append({"angle": 30 * k, "image": img, "bbox": bbox, "iou": round(iou(mask), 3),
                          "iou_color": round(iou(by_color), 3), "code": code, "rgb": rgb, "mask": mask})
        self.rotate_turntable(-self.cell.turn_angle)  # 처음 각도로 되돌린다
        ious, colors = [v["iou"] for v in views], [v["iou_color"] for v in views]
        log("Stage 3", f"{name} 12방향 촬영과 자동 라벨 (깊이 차이): 정답 분할과의 IoU 평균 {np.mean(ious):.3f}, 최소 {min(ious):.3f}. "
                      f"비교용 색 차이 라벨은 평균 {np.mean(colors):.3f}. 바코드를 읽은 방향 {[v['angle'] for v in views if v['code']]}",
            box=name, ious=ious, ious_color=colors, codes=[v["code"] for v in views])
        return views

    def color_roi(self, cam: dict, shape) -> np.ndarray | bool:
        """비교용 색 차이 라벨을 찾을 화면 영역. 트레이 배치는 화면 전체 (배경을 찍은 뒤 턴테이블 밖은 거의 바뀌지 않는다)."""
        return True

    def to_slot_from_table(self, name: str) -> None:
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        box_in_grip = self.grasp_box(arm, name, grasps(b, [b], Tray(1e4, -1e4, -1e4), self.depth, GRIP_DEPTH), record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 2가 턴테이블의 {name}을 집지 못했다")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, self.cfg["scan_slot_xy"], self.scan_yaw, self.z0)

    def isolate(self, name: str, kind: str) -> None:
        arm = self.cell.arms["arm2"]
        b = self.cell.box(name)
        options = grasps(b, [b], Tray(1e4, -1e4, -1e4), self.depth, GRIP_DEPTH)
        box_in_grip = self.grasp_box(arm, name, options, record=False)
        if box_in_grip is None:
            raise RuntimeError(f"Arm 2가 턴테이블의 {name}을 집지 못했다")
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        tray = next(t for t in self.cfg["isolation"]["trays"] if t["name"] == TRAYS[kind])
        self.place(arm, name, box_in_grip, tray["xy"], 0.0, self.z0)
        log("격리", f"Arm 2가 {name}을 {tray['name']} 트레이로 옮김", box=name, tray=tray["name"])

    def recognize_hidden(self, before: Gallery) -> None:
        """바코드를 가린 같은 상품을 스캔 슬롯에 다시 넣고, 등록 전과 후의 외관 목록으로 알아보는지 본다."""
        sx, sy = self.cfg["scan_slot_xy"]
        for name in ("hidden3", "hidden0"):
            self.cell.teleport(name, (sx, sy, self.z0 + self.size[2] / 2 + 1), self.scan_yaw + 0.3)
            self.cell.wait(0.5)
            code, f = self.scan(name)
            for tag, gallery in (("등록 전", before), ("등록 후", self.gallery)):
                product, score = gallery.nearest(f)
                found = product if score >= MATCH_THRESHOLD else None
                log("재인식", f"바코드를 가린 {name}(상품 {self.cell.meta[name]['product']}), {tag}: "
                             f"가장 비슷한 상품 {product} (유사도 {score:.3f}) → {'상품 ' + str(found) if found is not None else '모름'}",
                    box=name, stage=tag, nearest=product, score=score, answer=self.cell.meta[name]["product"], code=code)
            self.cell.teleport(name, self.cell.parking(self.cell.park_slot[name]), math.radians(self.cell.parking_yaw))
            self.cell.wait(0.3)

    def stage3(self, name: str, verdict: dict, slot_feature: np.ndarray) -> None:
        self.empty_turntable()
        self.to_turntable(name)
        views = self.capture_views(name)
        label = {"box": name, "result": verdict["result"], "product": verdict.get("product"), "code": verdict.get("code"),
                 "views": [{k: v for k, v in view.items() if k not in ("rgb", "mask")} for view in views],
                 "labeler": "같은 각도의 빈 턴테이블과의 깊이 차이 (Grounding DINO, SAM 2 아님)"}
        (OUT / f"stage3/{name}/label.json").write_text(json.dumps(label, ensure_ascii=False, indent=1), encoding="utf-8")
        if verdict["result"] == "new_product":
            before = self.gallery.copy()
            new_id = 100 + len(self.db)
            self.db[verdict["code"]] = new_id
            for view in views:
                if view["bbox"]:
                    self.gallery.add(self.features(view["rgb"], view["mask"]), new_id)
            self.gallery.add(slot_feature, new_id)
            log("등록", f"{name}을 신상품 {new_id}(바코드 {verdict['code']})로 등록: 턴테이블 사진 {len(views)}장 + 스캔 슬롯 사진 1장. "
                       f"사람의 첫 등록 승인은 자동으로 승인한 것으로 처리", box=name, product=new_id)
            self.isolate(name, "new_product")
            self.outcome(name, "new_product", "등록 후 신상품 트레이로 격리")
            self.recognize_hidden(before)
        else:
            codes = {v["code"] for v in views if v["code"]}
            known = [c for c in codes if c in self.db and self.db[c] == verdict.get("product")]
            if verdict["result"] in ("barcode_damage", "hold") and known:
                # 집게가 가린 면에 바코드가 있어 못 읽었던 경우: 턴테이블에서 읽혔고 외관과도 맞으면 정상으로 돌린다
                log("판정", f"{name}: 턴테이블에서 바코드 {known[0]}를 읽음. 외관과 같은 상품 {self.db[known[0]]}이라 "
                           f"{verdict['result']} → normal로 정정하고 벨트로 돌려보낸다", box=name, code=known[0])
                self.to_slot_from_table(name)
                self.discharge(name)
                self.outcome(name, "normal", f"{verdict['result']}에서 턴테이블 바코드로 정정, 벨트로 내보냄")
            else:
                self.isolate(name, verdict["result"])
                self.outcome(name, verdict["result"], f"{TRAYS[verdict['result']]} 트레이로 격리")

    # -- 전체 --
    def run(self) -> None:
        print(f"[시작] 더미 {len(self.cell.pile())}개", flush=True)
        self.setup_db()
        picked, pushes_in_row = 0, 0
        while picked < args.boxes:
            pile = self.cell.pile()
            d = decide(pile, self.tray, self.depth, GRIP_DEPTH, self.blade[:2], self.z0 + 10)
            chosen_push = self.choose_push(d.options, pile) if d.kind == "push" else None
            kind = "stuck" if d.kind == "push" and chosen_push is None else d.kind
            log("Stage 1", f"관측 {len(pile)}개 → {kind}"
                + (f" {d.grasp.box_id}" if d.grasp else "") + (f" {chosen_push.box_id}" if chosen_push else ""),
                boxes={b.id: b.center for b in pile})
            if kind == "empty":
                break
            if kind == "stuck" or pushes_in_row >= 3:
                log("Stage 1", "집을 수 있는 박스도, 효과 있는 밀기도 없다. 사람 호출")
                break
            if kind == "push":
                self.push(chosen_push)
                pushes_in_row += 1
                continue
            pushes_in_row = 0
            name = d.grasp.box_id
            arm = self.cell.arms["arm2"]
            box_in_grip = self.grasp_box(arm, name, d.options, record=True, refresh=lambda n=name: grasps(
                self.cell.box(n), self.cell.pile(), self.tray, self.depth, GRIP_DEPTH))
            if box_in_grip is None:  # 재시도까지 실패: 임시로 붙인다
                g = d.options[0]
                arm.gripper(jaw_angle(OPEN_GAP), 0.3)
                tcp = self.tcp_of(name)
                arm.line(lambda p: arm.kin.solve_down(p, g.finger_yaw, tcp), g.point + [0, 0, 60], g.point, 40)
                arm.gripper(CLOSED, 0.5)
                self.attach(arm, name)
                b = self.cell.box(name)
                t_box = np.block([[b.rot, b.center[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
                box_in_grip = np.linalg.inv(arm.kin.grip(arm.joints()[:-1], tcp)) @ t_box
            picked += 1
            try:
                self.process(name, box_in_grip)
            except (Unreachable, RuntimeError) as error:
                self.stats["failed"] += 1
                log("실패", f"{name} 처리 중 멈춤: {error}. 두 팔을 대기 자세로 돌리고 박스는 사람이 치운 것으로 처리", box=name)
                self.outcome(name, "실패", str(error))
                for a in self.cell.arms.values():
                    a.gripper(jaw_angle(OPEN_GAP), 0.3)
                    a.park()
                self.release_attach(name)
                self.cell.put_away(name)
        log("끝", f"집기 {self.stats['picks']}번 (재시도 {self.stats['pick_retries']}번, 임시 고정 {self.stats['attached']}번), "
                 f"밀기 {self.stats['pushes']}번, 떨어뜨림 {self.stats['dropped']}번, 처리 실패 {self.stats['failed']}번, "
                 f"남은 박스 {len(self.cell.pile())}개", **self.stats)
        summary = {"stats": self.stats, "outcomes": self.outcomes, "holds": self.holds}
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")

    def to_slot(self, arm: ArmDriver, name: str, box_in_grip: np.ndarray) -> bool:
        """든 박스를 스캔 슬롯에 바코드 막대가 스캔 카메라 쪽으로 뻗게(길이 방향 ±90도) 놓는다. 놓쳤으면 False."""
        sx, sy = self.cfg["scan_slot_xy"]
        self.lift_to_carry(arm, self.z0 + 40, name, box_in_grip)
        self.place(arm, name, box_in_grip, (sx, sy), self.scan_yaw, self.z0)
        b = self.cell.box(name)
        off = float(np.linalg.norm(b.center[:2] - [sx, sy]))
        log("놓기", f"{name}을 {self.slot_name}에 놓음: 가운데에서 {off:.1f}mm, "
                   f"길이 방향 {math.degrees(b.yaw):.0f}도 (목표 {math.degrees(self.scan_yaw):.0f}, 180도 돌아도 됨)",
            box=name, center=b.center, yaw=math.degrees(b.yaw))
        if off > 40:
            self.dropped(name, "스캔 슬롯으로 옮기는 중")
            return False
        return True

    def outcome(self, name: str, result: str, note: str = "") -> None:
        m = self.cell.meta[name]
        self.outcomes.append({"box": name, "product": m["product"], "barcode": m["barcode"], "damage": m.get("damage"),
                              "damage_face": m.get("damage_face"), "result": result, "note": note})

    def dropped(self, name: str, phase: str) -> None:
        """든 박스를 놓쳤을 때: 팔을 빼고, 트레이 안에 떨어졌으면 다음 판단에 맡기고, 밖이면 사람이 치운 것으로 처리한다."""
        arm = self.cell.arms["arm2"]
        self.stats["dropped"] += 1
        self.release_attach(name)
        arm.gripper(jaw_angle(OPEN_GAP), 0.3)
        arm.park()
        self.cell.wait(1.0)
        inside = any(b.id == name for b in self.cell.pile())
        log("떨어뜨림", f"{name}을 {phase}에 놓침. " + ("트레이 안에 떨어져 다시 판단한다" if inside else "트레이 밖에 떨어져 사람이 치운 것으로 처리"),
            box=name, inside=inside, at=self.cell.box(name).center)
        if not inside:
            self.outcome(name, "떨어뜨림", phase)
            self.cell.put_away(name)

    def process(self, name: str, box_in_grip: np.ndarray) -> None:
        """집은 박스 하나를 Stage 2, 스캔, 판정, (예외면) Stage 3까지 처리한다.

        가운데를 잡았으면 든 채로 Stage 2를 하고 슬롯에 놓는다. 비껴 잡았으면(밀어서 드러낸 박스) 기울일 때 손가락 선을 축으로
        돌아 떨어지므로, 먼저 슬롯에 놓고 윗면을 읽어 본 뒤 못 읽었을 때만 슬롯에서 가운데를 다시 잡아 Stage 2를 한다.
        """
        arm = self.cell.arms["arm2"]
        off_center = float(np.hypot(box_in_grip[0, 3], box_in_grip[1, 3]))
        code, shown = None, []
        if name in self.no_show:
            shown = [{"face": "-", "result": "앞서 Stage 2에서 놓쳐 건너뜀"}]
        elif off_center > 5:
            shown = [{"face": "-", "result": f"가운데에서 {off_center:.0f}mm 비껴 잡아 먼저 슬롯에 놓음"}]
            log("Stage 2", f"{name}을 가운데에서 {off_center:.0f}mm 비껴 잡았다. 기울이지 않고 먼저 슬롯에 놓는다", box=name)
        else:
            code, shown, lost, box_in_grip = self.show_faces(name, box_in_grip)
            if lost:
                self.no_show.add(name)  # 같은 박스를 다시 집으면 기울이지 않고 바로 슬롯으로 간다
                self.dropped(name, "Stage 2")
                return
        if not self.to_slot(arm, name, box_in_grip):
            return
        scan_code, feature = self.scan(name)
        if not (code or scan_code) and off_center > 5 and name not in self.no_show:
            log("Stage 2", f"{name}: 슬롯에서 윗면 바코드를 못 읽어 가운데를 다시 잡고 다른 면을 보인다", box=name)
            b = self.cell.box(name)
            box_in_grip = self.grasp_box(arm, name, grasps(b, [b], Tray(1e4, -1e4, -1e4), self.depth, GRIP_DEPTH), record=False)
            if box_in_grip is None:
                raise RuntimeError(f"Arm 2가 스캔 슬롯의 {name}을 다시 집지 못했다")
            code, more, lost, box_in_grip = self.show_faces(name, box_in_grip)
            shown += more
            if lost:
                self.no_show.add(name)
                self.dropped(name, "슬롯에서 다시 잡은 뒤 Stage 2")
                return
            if not self.to_slot(arm, name, box_in_grip):
                return
            scan_code, feature = self.scan(name)
        code = code or scan_code
        appearance = self.gallery.nearest(feature)
        verdict = judge(code, self.db, appearance, MATCH_THRESHOLD)
        log("판정", f"{name}(상품 {self.cell.meta[name]['product']}, 바코드 {self.cell.meta[name]['barcode']}): "
                   f"검사 카메라 {[s['face'] + ' ' + s['result'] for s in shown]}, 스캔 카메라 {scan_code or '못 읽음'}, "
                   f"외관 {appearance[0]} ({appearance[1]:.3f}) → {verdict['result']}",
            box=name, verdict=verdict, scan_code=scan_code, shown=shown, appearance=appearance)
        if verdict["result"] == "normal":
            self.discharge(name)
            self.outcome(name, "normal", "벨트로 내보냄")
        else:
            self.stage3(name, verdict, feature)


def main() -> None:
    Flow(load_config(args.config)).run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()  # 종료 과정에서 오류 내용이 사라지지 않게 먼저 출력한다
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        ws.simulation_app.close()
