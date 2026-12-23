"""박스 인스턴스 분할 학습 데이터 만들기 (창 없이 실행). 일렬 배치(workcell_line.yaml)의 상부 카메라(RGB-D)와 보조 카메라(RGB)로
무작위 더미를 찍고, Replicator의 정답 분할(instance_id_segmentation)을 박스별 마스크로 저장한다.

실행: python sim_isaac/perception_data.py --samples 1000 --seed 0
결과: sim_isaac/out/perception/<seed>/ 에
  NNNNN_top.png        상부 카메라 RGB 640x480
  NNNNN_top_depth.npy  상부 카메라 깊이 (mm, float16, 잡음 없음. 학습과 시험 때 Astra S 잡음을 얹는다)
  NNNNN_top_mask.png   박스 번호 마스크 (uint16, 0은 배경, k는 meta.json의 boxes[k-1])
  NNNNN_assist.png, NNNNN_assist_mask.png  보조 카메라 (960x540으로 줄임)
  meta.json            장면마다 박스의 상품, 종류, 크기, 자세(정답값), 층, 조명

장면 만들기
  - 상품마다 박스 3개씩(바코드 면은 무작위)을 미리 만들어 두고, 장면마다 trials.py와 같은 규칙으로 더미를 뽑아 그 자리로 옮긴다.
    쓰지 않는 박스는 숨긴다 (렌더와 분할에 나오지 않는다)
  - 더미 자리(Arm 1 앞) 70%, 벨트 위에 한 줄로 흩어 놓은 것 30%. 흩어 놓을 때 15%는 옆으로 세운다 (굴린 박스, 끝면으로 선 박스)
  - 떨어뜨린 뒤 1초 물리로 가라앉혀 쌓인 모양이 실제로 놓인 자세가 되게 한다
  - 조명 세기와 직사광 방향을 장면마다 바꾼다 (도메인 무작위화). 팔은 대기 자세에 있다

가정
  - 박스 겉면 무늬는 상품 10종(합성 줄무늬, 점, 세모)뿐이다. 실물 상품 사진은 없다
  - 깊이는 렌더러의 이상적인 깊이다. Astra S의 잡음, 빈 곳, 모서리 번짐은 학습 쪽에서 흉내 낸다
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

if "--config" not in sys.argv:
    sys.argv += ["--config", "workcell_line.yaml"]
if "--headless" not in sys.argv:
    sys.argv += ["--headless"]

from isaac_cell import Cell  # noqa: E402  (Isaac Sim을 띄운다)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import trials  # noqa: E402
import workcell_scene as ws  # noqa: E402
from box_model import FACES  # noqa: E402
from config import load_config  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--per-product", type=int, default=3)
args, _ = parser.parse_known_args()

OUT = ws.OUT / "perception" / f"{args.seed:02d}"
ASSIST_RES = (960, 540)
POOL_XY = (-400, 420)  # 처음 박스를 만드는 책상 구석 (만든 뒤 숨긴다)


def pool_entries(cfg: dict, rng: np.random.Generator) -> list[dict]:
    """상품마다 per_product개. Cell이 만들 수 있게 pile 항목 꼴로 책상 구석에 한 줄씩 둔다 (곧 숨긴다)."""
    px, py = cfg["pile_zone_xy"]
    out = []
    for product in sorted(cfg["products"]):
        size = cfg["box_types"][cfg["products"][product]["type"]]
        faces = [f for f in FACES if trials.barcode_scale(*trials.face_size_mm(f, size)) is not None]
        for _ in range(args.per_product):
            k = len(out)
            out.append({"product": int(product), "type": cfg["products"][product]["type"], "barcode": str(rng.choice(faces)),
                        "xy": [POOL_XY[0] + 160 * (k % 7) - px, POOL_XY[1] - 60 * (k // 7) - py], "yaw": 0, "layer": 0, "z": 0})
    return out


class Scenes:
    def __init__(self, cfg: dict) -> None:
        self.rng = np.random.default_rng(args.seed)
        self.cfg = dict(cfg, pile=pool_entries(cfg, self.rng))
        self.cell = Cell(self.cfg)
        self.stage = self.cell.scene.stage
        self.z0 = cfg["plane_height"]
        self.pool = {}  # 상품 -> 박스 이름들
        for name, m in self.cell.meta.items():
            if name.startswith("pile"):
                self.pool.setdefault(m["product"], []).append(name)
        self.hidden_spot = {name: k for k, name in enumerate(self.cell.meta)}
        self.dome = UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/Dome"))
        self.key = UsdLux.DistantLight(self.stage.GetPrimAtPath("/World/Key"))
        for name in self.cell.meta:
            self.hide(name)
        self.cell.wait(0.5)

    def visible(self, name: str, on: bool) -> None:
        img = UsdGeom.Imageable(self.stage.GetPrimAtPath(f"/World/Boxes/{name}"))
        img.MakeVisible() if on else img.MakeInvisible()

    def hide(self, name: str) -> None:
        """장면 밖 멀리, 중력을 끈 채 세워 둔다. 숨겨서 렌더와 분할에도 나오지 않는다."""
        k = self.hidden_spot[name]
        self.cell.bodies[name].set_enabled_gravities(False)
        self.cell.teleport(name, (3000 + 250 * k, 3000, 500))
        self.visible(name, False)

    def show(self, name: str) -> None:
        self.cell.bodies[name].set_enabled_gravities(True)
        self.visible(name, True)

    def place(self, sample: int) -> list[dict]:
        cfg = self.cfg
        mode = "pile" if self.rng.random() < 0.7 else "line"
        entries = trials.make_pile(int(self.rng.integers(1 << 30)), cfg) if mode == "pile" else self.line_entries()
        used, placed = {p: 0 for p in self.pool}, []
        px, py = cfg["pile_zone_xy"]
        for e in entries:
            name = self.pool[e["product"]][used[e["product"]]]
            used[e["product"]] += 1
            size = self.cell.meta[name]["size"]
            roll = e.get("roll", 0.0)
            h = size[1] if roll else size[2]
            z = self.z0 + e["z"] + h / 2 + 1 + (6 if e["layer"] else 0)
            self.cell.teleport(name, (e["xy"][0] + (px if mode == "pile" else 0), e["xy"][1] + (py if mode == "pile" else 0), z),
                               math.radians(e["yaw"]), roll)
            self.show(name)
            placed.append(name)
        for names in self.pool.values():
            for name in names:
                if name not in placed:
                    self.hide(name)
        self.cell.wait(1.0)
        return [dict(name=n, mode=mode) for n in placed]

    def line_entries(self) -> list[dict]:
        """벨트 위에 하나씩 흩어 놓는다 (줄 세우는 중이거나 굴린 뒤). 벨트 방향으로 겹치지 않게."""
        products = list(self.pool)
        n = int(self.rng.integers(2, 6))
        xs = sorted(self.rng.uniform(-200, 200, n))
        out, last = [], -1e9
        for x in xs:
            if x - last < 60:
                continue
            last = x
            product = int(self.rng.choice(products))
            out.append({"product": product, "xy": [float(x), float(self.rng.uniform(-35, 35))], "layer": 0, "z": 0,
                        "yaw": float(self.rng.choice([0, 180]) + self.rng.normal(0, 8 if self.rng.random() < 0.7 else 40)),
                        "roll": math.pi / 2 if self.rng.random() < 0.15 else 0.0})
        return out

    def light(self) -> dict:
        dome = float(self.rng.uniform(300, 650))
        key = float(self.rng.uniform(500, 1300))
        rot = (float(self.rng.uniform(15, 55)), float(self.rng.uniform(-40, 40)), 0.0)
        self.dome.GetIntensityAttr().Set(dome)
        self.key.GetIntensityAttr().Set(key)
        UsdGeom.XformCommonAPI(self.key).SetRotate(Gf.Vec3f(*rot))
        return {"dome": dome, "key": key, "key_rotate": rot}

    def masks(self, seg, names: list[str]) -> np.ndarray:
        """instance_id_segmentation을 박스 번호(names 순서 + 1) 마스크로 바꾼다. 박스 아래의 메시는 모두 그 박스로 본다."""
        ids, labels = seg
        out = np.zeros(ids.shape[:2], np.uint16)
        for i, path in labels.items():
            parts = str(path).split("/")
            if "Boxes" in parts and parts.index("Boxes") + 1 < len(parts):
                name = parts[parts.index("Boxes") + 1]
                if name in names:
                    out[ids == i] = names.index(name) + 1
        return out

    def shoot(self, sample: int, info: list[dict], light: dict) -> dict:
        names = [d["name"] for d in info]
        top = self.cell.shoot("top", depth=True, segment=True)
        assist = self.cell.shoot("assist", segment=True)
        stem = OUT / f"{sample:05d}"
        cv2.imwrite(f"{stem}_top.png", top["rgb"][..., ::-1])
        np.save(f"{stem}_top_depth.npy", (top["depth"] * 1000).astype(np.float16))
        cv2.imwrite(f"{stem}_top_mask.png", self.masks(top["seg"], names))
        cv2.imwrite(f"{stem}_assist.png", cv2.resize(assist["rgb"][..., ::-1], ASSIST_RES, interpolation=cv2.INTER_AREA))
        cv2.imwrite(f"{stem}_assist_mask.png", cv2.resize(self.masks(assist["seg"], names), ASSIST_RES, interpolation=cv2.INTER_NEAREST))
        boxes = []
        for d in info:
            b = self.cell.box(d["name"])
            m = self.cell.meta[d["name"]]
            boxes.append({"name": d["name"], "product": m["product"], "type": self.cfg["products"][m["product"]]["type"],
                          "size": list(m["size"]), "barcode": m["barcode"], "center": [round(float(v), 2) for v in b.center],
                          "rot": np.round(b.rot, 5).tolist(), "height": round(float(b.center[2] - self.z0), 2)})
        return {"sample": sample, "mode": info[0]["mode"] if info else None, "light": light, "boxes": boxes}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("workcell_line.yaml")
    scenes = Scenes(cfg)
    meta, t0 = [], time.time()
    for sample in range(args.samples):
        light = scenes.light()
        info = scenes.place(sample)
        meta.append(scenes.shoot(sample, info, light))
        if sample % 20 == 0 or sample == args.samples - 1:
            (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            print(f"[데이터] {sample + 1}/{args.samples}장, 장당 {(time.time() - t0) / (sample + 1):.1f}초", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        ws.simulation_app.close()
