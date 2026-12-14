"""카메라 배치 확인: 카메라마다 작업 자리가 화면 어디에 얼마나 크게 보이는지, Arm 2가 든 박스의 면을 검사 카메라에 보여줄 수 있는지 계산한다.

실행 (Isaac Sim 필요 없음): python sim_isaac/camera_check.py [--config workcell_line.yaml]
eye와 target을 직접 적은 카메라 설정(workcell_line.yaml)에 쓴다. 가려짐과 충돌은 보지 않는다. 렌더 영상으로 확인하려면
workcell_scene.py --capture --config workcell_line.yaml 을 돌린다.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from config import load_config
from layout_check import BAR_MM, MIN_PX_PER_BAR, box_corners
from so101 import GRIP_DEPTH, So101, finger_spec


class Camera:
    def __init__(self, c: dict, z0: float) -> None:
        self.eye = np.array(c["eye"], float) + [0, 0, z0]
        target = np.array(c["target"], float) + [0, 0, z0]
        self.look = (target - self.eye) / np.linalg.norm(target - self.eye)
        self.right = np.cross(self.look, c.get("up", (0, 0, 1)))
        self.right /= np.linalg.norm(self.right)
        self.down = np.cross(self.look, self.right)
        self.w, self.h = c["resolution"]
        self.focal = self.w / 2 / math.tan(math.radians(c["hfov"] / 2))

    def project(self, p) -> tuple[float, float, float]:
        """화면 좌표 (u, v)와 카메라 축 방향 깊이."""
        r = np.asarray(p, float) - self.eye
        z = float(r @ self.look)
        return self.focal * (r @ self.right) / z + self.w / 2, self.focal * (r @ self.down) / z + self.h / 2, z

    def inside(self, p, margin: float = 0.0) -> bool:
        u, v, z = self.project(p)
        m = self.focal * margin / z if z > 0 else 0
        return z > 0 and m <= u <= self.w - m and m <= v <= self.h - m

    def face(self, center, normal, half: float = 20.0) -> dict | None:
        """면 하나가 어떻게 보이는지. 뒷면이거나 화면 밖이면 None. 막대당 픽셀은 비스듬한 만큼 줄여 잡는다."""
        ray = np.asarray(center, float) - self.eye
        dist = float(np.linalg.norm(ray))
        angle = math.degrees(math.acos(np.clip(-ray @ normal / dist, -1, 1)))
        if angle >= 90 or not self.inside(center, half):
            return None
        depth = self.project(center)[2]
        return {"px_per_bar": self.focal / depth * BAR_MM * math.cos(math.radians(angle)), "angle": angle, "dist": dist}


def places(cfg: dict) -> dict[str, np.ndarray]:
    """작업 자리마다 박스 윗면 가운데 (턴테이블은 박스 옆면 가운데 높이)."""
    z0, (_, _, h) = cfg["plane_height"], cfg["box"]["size"]
    out = {"더미 윗면(2층)": np.array([*cfg["pile_zone_xy"], z0 + 2 * h]), "스캔 지점 윗면": np.array([*cfg["scan_slot_xy"], z0 + h]),
           "턴테이블 박스": np.array([*cfg["turntable"]["center_xy"], z0 + h / 2])}
    for t in cfg["isolation"]["trays"]:
        out[f"격리 {t['name']}"] = np.array([*t["xy"], z0])
    return out


def coverage(cfg: dict) -> None:
    for name, c in cfg["cameras"].items():
        if "mount" in c:  # 팔에 단 카메라는 자세가 바뀌므로 여기서 보지 않는다 (flow_line.py가 볼 자세를 찾는다)
            print(f"[{name}] {c['resolution'][0]}x{c['resolution'][1]}, {c['mount']}에 붙임 (건너뜀)")
            continue
        cam = Camera(c, cfg["plane_height"])
        print(f"[{name}] {c['resolution'][0]}x{c['resolution'][1]}, 수평 화각 {c['hfov']}도, 위치 {c['eye']} (벨트 윗면 기준)")
        for place, p in places(cfg).items():
            u, v, z = cam.project(p)
            if not cam.inside(p):
                print(f"    {place}: 화면 밖")
                continue
            px_mm = cam.focal / z
            mark = "바코드 가능" if px_mm * BAR_MM >= MIN_PX_PER_BAR else "바코드 부족"
            print(f"    {place}: 화면 ({u / cam.w:.2f}, {v / cam.h:.2f}), 거리 {np.linalg.norm(p - cam.eye):.0f}mm, "
                  f"{px_mm:.2f}px/mm, 정면으로 볼 때 막대당 {px_mm * BAR_MM:.2f}px ({mark})")


def presentation(cfg: dict, near: float, far: float, max_angle: float) -> None:
    """Arm 2가 수직으로 잡은 박스의 바닥·앞·뒤 면을 검사 카메라에 가장 크게 보여주는 자세. 거리는 초점을 맞출 범위로 묶는다."""
    c = cfg["cameras"]["inspect"]
    cam = Camera(c, cfg["plane_height"])
    size = cfg["box"]["size"]
    grip_h = size[2] - cfg["grasp"]["depth"] + GRIP_DEPTH
    trim, _ = finger_spec(cfg)
    arm = So101(cfg["arm2"]["axis_xy"], cfg["arm2"]["facing"], cfg["plane_height"] + cfg["arm_riser"], finger_trim=trim)
    faces = {"bottom": (np.array([0, 0, -grip_h]), np.array([0, 0, -1.0])),
             "front": (np.array([0, size[0] / 2, size[2] / 2 - grip_h]), np.array([0, 1.0, 0])),
             "back": (np.array([0, -size[0] / 2, size[2] / 2 - grip_h]), np.array([0, -1.0, 0]))}
    clear = cfg["plane_height"] + float(c.get("plate_z", 0.0)) + 15  # 든 박스 아랫면이 벨트·아크릴 판에서 15mm 위
    if cam.look[2] > 0.7:
        cx, cy = cam.eye[:2]
        xs, ys = range(int(cx) - 30, int(cx) + 31, 15), range(int(cy) - 30, int(cy) + 31, 15)
        zs = range(int(clear) + 35, int(clear) + 205, 15)
        near = min(near, 100.0)
    else:
        ax, ay = arm.axis[:2]
        xs, ys = range(int(ax) - 100, int(ax) + 101, 20), range(int(ay) - 210, int(ay) - 9, 20)
        zs = range(int(clear) + 40, int(clear) + 260, 15)
    best: dict[str, tuple] = {}
    for x in xs:
        for y in ys:
            for z in zs:
                for pitch in range(-30, 91, 15):
                    for spin in range(-150, 181, 30):
                        q = arm.solve((x, y, z), math.radians(pitch), math.radians(spin), size[1])
                        if q is None:
                            continue
                        t = arm.grip(q, size[1])
                        if box_corners(size, t, grip_h)[:, 2].min() < clear:
                            continue
                        for face, (fc, fn) in faces.items():
                            v = cam.face(t[:3, 3] + t[:3, :3] @ fc, t[:3, :3] @ fn)
                            if v and near <= v["dist"] <= far and v["angle"] <= max_angle and (
                                    face not in best or v["px_per_bar"] > best[face][0]["px_per_bar"]):
                                best[face] = (v, (x, y, z), pitch, spin)
    print(f"[Arm 2 → inspect] 든 박스의 면 보여주기 (카메라에서 {near:.0f}~{far:.0f}mm, 비스듬한 각 {max_angle:.0f}도 이하)")
    for face in faces:
        if face not in best:
            print(f"    {face}: 보여줄 자세 없음")
            continue
        v, at, pitch, spin = best[face]
        print(f"    {face}: 막대당 {v['px_per_bar']:.1f}px, 비스듬한 각 {v['angle']:.0f}도, 거리 {v['dist']:.0f}mm "
              f"(잡는 점 {at}, pitch {pitch}도, spin {spin}도)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="workcell_line.yaml")
    parser.add_argument("--near", type=float, default=200, help="면을 보여줄 때 카메라와의 최소 거리 (mm)")
    parser.add_argument("--far", type=float, default=340, help="최대 거리 (mm)")
    parser.add_argument("--max-angle", type=float, default=55)
    args = parser.parse_args()
    cfg = load_config(args.config)
    coverage(cfg)
    if "inspect" in cfg["cameras"]:  # 고정 검사 카메라가 있는 배치만
        presentation(cfg, args.near, args.far, args.max_angle)


if __name__ == "__main__":
    main()
