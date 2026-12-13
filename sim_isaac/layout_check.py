"""배치 확인: 박스를 들고 2층 더미를 넘을 수 있는지, 바닥면과 옆면을 검사 카메라에 보여줄 수 있는지 계산한다.

실행 (Isaac Sim 필요 없음): python sim_isaac/layout_check.py
받침 높이(arm_riser)를 바꿔 가며 같은 계산을 되풀이한다. 충돌은 박스와 더미의 높이만 본다.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml
from so101 import FINGER_TIP_Z, GRIP_DEPTH, So101, rot_z

HERE = Path(__file__).resolve().parent
RISERS = (0, 20, 40, 50, 60, 80)
CARRY_MARGIN = 10  # 든 박스 아랫면과 더미 윗면 사이에 두려는 여유
BAR_MM = 0.33
MIN_PX_PER_BAR = 2.0
MAX_VIEW_ANGLE = 45  # 면을 비스듬히 볼 때 허용하는 각 (deg). 편 뒤 읽으므로 스캔 카메라와 같은 45도까지 본다


def box_corners(size, grip: np.ndarray, grip_height: float) -> np.ndarray:
    """잡은 박스의 꼭짓점 8개. 박스 길이는 손가락 방향과 직각, 잡는 점은 박스 바닥에서 grip_height."""
    length, width, height = size
    local = np.array([[x, y, z] for x in (-width / 2, width / 2) for y in (-length / 2, length / 2)
                      for z in (-grip_height, height - grip_height)])
    return grip[:3, 3] + local @ grip[:3, :3].T


def lift_height(arm: So101, cfg: dict, radius: float, pitches) -> tuple[float, float]:
    """어깨축에서 radius만큼 떨어진 곳에서 든 박스의 아랫면을 가장 높이 올린 높이(벨트 기준)와 그때의 pitch(도)."""
    size = cfg["box"]["size"]
    grip_h = size[2] - cfg["grasp"]["depth"] + GRIP_DEPTH
    out = cfg["plane_height"]
    best = (-math.inf, 90.0)
    direction = rot_z(arm.facing) @ np.array([1.0, 0, 0])
    for pitch in pitches:
        for z in np.arange(out + 10, out + 300, 2.0):
            point = arm.axis * [1, 1, 0] + direction * radius + [0, 0, z]
            for spin in (math.pi / 2, 0.0):
                q = arm.solve(point, math.radians(pitch), spin, size[1])
                if q is None:
                    continue
                low = float(box_corners(size, arm.grip(q, size[1]), grip_h)[:, 2].min()) - out
                if low > best[0]:
                    best = (low, float(pitch))
    return best


def inspect_eye(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """검사 카메라의 위치와 보는 방향. workcell_scene.py와 같은 식."""
    ins, (tx, ty) = cfg["cameras"]["inspect"], cfg["turntable"]["center_xy"]
    target = np.array([tx, ty, cfg["plane_height"] + cfg["box"]["size"][2] / 2])
    e = math.radians(ins["elevation"])
    eye = target + ins["distance"] * np.array([-math.cos(e), 0, math.sin(e)])
    return eye, (target - eye) / ins["distance"]


def face_view(eye, look, center, normal, cam: dict, half: float = 20.0) -> dict | None:
    """면 하나가 카메라에 어떻게 보이는지. 화면 밖이거나 뒷면이면 None."""
    ray = center - eye
    depth = float(ray @ look)
    dist = float(np.linalg.norm(ray))
    angle = math.degrees(math.acos(np.clip(-ray @ normal / dist, -1, 1)))
    if depth <= 0 or angle >= 90:
        return None
    w, h = cam["resolution"]
    focal = w / 2 / math.tan(math.radians(cam["hfov"] / 2))
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(look, right)
    u, v = focal * (ray @ right) / depth, focal * (ray @ down) / depth
    margin = focal * half / depth
    if abs(u) + margin > w / 2 or abs(v) + margin > h / 2:
        return None
    return {"px_per_bar": focal / depth * BAR_MM * math.cos(math.radians(angle)), "angle": angle, "dist": dist}


def best_views(arm: So101, cfg: dict) -> dict[str, tuple]:
    """Arm 2가 든 박스의 면마다 검사 카메라에 가장 잘 보이는 자세를 찾는다."""
    size, cam = cfg["box"]["size"], cfg["cameras"]["inspect"]
    width, grip_h = size[1], size[2] - cfg["grasp"]["depth"] + GRIP_DEPTH
    eye, look = inspect_eye(cfg)
    faces = {  # 잡는 점 좌표에서 본 면의 중심과 법선
        "bottom": (np.array([0, 0, -grip_h]), np.array([0, 0, -1.0])),
        "front": (np.array([0, size[0] / 2, size[2] / 2 - grip_h]), np.array([0, 1.0, 0])),
        "back": (np.array([0, -size[0] / 2, size[2] / 2 - grip_h]), np.array([0, -1.0, 0])),
    }
    clear = cfg["plane_height"] + CARRY_MARGIN
    best: dict[str, tuple] = {}
    for x in range(-260, -59, 20):
        for y in range(-60, 141, 20):
            for z in range(int(clear) + 30, 300, 15):
                for pitch in range(-30, 91, 15):
                    for spin_deg in range(-150, 181, 30):
                        q = arm.solve((x, y, z), math.radians(pitch), math.radians(spin_deg), width)
                        if q is None:
                            continue
                        t = arm.grip(q, width)
                        if box_corners(size, t, grip_h)[:, 2].min() < clear:
                            continue
                        for face, (c, n) in faces.items():
                            view = face_view(eye, look, t[:3, 3] + t[:3, :3] @ c, t[:3, :3] @ n, cam)
                            if view is None:
                                continue
                            score = view["px_per_bar"]
                            if face not in best or score > best[face][0]["px_per_bar"]:
                                best[face] = (view, (x, y, z), pitch, spin_deg, q)
    return best


def main() -> None:
    cfg = yaml.safe_load((HERE / "workcell.yaml").read_text(encoding="utf-8"))
    box_h = cfg["box"]["size"][2]
    pile = 2 * box_h
    need = pile + CARRY_MARGIN
    print(f"손가락 끝은 잡는 점보다 {GRIP_DEPTH}mm 아래, 잡는 깊이 {cfg['grasp']['depth']}mm, 끝의 z {FINGER_TIP_Z}mm")
    print(f"필요한 높이: 든 박스의 아랫면이 벨트에서 {need}mm 위 (2층 더미 {pile} + 여유 {CARRY_MARGIN})")
    radii = (100, 130, 160, 190, 220)
    for riser in RISERS:
        arm = So101(cfg["arm2"]["axis_xy"], cfg["arm2"]["facing"], cfg["plane_height"] + riser)
        down = [lift_height(arm, cfg, r, [90])[0] for r in radii]
        tilt = [lift_height(arm, cfg, r, range(30, 91, 10)) for r in radii]
        print(f"[받침 {riser:2d}mm] 수직 자세 " + ", ".join(f"r{r}:{v:.0f}" for r, v in zip(radii, down))
              + " | 기울인 자세 " + ", ".join(f"r{r}:{v:.0f}({p:.0f}도)" for r, (v, p) in zip(radii, tilt)))
        for name, key, xy, z in (("Arm 1 턴테이블", "arm1", cfg["turntable"]["center_xy"], 0),
                                 ("Arm 2 스캔 슬롯", "arm2", cfg["scan_slot_xy"], 0)):
            a = So101(cfg[key]["axis_xy"], cfg[key]["facing"], cfg["plane_height"] + riser)
            grip_h = box_h - cfg["grasp"]["depth"] + GRIP_DEPTH
            low = [up for up in range(0, 60, 2) if a.solve_down((*xy, cfg["plane_height"] + z + grip_h + up), 0.0, 40) is not None
                   or a.solve_down((*xy, cfg["plane_height"] + z + grip_h + up), math.pi / 2, 40) is not None]
            print(f"    {name}: 수직으로 놓고 들어 올릴 수 있는 높이 {f'{min(low)}~{max(low)}mm' if low else '없음'}")
        if riser not in (0, cfg["arm_riser"]):
            continue  # 면 보여주기는 오래 걸려 받침이 없을 때와 지금 설정만 계산한다
        for face, (view, at, pitch, spin, _) in best_views(arm, cfg).items():
            ok = view["px_per_bar"] >= MIN_PX_PER_BAR and view["angle"] <= MAX_VIEW_ANGLE
            print(f"    {face}: 막대당 {view['px_per_bar']:.1f}px, 비스듬한 각 {view['angle']:.0f}도, 거리 {view['dist']:.0f}mm, "
                  f"위치 {at}, pitch {pitch}도, spin {spin}도 {'OK' if ok else '부족'}")


if __name__ == "__main__":
    main()
