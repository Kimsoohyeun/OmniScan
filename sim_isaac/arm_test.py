"""팔 두 대의 손끝 오차와 자세 유지 시험 (창 없이 실행).

실행: python sim_isaac/arm_test.py
작업에 쓰는 자리마다 식으로 푼 관절각을 보내고, Isaac Sim이 계산한 그리퍼 자세에서 손끝 위치를 재어 목표와 비교한다.
통과 기준: 도착했을 때와 5초 동안의 손끝 오차가 모두 2mm 이하.
"""

from __future__ import annotations

import math
import sys

if "--headless" not in sys.argv:
    sys.argv.append("--headless")  # workcell_scene을 불러오는 순간 Isaac Sim이 켜진다
import workcell_scene as ws
import numpy as np
import yaml
from arms import ArmDriver
from box_model import wxyz_to_matrix
from isaacsim.core.experimental.prims import RigidPrim
from so101 import grip_offset

HOLD_SECONDS = 5.0
TOLERANCE_MM = 2.0
WIDTH = 40.0


def link_path(stage, arm: str, link: str) -> str:
    return next(str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith(f"/World/{arm}/") and p.GetName() == link)


def grip_point(gripper: RigidPrim) -> np.ndarray:
    p, q = (np.asarray(a.numpy(), float).reshape(-1) for a in gripper.get_world_poses())
    return p * 1000 + wxyz_to_matrix(q) @ grip_offset(WIDTH)


def main() -> bool:
    cfg = yaml.safe_load((ws.HERE / "workcell.yaml").read_text(encoding="utf-8"))
    cfg["pile"], cfg["slot_box"], cfg["table_box"] = [], None, None
    s, _, _ = ws.build_workcell(cfg)
    ws.app_utils.play()
    ws.step(2)
    z = cfg["plane_height"]
    spots = {"트레이 왼쪽": (-60, 60), "트레이 가운데": (0, 0), "트레이 오른쪽": (60, -60)}
    both = spots | {"스캔 슬롯": cfg["scan_slot_xy"], "턴테이블": cfg["turntable"]["center_xy"]}
    isolation = {f"격리 {t['name']}": t["xy"] for t in cfg["isolation"]["trays"]}
    ok = True
    drivers = {n: ArmDriver(n, cfg, f"/World/{n}", lambda: ws.step(1)) for n in ("arm1", "arm2")}
    grippers = {n: RigidPrim(link_path(s.stage, n, "gripper_link")) for n in drivers}
    for name, targets in (("arm1", both), ("arm2", both | isolation)):
        arm, gripper = drivers[name], grippers[name]
        for place, (x, y) in targets.items():
            for height in (35, 75):
                target = np.array([x, y, z + height], float)
                q = next((q for yaw in (0, math.pi / 2, math.pi, -math.pi / 2)
                          if (q := arm.kin.solve_down(target, yaw, WIDTH)) is not None), None)
                if q is None:
                    print(f"[오차] {name} {place} 높이 {height}: 닿지 않음", flush=True)
                    ok = False
                    continue
                arm.move(q)
                arm.wait(0.3)
                first = float(np.linalg.norm(grip_point(gripper) - target))
                worst = first
                for _ in range(round(HOLD_SECONDS * 60)):
                    ws.step(1)
                    worst = max(worst, float(np.linalg.norm(grip_point(gripper) - target)))
                model = float(np.linalg.norm(arm.kin.grip(arm.joints()[:5], WIDTH)[:3, 3] - grip_point(gripper)))
                good = worst <= TOLERANCE_MM
                ok &= good
                print(f"[오차] {name} {place} 높이 {height}: 도착 {first:.2f}mm, 5초 동안 최대 {worst:.2f}mm, "
                      f"기구학 식과 Isaac의 차이 {model:.3f}mm {'OK' if good else '초과'}", flush=True)
        arm.park()
    print(f"[오차] 결과: {'통과' if ok else '실패'}", flush=True)
    return ok


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()  # 종료 과정에서 오류 내용이 사라지지 않게 먼저 출력한다
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        ws.simulation_app.close()
