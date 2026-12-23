"""스캔 슬롯에 박스가 비뚤게 놓여도 바코드가 읽히는지 시험 (창 없이 실행).

실행: C:\\isaacsim\\python.bat sim_isaac\\scan_test.py

스캔 카메라는 팔과 부딪히지 않게 비스듬히 달려 있어서 바코드가 찌그러져 보인다.
카메라 위치를 알고 있으므로, 박스 윗면을 바로 위에서 본 모양으로 편 뒤 읽는다.
"""

from __future__ import annotations

import sys

if "--headless" not in sys.argv:
    sys.argv.append("--headless")  # workcell_scene을 불러오는 순간 Isaac Sim이 켜진다
import workcell_scene as ws
import cv2
import yaml
from box_model import ean13
from scan_geometry import HALF_MM, PX_PER_MM, flatten_top

# 막대가 카메라 쪽으로 뻗은 방향에서 벗어난 각도 (deg)
OFF_ANGLES = (0, 11, 26, 41, 56, 71, 90, 101, 116, 131, 146, 161, 180)


def main() -> None:
    cfg = yaml.safe_load((ws.HERE / "workcell.yaml").read_text(encoding="utf-8"))
    scan = cfg["cameras"]["scan"]
    want = ean13(cfg["slot_box"]["product"])[0]
    detector = cv2.barcode.BarcodeDetector()
    count = [0, 0]
    for off in OFF_ANGLES:
        cfg["slot_box"]["yaw"] = 90 - off
        _, cams, _ = ws.build_workcell(cfg)
        ws.app_utils.play()
        ws.step(40)
        ws.capture({"scan": cams["scan"]})
        image = cv2.imread(str(ws.OUT / "scan.png"))
        flat = flatten_top(image, scan["distance"], scan["elevation"], scan["hfov"])
        read = [detector.detectAndDecode(im)[0] == want for im in (image, flat)]
        count = [n + r for n, r in zip(count, read)]
        print(f"[스캔] {off:3d}도 틀어짐: 원본 {'읽음' if read[0] else '실패'}, 편 뒤 {'읽음' if read[1] else '실패'}", flush=True)
        ws.app_utils.stop()
        ws.step(1)
    print(f"[스캔] 합계: 원본 {count[0]}/{len(OFF_ANGLES)}, 편 뒤 {count[1]}/{len(OFF_ANGLES)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        ws.simulation_app.close()
