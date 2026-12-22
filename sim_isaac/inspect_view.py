"""위를 향한 검사 카메라의 빈 화면과 현재 RGB를 비교한다."""

import cv2
import numpy as np

COMPARE_WIDTH = 320  # 5MP 영상의 센서 잡음을 면적 평균하고, 넓은 가림의 윤곽은 남긴다.
EXPOSURE_SHIFT = 28  # 화면 전체 밝기를 보정하되, 화면 대부분을 덮은 물체까지 보정하지 않게 제한한다.
LUMA_CHANGE = 38  # 8비트 밝기가 이보다 덜 변하는 무채색 그림자는 가림에서 제외한다.
CHROMA_CHANGE = 18  # 밝기와 독립적인 채널 간 변화로 색이 있는 포장재도 잡는다.
BLOCKED_AREA = 0.005  # 비교 화면의 0.5% 미만인 작은 얼룩이나 가장자리 조각은 제외한다.


def inspect_blockage(empty: np.ndarray, current: np.ndarray) -> float:
    """가장 큰 연속 변화가 화면에서 차지하는 비율. 두 영상 모두 RGB 8비트다."""
    height, width = empty.shape[:2]
    res = (COMPARE_WIDTH, max(1, round(height * COMPARE_WIDTH / width)))
    bg = cv2.resize(empty, res, interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = cv2.resize(current, res, interpolation=cv2.INTER_AREA).astype(np.float32)
    delta = rgb - bg
    luma = delta.mean(axis=2)
    offset = np.clip(np.median(luma), -EXPOSURE_SHIFT, EXPOSURE_SHIFT)
    chroma = np.ptp(delta, axis=2)
    changed = (np.abs(luma - offset) > LUMA_CHANGE) | (chroma > CHROMA_CHANGE)
    # 고립된 잡음과 1~2픽셀짜리 윤곽 흔들림을 버린다.
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return float(stats[1:, cv2.CC_STAT_AREA].max(initial=0) / mask.size)
