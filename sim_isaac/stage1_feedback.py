"""시뮬레이터에서 명령 이후의 실제 결과를 측정한다. 동작 선택에는 쓰지 않는다."""


def landed_on_belt(box, belt, z0):
    """기존 벨트 이탈 기준과 동일하게 중심 좌표와 최저점으로 판단한다."""
    return (abs(box.center[0] - belt["center_x"]) <= belt["length"] / 2
            and abs(box.center[1]) <= belt["width"] / 2 and box.bottom >= z0 - 5)


def lifted_body(before, after, matched, threshold):
    """대응된 박스가 들리지 않았으면 실제로 상승한 박스를 찾아 쥠을 유지한다."""
    rises = {n: float(after[n] - z) for n, z in before.items() if n in after}
    if rises.get(matched, 0) > threshold:
        return matched, rises[matched]
    highest = max(rises, key=rises.get, default=None)
    if highest is not None and rises[highest] > threshold:
        return highest, rises[highest]
    return None, rises.get(matched, 0.0)
