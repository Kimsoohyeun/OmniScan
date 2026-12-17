"""벨트 좌표계(mm)의 RGB-D 외부 보정과 SO-101 관절 유격 모델."""
import numpy as np


def fit_camera(camera_mm, belt_mm):
    """카메라 좌표(우·하·전방)와 벨트 기준점의 대응으로 강체 변환을 구한다."""
    a, b = np.asarray(camera_mm, float), np.asarray(belt_mm, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 4:
        raise ValueError("대응하는 3D 기준점 4개 이상 필요")
    if not np.isfinite([a, b]).all() or np.any(a[:, 2] <= 0):
        raise ValueError("기준점 깊이 또는 좌표 오류")
    x, y = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    if s[1] < 1e-4 * s[0] or s[1] == 0:
        raise ValueError("기준점을 두 축에 걸쳐 배치하세요")
    rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    eye = b.mean(0) - a.mean(0) @ rot
    if eye[2] <= b[:, 2].max() or rot[2, 2] >= 0:
        raise ValueError("상부 카메라 축과 대응 순서를 확인하세요")
    errors = np.linalg.norm(a @ rot + eye - b, axis=1)
    return eye, rot, errors


def extrinsics(eye, rot, z0):
    eye = np.asarray(eye) - [0, 0, z0]
    return dict(eye=eye.tolist(), target=(eye + 600 * rot[2]).tolist(), up=(-rot[1]).tolist())


class JointPlay:
    """명령 방향 반전 시 유격 폭을 되짚을 때까지 출력이 유지되는 준정적 모델."""
    def __init__(self, initial, bias_deg, backlash_deg):
        self.output = np.array(initial, float)
        self.bias = np.deg2rad(bias_deg)
        self.half = np.deg2rad(backlash_deg) / 2
        if (self.bias.shape != self.output.shape or self.half.shape != self.output.shape
                or not np.isfinite([self.bias, self.half]).all() or (self.half < 0).any()):
            raise ValueError("관절별 영점과 음수가 아닌 유격 폭을 지정하세요")

    def step(self, target, lower, upper):
        self.output = np.clip(self.output, target - self.half, target + self.half)
        return np.clip(self.output + self.bias, lower, upper)


def calibration_report(train, check, z0):
    """각 행은 카메라 xyz, 벨트면 기준 xyz(mm). 검증점은 적합에서 제외한다."""
    train = np.asarray(train, float)
    check = np.asarray(check, float)
    for data in (train, check):
        if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all() or np.any(data[:, 2] <= 0):
            raise ValueError("카메라 xyz와 벨트 xyz 여섯 열을 mm 단위로 입력하세요")
    if not len(check) or not np.isfinite(z0):
        raise ValueError("별도 검증점과 유효한 벨트 높이가 필요합니다")
    if len(np.unique(np.vstack((train, check))[:, 3:], axis=0)) != len(train) + len(check):
        raise ValueError("기준점과 검증점에 서로 다른 위치를 사용하세요")
    origin = np.array([0, 0, z0])
    eye, rot, residual = fit_camera(train[:, :3], train[:, 3:] + origin)
    if eye[2] <= z0 or rot[2, 2] >= 0:
        raise ValueError("카메라가 벨트 위에서 아래를 보는지, 축 방향과 대응 순서를 확인하세요")
    delta = check[:, :3] @ rot + eye - origin - check[:, 3:]
    return {"top": extrinsics(eye, rot, z0), "fit_mm": residual.tolist(),
            "check_delta_mm": delta.tolist(), "check_max_mm": float(np.linalg.norm(delta, axis=1).max())}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="상부 카메라 외부 보정 후보 출력 (설정 변경 없음)")
    parser.add_argument("train", help="헤더 없는 CSV: camera_xyz, belt_xyz (mm)")
    parser.add_argument("check", help="같은 형식의 별도 검증점 CSV")
    args = parser.parse_args()
    try:
        report = calibration_report(np.loadtxt(args.train, delimiter=",", ndmin=2),
                                    np.loadtxt(args.check, delimiter=",", ndmin=2), 0.0)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
