"""SO-101 관절 좌표 변환과 LeRobot 입출력. CLI는 위치만 읽는다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from so101 import GRIPPER, JOINTS

READ_SLACK = 3.0  # 읽을 때만 허용하는 기준 자세 바깥(도, 그리퍼는 0~100 단위). 대기 자세가 관절 끝(-100도)이라 읽은 값이 조금씩 넘나든다
FIELDS = tuple(f"{name}.pos" for name in (*JOINTS, GRIPPER))


def vector(values):
    data = np.asarray(values, dtype=float)
    if data.shape != (len(FIELDS),) or not np.isfinite(data).all():
        raise ValueError("유한한 SO-101 관절 6개 값을 지정하세요.")
    return data


def positions(values):
    return vector([values[key] for key in FIELDS])


class JointMap:
    """관절별 두 실측 기준점 사이를 변환한다. 접속 상태와 무관하다."""

    def __init__(self, robot_id, model_deg, follower):
        if not isinstance(robot_id, str) or not robot_id.strip():
            raise ValueError("보정에 사용할 SO-101 ID가 필요합니다.")
        self.robot_id = robot_id
        self.model_deg = np.stack([vector(row) for row in model_deg])
        self.follower = np.stack([vector(row) for row in follower])
        for pair in (self.model_deg, self.follower):
            if pair.shape != (2, len(FIELDS)) or np.any(pair[0] == pair[1]):
                raise ValueError("모든 관절에서 서로 다른 두 보정 위치가 필요합니다.")
        if np.any((self.follower[:, -1] < 0) | (self.follower[:, -1] > 100)):
            raise ValueError("LeRobot 그리퍼 범위는 0~100입니다.")

    @staticmethod
    def _convert(values, source, dest, slack=0.0):
        values = vector(values)
        low, high = source.min(axis=0), source.max(axis=0)
        # 각도와 라디안 왕복 변환으로 생기는 끝점 반올림 오차만 허용한다.
        if np.any(values < low - slack - 1e-9) or np.any(values > high + slack + 1e-9):
            raise ValueError("보정할 때 측정한 관절 범위를 벗어났습니다.")
        values = np.clip(values, low - slack, high + slack)
        return dest[0] + (values - source[0]) * (dest[1] - dest[0]) / (source[1] - source[0])

    def encode(self, radians):
        target = self._convert(np.rad2deg(vector(radians)), self.model_deg, self.follower)
        return dict(zip(FIELDS, map(float, target)))

    def decode(self, observation):
        """읽은 위치를 모델 각도로 바꾼다. 보내는 목표(encode)는 기준 자세 안쪽만 된다."""
        return np.deg2rad(self._convert(positions(observation), self.follower, self.model_deg, READ_SLACK))

    def nearest(self, radians):
        """보낼 수 있는 가장 가까운 각도(rad)."""
        return np.clip(vector(radians), *np.deg2rad([self.model_deg.min(axis=0), self.model_deg.max(axis=0)]))


class SO101Control:
    """이미 연결된 LeRobot follower를 감싼다. 동작 목표는 모델의 라디안 순서다."""

    def __init__(self, follower, joint_map, max_step):
        if (not follower.is_connected or not follower.config.use_degrees
                or follower.id != joint_map.robot_id or not follower.is_calibrated):
            raise ValueError("같은 ID로 보정하고 degree 모드로 연결한 follower가 필요합니다.")
        self.follower = follower
        self.joint_map = joint_map
        self.max_step = vector(max_step)
        if np.any(self.max_step <= 0):
            raise ValueError("한 번에 허용할 축별 목표 변화량은 양수여야 합니다.")

    def joints(self):
        return self.joint_map.decode(self.follower.get_observation())

    def send(self, radians, *, step_reference=None):
        """기준 위치에서 너무 먼 목표는 거절한다. 생략하면 현재 위치를 읽는다."""
        action = self.joint_map.encode(radians)
        if step_reference is None:
            step_reference = self.follower.get_observation()
        self.joint_map.decode(step_reference)
        if np.any(np.abs(positions(action) - positions(step_reference)) > self.max_step):
            raise ValueError("기준 위치에서 허용된 1회 이동량을 넘었습니다.")
        return self.joint_map.decode(self.follower.send_action(action))


def read_follower(port, robot_id):
    """일반 follower.connect() 대신 버스만 열어 위치와 보정 일치 여부를 읽는다."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    follower = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
    if not follower.calibration:
        raise ValueError(f"먼저 해당 ID의 LeRobot 보정이 필요합니다. {follower.calibration_fpath}")
    follower.bus.connect()
    try:
        if not follower.is_calibrated:
            raise ValueError("LeRobot 보정 파일과 모터 보정이 일치하지 않습니다.")
        raw = follower.bus.sync_read("Present_Position")
        return dict(zip(FIELDS, map(float, positions({f"{key}.pos": v for key, v in raw.items()}))))
    finally:
        follower.bus.disconnect(disable_torque=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--mapping", type=Path, help="실측 관절 보정 JSON 경로")
    args = parser.parse_args()
    try:
        joint_map = JointMap(**json.loads(args.mapping.read_text())) if args.mapping else None
        if joint_map and joint_map.robot_id != args.id:
            raise ValueError("관절 보정 파일의 SO-101 ID가 다릅니다.")
        observation = read_follower(args.port, args.id)
        report = {"robot_id": args.id, "follower_positions": observation}
        if joint_map:
            report["model_deg"] = np.rad2deg(joint_map.decode(observation)).tolist()
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
