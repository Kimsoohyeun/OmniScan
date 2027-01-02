"""받침과 손·상자의 여유를 실제 명령과 같은 관절 보간 경로에서 검사한다."""

from functools import lru_cache
import math

import numpy as np

from arm_motion import line_points
from arm_stands import STAND_CLEAR
from normal_spot import gaps
from so101 import FIXED_GAP, PUSHER_X, collision_boxes, finger_spec, finger_tip_z, hand_parts

# 각 관절 보간 구간에서 끝점을 포함한다. 제어 주기의 완급은 지나는 관절 경로를 바꾸지 않는다.
JOINT_STEP = math.radians(1.0)
OPEN_ALLOWANCE = 4.0  # 정한 상자 폭과 고정 손가락의 여유 외에 움직이는 턱 쪽에 남기는 최소 틈


def solve_path(solve, points):
    qs = []
    for point in points:
        q = solve(point)
        if q is None:
            return None
        qs.append(q)
    return qs


def solve_line(solve, start, end):
    return solve_path(solve, line_points(start, end)[0])


def joint_samples(path):
    qs = np.asarray(path)
    delta = np.diff(qs, axis=0)
    if not len(delta):
        return qs
    counts = np.maximum(1, np.ceil(np.abs(delta).max(axis=1) / JOINT_STEP).astype(int))
    segments = np.repeat(np.arange(len(delta)), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    fractions = (np.arange(len(segments)) - first + 1) / counts[segments]
    return np.vstack((qs[0], qs[segments] + delta[segments] * fractions[:, None]))


def box_transform(box):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = box.rot, box.center
    return pose


class StandMotion:
    def __init__(self, cfg, name, kin, stands):
        self.kin = kin
        self.stands = tuple(stands)
        self.lo = np.array([b.center - b.size / 2 for b in stands])
        self.hi = np.array([b.center + b.size / 2 for b in stands])
        self.trim, self.thickness = finger_spec(cfg)
        boxes = collision_boxes(self.trim, self.thickness)
        self.fixed = [(link, np.array(c), np.eye(3), np.array(s) / 2) for link in
                      ("upper_arm_link", "lower_arm_link", "wrist_link") for _, c, s, _ in boxes[link]]
        wrist = (cfg.get("cameras") or {}).get("wrist")
        if wrist and wrist.get("mount", "arm2") == name:
            self.fixed.extend(("gripper_link", np.array(c), np.eye(3), np.array(s) / 2)
                              for c, s in ((wrist["eye"], (34, 34, 34)), ((2.5, 55, -7), (36, 67, 44))))
        if blade := cfg[name].get("pusher"):
            width, thick, height = blade
            self.fixed.append(("gripper_link", np.array([PUSHER_X - thick / 2, 0, finger_tip_z(self.trim) + height / 2]),
                               np.eye(3), np.array([thick, width, height]) / 2))

    def _clear(self, centers, rotations, half):
        """먼 표본은 셀 좌표 AABB로 제외하고, 가까운 것만 3D 분리축으로 잰다."""
        radii = np.abs(rotations) @ half
        far = np.maximum(self.lo - (centers + radii)[:, None, :], (centers - radii)[:, None, :] - self.hi)
        nearby = np.any(np.all(far < STAND_CLEAR, axis=-1), axis=0)
        if not np.any(nearby):
            return True
        for j in np.flatnonzero(nearby):
            close = np.all(far[:, j] < STAND_CLEAR, axis=1)
            parts = [(c, r, half) for c, r in zip(centers[close], rotations[close])]
            if gaps(parts, [self.stands[j]]).min() < STAND_CLEAR:
                return False
        return True

    def _fixed_free(self, links, part):
        link, c, r, h = part
        pose = links[link]
        return self._clear(pose[:, :3, :3] @ c + pose[:, :3, 3], pose[:, :3, :3] @ r, h)

    def path_free(self, path, jaw, held=None):
        """held: 그리퍼 링크에서 본 상자 자세와 상자의 반 크기."""
        poses = joint_samples(path)
        if held is None:
            return self._empty_free(tuple(map(tuple, poses)), jaw)
        return self._path_free(poses, jaw, held)

    @lru_cache(maxsize=512)
    def _empty_free(self, poses, jaw):
        return self._path_free(np.asarray(poses), jaw, None)

    def _path_free(self, poses, jaw, held):
        links = self.kin.link_path(poses)
        parts = [*self.fixed, *(("gripper_link", c, r, h) for _, c, r, h in hand_parts(jaw, self.trim, self.thickness))]
        if held is not None:
            box, half = held
            parts.append(("gripper_link", box[:3, 3], box[:3, :3], half))
        return all(self._fixed_free(links, part) for part in parts)

    def jaw_free(self, q, start, end):
        pose = self.kin.links(q)["gripper_link"]
        n = max(1, math.ceil(abs(end - start) / JOINT_STEP))
        samples = [hand_parts(float(jaw), self.trim, self.thickness) for jaw in np.linspace(start, end, n + 1)]
        rot = pose[:3, :3]
        for parts in zip(*samples):
            _, c, r, h = zip(*parts)
            if not self._clear(np.array(c) @ rot.T + pose[:3, 3], rot @ np.array(r), h[0]):
                return False
        return True

    def pick_free(self, start, point, yaw, tcp_open, tcp_hold, opened, holding, closed, box, approach=60.0):
        kin = self.kin
        above = point + [0, 0, approach]
        f = [math.cos(yaw), math.sin(yaw), 0.0]
        solve_open = lambda p: kin.solve_down(p, yaw, tcp_open)
        solve_hold = lambda p: kin.solve_down(p, yaw, tcp_hold)
        q_above = solve_open(above)
        q_at = solve_hold(point)
        if q_above is None or q_at is None:
            return False
        # 먼저 손이 가장 낮은 경로를 확인한다. 여기서 막히면 접근·들림은 계산할 필요가 없다.
        descent = solve_line(solve_open, above, point)
        touch = solve_line(solve_hold, point - np.array(f) * FIXED_GAP, point)
        lift = solve_line(solve_hold, point, point + [0, 0, 30])
        if descent is None or touch is None or lift is None:
            return False
        if not self.path_free([*descent, *touch], opened) or not self.jaw_free(q_at, opened, closed):
            return False
        hand = kin.links(q_at)["gripper_link"]
        held = np.linalg.solve(hand, box_transform(box)), np.asarray(box.size, float) / 2
        return (self.path_free([q_at, *lift], holding, held)
                and self.path_free([start[:-1], q_above, descent[0]], opened)
                and self.jaw_free(start[:-1], float(start[-1]), opened))
