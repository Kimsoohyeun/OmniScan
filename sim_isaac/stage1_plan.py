"""상부 관측으로 Arm 1의 정렬 동작을 고른다. Isaac, 정답 라벨 없이 재생 가능하다."""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import replace

import cv2
import numpy as np

import perception as perc
from belt_split import split_options
from cell_logic import (FINGER_SPAN, FIXED_CLEAR, MAX_TILT, MOVING_CLEAR, PUSH_GAP, Box, GraspGeometryCache, Push, Tray,
                        _blocked, _sep_axis_overlap, covered, grasps, grip_depth, moved, pushes, rect)
from hand_clear import LIFT, NEIGHBOR_TOL, TARGET_TOL, overlap, place_hand, worst_overlap
from place_path import BELT_CLEAR, CLEAR_ABOVE, high_place_candidates, release_offset
from so101 import FIXED_GAP, GRIP_DEPTH, JAW_CLOSED, OPEN_GAP, end_open_gap, finger_spec, hand_parts, jaw_angle, jaw_gap_limits, pusher_tcp, rot_z

LINE_GAP = 20.0  # 늘어놓을 때 앞뒤 박스 사이 (벨트 방향)
LINE_GAP_TIGHT = 10.0  # LINE_GAP으로 놓을 자리가 없을 때의 간격
LINE_GAP_OK = 8.0  # 이만큼 떨어져 있으면 줄 선 것으로 본다 (놓은 자리가 몇 mm 어긋나도 다시 옮기지 않게)
YAW_OK = math.radians(12)  # 길이 방향이 벨트 방향에서 이만큼 안이면 맞춘 것으로 본다
Y_OK = 35.0  # 벨트 가운데에서 이만큼 안
SLOT_MIN_X = -180.0  # Arm 1이 놓는 자리 중 가장 상류 (벨트 시작 -225에서 80mm 박스의 반 길이와 여유를 뺀 자리)
BELT_END_CLEAR = 5.0  # 놓은 박스의 끝과 벨트 시작 사이
GUIDE_CLEAR = 1.5  # 벨트 옆 가이드 윗면과 손끝 사이 여유 (mm)
BELT_MOVE_MARGIN = 5.0  # 벨트 정지 오차와 인지 오차 여유 (mm)
PILE_MAX_TILT = math.radians(38.0)  # Stage 1에서 집을 것도 밀 것도 없을 때, 위층에 비스듬히 얹힌 박스를 집어 보는 최대 기운 각 (길이 축으로 기운 박스는 _span_along으로 가른다; seed 1, 15)
LINE_PUSH_DISTANCES = (10.0, 20.0, 30.0, 45.0)  # 벨트 위 밀기 거리 후보. 트레이(cell_logic.PUSH_DISTANCES, 3~5cm)보다 짧은 것도 둔다
PUSHER_FROM_FACE = (15.0, 31.0)  # Arm 1이 집으러 내려갈 때 푸셔 판이 박스 면에서 떨어진 범위 (arms.PUSHER_X, 판 두께 6, 내려갈 때 틈 6)
FORK_HEIGHT = 16.0  # 포크 밀기와 벨트 분리에서 손끝 기준점(손끝보다 4mm 위)의 벨트 위 높이. 턱 뿌리가 40mm 상자 윗면보다 3.6mm 위, 벌린 턱 끝(손끝보다 2.3mm 아래)이 옆 가이드 여유(9.5mm) 위로 지나간다
PUSH_FINGER_BACK = (15.0, 52.0)  # 밀 때 푸셔 앞면 뒤쪽(미는 반대 방향)으로 손가락·닫은 턱·쐐기 패드가 차지하는 범위 (실측 18.1~52.2mm, z0+6mm 이상)
PUSH_FINGER_HALF_W = 10.0  # 푸셔 뒤쪽 손가락·턱 반폭 (실측 ±8.7mm)
PUSH_ROOT_BACK = (35.0, 63.0)  # 밀 때 움직이는 턱 뿌리가 차지하는 범위 (실측 36.6~62.3mm, z0+37.8mm 이상)
PUSH_ROOT_HALF_W = 24.0  # 움직이는 턱 뿌리 반폭 (실측 ±23.2mm)
SHALLOW_DEPTHS = (14.0, 12.0)  # 기본 깊이(22mm)로 이웃의 낮은 박스에 막힐 때 쓰는 얕은 잡기 깊이 (seed 15)
DEFAULT_PUSH_LOOKAHEAD = 1  # 바로 집기가 늘지 않을 때 내다볼 밀기 수 (--push-lookahead)
PREP_PUSH_MAX = 4  # 한 실행에서 준비 밀기(바로는 집기가 늘지 않지만 다음 밀기를 여는 밀기)를 허용하는 횟수. 같은 박스를 오가며 미는 것을 막는다


def x_span(b: Box) -> tuple[float, float]:
    fp = b.footprint()
    return float(fp[:, 0].min()), float(fp[:, 0].max())


def stall_action(ready_left: int, human_remove: bool, retry_after_ready: bool, *, done_left: bool = False) -> str:
    """Stage 1이 막혔을 때(할 동작이 없거나 밀기만 이어짐) 다음 할 일.
    ready_first: 줄 선 상자부터 처리하고 다시 시도. 한 번에 하나씩 벨트를 떠나므로 줄 선 상자 수만큼만 되풀이된다.
    exit_done: 줄 선 상자가 없으면 판정이 끝난 상자를 내보내고 다시 시도한다.
    human: 사람이 하나를 치운다. give_up: 남은 것만 처리한다."""
    if retry_after_ready and ready_left:
        return "ready_first"
    if retry_after_ready and done_left:
        return "exit_done"
    return "human" if human_remove else "give_up"


class PlanBudget:
    def __init__(self, seconds: float):
        self.deadline = time.monotonic() + seconds

    def expired(self) -> bool:
        return time.monotonic() >= self.deadline

    @contextmanager
    def pause(self):
        """선택한 동작을 실행하는 시간은 계획 시간에서 뺀다."""
        paused = time.monotonic()
        try:
            yield
        finally:
            self.deadline += time.monotonic() - paused


class Stage1Planning:
    grasp_clear = None  # (고정 손가락 쪽, 움직이는 손가락 쪽) 비어 있어야 할 폭 mm. None이면 cell_logic 기본값 (--grasp-clear)
    push_lookahead = DEFAULT_PUSH_LOOKAHEAD
    _prep_pushes = 0  # 이번 실행에서 한 준비 밀기 수
    push_scorer = None  # 밀기 후보 점수 모델 (push_scorer.PushScorer, --push-model). None이면 규칙 순서

    def plan_budget(self) -> PlanBudget | None:
        seconds = self.cfg.get("stage1", {}).get("plan_time_limit_s")
        if seconds is None:
            return None
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("stage1.plan_time_limit_s는 0 이상의 초 또는 null이어야 합니다.")
        return PlanBudget(seconds)

    def is_layer0(self, b: Box) -> bool:
        """1층(벨트 바닥) 박스인가. 인지 모드에서는 깊이 잡음의 영향이 적은 perceive 분류 층을 쓴다."""
        if self.perception != "gt" and b.id in self._perc_layer:
            return self._perc_layer[b.id] == 0
        return b.bottom < self.z0 + 5

    def center_limit(self, b: Box) -> float:
        belt_width = self.cfg["belt"]["width"]
        half_width = b.dims[1] / 2
        if belt_width < 150.0:
            half_width = float(np.max(np.abs(b.footprint()[:, 1] - b.center[1])))
        return min(Y_OK, belt_width / 2 - half_width)

    def lined_up(self, boxes: list[Box], use_gt: bool = False) -> dict[str, bool]:
        """한 층이고, 길이 방향이 벨트 방향이고, 벨트 가운데 근처이고, 벨트 방향 구간이 다른 박스와 겹치지 않는가."""
        spans = {b.id: x_span(b) for b in boxes}
        ok = {}
        for b in boxes:
            lo, hi = spans[b.id]
            layer0 = (b.bottom < self.z0 + 5) if use_gt else self.is_layer0(b)
            flat = b.tilt < MAX_TILT and layer0 and not covered(b, boxes)
            square = b.dims[0] - b.dims[1] < 1  # 끝면으로 선 작은 박스는 위에서 보면 정사각형이라 90도 돌아도 같다
            aligned = abs(math.remainder(b.yaw, math.pi / 2 if square else math.pi)) < YAW_OK
            alone = all(o == b.id or h + LINE_GAP_OK <= lo or hi + LINE_GAP_OK <= l for o, (l, h) in spans.items())
            on_belt = not self.cfg.get("feed_stage_mm") or lo >= self.belt_start
            visible_clear = use_gt or b.id not in getattr(self, "side_blocked", set())
            ok[b.id] = on_belt and flat and aligned and abs(b.center[1]) <= self.center_limit(b) and alone and visible_clear
        return ok

    def slot_band(self) -> list[float]:
        """Arm 1이 박스를 벨트 가운데에 길이 방향으로 놓을 수 있는 x (손가락이 벨트 폭 방향)."""
        arm, tcp = self.kinematics["arm1"], self.grip_offset(self.size[1])
        xs = []
        for x in np.arange(SLOT_MIN_X, self.scan_xy[0], 5.0):
            for fy in (math.pi / 2, -math.pi / 2):
                if all(arm.solve_down([x, 0, z], fy, tcp) is not None for z in (self.z0 + self.grip_h + 1, self.z0 + self.grip_h + 70)):
                    xs.append(float(x))
                    break
        self.plan_log("Stage 1", f"Arm 1이 벨트 가운데에 놓을 수 있는 박스 가운데 x: {min(xs):.0f}~{max(xs):.0f}mm", band=[min(xs), max(xs)])
        return xs

    def _arm1_reaches_alone(self, b: Box) -> bool:
        """이웃을 치웠을 때 Arm 1이 이 박스에 닿을 수 있는가 (벨트 이동 안전 확인용)."""
        if b.tilt <= PILE_MAX_TILT:
            return bool(self.arm1_grasps(b, [b], max_tilt=max(MAX_TILT, min(PILE_MAX_TILT, b.tilt + 0.02))))
        upright = Box(b.id, b.product, np.array([b.center[0], b.center[1], self.z0 + b.dims[2] / 2]), rot_z(b.yaw), b.dims, "")
        return bool(self.arm1_grasps(upright, [upright], max_tilt=MAX_TILT))

    def _todo_safe_after_belt(self, todo: list[Box], dx: float) -> bool:
        """벨트를 dx만큼 움직인 뒤에도 아직 줄 서지 않은(todo) 박스가 Arm 1이 닿는 범위를 벗어나지 않는가."""
        if dx <= 0:
            return False
        max_slot = max(self.slot_xs)
        guarded_dx = dx + BELT_MOVE_MARGIN
        shift = np.array([guarded_dx, 0.0])
        for b in todo:
            if b.center[0] + guarded_dx > max_slot:
                return False
            if self._arm1_reaches_alone(b) and not self._arm1_reaches_alone(moved(b, shift)):
                return False
        return True

    def slot_min(self, half: float) -> float:
        """반 길이가 half인 박스를 놓을 수 있는 가장 상류 자리. 긴 박스는 벨트 시작 밖으로 나가지 않게 더 하류에 놓는다."""
        return max(SLOT_MIN_X, self.belt_start + half + BELT_END_CLEAR)

    def free_slot(self, boxes: list[Box], moving: str, max_x: float | None = None, check_depth: bool = False, *, off_belt: Box | None = None, available=None, budget=None) -> float | None:
        """moving을 놓을 빈자리. 다른 박스와 벨트 방향 구간이 LINE_GAP 이상 떨어진 곳 중 가장 하류. 없으면 간격을 좁혀 다시 찾는다.
        check_depth가 참(인지 모드)이면 같은 인지 호출의 잡음 깊이로 발자국 안에 미검출 박스가 없는지 한 번 더 확인한다."""
        spans = [x_span(o) for o in boxes if o.id != moving]
        target = next((o for o in boxes if o.id == moving), None)
        ref_box = target if target is not None else off_belt
        if ref_box is None:
            raise ValueError(f"놓을 박스가 관측되지 않았습니다. {moving}")
        if ref_box.dims[1] > self.cfg["belt"]["width"]:
            return None
        half = ref_box.dims[0] / 2
        size_xy = (float(ref_box.dims[0]), float(ref_box.dims[1]))
        use_depth = check_depth and self.perception != "gt" and self._perc_depth is not None and self._perc_cam is not None
        excl = self._perc_masks.get(moving) if use_depth else None
        depth_skipped: set[float] = set()
        for gap in (LINE_GAP, LINE_GAP_TIGHT):
            for x in sorted(self.slot_xs, reverse=True):
                if budget is not None and budget.expired():
                    return None
                if (max_x is None or x <= max_x) and x >= self.slot_min(half) \
                        and all(h + gap <= x - half or x + half + gap <= l for l, h in spans):
                    if use_depth:
                        if x in depth_skipped:
                            continue
                        occ, n_high, n_valid = perc.slot_occupied(
                            self._perc_cam, self._perc_depth, self.z0, (x, 0.0), size_xy, exclude_mask=excl
                        )
                        if occ:
                            depth_skipped.add(x)
                            if not n_valid:
                                self.plan_log("인지", f"놓을 자리 x {x:.0f} 깊이 부족으로 건너뜀",
                                              mode=self.perception, box=moving, slot=x, valid_pts=0)
                                continue
                            self.plan_log("인지", f"놓을 자리 x {x:.0f}에 벨트보다 {perc.SLOT_DEPTH_HEIGHT:.0f}mm 넘게 높은 깊이 점 "
                                        f"{n_high}/{n_valid}개가 있어 빈자리가 아닌 것으로 보고 건너뜀",
                                mode=self.perception, box=moving, slot=x, high_pts=n_high, valid_pts=n_valid)
                            continue
                    if available is None or available(x, gap):
                        return x
        return None

    def grasp_geometry(self, b, boxes, depth, max_tilt=MAX_TILT):
        settings = self._grasp_settings()
        guide = settings["guide"]
        if guide is not None:
            belt = self.cfg["belt"]
            length = belt.get("length")
            off_x = length is not None and abs(b.center[0] - belt.get("center_x", 0.0)) > length / 2 + 10
            if off_x or abs(b.center[1]) > guide[0] + 10:
                settings["guide"] = None
        return grasps(b, boxes, self.tray, depth, GRIP_DEPTH, max_tilt, self.grasp_clear, **settings)

    def _grasp_settings(self):
        settings = self.cfg.get("stage1", {})
        return dict(end_max=settings.get("end_grasp_max_mm", 0.0),
                    end_clear=settings.get("end_grasp_clear_mm", 20.0),
                    finger_span=settings.get("finger_span_mm", FINGER_SPAN), guide=self.belt_guide())

    def belt_guide(self) -> tuple[float, float] | None:
        """벨트 옆 가이드의 (안쪽 면 |y|, 손끝이 지나야 할 높이 z). 설정에 없으면 None."""
        belt = self.cfg["belt"]
        if not (guide := belt.get("guide_mm")):
            return None
        return belt["width"] / 2 + guide[0], self.z0 + guide[1] + GUIDE_CLEAR

    def guide_boxes(self) -> list[Box]:
        """벨트 옆 가이드 바깥쪽 전체를 손이 넘을 수 없는 낮은 상자로 본다 (손끝 집기의 guide 규칙과 같다)."""
        if (guide := self.belt_guide()) is None:
            return []
        inner, top = guide
        length, width = self.cfg["belt"]["length"], 200.0
        return [Box("guide", 0, np.array([self.belt_start + length / 2, side * (inner + width / 2), top - 50.0]), np.eye(3),
                    (length, width, 100.0)) for side in (-1, 1)]

    def _reachable_at(self, arm: str, b: Box, boxes: list[Box], depth: float, max_tilt: float) -> list:
        kin = self.kinematics[arm]
        candidates = (self.grasp_geometry(b, boxes, depth, max_tilt) if arm == "arm1"
                      else grasps(b, boxes, self.tray, depth, GRIP_DEPTH, max_tilt, self.grasp_clear))
        if getattr(self, "stand_motions", {}):
            arm_port = self.cell.arms[arm]
            return [g for g, _ in self.pick_openings(arm_port, b, candidates)]
        out = []
        for g in candidates:
            width = g.end_width or b.dims[1]
            tcp_open, tcp_hold = self.grip_offset(width + 2 * FIXED_GAP), self.grip_offset(width)
            if all(kin.solve_down(g.point + [0, 0, up], g.finger_yaw, tcp) is not None
                   for up, tcp in ((60, tcp_open), (0, tcp_open), (30, tcp_hold))):
                out.append(g)
        return out

    def _grasp_depths(self, b: Box) -> list[float]:
        """기본 깊이와, 이웃의 낮은 박스 위로 집을 때 쓸 얕은 깊이 후보."""
        base_d = grip_depth(b, self.depth)
        return [self.depth, *(d for d in SHALLOW_DEPTHS if d < base_d - 0.5)]

    def reachable(self, arm: str, b: Box, boxes: list[Box], max_tilt: float = MAX_TILT) -> list:
        """이 팔이 닿는 집기만. 기본 깊이로 막히면(옆의 낮은 박스에 손끝이 걸리는 경우, seed 15) 얕은 깊이로 다시 찾는다."""
        for d in self._grasp_depths(b):
            out = self._reachable_at(arm, b, boxes, d, max_tilt)
            if out:
                return out
        return []

    def plate_free(self, g, b: Box, boxes: list[Box]) -> bool:
        """Arm 1은 고정 손가락 바깥에 푸셔 판(폭 60mm, 손가락 끝 높이까지 내려옴)이 있어 그 자리도 비어 있어야 한다."""
        if self.blade is None:
            return True
        f = np.array([math.cos(g.finger_yaw), math.sin(g.finger_yaw)])  # 고정 손가락 → 움직이는 손가락
        face = g.point[:2] - f * (g.end_width or b.dims[1]) / 2
        mid = face - f * sum(PUSHER_FROM_FACE) / 2
        plate = rect(mid, np.array([-f[1], f[0]]), f, self.blade[0] / 2, (PUSHER_FROM_FACE[1] - PUSHER_FROM_FACE[0]) / 2)
        return not _blocked(plate, float(g.point[2] - GRIP_DEPTH), boxes, b.id, self.tray)

    @staticmethod
    def _span_along(b: Box, yaw: float) -> float:
        """박스 꼭짓점 8개를 수평 방향 yaw로 투영한 폭 (mm). 기운 박스가 벌린 손가락 사이에 들어가는지 확인한다."""
        u = np.array([math.cos(yaw), math.sin(yaw)])
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * (np.asarray(b.size) / 2)
        proj = (corners @ b.rot.T)[:, :2] @ u
        return float(proj.max() - proj.min())

    @staticmethod
    def _poly_overlap_area(p: np.ndarray, q: np.ndarray) -> float:
        """볼록 다각형 두 개의 2D 겹침 넓이 (mm^2). 겹치지 않으면 0."""
        if not _sep_axis_overlap(p, q):
            return 0.0
        area, _ = cv2.intersectConvexConvex(np.asarray(p, np.float32), np.asarray(q, np.float32))
        return max(0.0, float(area))

    def _grasp_neighbor_overlap(self, g, b: Box, boxes: list[Box]) -> float:
        """집기 후보 g의 두 손가락 자리가 이웃 박스들과 겹치는 총 넓이 (mm^2). --no-push 정렬용."""
        f = np.array([math.cos(g.finger_yaw), math.sin(g.finger_yaw)])
        along = np.array([-f[1], f[0]])
        width = b.dims[1]
        mid = g.point[:2]
        low = float(g.point[2] - GRIP_DEPTH)
        fixed_poly = rect(mid - f * (width / 2 + FIXED_CLEAR / 2), along, f, FINGER_SPAN / 2, FIXED_CLEAR / 2)
        moving_poly = rect(mid + f * (width / 2 + MOVING_CLEAR / 2), along, f, FINGER_SPAN / 2, MOVING_CLEAR / 2)
        total = 0.0
        for o in boxes:
            if o.id == b.id or o.top <= low + 1:
                continue
            fp = o.footprint()
            total += self._poly_overlap_area(fixed_poly, fp) + self._poly_overlap_area(moving_poly, fp)
        return total

    def _end_hand_free(self, width: float, point, finger_yaw: float, others: list[Box], picking: bool) -> bool:
        """끝면을 잡거나 놓으려고 벌린 손이 다른 상자를 치지 않는가. 집을 때는 고정 손가락을 FIXED_GAP만큼 띄우고 내려와 붙이고,
        놓을 때는 붙인 채로 벌리고 올라온다. 벌린 턱은 끝면에서 약 30mm까지 나온다."""
        spec = finger_spec(self.cfg)
        parts = hand_parts(jaw_angle(end_open_gap(width, spec[0]), spec[0]), *spec)
        shift = np.array([math.cos(finger_yaw), math.sin(finger_yaw), 0.0]) * (FIXED_GAP if picking else 0.0)
        hand = place_hand(parts, np.asarray(point, float) - shift, finger_yaw, self.grip_offset(width))
        return worst_overlap(hand, [(b, motion) for b in others for motion in (np.array([0, 0, -LIFT]), -shift)]) <= NEIGHBOR_TOL

    def arm1_grasps(self, b: Box, boxes: list[Box], max_tilt: float = MAX_TILT) -> list:
        """Arm 1이 닿고 푸셔 판 자리까지 빈 집기. 기본 깊이로 막히면 얕은 깊이로 다시 찾는다. --no-push면 푸셔 판 자리 확인을 끈다."""
        side, end = [], []
        for d in self._grasp_depths(b):
            out = [g for g in self._reachable_at("arm1", b, boxes, d, max_tilt)
                   if (self.no_push or self.plate_free(g, b, boxes))
                   and (max_tilt <= MAX_TILT or self._span_along(b, g.finger_yaw)
                        <= (g.end_width or self.open_gap(b.dims[1]) - 6.0))]
            if not side:
                side = [g for g in out if g.end_width is None]
            if not end:
                end = [g for g in out if g.end_width is not None
                       and self._end_hand_free(g.end_width, g.point, g.finger_yaw, [o for o in boxes if o.id != b.id], True)]
            if side and (end or not self.cfg.get("stage1", {}).get("end_grasp_max_mm")):
                break
        return side + end

    def arm1_grasps_direct(self, b: Box, boxes: list[Box], max_tilt: float = MAX_TILT) -> list:
        """--no-push 대안: 이웃 박스를 무시하고 구한 Arm 1 집기 후보를 이웃과 덜 겹치는 순서로 돌려준다 (푸셔 판 확인 안 함)."""
        if b.tilt > max_tilt or covered(b, boxes):
            return []
        span_limit = self.open_gap(b.dims[1]) - 6.0 if max_tilt > MAX_TILT else None
        for d in self._grasp_depths(b):
            cands = [g for g in self._reachable_at("arm1", b, [b], d, max_tilt)
                     if g.end_width is None and (span_limit is None or self._span_along(b, g.finger_yaw) <= span_limit)]
            if cands:
                cands.sort(key=lambda g: (self._grasp_neighbor_overlap(g, b, boxes), abs(g.shift)))
                return cands
        return []

    def _push_back_free(self, p, boxes: list[Box], back_range: tuple[float, float], half_w: float, low_z: float) -> bool:
        d = p.direction
        side = np.array([-d[1], d[0]])
        span = float(np.linalg.norm(p.end - p.start))
        b0, b1 = back_range
        center = p.start + d * ((span - b0 - b1) / 2)
        sweep = rect(center, d, side, (span - b0 + b1) / 2, half_w)
        return not _blocked(sweep, low_z, boxes, p.box_id, self.tray)

    def fork_jaw(self, gap: float) -> float:
        """두 손가락을 gap(mm)만큼 벌리는 그리퍼 관절각. 만들 수 있는 가장 좁은 간격보다 좁으면 끝까지 닫는다."""
        trim, _ = finger_spec(self.cfg)
        return jaw_angle(gap, trim) if gap > jaw_gap_limits(trim)[0] else JAW_CLOSED

    def fork_hand(self, gap: float) -> list:
        """두 손가락을 gap만큼 벌린 손의 충돌 모양 (gripper_link 좌표)."""
        return hand_parts(self.fork_jaw(gap), *finger_spec(self.cfg))

    def rod_span(self) -> tuple[float, float]:
        """닫은 두 손끝(막대)이 차지하는 폭. gripper_link의 x 최소, 최대."""
        pads = [(center[0], np.abs(rot[0]) @ half) for name, center, rot, half in self.fork_hand(0.0) if name in ("pad", "jaw_pad")]
        return min(x - half for x, half in pads), max(x + half for x, half in pads)

    def fork_pose(self, direction, gap, turned=False):
        """나란히 선 두 손가락의 앞면(미는 쪽) 가운데를 TCP로 쓴다. 손의 나머지는 미는 방향의 반대쪽에 있다.
        turned: 손목을 180도 돌려 움직이는 턱을 반대쪽에 둔다."""
        side = 1 if turned else -1  # gripper_link의 이 y쪽이 미는 방향이 된다
        yaw = math.atan2(direction[1], direction[0]) - side * math.pi / 2
        tcp = self.grip_offset(gap).copy()
        if self.fork_jaw(gap) == JAW_CLOSED:
            tcp[0] = sum(self.rod_span()) / 2  # 닫으면 두 손끝이 막대 하나가 된다
        # 가장 앞으로 나온 손가락 면. 턱이 손끝 패드보다 2mm 앞서 나온다
        tcp[1] = side * max(side * center[1] + np.abs(rot[1]) @ half
                            for name, center, rot, half in self.fork_hand(gap) if name not in ("palm", "jaw_root"))
        tcp[2] += 4 - GRIP_DEPTH
        return yaw, tcp

    def push_pose(self, p):
        if p.fork_gap is not None:
            return self.fork_pose(p.direction, p.fork_gap, p.turned)
        return math.atan2(-p.direction[1], -p.direction[0]), pusher_tcp(self.blade, self.finger_trim)

    def push_jaw(self, p) -> float:
        """미는 동안의 그리퍼 관절각. 포크는 계획한 벌림(fork_gap)대로 벌리고, 푸셔 판은 끝까지 닫는다."""
        return JAW_CLOSED if p.fork_gap is None else self.fork_jaw(p.fork_gap)

    def push_finger_free(self, p, boxes: list[Box]) -> bool:
        """밀 때 푸셔 판 앞면 뒤쪽(미는 반대 방향)으로 뻗은 고정 손가락과 닫은 움직이는 턱이 이웃 박스를 건드리지 않는가 (seed 10, 17)."""
        if p.fork_gap is not None:
            return True  # 손 전체를 fork_push()에서 검사한다.
        return self._push_back_free(p, boxes, PUSH_FINGER_BACK, PUSH_FINGER_HALF_W, self.z0 + 6.0)

    def push_root_free(self, p, boxes: list[Box]) -> bool:
        """밀 때 움직이는 턱 뿌리(z0+37mm 이상)가 이웃의 키 큰 박스를 건드리지 않는가."""
        if p.fork_gap is not None:
            return True  # 위와 같다.
        return self._push_back_free(p, boxes, PUSH_ROOT_BACK, PUSH_ROOT_HALF_W, self.z0 + 37.0)

    def _fork_clearance(self, direction, gap, turned, box_id, stages) -> float | None:
        """손과 대상이 아닌 상자의 가장 깊은 겹침 (mm, 떨어져 있으면 음수). 상자를 치거나 대상을 누르면 None.
        stages: [(손끝 기준점, [(상자, 상자가 손에 대해 움직이는 거리)])]"""
        yaw, tcp = self.fork_pose(direction, gap, turned)
        worst = -np.inf
        for point, moves in stages:
            for part in place_hand(self.fork_hand(gap), point, yaw, tcp):
                for box, motion in moves:
                    depth = overlap(part, box, motion)
                    side = box.id == box_id and part[0] not in ("palm", "jaw_root")
                    if depth > (TARGET_TOL if side else NEIGHBOR_TOL):
                        return None
                    if box.id != box_id:
                        worst = max(worst, depth)
        return worst

    def _fork_turn(self, direction, gap, box_id, stages, reaches) -> bool | None:
        """팔이 닿고 손이 다른 상자를 치지 않는 손목 방향 (fork_pose의 turned). 둘 다 되면 옆 상자에서 더 먼 쪽을 쓴다."""
        fits = [(max(clearance, -10.0), turned) for turned in (False, True) if reaches(turned)
                and (clearance := self._fork_clearance(direction, gap, turned, box_id, stages)) is not None]
        return min(fits)[1] if fits else None

    def fork_push(self, p, boxes: list[Box]):
        """포크 밀기 p의 손목 방향을 정한다. 내려가기, 밀기, 물러나 올라오기 가운데 하나라도 막히면 None."""
        d = np.array([*p.direction, 0.0])
        start, end = np.array([*p.start, p.height]), np.array([*p.end, p.height])
        back, up = end - d * PUSH_GAP, np.array([0, 0, LIFT])
        points = [start + up, end + up, back + up, *np.linspace(start, end, math.ceil(p.distance / 5) + 1), back]
        after = [moved(b, p.direction * p.distance) if b.id == p.box_id else b for b in boxes]
        scene = [*boxes, *self.guide_boxes()]
        stages = [(start, [(b, -up) for b in scene]),
                  (start, [(b, -d * PUSH_GAP if b.id == p.box_id else start - end) for b in scene]),
                  (back, [(b, -up) for b in after])]

        def reaches(turned):
            yaw, tcp = self.fork_pose(p.direction, p.fork_gap, turned)
            return all(self.kinematics["arm1"].solve_down(q, yaw, tcp) is not None for q in points)

        turned = self._fork_turn(p.direction, p.fork_gap, p.box_id, stages, reaches)
        return None if turned is None else replace(p, turned=turned)

    def push_options(self, boxes: list[Box], todo: list[Box], allow_hit_ready: bool = True, *, correcting=False,
                     keep_zero: bool | None = None, budget=None) -> list:
        """밀기 후보 (줄 서지 않은 박스만). 민 뒤에도 벨트 폭 안(트레이 벽처럼 가장자리에서 3mm), Arm 1이 놓을 수 있는 구간 안에 있어야 한다.
        푸셔 뒤쪽 손가락·턱이 이웃을 건드리지 않는 후보를 우선 고르되, 그런 후보가 전혀 없으면(seed 5, 8) 남은 후보를 쓴다.
        단, 이미 줄 선 박스(ready)를 뒤쪽 손가락·턱으로 치는 후보는 하류(+x)나 벨트 옆으로 밀어 Arm 1 범위 밖으로 보내므로(seed 16),
        하류(+x)로 밀면서 치는 대상이 미는 박스보다 상류이고 도달 여유가 충분한 경우만 예외로 허용한다."""
        fork = self.cfg["arm1"].get("fork") if self.blade is None else None
        if self.blade is None and not fork:
            return []
        blade = (OPEN_GAP, fork[0]) if fork else self.blade[:2]
        fork_args = {"fork_thickness": fork[1]} if fork else {}
        height = self.z0 + (FORK_HEIGHT if fork else 10.0)
        settings = self.cfg.get("stage1", {})
        margin = settings.get("push_edge_margin_mm", 3.0)
        half_w = self.cfg["belt"]["width"] / 2 - margin
        bounds = (self.belt_start - self.cfg.get("feed_stage_mm", 0) + margin,
                  max(self.slot_xs) + 40, -half_w, half_w)
        # 밀어서 늘어나는지는 푸셔 판 자리까지 빈 집기로 센다. 집기 후보는 있는데 판 자리가 막힌 박스(seed 17)를 그냥 두면
        # 밀기 후보가 없어 멈췄다 (팔이 닿는지는 계산이 무거워 여기서는 보지 않는다)
        # 벨트는 폭이 150mm라 나란히 누운 두 박스를 3cm 넘게 밀면 벨트 밖으로 나간다. 1~2cm만 밀어 틈을 벌리는 후보도 둔다
        push_tray = Tray(1e4, self.z0 + 15.0, self.z0) if self.perception != "gt" else self.tray
        todo_ids = {b.id for b in todo}
        ids = {b.id for b in todo if self.is_layer0(b)} if self.perception != "gt" else todo_ids
        by_id = {b.id: b for b in boxes}
        ready = [b for b in boxes if b.id not in todo_ids]
        safe_ready_x = max(self.slot_xs) - 70.0
        arm = self.kinematics["arm1"]

        def reachable_placements(layout):
            count = 0
            for b in layout:
                if budget is not None and budget.expired():
                    return None
                if b.id in todo_ids and (gs := self.arm1_grasps(b, layout)):
                    count += self.choose_slot(layout, [(b, gs)], budget=budget) is not None
            return None if budget is not None and budget.expired() else count

        before = None

        def validate(p):
            nonlocal before
            if p.box_id not in ids:
                return None
            if p.fork_gap is None:
                yaw, tcp = self.push_pose(p)
                if not all(arm.solve_down([*q, height + dz], yaw, tcp) is not None for q in (p.start, p.end, p.end - p.direction * 8) for dz in (0, 70)):
                    return None
            else:
                p = self.fork_push(p, boxes)
                if p is None:
                    return None
                if not correcting and p.gain >= 1:
                    if before is None:
                        before = reachable_placements(boxes)
                    if before is None:
                        return None
                    layout = [moved(b, p.direction * p.distance) if b.id == p.box_id else b for b in boxes]
                    after = reachable_placements(layout)
                    if after is None or after <= before:
                        return None
            if getattr(self, "stand_motions", {}) and not self.stand_push_free(p):
                return None
            hit_ready = [r for r in ready if not self.push_finger_free(p, [r]) or not self.push_root_free(p, [r])]
            if correcting and (not self.push_finger_free(p, boxes) or not self.push_root_free(p, boxes)):
                return None
            if hit_ready:
                target_x = float(by_id[p.box_id].center[0])
                if not allow_hit_ready or p.direction[0] <= 0.3 or any(r.center[0] >= target_x - 10.0 or r.center[0] > safe_ready_x for r in hit_ready):
                    return None
            return p, bool(hit_ready)

        checked = {}

        def check_now(candidate):
            if not budget.expired():
                checked[id(candidate)] = validate(candidate)

        limits = {} if budget is None else {"expired": budget.expired, "on_candidate": check_now}
        if correcting:
            # 집기 여유가 있어도 관절이 닿지 않는 경우 중앙으로 밀어 정렬한다.
            def centered(b, layout):
                return abs(b.center[1]) <= self.center_limit(b)
            out = pushes(boxes, push_tray, self.depth, GRIP_DEPTH, blade,
                         height, bounds, centered, (25, 35, 45), **fork_args, **limits)
        else:
            search = GraspGeometryCache(self.tray, GRIP_DEPTH, self.grasp_clear, **self._grasp_settings())

            def free(b, layout):
                if getattr(self, "stand_motions", {}):
                    return bool(self.arm1_grasps(b, layout))
                return any(self.plate_free(g, b, layout) for d in self._grasp_depths(b)
                           for g in search.grasps(b, layout, d))

            scored = self.push_scorer is not None if keep_zero is None else keep_zero
            lookahead = self.push_lookahead if self._prep_pushes < PREP_PUSH_MAX and not scored else 0
            more = {"keep_zero": True} if scored and self._prep_pushes < PREP_PUSH_MAX else {}
            out = pushes(boxes, push_tray, self.depth, GRIP_DEPTH, blade,
                         height, bounds, free, LINE_PUSH_DISTANCES, lookahead, **fork_args, **more, **limits)
        # 시간 제한이 켜져 있으면 탐색 중 검증을 마친 후보만 원래의 순위로 모은다.
        results = (validate(p) for p in out) if budget is None else (checked.get(id(p)) for p in out)
        ok = [item for item in results if item is not None]
        timed_out = budget is not None and budget.expired()
        if timed_out and self.push_scorer is not None:
            self.last_push_scores = []
        if (not ok and not correcting and not timed_out and self.perception == "model"
                and self.cfg.get("equipment_profile") == "basic"):
            return self.push_options(boxes, todo, allow_hit_ready=False, correcting=True, budget=budget)
        ok.sort(key=lambda item: (item[1], not self.push_finger_free(item[0], boxes), not self.push_root_free(item[0], boxes)))
        if self.push_scorer is not None and keep_zero is None and not correcting and ok and not timed_out:
            # 학습한 점수로 순위를 다시 매긴다. 후보는 위 규칙 검사를 모두 통과한 것뿐이라 모델이 틀려도 위험한 밀기는 고르지 않는다
            safe = [p for p, hit in ok if not hit and self.push_finger_free(p, boxes) and self.push_root_free(p, boxes)] or [p for p, _ in ok]
            scores = self.push_scorer.score(self, boxes, todo, safe)
            order = sorted(range(len(safe)), key=lambda i: -scores[i])
            self.last_push_scores = [(safe[i], float(scores[i])) for i in order]
            return [safe[i] for i in order]
        return [p for p, _ in ok]

    def belt_split_options(self, boxes, todo, *, budget=None):
        fork = self.cfg["arm1"].get("fork")
        blocked = getattr(self, "side_blocked", set())
        if not self.cfg.get("stage1", {}).get("belt_split") or not fork or self.blade is not None or blocked:
            return []
        eligible = {b.id for b in todo}
        kin = self.kinematics["arm1"]
        height, rod, guides = self.z0 + FORK_HEIGHT, self.rod_span(), self.guide_boxes()

        def reaches(point, direction, turned):
            # 상자가 벨트를 타고 오는 쪽(-direction)이 손가락 앞면이다.
            yaw, tcp = self.fork_pose(np.array([-direction, 0.0]), 0.0, turned)
            return all(kin.solve_down([*point, height + up], yaw, tcp) is not None
                       for up in range(0, 71, 5))

        def reaches_gate(point, direction):
            return any(reaches(point, direction, turned) for turned in (False, True))

        def hand_turn(contact, direction, box_id, offsets):
            point, up = np.array([*contact, height]), np.array([0, 0, LIFT])
            shift = {name: np.array([dx, 0.0, 0.0]) for name, dx in offsets.items()}
            after = [moved(b, shift[b.id][:2]) for b in boxes]
            stages = [(point, [(b, -up) for b in [*boxes, *guides]]), (point, [(b, shift[b.id]) for b in boxes]),
                      (point, [(b, -up) for b in after])]
            return self._fork_turn(np.array([-direction, 0.0]), 0.0, box_id, stages,
                                   lambda turned: reaches(contact, direction, turned))

        def pickable(layout):
            return {b.id for b in layout if b.id in eligible
                    and (gs := self.arm1_grasps(b, layout)) and self.choose_slot(layout, [(b, gs)], budget=budget) is not None}

        belt = self.cfg["belt"]
        options = split_options(boxes, bounds=(self.belt_start, self.belt_start + belt["length"], belt["width"] / 2),
                                floor=self.z0, gate_size=(fork[0], rod[1] - rod[0]), eligible=eligible,
                                layer0=self.is_layer0, reaches_gate=reaches_gate, reaches_box=self._arm1_reaches_alone,
                                pickable=pickable, side_ledge=belt.get("side_ledge_mm", 0.0), hand_turn=hand_turn,
                                expired=None if budget is None else budget.expired)
        # 정렬된 미판정 상자가 스캔 지점을 지나면 정방향 이송으로 다시 맞출 수 없다.
        done = getattr(self, "done", set())
        ready = [b for b in boxes if b.id not in eligible and b.id not in done]
        return [p for p in options if all(p.offsets[b.id] <= max(0.0, self.scan_xy[0] + 0.5 - b.center[0])
                                          for b in ready)]

    def fails(self, b: Box) -> int:
        """지금 자리에서 집기에 실패한 횟수. 박스가 5mm 넘게 움직였으면 다시 센다."""
        count, at = self.pick_fails.get(b.id, (0, b.center))
        return count if np.linalg.norm(b.center - at) < 5 else 0

    def placement_grasps(self, b, options, boxes, slot, *, budget=None):
        """집은 점을 박스와 함께 돌려 놓기·손 빼기 경로가 풀리는 후보를 남긴다."""
        kin = self.kinematics["arm1"]
        turns = tuple(k * math.pi / 2 for k in range(4)) if b.dims[0] - b.dims[1] < 1 else (0.0, math.pi)
        valid = []
        for g in options:
            if budget is not None and budget.expired():
                break
            width = g.end_width or b.dims[1]
            if g.end_width is not None:
                gap = self.cfg.get("stage1", {}).get("end_grasp_clear_mm", 20.0)
                if any(o.id != b.id and not (x_span(o)[1] <= slot - width / 2 - gap
                                             or x_span(o)[0] >= slot + width / 2 + gap) for o in boxes):
                    continue
            tcp = self.grip_offset(width)
            to_grip = rot_z(-g.finger_yaw)
            offset = to_grip @ (b.center - g.point)
            held = b.yaw - g.finger_yaw
            extra_z = max(0.0, b.center[2] - b.bottom - b.dims[2] / 2) if b.tilt > MAX_TILT else 0.0
            surface = self.z0 + extra_z
            goal = np.array([slot, 0.0, surface + b.dims[2] / 2 + 1])
            grip_height = g.point[2] - b.bottom
            tops = [o.top + BELT_CLEAR for o in boxes if o.id != b.id]
            want = max(surface + CLEAR_ABOVE, self.z0 + CLEAR_ABOVE, *tops) + grip_height
            lift_goal = max(want, self.z0 + 40 + CLEAR_ABOVE + grip_height, g.point[2] + 30)
            start = g.point + [0, 0, 30]
            while lift_goal > start[2] and kin.solve_down([*start[:2], lift_goal], g.finger_yaw, tcp) is None:
                lift_goal -= 5
            start[2] = max(start[2], lift_goal)
            release = lambda p, fy: release_offset(kin, self.grip_offset, p, fy, width)  # noqa: E731
            ways = high_place_candidates(kin, tcp, release, start, g.finger_yaw, goal, 0.0, held, offset, turns, want)
            others = [o for o in boxes if o.id != b.id]
            # 놓는 방향은 실행할 때 다시 고르므로 가능한 방향 모두에서 손을 벌릴 자리가 있어야 한다.
            if ways and (g.end_width is None or all(self._end_hand_free(width, way[1], way[0], others, False) for way in ways)):
                valid.append(g)
        return valid

    def choose_slot(self, boxes, pickable, presorted=False, *, budget=None):
        if not presorted:
            pickable.sort(key=lambda x: (-round(x[0].top), abs(x[1][0].shift)))
        margin = self.cfg.get("recovery_slot_margin_mm", 0) if self.perception == "model" else 0
        # 긴 옆면을 잡는 조합을 모든 자리에서 먼저 찾는다.
        side = [(b, [g for g in gs if g.end_width is None]) for b, gs in pickable]
        end = [(b, [g for g in gs if g.end_width is not None]) for b, gs in pickable]
        for b, grasps_at_box in side + end:
            if not grasps_at_box:
                continue
            options = grasps_at_box

            def available(slot, _gap):
                nonlocal options
                options = self.placement_grasps(b, grasps_at_box, boxes, slot, budget=budget)
                return bool(options)

            if margin:
                slot = self.free_slot(boxes, b.id, max_x=max(self.slot_xs) - margin, check_depth=True, available=available,
                                      budget=budget)
                if slot is not None:
                    return b, options, slot
            slot = self.free_slot(boxes, b.id, check_depth=self.perception != "gt", available=available, budget=budget)
            if slot is not None:
                return b, options, slot
        return None

    def observe(self, depth, masks, side_depth=None):
        """검출 순서와 무관하게 기하를 추정한다. 정답 매칭 이전에 모든 후보를 확정한다."""
        # 결측 프레임은 트랙·시도 횟수를 갱신하지 않는다. 50%는 실측 전 시험 기준이다.
        self.depth_decision = None
        self.side_evidence = {}
        self.side_blocked = set()
        self._side_depth = side_depth
        if perc.insufficient_depth(self.cfg, self._perc_cam, depth, masks):
            self.depth_decision = {"action": "stop" if getattr(self, "_retry_depth", False) else "recapture",
                                   "reason": "insufficient_mask_depth"}
            self._retry_depth = True
            return [], []
        self._retry_depth = False
        # 지지면 추정에도 동일한 순서를 사용한다. 원래 마스크 번호는 평가용으로 돌려준다.
        order = sorted(range(len(masks)), key=lambda i: np.packbits(masks[i]).tobytes())
        found = perc.perceive_belt(self.cfg, depth, [masks[i] for i in order])
        for f in found:
            f["mask_index"] = order[f["mask_index"]]
        found.sort(key=lambda f: tuple(f["center"]))
        names = self.tracks.update([f["center"] for f in found], [f["type"] for f in found])
        self._perc_depth = depth
        self._perc_layer = {n: int(f["layer"]) for n, f in zip(names, found)}
        self._perc_masks = {n: masks[f["mask_index"]] for n, f in zip(names, found)}
        boxes = [perc.perceived_box(f, n, self.cfg, self.z0) for n, f in zip(names, found)]
        if "support" in self.cfg["cameras"] and self.cfg.get("side_support_planning", True):
            self.side_evidence = perc.side_support(self.cfg, side_depth, boxes)
            for name, evidence in self.side_evidence.items():
                if evidence["elevated"]:
                    self._perc_layer[name] = 1
                if evidence["above"] >= 24 or (evidence["elevated"] and evidence["below"] < 24):
                    self.side_blocked.add(name)
                if self._perc_layer[name] == 0 and name not in self.side_blocked:
                    levels = perc.mask_top_levels(self._perc_cam, depth, self._perc_masks[name], self.z0)
                    if levels:
                        evidence["mask_levels_mm"] = levels
                        self.side_blocked.add(name)
        return found, boxes

    def note_command(self, decision, boxes, *, push: Push | None = None):
        """재시도 제한도 같은 관측·명령 이력만 쓴다. 같은 위치에서는 두 번까지 시도한다."""
        self.tracks.predict(decision, boxes)
        if push is not None and push.gain < 1:
            self._prep_pushes += 1
        if decision["action"] == "push" and "height" in decision:
            self._stack_push_used = True
        if decision["action"] == "pick":
            n = decision["track"]
            b = next(b for b in boxes if b.id == n)
            self._stage1_picks[n] = self._stage1_picks.get(n, 0) + 1
            self.pick_fails[n] = (self.fails(b) + 1, b.center.copy())

    @staticmethod
    def observations(boxes):
        return {b.id: b.center.round(2).tolist() for b in boxes}

    def room_advance(self, boxes, todo):
        """앞 상자가 정렬돼 있고 출구 쪽 여유가 있을 때만 벨트를 짧게 이송한다."""
        if not self.cfg.get("advance_for_room") or not boxes:
            return None
        front = max(boxes, key=lambda b: x_span(b)[1])
        if any(b.id == front.id for b in todo) or x_span(front)[0] < self.belt_start:
            return None
        belt_end = self.belt_start + self.cfg["belt"]["length"]
        distance = min(25.0, belt_end - x_span(front)[1] - 12.0)
        if distance < 10.0:
            return None
        return dict(action="advance", track=front.id, distance=round(distance, 2))

    def downstream_stack_push(self, boxes, todo):
        """한 번만 윗상자 높이에서 하류로 밀어 새 관측에서 집기 기회를 찾는다."""
        if not self.cfg.get("stack_recovery") or self.blade is None or self._stack_push_used:
            return None
        ready = self.lined_up(boxes)
        for b in todo:
            evidence = self.side_evidence.get(b.id, {})
            # 이미 분리해 놓은 하류 상자가 있어야 남은 적층에 밀기를 적용한다.
            if not any(ready[o.id] and x_span(o)[0] > x_span(b)[1] for o in boxes) or evidence.get("above", 0) >= 24:
                continue
            levels = evidence.get("mask_levels_mm")
            stack_mask = self._perc_masks[b.id].copy()
            target = b
            if levels:
                mask = perc.upper_mask(self._perc_cam, self._perc_depth, stack_mask, self.z0 + levels[-1])
                if mask is None:
                    continue
                points = perc.to_world(self._perc_cam, self._perc_depth, mask)
                if len(points) < 40:
                    continue
                (x, y), (length, width), angle = cv2.minAreaRect(points[:, :2].astype(np.float32))
                if length < width:
                    length, width, angle = width, length, angle + 90
                bottom, top = self.z0 + levels[0], float(np.percentile(points[:, 2], 90))
                target = Box(b.id, -1, np.array([x, y, (bottom + top) / 2]), rot_z(math.radians(angle)),
                             (length, width, top - bottom))
                evidence = perc.side_support(self.cfg, self._side_depth, [target])[b.id]
                stack_mask |= mask
            elif not evidence.get("elevated") or evidence.get("below", 0) < 24 or b.tilt > MAX_TILT:
                continue
            if evidence["below"] < 24 or evidence["above"] >= 24:
                continue
            supporting = [o for o in boxes if o.id != b.id and self.is_layer0(o) and
                          abs(o.top - target.bottom) <= 8.0 and _sep_axis_overlap(o.footprint(), target.footprint())]
            if not levels and not supporting:
                continue
            for support in supporting:
                stack_mask |= self._perc_masks[support.id]
            obstacles = [o for o in boxes if o.id != b.id and all(o.id != s.id for s in supporting)]
            candidate = self._downstream_push_path(target, supporting, obstacles, stack_mask)
            if candidate is not None:
                return candidate
        return None

    def _downstream_push_path(self, target, supporting, obstacles, mask):
        direction, _ = target.axes()
        if direction[0] < 0:
            direction = -direction
        height = target.bottom + 10.0
        if direction[0] < math.cos(YAW_OK) or target.top - height < 16:
            return None
        distance = 85.0
        footprint = target.footprint()
        points = perc.to_world(self._perc_cam, self._perc_depth, mask)
        visible = points[points[:, 2] >= self.z0 + 6, :2]
        moving = np.concatenate([footprint, visible, *(o.footprint() for o in supporting)])
        swept = np.concatenate([moving, moving + direction * distance])
        lower, upper = swept.min(axis=0), swept.max(axis=0)
        belt = self.cfg["belt"]
        half_width = belt["width"] / 2 - 3.0
        if (lower[0] < self.belt_start + 3 or
                upper[0] > min(self.belt_start + belt["length"] - 3, max(self.slot_xs) + 40) or
                lower[1] < -half_width or upper[1] > half_width):
            return None
        center, size = (lower + upper) / 2, upper - lower
        corridor = rect(center, np.array([1, 0]), np.array([0, 1]), *(size / 2))
        if any(_sep_axis_overlap(corridor, o.footprint(), 3.0) for o in obstacles):
            return None
        occupied, _, _ = perc.slot_occupied(self._perc_cam, self._perc_depth, self.z0,
                                           center, size, exclude_mask=mask)
        if occupied:
            return None
        edge = float((footprint @ direction).min() - target.center[:2] @ direction)
        start = target.center[:2] + direction * (edge - PUSH_GAP)
        candidate = Push(target.id, start, direction, distance, 1, height)
        blade_width, blade_thickness, _ = self.blade
        span = distance + PUSH_GAP
        sweep = rect(start + direction * (span - blade_thickness) / 2, direction,
                     np.array([-direction[1], direction[0]]), (span + blade_thickness) / 2, blade_width / 2)
        low = height - 4.0
        scene = obstacles + supporting
        if (_blocked(sweep, low, scene, target.id, self.tray) or
                not self._push_back_free(candidate, scene, PUSH_FINGER_BACK, PUSH_FINGER_HALF_W, low) or
                not self._push_back_free(candidate, scene, PUSH_ROOT_BACK, PUSH_ROOT_HALF_W, low + 31.0)):
            return None
        arm, tcp = self.kinematics["arm1"], pusher_tcp(self.blade, self.finger_trim)
        yaw = math.atan2(-direction[1], -direction[0])
        a, b, c = (np.array([*xy, height]) for xy in (start, candidate.end, candidate.end - direction * 8))
        up = np.array([0, 0, 70])
        route = (a + up, a, b, c, c + up)
        if not all(arm.solve_down(p, yaw, tcp) is not None for first, last in zip(route, route[1:])
                   for p in np.linspace(first, last, math.ceil(np.linalg.norm(last - first) / 5.0) + 1)):
            return None
        return candidate

    def basic_choices(self, boxes, todo):
        """일반 집기 → 밀기 → 벨트 분리 → 기운 박스 집기 순서로 후보를 낸다."""
        budget = self.plan_budget()
        for decision, payload in self._basic_choices(boxes, todo, budget):
            if budget is not None and budget.expired():
                if decision["action"] == "no_room":
                    decision = {"action": "stuck"}
                decision["plan_timed_out"] = True
                self.plan_log("Stage 1", "Arm 1 계획 시간 제한에 도달", plan_timed_out=True, action=decision["action"])
            if budget is None:
                yield decision, payload
            else:
                with budget.pause():
                    yield decision, payload

    def _basic_choices(self, boxes, todo, budget):
        if budget is not None and budget.expired():
            yield {"action": "stuck"}, None
            return
        stack_push = self.downstream_stack_push(boxes, todo)
        blocked = getattr(self, "side_blocked", set())
        eligible = [b for b in todo if b.id not in blocked and self.fails(b) < 2 and self._stage1_picks.get(b.id, 0) < 3]
        needs_room = False
        movable = [b for b in todo if b.id not in blocked]
        for tilt in (MAX_TILT, PILE_MAX_TILT):
            if budget is not None and budget.expired() and stack_push is None:
                break
            if tilt != MAX_TILT:
                for p in self.push_options(boxes, movable, budget=budget)[:4]:
                    decision = {"action": "push", "track": p.box_id, "distance": float(p.distance),
                                "start": p.start.round(2).tolist(), "direction": np.asarray(p.direction).tolist()}
                    if p.fork_gap is not None:
                        decision.update(fork_gap=p.fork_gap, turned=p.turned)
                    yield decision, p
                if budget is not None and budget.expired():
                    break
                for split in self.belt_split_options(boxes, movable, budget=budget):
                    yield {"action": "split", "track": split.box_id, "distance": split.distance,
                           "offsets": split.offsets, "turned": split.turned}, split
                if budget is not None and budget.expired():
                    break
                eligible = [b for b in eligible if MAX_TILT < b.tilt <= tilt]
            picks = [(b, g) for b in eligible if (stack_push is None or self.is_layer0(b))
                     and (g := self.arm1_grasps(b, boxes, max_tilt=tilt))]
            choice = self.choose_slot(boxes, picks, budget=budget) if picks else None
            if choice is None and stack_push is not None:
                p = stack_push
                yield {"action": "push", "track": p.box_id, "distance": p.distance, "height": round(p.height, 2),
                       "start": p.start.round(2).tolist(), "direction": p.direction.round(6).tolist()}, p
                return
            if picks:
                if choice is None:
                    if tilt == MAX_TILT and self.cfg.get("stage1", {}).get("belt_split"):
                        needs_room = True
                        continue
                    yield self.room_advance(boxes, todo) or {"action": "no_room"}, None
                else:
                    b, options, slot = choice
                    yield {"action": "pick", "track": b.id, "slot": slot,
                           "point": options[0].point.round(2).tolist(),
                           "finger_yaw": round(float(options[0].finger_yaw), 6), "shift": float(options[0].shift)}, (choice, tilt)
                return
        if needs_room and (budget is None or not budget.expired()):
            yield self.room_advance(boxes, todo) or {"action": "no_room"}, None
        else:
            yield {"action": "stuck"}, None


class Tracks:
    """벨트 좌표(mm)에서 직전 관측과 일대일 대응. 사라진 상자의 ID는 재사용하지 않는다."""

    def __init__(self):
        self.positions = {}
        self.next_id = 0
        self.previous = {}
        self.placed = None
        self.types = {}

    def update(self, centers, types=None):
        candidates = []
        for i, center in enumerate(centers):
            for name, pos in self.positions.items():
                # 명령이 실패해 제자리인 경우도 고려한다. 같은 거리라면 명령 위치를 우선한다.
                if name == self.placed and types is not None and self.types.get(name) != types[i]:
                    continue
                refs = (pos, self.previous[name]) if name in self.previous else (pos,)
                for fallback, ref in enumerate(refs):
                    diff = np.asarray(center) - ref
                    distance = np.linalg.norm(diff)
                    if distance <= 35 and abs(diff[2]) <= 15:
                        candidates.append((distance, fallback, name, i))
        used = set()
        assigned = {}
        for _, _, name, i in sorted(candidates):
            if name not in used and i not in assigned:
                assigned[i] = name
                used.add(name)
        # 정상 대응을 우선하고, 놓기 직후 유일하게 남은 근거리 후보만 복구한다.
        remaining = set(self.positions) - used
        unmatched = set(range(len(centers))) - assigned.keys()
        if remaining == {self.placed} and types is not None:
            matches = []
            for i in unmatched:
                dx, dy, dz = np.asarray(centers[i]) - self.positions[self.placed]
                if self.types.get(self.placed) == types[i] and abs(dx) <= 20 and abs(dy) <= 50 and abs(dz) <= 10:
                    matches.append(i)
            if len(matches) == 1:
                assigned[matches[0]] = self.placed
        self.placed = None
        names = []
        for i in range(len(centers)):
            if i not in assigned:
                assigned[i] = f"track{self.next_id}"
                self.next_id += 1
            names.append(assigned[i])
        self.types = dict(zip(names, types)) if types is not None else {}
        self.previous.clear()
        self.positions = {n: np.array(c, float) for n, c in zip(names, centers)}
        return names

    def predict(self, decision, boxes):
        """다음 대응에 명령값만 쓴다. 실제 움직인 거리는 사용하지 않는다."""
        if decision["action"] == "split":
            for name, dx in decision["offsets"].items():
                self.previous[name] = self.positions[name].copy()
                self.positions[name][0] += dx
            return
        name = decision["track"]
        pos = self.positions[name]
        self.previous[name] = pos.copy()
        if decision["action"] == "push":
            pos[:2] += np.asarray(decision["direction"]) * decision["distance"]
        else:
            b = next(b for b in boxes if b.id == name)
            self.placed = name
            pos[:] = [decision["slot"], 0, b.dims[2] / 2]
