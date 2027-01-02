"""무작위 더미와 실패 주입으로 TrackedCell의 확인 정확도와 추적 오차를 채점한다."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.append(_HERE)

import flow_line
import perception as perc
from arm_motion import Unreachable
from box_ledger import DepthSurface, FOOTPRINT_MARGIN_MM, POSITION_MM, Region, _same_pose
from cell_logic import Box, _sep_axis_overlap, face_toward, grip_depth
from cell_port import Ask, Check, Unconfirmed, Verdict
from config import OUT, load_config
from incline import belt_center
from mock_cell import Fault, MockCell
from so101 import GRIP_DEPTH
from mock_device import BlindDevice, shuffled_box_masks
from tracked_cell import TURN_SETTLE_S, TrackedCell

BOX_TYPES = ("standard", "small", "cube", "flat", "mini", "tiny")
TYPE_PRODUCT = {"standard": 0, "long": 1, "small": 2, "cube": 4, "flat": 5, "mini": 6, "tiny": 7}
TURNING_FROM = 1_000_000  # 이 번호부터는 턴테이블이 도는 동안 벨트에서 집고 놓는 장면
SHORT_FROM = 2_000_000  # 이 번호부터는 벨트 위에서 가까이(4~30mm) 옮기는 장면
PICK_FAULTS = ("놓침", "운반 중 놓침", "함께 들림", "다른 상자를 집음", "놓은 자리 어긋남", "빈 영상", "빈 영상2")


@dataclass
class CheckStats:
    # (ask_name, truth_bool, check_name) -> count
    matrix: Counter = field(default_factory=Counter)
    # (zone, is_normal, check_name) -> count  (PLACED 중심, 각 자리별)
    by_zone: Counter = field(default_factory=Counter)
    # (ask_name, zone, check_name, reason) -> count (정상 동작에서 YES가 아닌 까닭)
    missed_reasons: Counter = field(default_factory=Counter)
    # (ask_name, fault_tag, check_name) -> count
    by_fault: Counter = field(default_factory=Counter)
    false_yes: list[dict] = field(default_factory=list)
    name_swaps: int = 0
    swap_details: list[dict] = field(default_factory=list)
    pose_checks: int = 0
    pos_errors: list[float] = field(default_factory=list)
    xy_errors: list[float] = field(default_factory=list)
    yaw_errors: list[float] = field(default_factory=list)
    actions: Counter = field(default_factory=Counter)
    # (zone, group, check_name) -> count. 비켜 보기 전 첫 답
    first_answer: Counter = field(default_factory=Counter)
    # (정답, 자세가 붙었는가 또는 "틀린 자세") -> count. 굴림을 모른다고 한 답
    rolled_pose: Counter = field(default_factory=Counter)
    # 정상 동작인데 정답이 실패인 까닭
    real_failures: Counter = field(default_factory=Counter)
    # 채점하지 못하고 끝난 동작
    skipped: Counter = field(default_factory=Counter)
    # YES여야 하는데 못 한 답의 장면 번호와 까닭 (다시 만들어 볼 때 쓴다)
    misses: list[dict] = field(default_factory=list)
    # 이름과 자리가 확실하다던 상자의 자세가 허용 오차보다 틀린 경우
    outliers: list[dict] = field(default_factory=list)
    episode: int = -1

    def merge(self, other: CheckStats) -> None:
        self.matrix += other.matrix
        self.by_zone += other.by_zone
        self.missed_reasons += other.missed_reasons
        self.by_fault += other.by_fault
        self.false_yes.extend(other.false_yes)
        self.name_swaps += other.name_swaps
        self.swap_details.extend(other.swap_details)
        self.pose_checks += other.pose_checks
        self.pos_errors.extend(other.pos_errors)
        self.xy_errors.extend(other.xy_errors)
        self.yaw_errors.extend(other.yaw_errors)
        self.actions += other.actions
        self.first_answer += other.first_answer
        self.rolled_pose += other.rolled_pose
        self.real_failures += other.real_failures
        self.skipped += other.skipped
        self.misses += other.misses
        self.outliers += other.outliers


def _make_pile(rng: np.random.Generator, mode: str) -> list[dict]:
    """Arm 1·Arm 2 작업 영역에 무작위 더미를 배치한다."""
    cfg = load_config("workcell_line.yaml")
    sizes = cfg["box_types"]
    boxes: list[dict] = []
    placed_polys: list[tuple[np.ndarray, float]] = []

    def footprint(cx, cy, l, w, yaw_deg):
        a = math.radians(yaw_deg)
        ux, uy = math.cos(a), math.sin(a)
        vx, vy = -uy, ux
        return np.array([
            [cx + sx * ux * l / 2 + sy * vx * w / 2, cy + sx * uy * l / 2 + sy * vy * w / 2]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ])

    def try_add(btype: str, x_range, y_range, yaw_range, *, min_gap=10.0, layer=0, xy_fixed=None, yaw_fixed=None):
        l, w, h = sizes[btype]
        for _ in range(40):
            cx = float(rng.uniform(*x_range)) if xy_fixed is None else float(xy_fixed[0])
            cy = float(rng.uniform(*y_range)) if xy_fixed is None else float(xy_fixed[1])
            yaw = float(rng.uniform(*yaw_range)) if yaw_fixed is None else float(yaw_fixed)
            fp = footprint(cx, cy, l, w, yaw)
            if abs(fp[:, 1]).max() > 68.0 or fp[:, 0].min() < -215.0 or fp[:, 0].max() > 210.0:
                if xy_fixed is not None:
                    return False
                continue
            if layer == 0 and any(_sep_axis_overlap(fp, p, margin=min_gap) for p, pl in placed_polys if pl == 0):
                if xy_fixed is not None:
                    return False
                continue
            boxes.append(dict(
                type=btype, product=TYPE_PRODUCT[btype],
                xy=[round(cx + 125.0, 1), round(cy, 1)],  # pile_zone_xy=[-125, 0] 기준
                layer=layer, yaw=round(yaw, 1), barcode=str(rng.choice(("top", "side", "bottom"))),
            ))
            placed_polys.append((fp, layer))
            return True
        return False

    if mode == "scan_ready":
        # 스캔 지점(x=125)에 작업 대상 1개 + 상류에 배경 1~3개
        scan_type = str(rng.choice(BOX_TYPES))
        try_add(scan_type, (125, 125), (0, 0), (0, 0), xy_fixed=(125.0, 0.0), yaw_fixed=0.0)
        for _ in range(int(rng.integers(1, 4))):
            t = str(rng.choice(BOX_TYPES))
            try_add(t, (-170.0, 20.0), (-45.0, 45.0), (-30.0, 30.0), min_gap=12.0)
    elif mode == "roll":
        # 굴리기 전용: flat과 정사각형 단면을 섞어 스캔 지점에 배치
        scan_type = "flat" if rng.random() < 0.55 else str(rng.choice(("standard", "small", "cube", "mini", "tiny")))
        try_add(scan_type, (125, 125), (0, 0), (0, 0), xy_fixed=(125.0, 0.0), yaw_fixed=0.0)
        for _ in range(int(rng.integers(1, 3))):
            t = str(rng.choice(BOX_TYPES))
            try_add(t, (-175.0, -30.0), (-40.0, 40.0), (-20.0, 20.0), min_gap=15.0)
    elif mode == "push":
        # 밀기가 나오도록 좁은 간격(2~5mm)으로 붙인 2~4개 배치
        base_type = str(rng.choice(("standard", "small", "cube", "mini")))
        bl, bw, _ = sizes[base_type]
        bx = float(rng.uniform(-145.0, -90.0))
        by = float(rng.uniform(-15.0, 15.0))
        try_add(base_type, (bx, bx), (by, by), (0, 0), xy_fixed=(bx, by), yaw_fixed=0.0)
        gap = float(rng.uniform(2.0, 5.0))
        other_type = str(rng.choice(("standard", "small", "cube", "mini")))
        ol, ow, _ = sizes[other_type]
        if rng.random() < 0.5:
            # 옆(+y 또는 -y)에 바짝 붙임
            sign = 1.0 if by < 0 else -1.0
            try_add(other_type, (0, 0), (0, 0), (0, 0), min_gap=0.5,
                    xy_fixed=(bx, by + sign * (bw / 2 + ow / 2 + gap)), yaw_fixed=0.0)
        else:
            # 앞(+x)에 바짝 붙임
            try_add(other_type, (0, 0), (0, 0), (0, 0), min_gap=0.5,
                    xy_fixed=(bx + bl / 2 + ol / 2 + gap, by), yaw_fixed=0.0)
        for _ in range(int(rng.integers(1, 3))):
            t = str(rng.choice(BOX_TYPES))
            try_add(t, (-175.0, 20.0), (-45.0, 45.0), (-25.0, 25.0), min_gap=10.0)
    else:
        # 일반 벨트 더미: 1층 2~4개 (+ 35% 확률로 2단 쌓임, 같은 종류 중복 허용)
        n = int(rng.integers(2, 5))
        first_type = str(rng.choice(BOX_TYPES))
        for k in range(n):
            t = first_type if (k == 1 and rng.random() < 0.45) else str(rng.choice(BOX_TYPES))
            try_add(t, (-170.0, 45.0), (-42.0, 42.0), (-35.0, 35.0), min_gap=8.0)
        if rng.random() < 0.35 and boxes:
            # 가장 큰 1층 상자 위에 2층 상자 얹기
            base = max(boxes, key=lambda e: sizes[e["type"]][0] * sizes[e["type"]][1])
            bl, bw, bh = sizes[base["type"]]
            small_cands = [t for t in BOX_TYPES if sizes[t][0] <= bl and sizes[t][1] <= bw]
            if small_cands:
                top_t = str(rng.choice(small_cands))
                boxes.append(dict(
                    type=top_t, product=TYPE_PRODUCT[top_t],
                    xy=list(base["xy"]), layer=1, z=bh,
                    yaw=round(float(base["yaw"] + rng.uniform(-15.0, 15.0)), 1),
                    barcode=str(rng.choice(("top", "side", "bottom"))),
                ))
    return boxes


class _Spin:
    """흐름의 턴테이블 촬영처럼 30도씩 돌리고 0.5초 쉬는 일을 틱마다 한 걸음씩 한다."""

    def __init__(self, cell: TrackedCell) -> None:
        self.cell, self.count, self.start = cell, 0, cell.turn_angle

    def on_tick(self) -> None:
        self.count += 1
        step, k = divmod(self.count, 90)
        u = min(k, 60) / 60
        self.cell.turn_to(self.start + 30.0 * (step + u * u * (3 - 2 * u)))


class _EpisodeRunner:
    """정답을 아는 채점 하네스. TrackedCell에는 BlindDevice만 넘긴다."""

    def __init__(self, cfg: dict, faults: list[Fault], rng: np.random.Generator, stats: CheckStats,
                 *, height_bias_mm: float = 0.0, on_table: str | None = None) -> None:
        self.cfg = cfg
        self.rng = rng
        self.stats = stats
        self.raw = MockCell(cfg, faults)
        if on_table is not None:
            self.raw.teleport(on_table, (*cfg["turntable"]["center_xy"], self.raw.z0 + 60.0), float(rng.uniform(-math.pi, math.pi)))
            self.raw.land(on_table)
        self.tracked = TrackedCell(BlindDevice(self.raw, rng, height_bias_mm=height_bias_mm), cfg, shuffled_box_masks(rng))
        self.gt_map: dict[str, str] = {}  # track_id -> gt_name
        self._active_fault = "정상"
        self._wrap_confirm()
        # 정답 판정용: 이번 동작에서 실제로 손에 붙은 상자
        self._bound: set[str] = set()
        bind = self.raw._bind

        def spy_bind(arm, name, *args, **kwargs):
            self._bound.add(name)
            return bind(arm, name, *args, **kwargs)

        self.raw._bind = spy_bind

        # 처음 한 번은 두 팔을 비켜 셀 전체를 보고(LineFlow가 loaded_boxes를 부를 때), 차례 시작은 대기 자세에서 본다.
        self._arms_to("view")
        self.line = flow_line.LineFlow(cfg, cell=self.tracked)
        self._arms_to("park")
        self.tracked.look()
        self._sync_initial_gt_map()

    def _arms_to(self, where: str) -> None:
        for name, arm in self.tracked.arms.items():
            if where == "park":
                arm.park()
            else:
                arm.move(arm.kin.expand(np.radians(self.cfg[name]["view_pose"])))

    def _ask(self, ask: Ask, tid: str, *, arm=None) -> tuple[Verdict, Verdict]:
        """묻고, 모르면 두 팔을 비킨 뒤 한 번 더 묻는다. (첫 답, 마지막 답)."""
        first = last = self.tracked.confirm(ask, tid, arm=arm)
        if first.check is Check.UNKNOWN:
            self._arms_to("view")
            last = self.tracked.confirm(ask, tid, arm=arm)
            self._arms_to("park")
        return first, last

    def _pose_ok(self, verdict: Verdict, gt_name: str) -> bool:
        """YES에 붙은 자세가 실제 상자와 같은가."""
        return verdict.pose is not None and float(np.linalg.norm(verdict.pose.center - self.raw.box(gt_name).center)) <= POSITION_MM

    def _wrap_confirm(self) -> None:
        orig_confirm = self.tracked.confirm

        def spied(ask: Ask, name: str, *, arm=None) -> Verdict:
            verdict = orig_confirm(ask, name, arm=arm)
            if ask in (Ask.LIFTED, Ask.HELD):
                raw_arm = self.raw.arms[arm.name] if arm is not None else None
                truth = bool(raw_arm.held) if raw_arm is not None else False
                self._record(ask, truth, verdict, zone="hand", fault=self._active_fault)
            elif ask is Ask.ARRIVED and self._belt_spy is not None:
                self._belt_spy.append(verdict)
            return verdict

        self._belt_spy: list[Verdict] | None = None
        self.tracked.confirm = spied

    def _sync_initial_gt_map(self) -> None:
        """처음 관측된 track_id를 정답 상자 이름에 가까운 짝부터 1:1 대응한다 (채점 전용)."""
        pairs = sorted((float(np.linalg.norm(self.raw.box(gt).center - pose.center)), tid, gt)
                       for tid, pose in self.tracked.observed.items() for gt in self.raw._active)
        for distance, tid, gt in pairs:
            if distance < 25.0 and tid not in self.gt_map and gt not in self.gt_map.values():
                self.gt_map[tid] = gt

    def _check_names_and_errors(self) -> None:
        """확실하고 관측된 모든 상자의 이름 일치 여부와 위치·각도 오차를 잰다."""
        for tid in list(self.tracked.observed):
            try:
                track = self.tracked.ledger.box(tid)
            except KeyError:
                continue
            if not (track.certain and not track.occluded):
                continue
            obs = track.pose
            nearest = min(
                ((float(np.linalg.norm(self.raw.box(g).center - obs.center)), g) for g in self.raw._active),
                default=(math.inf, None),
            )
            actual_gt = nearest[1] if nearest[0] < 25.0 else None
            expected_gt = self.gt_map.get(tid)
            if expected_gt is None and actual_gt is not None:
                self.gt_map[tid] = actual_gt
                expected_gt = actual_gt
            if expected_gt is None or actual_gt is None:
                continue
            self.stats.pose_checks += 1
            if actual_gt != expected_gt:
                self.stats.name_swaps += 1
                if len(self.stats.swap_details) < 20:
                    self.stats.swap_details.append(dict(
                        episode=self.stats.episode, fault=self._active_fault, track=tid, expected=expected_gt, actual=actual_gt,
                        obs=obs.center.round(1).tolist(),
                    ))
                continue
            gt_pose = self.raw.box(expected_gt)
            self.stats.pos_errors.append(float(np.linalg.norm(obs.center - gt_pose.center)))
            self.stats.xy_errors.append(float(np.linalg.norm(obs.center[:2] - gt_pose.center[:2])))
            self.stats.yaw_errors.append(float(perc.yaw_error(obs.yaw, gt_pose.rot, gt_pose.dims[:2], gt_pose.size)))
            if self.stats.pos_errors[-1] > POSITION_MM or self.stats.yaw_errors[-1] > 12:
                self.stats.outliers.append(dict(
                    episode=self.stats.episode, fault=self._active_fault, track=tid, kind=track.kind,
                    seen=[*obs.center.round(1).tolist(), *obs.dims], real=[*gt_pose.center.round(1).tolist(), *gt_pose.dims],
                    mm=round(self.stats.pos_errors[-1], 1), deg=round(self.stats.yaw_errors[-1], 1)))

    def _record(self, ask: Ask, truth: bool, verdict: Verdict, *, zone: str, fault: str, detail: str = "",
                first: Verdict | None = None) -> None:
        self.stats.matrix[(ask.value, truth, verdict.check.value)] += 1
        self.stats.by_fault[(ask.value, fault, verdict.check.value)] += 1
        if ask is Ask.PLACED:
            if fault == "정상":
                group = "정상(성공)" if truth else "정상(실제 실패)"
            elif fault in ("빈 영상", "빈 영상_roll"):
                group = "단발 빈 영상"
            else:
                group = "실패 주입"
            self.stats.by_zone[(zone, group, verdict.check.value)] += 1
            if first is not None:
                self.stats.first_answer[(zone, group, first.check.value)] += 1
            if group == "정상(실제 실패)":
                self.stats.real_failures[(zone, detail)] += 1
        if not truth and verdict.check is Check.YES:
            self.stats.false_yes.append(dict(
                episode=self.stats.episode, ask=ask.value, zone=zone, fault=fault, reason=verdict.reason, detail=detail,
            ))
        if truth and fault == "정상" and verdict.check is not Check.YES:
            self.stats.missed_reasons[(ask.value, zone, verdict.check.value, verdict.reason)] += 1
            self.stats.misses.append(dict(episode=self.stats.episode, ask=ask.value, zone=zone, check=verdict.check.value,
                                          reason=verdict.reason))

    def _fired_fault_kinds(self, before_fired: set[int]) -> list[str]:
        return [self.raw._faults[i].kind for i in sorted(self.raw._fired - before_fired)]

    def _active_snapshot(self) -> dict[str, Box]:
        return {g: replace(self.raw.box(g), center=self.raw.box(g).center.copy(), rot=self.raw.box(g).rot.copy())
                for g in self.raw._active}

    def _pick_and_place(
        self,
        arm_name: str,
        tid: str,
        options: list,
        dest_xy: tuple[float, float],
        dest_yaw: float,
        surface_z: float,
        zone: str,
        *,
        zone_label: str | None = None,
        turns=None,
        prefer_high: bool = False,
        aside_arm: str | None = None,
        fault_tag: str = "정상",
        attempts: int = 1,
    ) -> bool:
        """집기→운반→놓기→PLACED 확인을 수행하고 채점한다. 성공적으로 놓기를 마쳤으면 True."""
        from contextlib import nullcontext

        zlabel = zone_label or zone
        gt_name = self.gt_map.get(tid)
        if gt_name is None or not options:
            return False
        arm = self.tracked.arms[arm_name]
        before_snap = self._active_snapshot()
        before_fired = set(self.raw._fired)
        self._bound.clear()
        self._active_fault = fault_tag
        self.stats.actions[f"pick_place:{zlabel}"] += 1

        dropped_on_carry = False
        goal_box = None
        ctx = self.line.aside(aside_arm) if aside_arm else nullcontext()
        with ctx:
            # 집기 시도
            try:
                bg = flow_line.flow.Flow.grasp_box(self.line, arm, tid, options, record=False, attempts=attempts)
            except Unconfirmed:
                arm.gripper(self.line.jaw_angle(flow_line.OPEN_GAP), 0.3)
                arm.park()
                self.stats.skipped[f"집기 확인 실패:{fault_tag}"] += 1
                return False
            except Unreachable:
                arm.park()
                self.stats.skipped["집기 닿지 않음"] += 1
                return False
            if bg is None:
                arm.park()
                self.stats.skipped["집을 자세 없음"] += 1
                return False

            # 운반 높이로 상승
            try:
                self.line.lift_to_carry(arm, self.line.z0 + 40, tid, bg)
            except Unconfirmed:
                dropped_on_carry = True
            except Unreachable:
                arm.gripper(self.line.jaw_angle(flow_line.OPEN_GAP), 0.3)
                arm.park()
                self.stats.skipped["운반 높이 닿지 않음"] += 1
                return False

            # 놓기
            if dropped_on_carry:
                # 운반 중 놓침 후에도 놓기 완료 알림과 PLACED 확인을 거쳐 NO가 나오는지까지 검증한다.
                b_plan = self.tracked.box(tid)
                goal_box = Box(tid, -1, np.array([*dest_xy, surface_z + b_plan.dims[2] / 2 + 1.0]),
                               b_plan.rot.copy(), b_plan.size, "")
                arm.gripper(self.line.jaw_angle(flow_line.OPEN_GAP), 0.3)
                self.tracked.placed(arm, tid, goal_box, zone)
                arm.park()
            else:
                orig_placed = self.tracked.placed
                captured: list[Box] = []

                def spy_placed(a, n, g, z):
                    captured.append(g)
                    return orig_placed(a, n, g, z)

                self.tracked.placed = spy_placed
                try:
                    self.line.place(arm, tid, bg, dest_xy, dest_yaw, surface_z,
                                    turns=turns, prefer_high=prefer_high, zone=zone)
                except Unconfirmed:
                    # place 내부 놓기 직전 check_hold에서 운반 중 놓침을 잡은 경우
                    dropped_on_carry = True
                    b_plan = self.tracked.box(tid)
                    goal_box = Box(tid, -1, np.array([*dest_xy, surface_z + b_plan.dims[2] / 2 + 1.0]),
                                   b_plan.rot.copy(), b_plan.size, "")
                    arm.gripper(self.line.jaw_angle(flow_line.OPEN_GAP), 0.3)
                    orig_placed(arm, tid, goal_box, zone)
                    arm.park()
                except Unreachable:
                    arm.gripper(self.line.jaw_angle(flow_line.OPEN_GAP), 0.3)
                    arm.park()
                    self.stats.skipped["놓을 자세 없음"] += 1
                    return False
                finally:
                    self.tracked.placed = orig_placed
                if captured:
                    goal_box = captured[-1]

        if goal_box is None:
            return False

        # PLACED 확인 및 정답 대조
        first, verdict = self._ask(Ask.PLACED, tid, arm=arm)
        self._check_names_and_errors()

        fired = self._fired_fault_kinds(before_fired)
        gt_after = self.raw.box(gt_name)
        # 넣은 실패의 이름이 아니라 실제로 일어난 일로 정답을 정한다. 목표만 손에 붙었고, 놓을 자리에 있고, 이웃이 크게 밀려나지 않았다.
        pivot = np.array(self.cfg["turntable"]["center_xy"], float)
        moved = {}
        for g, b in before_snap.items():
            if g == gt_name:
                continue
            now = self.raw.box(g).center
            if self._spinning and self.raw._on_table(b):  # 돌기만 했으면 중심축까지의 거리와 높이가 그대로다
                moved[g] = math.hypot(np.linalg.norm(now[:2] - pivot) - np.linalg.norm(b.center[:2] - pivot), now[2] - b.center[2])
            else:
                moved[g] = float(np.linalg.norm(now - b.center))
        at_goal = _same_pose(goal_box, gt_after)
        alone = self._bound == {gt_name}
        knocked = [g for g, mm in moved.items() if mm > 35.0]
        truth = bool(alone and at_goal and not dropped_on_carry and not knocked)
        detail = f"fired={fired} 손에 붙음={len(self._bound)} at_goal={at_goal} 밀려난 이웃={len(knocked)}"
        if truth and verdict.check is Check.YES:
            # YES라면 붙인 자세가 맞고, 자리가 달라진 이웃을 모두 알렸어야 한다.
            told = {self.gt_map.get(n) for n in verdict.neighbors}
            silent = [g for g, mm in moved.items() if mm > POSITION_MM and g not in told]
            if silent or not self._pose_ok(verdict, gt_name):
                truth, detail = False, f"{detail} 알리지 않은 이웃={len(silent)} 자세 맞음={self._pose_ok(verdict, gt_name)}"
        self._record(Ask.PLACED, truth, verdict, zone=zlabel, fault=fault_tag, detail=detail, first=first)
        return verdict.check is Check.YES and truth

    _spinning = False

    def run_belt_transfer(self, fault_tag: str = "정상", zone_label: str = "belt") -> bool:
        boxes = self.tracked.pile()
        if not boxes:
            return False
        state = self.line.lined_up(boxes)
        todo = [b for b in boxes if not state[b.id]]
        if not todo:
            return False
        pickable = [(b, g) for b in todo if (g := self.line.arm1_grasps(b, boxes))]
        if not pickable:
            return False
        choice = self.line.choose_slot(boxes, pickable)
        if choice is None:
            return False
        b, opts, slot = choice
        # 이미 놓으려는 자리와 거의 같은 자리(15mm 이내, 1층)면 불필요한 제자리 집기를 건너뛴다.
        if math.hypot(b.center[0] - slot, b.center[1]) < 15.0 and b.bottom < self.line.z0 + 12.0:
            return False
        return self._pick_and_place("arm1", b.id, opts, (slot, 0.0), 0.0, self.line.z0, "belt",
                                    zone_label=zone_label, prefer_high=True, fault_tag=fault_tag, attempts=1)

    def run_short_transfer(self, fault_tag: str = "정상") -> None:
        """벨트 1층 상자를 이웃과 겹치지 않게 4~30mm만 옮긴다. 목표도 이웃도 옛 자리와 겹쳐 가장 헷갈린다."""
        boxes, rng = self.tracked.pile(), self.rng
        for b in (boxes[i] for i in rng.permutation(len(boxes))):
            options = self.line.arm1_grasps(b, boxes) if b.bottom <= self.line.z0 + 12.0 else []
            for _ in range(30 if options else 0):
                angle, distance = rng.uniform(0, 2 * np.pi), rng.uniform(4, 30)
                xy = b.center[:2] + distance * np.array([np.cos(angle), np.sin(angle)])
                yaw = 0.0 if rng.random() < 0.5 else float(rng.uniform(-0.5, 0.5))
                c, s = np.cos(yaw), np.sin(yaw)
                half = np.array(b.dims[:2]) / 2 + 3
                goal = (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half) @ np.array([[c, s], [-s, c]]) + xy
                if abs(xy[1]) < 45 and not any(_sep_axis_overlap(goal, o.footprint()) for o in boxes if o.id != b.id):
                    self._pick_and_place("arm1", b.id, options, tuple(xy), yaw, self.line.z0, "belt",
                                         zone_label="belt(가까이)", prefer_high=True, fault_tag=fault_tag)
                    return

    def run_turning_transfer(self, gt_table: str, fault_tag: str = "정상") -> None:
        """턴테이블이 상자를 돌리는 동안 Arm 1이 벨트에서 집고 놓는다. 끝나면 턴테이블 위 상자도 확인한다."""
        tid = next((t for t, g in self.gt_map.items() if g == gt_table), None)
        spin = _Spin(self.tracked)
        self.raw.jobs.append(spin)
        self._spinning = True
        self.stats.actions["turning"] += 1
        for _ in range(3):
            if not self.run_belt_transfer(fault_tag, "belt(회전 중)") or fault_tag != "정상":
                break
        if tid is not None:
            for _ in range(12):  # 돌고 있을 때 물으면 모른다고 해야 한다
                self.tracked.tick()
            while spin.count % 90 not in range(5, 55):
                self.tracked.tick()
            verdict = self.tracked.confirm(Ask.ARRIVED, tid)
            self._record(Ask.ARRIVED, False, verdict, zone="turntable(회전 중)", fault="도는 중에 물음")
        self.raw.jobs.remove(spin)
        self._spinning = False
        self.tracked.wait(TURN_SETTLE_S)
        if tid is not None:
            _, verdict = self._ask(Ask.ARRIVED, tid)
            self._check_names_and_errors()
            truth = verdict.check is not Check.YES or self._pose_ok(verdict, gt_table)
            self._record(Ask.ARRIVED, truth, verdict, zone="turntable(회전 뒤)", fault=fault_tag)

    def run_tray_roundtrip(self, tray_name: str, fault_tag: str = "정상") -> None:
        boxes = self.tracked.pile()
        if not boxes:
            return
        tray = next(t for t in self.cfg["isolation"]["trays"] if t["name"] == tray_name)
        arm_name = "arm1" if tray_name == "new_product" else "arm2"
        other_arm = "arm2" if arm_name == "arm1" else "arm1"
        cand = sorted(boxes, key=lambda b: b.center[0] if arm_name == "arm1" else -b.center[0])
        target, opts = None, []
        for b in cand:
            g = self.line.reachable(arm_name, b, boxes)
            if g:
                target, opts = b, g
                break
        if target is None:
            return
        ok_put = self._pick_and_place(
            arm_name, target.id, opts, tuple(tray["xy"]), 0.0, self.line.z0, "storage",
            zone_label=f"tray:{tray_name}", aside_arm=other_arm, fault_tag=fault_tag, attempts=1,
        )
        if not ok_put or fault_tag != "정상":
            return
        # 트레이에서 다시 집어 벨트 빈자리에 놓기
        slot = self.line.free_slot(self.tracked.pile(), target.id, off_belt=self.tracked.box(target.id))
        if slot is None:
            return
        b_tray = self.tracked.box(target.id)
        opts_back = self.line.reachable(arm_name, b_tray, [b_tray])
        if not opts_back:
            return
        self._pick_and_place(
            arm_name, target.id, opts_back, (slot, 0.0), 0.0, self.line.z0, "belt",
            zone_label="belt(from_tray)", aside_arm=other_arm, fault_tag="정상", attempts=1,
        )

    def run_turntable_cycle(self, fault_tag: str = "정상") -> None:
        boxes = self.tracked.pile()
        if not boxes:
            return
        b = max(boxes, key=lambda x: x.center[0])
        opts = self.line.reachable("arm2", b, boxes)
        if not opts:
            return
        ok_put = self._pick_and_place(
            "arm2", b.id, opts, tuple(self.cfg["turntable"]["center_xy"]), 0.0, self.line.z0, "table",
            zone_label="turntable", aside_arm="arm1", fault_tag=fault_tag, attempts=1,
        )
        if fault_tag != "정상":
            return
        # 턴테이블에 실제로 놓였으면 회전 + ARRIVED 확인 + 다시 집기
        gt = self.gt_map.get(b.id)
        if gt is None or not self.raw._on_table(self.raw.box(gt)):
            return
        self.stats.actions["turntable_rotate"] += 1
        delta = float(self.rng.choice((30.0, 60.0, 90.0)))
        self.tracked.turn_to(self.tracked.turn_angle + delta)
        self.tracked.turn_angle += delta
        self.tracked.wait(TURN_SETTLE_S)
        _, verdict = self._ask(Ask.ARRIVED, b.id)
        self._check_names_and_errors()
        gt_after = self.raw.box(gt)
        truth = bool(self.raw._on_table(gt_after))
        if verdict.check is Check.YES:  # 이름이 뒤바뀌거나 실제 위치에서 벗어나면 잘못된 YES로 잡는다
            truth = truth and self._pose_ok(verdict, gt)
        self._record(Ask.ARRIVED, truth, verdict, zone="turntable", fault="정상")
        if not ok_put:
            return
        # 턴테이블에서 다시 집어 벨트(또는 item_damage 트레이)로 옮기기
        b_tt = self.tracked.box(b.id)
        slot = self.line.free_slot(self.tracked.pile(), b.id, max_x=-20.0, off_belt=b_tt)
        if slot is not None:
            opts_back = self.line.reachable("arm1", b_tt, [b_tt])
            if opts_back:
                self._pick_and_place("arm1", b.id, opts_back, (slot, 0.0), 0.0, self.line.z0, "belt",
                                     zone_label="belt(from_table)", aside_arm="arm2", fault_tag="정상", attempts=1)

    def run_plate_and_roll(self, fault_tag: str = "정상") -> None:
        boxes = self.tracked.pile()
        if not boxes:
            return
        b = max(boxes, key=lambda x: x.center[0])
        arm2 = self.tracked.arms["arm2"]
        plate_y = self.line.plate_y(b.dims[1], b.dims[2])
        surface = self.line.plate_z(plate_y - b.dims[1] / 2)
        tcp = self.line.grip_offset(b.dims[1])
        pt = np.array([self.line.scan_xy[0], plate_y, surface + b.dims[2] + 1 - grip_depth(b, self.line.depth) + GRIP_DEPTH])
        opts, chosen_yaw = [], 0.0
        for yaw_goal in (0.0, math.pi):
            cand = [g for g in self.line.reachable("arm2", b, boxes)
                    if all(arm2.kin.solve_down(pt + [0, 0, up], g.finger_yaw + yaw_goal - b.yaw, tcp) is not None for up in (0, 40))
                    and self.line.release_tcp(arm2, pt, g.finger_yaw + yaw_goal - b.yaw, b.dims[1]) is not None]
            if cand:
                opts, chosen_yaw = cand, yaw_goal
                break
        if not opts:
            return
        place_fault = "정상" if fault_tag in ("굴림 실패", "빈 영상_roll", "빈 영상2_roll") else fault_tag
        ok_put = self._pick_and_place(
            "arm2", b.id, opts, (self.line.scan_xy[0], plate_y), chosen_yaw, surface, "plate",
            zone_label="plate", turns=(0.0,), fault_tag=place_fault, attempts=1,
        )
        if not ok_put or place_fault != "정상":
            return
        gt = self.gt_map.get(b.id)
        if gt is None:
            return
        b_plate = self.tracked.box(b.id)
        limit = self.line.roll_limit(b_plate.dims[2], b_plate.dims[1])
        if limit < 45.0:
            return
        face_before = face_toward(self.raw.box(gt), (0, 0, 1))
        self.stats.actions["roll"] += 1
        self._active_fault = fault_tag
        try:
            self.line.roll(b.id, limit)
        except Unreachable:
            arm2.park()
            return
        _, verdict = self._ask(Ask.ROLLED, b.id, arm=arm2)
        self._check_names_and_errors()
        face_after = face_toward(self.raw.box(gt), (0, 0, 1))
        truth = face_after != face_before
        if verdict.check is Check.YES:
            truth = truth and self._pose_ok(verdict, gt)
        elif verdict.check is Check.UNKNOWN:
            self.stats.rolled_pose[(truth, "자세 없음" if verdict.pose is None else
                                    "자세 있음" if self._pose_ok(verdict, gt) else "틀린 자세")] += 1
        self._record(Ask.ROLLED, truth, verdict, zone="plate", fault=fault_tag,
                     detail=f"dims={b_plate.dims} {face_before}->{face_after}")

        # 받침에서 다시 집어 스캔 지점(벨트)으로 복귀
        if fault_tag == "정상":
            b_after = self.tracked.box(b.id)
            opts_rec = self.line.reachable("arm2", b_after, self.tracked.pile(), flow_line.PLATE_MAX_TILT)
            if opts_rec:
                self._pick_and_place("arm2", b.id, opts_rec, tuple(self.line.scan_xy), 0.0, self.line.z0, "belt",
                                     zone_label="belt(from_plate)", fault_tag="정상", attempts=1)

    def run_push(self, fault_tag: str = "정상") -> None:
        boxes = self.tracked.pile()
        if not boxes:
            return
        opts = self.line.push_options(boxes, boxes)
        if not opts:
            return
        p = opts[0]
        gt = self.gt_map.get(p.box_id)
        if gt is None:
            return
        self.stats.actions["push"] += 1
        self._active_fault = fault_tag
        try:
            self.line.push(p)
        except Unreachable:
            self.tracked.arms["arm1"].park()
            return
        _, verdict = self._ask(Ask.ARRIVED, p.box_id)
        self._check_names_and_errors()
        # 밀기는 목적지가 셀에 전달되지 않으므로, 이름과 위치가 실제 상자와 일치하는지 검증
        truth = verdict.check is not Check.YES or self._pose_ok(verdict, gt)
        self._record(Ask.ARRIVED, truth, verdict, zone="belt(push)", fault=fault_tag)

    def run_belt_move(self, fault_tag: str = "정상") -> None:
        boxes = self.tracked.pile()
        if not boxes:
            return
        ref = min(boxes, key=lambda b: b.center[0])
        gt = self.gt_map.get(ref.id)
        if gt is None:
            return
        # 벨트 끝을 넘지 않는 이동 거리 선택
        max_x = max(b.center[0] + b.dims[0] / 2 for b in boxes)
        room = 210.0 - max_x
        if room < 30.0:
            return
        dist = float(self.rng.uniform(28.0, min(90.0, room)))
        x0_gt = float(self.raw.box(gt).center[0])
        x0_plan = float(ref.center[0])
        self.stats.actions["belt_move"] += 1
        self._active_fault = fault_tag
        t0 = self.tracked.ticks
        self._belt_spy = []
        try:
            self.line.run_belt(lambda: self.tracked.box(ref.id).center[0] - x0_plan >= dist,
                               "벨트 이동", ref.id)
        except Unconfirmed:
            pass
        verdicts = self._belt_spy
        self._belt_spy = None
        if not verdicts:
            return
        verdict = verdicts[-1]
        if verdict.check is Check.UNKNOWN:
            _, verdict = self._ask(Ask.ARRIVED, ref.id)
        self._check_names_and_errors()
        # run_belt는 wait(0.4)=24틱을 포함하므로 실제 구동 틱은 명령 거리에서 복원한다.
        cmd_ticks = max(1, math.ceil(dist * 60.0 / self.cfg["belt"]["speed"]))
        cmd_dist = cmd_ticks * self.cfg["belt"]["speed"] / 60.0
        actual_dx = float(self.raw.box(gt).center[0]) - x0_gt
        truth = abs(actual_dx - cmd_dist) <= POSITION_MM
        if verdict.check is Check.YES:
            truth = truth and self._pose_ok(verdict, gt)
        self._record(Ask.ARRIVED, truth, verdict, zone="belt(move)", fault=fault_tag,
                     detail=f"cmd={cmd_dist:.1f} actual={actual_dx:.1f} t={self.tracked.ticks - t0}")

    def run_exit(self, fault_tag: str = "정상") -> None:
        boxes = self.tracked.pile()
        if not boxes:
            return
        lead = max(boxes, key=lambda b: b.center[0])
        gt = self.gt_map.get(lead.id)
        if gt is None:
            return
        belt = self.cfg["belt"]
        belt_end = float(belt_center(belt)) + float(belt["length"]) / 2
        rear = float(lead.center[0] - lead.dims[0] / 2)
        need = max(60.0, belt_end - rear + 35.0)
        if fault_tag == "이동 부족":
            dist = max(25.0, (belt_end - float(lead.center[0])) * 0.4)
        else:
            dist = need
        self.stats.actions["exit"] += 1
        self._active_fault = fault_tag
        self.tracked.belt_run(1)
        ticks = max(1, round(dist * 60.0 / belt["speed"]))
        exited: set[str] = set()
        for _ in range(ticks):
            self.tracked.tick()
            # 모의 셀에는 벨트 끝 낙하가 없으므로, 실제 상자가 벨트 끝에 도달하면 물리 배출을 모사한다.
            for g in self.raw._active:
                if g not in exited and self.raw._on_belt(self.raw.box(g), 10.0, feed=True) and self.raw.box(g).center[0] >= belt_end - 2.0:
                    self.raw.put_away(g)
                    exited.add(g)
        self.tracked.belt_stop()
        self.tracked.wait(0.3)
        _, verdict = self._ask(Ask.EXITED, lead.id)
        self._check_names_and_errors()
        truth = not self.raw._on_belt(self.raw.box(gt), 10.0, feed=True)
        self._record(Ask.EXITED, truth, verdict, zone="belt(exit)", fault=fault_tag,
                     detail=f"raw_x={self.raw.box(gt).center[0]:.1f} dist={dist:.1f}")


def _build_faults(kind: str) -> list[Fault]:
    if kind == "정상" or kind == "이동 부족":
        return []
    if kind == "빈 영상":
        # look() 두 번 다음 confirm 1차 촬영(3)을 빈 영상으로
        return [Fault("빈 영상", "top", occurrence=3)]
    if kind == "빈 영상2":
        return [Fault("빈 영상", "top", occurrence=n) for n in (3, 4)]
    if kind == "빈 영상_roll":
        # look(1, 2), plate PLACED(3), ROLLED 1차(4)
        return [Fault("빈 영상", "top", occurrence=4)]
    if kind == "빈 영상2_roll":
        return [Fault("빈 영상", "top", occurrence=n) for n in (4, 5)]
    return [Fault(kind, "*", occurrence=1)]


def _run_batch(args: tuple) -> CheckStats:
    """(첫 장면 번호, 장면 수, 시드[, 높이 치우침 mm])."""
    start_ep, count, base_seed, bias = (*args, 0.0)[:4]
    stats = CheckStats()
    base_cfg = load_config("workcell_line.yaml")
    # 로그 파일 생성과 ResNet 로딩을 차단한다.
    with patch.object(flow_line.flow, "Features", return_value=None), \
            patch.object(flow_line.flow, "log"), \
            patch.object(flow_line, "log"), \
            patch.object(flow_line.flow, "open_log"):
        for ep in range(start_ep, start_ep + count):
            stats.episode = ep
            rng = np.random.default_rng(base_seed + ep)
            scenario = ep % 26
            if ep >= SHORT_FROM:
                fkind = "정상" if rng.random() < 0.6 else str(rng.choice(PICK_FAULTS[:5]))
                runner = _EpisodeRunner(dict(base_cfg, pile=_make_pile(rng, "belt")), _build_faults(fkind), rng, stats,
                                        height_bias_mm=bias)
                runner.run_short_transfer(fkind)
            elif ep >= TURNING_FROM:
                # 턴테이블이 상자를 돌리는 동안 벨트에서 집고 놓기 (정상 60%, 실패 40%)
                fkind = "정상" if rng.random() < 0.6 else str(rng.choice(PICK_FAULTS[:5]))
                pile = _make_pile(rng, "belt")
                kind = str(rng.choice(BOX_TYPES))
                pile.append(dict(type=kind, product=TYPE_PRODUCT[kind], xy=[0, 0], layer=0, yaw=0, barcode="side"))
                name = f"pile{len(pile) - 1}"
                runner = _EpisodeRunner(dict(base_cfg, pile=pile), _build_faults(fkind), rng, stats,
                                        height_bias_mm=bias, on_table=name)
                runner.run_turning_transfer(name, fkind)
            elif scenario < 8:
                # 벨트 위 정상 연속 최대 3회 동작 (줄 서지 않은 상자만 골라 빈자리에 놓기)
                cfg = dict(base_cfg, pile=_make_pile(rng, "belt"))
                runner = _EpisodeRunner(cfg, [], rng, stats, height_bias_mm=bias)
                for _ in range(3):
                    if not runner.run_belt_transfer("정상"):
                        break
            elif scenario < 14:
                # 벨트 위 실패 주입 (7종 순환)
                fkind = PICK_FAULTS[(ep // 26 * 6 + (scenario - 8)) % len(PICK_FAULTS)]
                cfg = dict(base_cfg, pile=_make_pile(rng, "belt"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_belt_transfer(fkind)
            elif scenario in (14, 15):
                # 격리 트레이 3종 (정상 65%, 실패 35%)
                tray_name = ("item_damage", "new_product", "barcode_damage")[(ep // 26 * 2 + (scenario - 14)) % 3]
                fkind = "정상" if rng.random() < 0.65 else str(rng.choice(("놓은 자리 어긋남", "운반 중 놓침", "빈 영상2")))
                cfg = dict(base_cfg, pile=_make_pile(rng, "scan_ready" if tray_name != "new_product" else "belt"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_tray_roundtrip(tray_name, fkind)
            elif scenario in (16, 17):
                # 턴테이블 놓기 + 돌리기 + 복귀 (정상 65%, 실패 35%)
                fkind = "정상" if rng.random() < 0.65 else str(rng.choice(("놓은 자리 어긋남", "운반 중 놓침", "빈 영상2")))
                cfg = dict(base_cfg, pile=_make_pile(rng, "scan_ready"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_turntable_cycle(fkind)
            elif scenario in (18, 19, 20):
                # 뒤집기 받침 놓기 + 굴리기 + 복귀
                roll_choices = ("정상", "정상", "굴림 실패", "굴림 실패", "놓은 자리 어긋남", "빈 영상2_roll")
                fkind = roll_choices[(ep // 26 * 3 + (scenario - 18)) % len(roll_choices)]
                cfg = dict(base_cfg, pile=_make_pile(rng, "roll"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_plate_and_roll(fkind)
            elif scenario == 21:
                # 밀기 (정상 / 빈 영상2)
                fkind = "정상" if rng.random() < 0.75 else "빈 영상2"
                cfg = dict(base_cfg, pile=_make_pile(rng, "push"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_push(fkind)
            elif scenario in (22, 23):
                # 벨트 이동 (정상 / 벨트가 덜 감 / 빈 영상 / 빈 영상2)
                belt_choices = ("정상", "정상", "벨트가 덜 감", "벨트가 덜 감", "빈 영상", "빈 영상2")
                fkind = belt_choices[(ep // 26 * 2 + (scenario - 22)) % len(belt_choices)]
                cfg = dict(base_cfg, pile=_make_pile(rng, "belt"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_belt_move(fkind)
            else:
                # 배출 (정상 / 벨트가 덜 감 / 이동 부족 / 빈 영상2)
                exit_choices = ("정상", "정상", "벨트가 덜 감", "이동 부족", "빈 영상2")
                fkind = exit_choices[(ep // 26 * 2 + (scenario - 24)) % len(exit_choices)]
                cfg = dict(base_cfg, pile=_make_pile(rng, "scan_ready"))
                runner = _EpisodeRunner(cfg, _build_faults(fkind), rng, stats, height_bias_mm=bias)
                runner.run_exit(fkind)
    return stats


def measure_zone_visibility(cfg: dict) -> list[dict]:
    """팔 자세마다 각 자리에 놓인 상자가 위 카메라에 다 보이는지 잰다. (보인 자리 수, 본 자리 수)."""
    z0 = float(cfg["plane_height"])
    cam = perc.camera(cfg, "top")
    belt = cfg["belt"]
    spots = {
        "belt": [(belt["center_x"] + dx * belt["length"], dy * belt["width"]) for dx in (-0.3, 0.0, 0.3) for dy in (-0.25, 0.0, 0.25)],
        "plate": [(125.0, -130.0)],
        "turntable": [tuple(cfg["turntable"]["center_xy"])],
        **{f"tray:{t['name']}": [tuple(t["xy"])] for t in cfg["isolation"]["trays"]},
    }
    rows = []
    for label, looking in (("두 팔 대기", ()), ("두 팔 보는 자세", ("arm1", "arm2")),
                           ("arm1만 보는 자세", ("arm1",)), ("arm2만 보는 자세", ("arm2",))):
        for zone, xys in spots.items():
            seen = {}
            for btype in BOX_TYPES:
                cell = MockCell(dict(cfg, pile=[dict(type=btype, product=TYPE_PRODUCT[btype], xy=[0, 0], layer=0, yaw=0, barcode="top")]))
                cell.teleport("pile0", (*cfg["scan_slot_xy"], z0 + 200.0), 0.0)
                for name in looking:
                    arm = cell.arms[name]
                    arm.move(arm.kin.expand(np.radians(cfg[name]["view_pose"])))
                ok = 0
                for x, y in xys:
                    cell.teleport("pile0", (x, y, z0 + 60.0), 0.0)
                    cell.land("pile0")
                    depth = cell.shoot("top", depth=True)["depth"]
                    surf = DepthSurface(np.where(np.isfinite(depth), depth * 1000.0, 0.0).astype(np.float32), cam)
                    ok += surf.clear_top(cell.box("pile0"), FOOTPRINT_MARGIN_MM)
                seen[btype] = (int(ok), len(xys))
            rows.append(dict(arms=label, zone=zone, seen=seen))
    return rows


def format_report(stats: CheckStats, vis: list[dict], episodes: int, elapsed: float) -> str:
    lines = [f"# TrackedCell 채점 결과 ({episodes} 에피소드, {elapsed:.1f}초)", ""]

    # 1. 질문별 정답 × 답 표
    lines.append("## 1. 질문별 정답 × 답")
    lines.append("| 질문 | 정답 | YES | NO | UNKNOWN | 합계 | 비고 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for ask in Ask:
        note = "닿은 것만 확인(별도 집계)" if ask in (Ask.LIFTED, Ask.HELD) else ""
        for truth, tlabel in ((True, "성공"), (False, "실패")):
            y = stats.matrix[(ask.value, truth, "yes")]
            n = stats.matrix[(ask.value, truth, "no")]
            u = stats.matrix[(ask.value, truth, "unknown")]
            tot = y + n + u
            lines.append(f"| {ask.value} | {tlabel} | {y} | {n} | {u} | {tot} | {note} |")

    false_yes_non_jaw = [r for r in stats.false_yes if r["ask"] not in ("lifted", "held")]
    false_yes_jaw = [r for r in stats.false_yes if r["ask"] in ("lifted", "held")]
    lines.append("")
    lines.append(f"- 잘못된 YES (관측 기반 질문): **{len(false_yes_non_jaw)}건** / (그리퍼 접촉 질문): **{len(false_yes_jaw)}건**")
    lines.append(f"- 이름 뒤바뀜: **{stats.name_swaps}건** (확실·관측 상자 점검 {stats.pose_checks}회 중)")

    # 2. 위치·각도 오차
    lines.append("")
    lines.append("## 2. 이름이 확실한 상자의 위치·각도 오차")
    if stats.pos_errors:
        pos = np.array(stats.pos_errors)
        xy = np.array(stats.xy_errors)
        yaw = np.array(stats.yaw_errors)
        lines.append("| 항목 | 중앙값 | 95% | 최대 |")
        lines.append("| --- | ---: | ---: | ---: |")
        lines.append(f"| 3D 위치 오차 (mm) | {np.median(pos):.2f} | {np.percentile(pos, 95):.2f} | {pos.max():.2f} |")
        lines.append(f"| XY 위치 오차 (mm) | {np.median(xy):.2f} | {np.percentile(xy, 95):.2f} | {xy.max():.2f} |")
        lines.append(f"| 윗면 각도 오차 (도) | {np.median(yaw):.2f} | {np.percentile(yaw, 95):.2f} | {yaw.max():.2f} |")

    # 3. 자리별 PLACED 답한 비율
    lines.append("")
    lines.append("## 3. 자리별 PLACED 답한 비율")
    lines.append("| 자리 | 구분 | YES | NO | UNKNOWN | 합계 | YES 비율 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    zones = sorted({z for z, _, _ in stats.by_zone})
    for z in zones:
        for group in ("정상(성공)", "정상(실제 실패)", "단발 빈 영상", "실패 주입"):
            y = stats.by_zone[(z, group, "yes")]
            n = stats.by_zone[(z, group, "no")]
            u = stats.by_zone[(z, group, "unknown")]
            tot = y + n + u
            if tot:
                lines.append(f"| {z} | {group} | {y} | {n} | {u} | {tot} | {100.0 * y / tot:.1f}% |")
    # 벨트 전체(정상 성공) 합산 요약
    belt_zones = [z for z in zones if z == "belt" or z.startswith("belt(")]
    by = sum(stats.by_zone[(z, "정상(성공)", "yes")] for z in belt_zones)
    bn = sum(stats.by_zone[(z, "정상(성공)", "no")] for z in belt_zones)
    bu = sum(stats.by_zone[(z, "정상(성공)", "unknown")] for z in belt_zones)
    bt = by + bn + bu
    if bt:
        lines.append(f"| **벨트 전체** | **정상(성공)** | **{by}** | **{bn}** | **{bu}** | **{bt}** | **{100.0 * by / bt:.1f}%** |")

    # 4. 실패 종류별 판정
    lines.append("")
    lines.append("## 4. 실패 종류별 판정")
    lines.append("| 질문 | 조건/실패 | YES | NO | UNKNOWN | 합계 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    pairs = sorted({(a, f) for a, f, _ in stats.by_fault})
    for a, f in pairs:
        y = stats.by_fault[(a, f, "yes")]
        n = stats.by_fault[(a, f, "no")]
        u = stats.by_fault[(a, f, "unknown")]
        lines.append(f"| {a} | {f} | {y} | {n} | {u} | {y + n + u} |")

    # 5. 정상 동작에서 YES가 아닌 까닭
    lines.append("")
    lines.append("## 5. 정상 동작에서 YES라고 못 한 까닭")
    if stats.missed_reasons:
        for (a, z, c, r), cnt in stats.missed_reasons.most_common():
            lines.append(f"- `{a}` · `{z}` · {c}: {r} ({cnt}건)")
    else:
        lines.append("- 없음")

    # 6. 비켜 보기 전 첫 답
    lines += ["", "## 6. 비켜 보기 전 첫 답과 마지막 답 (PLACED, 정상 성공)",
              "| 자리 | 첫 답 YES | 마지막 답 YES | 합계 |", "| --- | ---: | ---: | ---: |"]
    for z in zones:
        tot = sum(stats.by_zone[(z, "정상(성공)", c)] for c in ("yes", "no", "unknown"))
        if tot:
            lines.append(f"| {z} | {stats.first_answer[(z, '정상(성공)', 'yes')]} | {stats.by_zone[(z, '정상(성공)', 'yes')]} | {tot} |")

    lines += ["", "## 7. 채점에서 빠지거나 정답이 실패인 정상 동작"]
    lines += [f"- 끝까지 못 간 동작 · {k}: {n}건" for k, n in stats.skipped.most_common()]
    lines += [f"- 정상인데 실제 실패 · {z}: {d} ({n}건)" for (z, d), n in stats.real_failures.most_common()]

    lines += ["", "## 8. 굴림을 모른다고 했을 때 붙인 자세", "| 실제로 굴렀나 | 붙인 자세 | 수 |", "| --- | --- | ---: |"]
    lines += [f"| {'예' if t else '아니요'} | {k} | {n} |" for (t, k), n in sorted(stats.rolled_pose.items())]

    # 9. 자리별 상부 카메라 가시성
    lines += ["", f"## 9. 팔 자세별로 윗면이 다 보인 자리 수 (여유 {FOOTPRINT_MARGIN_MM:g}mm)",
              "| 팔 자세 | 자리 | " + " | ".join(BOX_TYPES) + " |", "| --- | --- |" + " ---: |" * len(BOX_TYPES)]
    for row in vis:
        lines.append(f"| {row['arms']} | {row['zone']} | " + " | ".join("{}/{}".format(*row["seen"][t]) for t in BOX_TYPES) + " |")

    if stats.swap_details:
        lines.append("")
        lines.append("## 이름 뒤바뀜 상세 (최대 10건)")
        for item in stats.swap_details[:10]:
            lines.append(f"- {item}")

    if stats.false_yes:
        lines.append("")
        lines.append("## 잘못된 YES 상세 (최대 20건)")
        for item in stats.false_yes[:20]:
            lines.append(f"- {item}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=2000, help="총 무작위 에피소드 수 (기본 2000 → PLACED 2000+, 나머지 각 100+)")
    parser.add_argument("--seed", type=int, default=20261223, help="난수 고정 시드")
    parser.add_argument("--workers", type=int, default=4, help="병렬 프로세스 수 (최대 4)")
    parser.add_argument("--turning", type=int, default=200, help="턴테이블이 도는 동안 벨트에서 집고 놓는 장면 수")
    parser.add_argument("--short", type=int, default=200, help="벨트 위에서 가까이(4~30mm) 옮기는 장면 수")
    parser.add_argument("--height-bias", type=float, default=0.0, help="위 카메라가 높이를 잘못 재는 크기(mm, 양수면 높게)")
    parser.add_argument("--out", type=Path, default=OUT / "tracked_check", help="결과 저장 폴더")
    args = parser.parse_args(argv)
    workers = max(1, min(4, args.workers))

    t0 = time.perf_counter()
    cfg = load_config("workcell_line.yaml")
    vis = measure_zone_visibility(cfg)

    stats = CheckStats()
    chunk = max(1, math.ceil(args.episodes / workers / 4))
    batches = [(first + i, min(chunk, n - i), args.seed, args.height_bias)
               for first, n in ((0, args.episodes), (TURNING_FROM, args.turning), (SHORT_FROM, args.short)) for i in range(0, n, chunk)]
    if workers == 1:
        for batch in batches:
            stats.merge(_run_batch(batch))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_run_batch, batches):
                stats.merge(part)

    elapsed = time.perf_counter() - t0
    report = format_report(stats, vis, args.episodes + args.turning + args.short, elapsed)
    print(report)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    summary = dict(
        episodes=args.episodes,
        turning=args.turning,
        short=args.short,
        height_bias_mm=args.height_bias,
        seed=args.seed,
        elapsed_s=round(elapsed, 2),
        matrix={f"{a}|{int(t)}|{c}": n for (a, t, c), n in stats.matrix.items()},
        by_zone={f"{z}|{group}|{c}": n for (z, group, c), n in stats.by_zone.items()},
        by_fault={f"{a}|{f}|{c}": n for (a, f, c), n in stats.by_fault.items()},
        missed_reasons={f"{a}|{z}|{c}|{r}": n for (a, z, c, r), n in stats.missed_reasons.items()},
        first_answer={f"{z}|{g}|{c}": n for (z, g, c), n in stats.first_answer.items()},
        rolled_pose={f"{int(t)}|{k}": n for (t, k), n in stats.rolled_pose.items()},
        real_failures={f"{z}|{d}": n for (z, d), n in stats.real_failures.items()},
        skipped=dict(stats.skipped),
        name_swaps=stats.name_swaps,
        swap_details=stats.swap_details,
        pose_checks=stats.pose_checks,
        pos_mm=dict(median=float(np.median(stats.pos_errors)), p95=float(np.percentile(stats.pos_errors, 95)),
                    max=float(max(stats.pos_errors))) if stats.pos_errors else {},
        xy_mm=dict(median=float(np.median(stats.xy_errors)), p95=float(np.percentile(stats.xy_errors, 95)),
                   max=float(max(stats.xy_errors))) if stats.xy_errors else {},
        yaw_deg=dict(median=float(np.median(stats.yaw_errors)), p95=float(np.percentile(stats.yaw_errors, 95)),
                     max=float(max(stats.yaw_errors))) if stats.yaw_errors else {},
        visibility=vis,
        false_yes_count=len(stats.false_yes),
        false_yes=stats.false_yes[:50],
        misses=stats.misses,
        outliers=stats.outliers,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if stats.false_yes else 0


if __name__ == "__main__":
    raise SystemExit(main())
