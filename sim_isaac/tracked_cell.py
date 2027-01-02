"""정답 없이 상부 RGB-D 관측과 그리퍼 각도, 자기 명령만으로 동작하는 셀."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable

import numpy as np

import perception as perc
from box_ledger import BoxLedger, DepthSurface, Detection, MIN_PIXELS, Observation, Region
from cell_logic import Box
from cell_port import ArmPort, Ask, Check, Verdict
from incline import belt_center, in_normal_spot, input_area, spot_z, table_z, tray_z
from so101 import JAW_CLOSED, finger_spec, grip_offset

DEFAULT_BELT_ERROR_MM = 5.0  # 벨트 정지 고정 오차 한계(mm, 실측 전 가정)
DEFAULT_BELT_ERROR_RATIO = 0.05  # 벨트 이동량 비례 오차 한계(실측 전 가정)
DEFAULT_EXIT_STRIP_MM = 20.0  # 출구 앞 확인 띠 폭(mm)
DEFAULT_EMPTY_JAW_MARGIN_DEG = 2.0  # 빈손 각에서 이 안쪽이면 빈손으로 본다(도, 실측 전 가정)
PARK_TOL_RAD = math.radians(5.0)  # 대기 자세 허용 오차(rad)

_DEVICE_METHODS = frozenset({
    "has_camera", "shoot", "camera_model", "tick", "wait",
    "belt_run", "belt_stop", "turn_to", "add_fixed_camera", "belt_slope", "close",
})
_DEVICE_ATTRS = frozenset({
    "arms", "ticks", "recorder", "movies", "jobs", "parking_yaw", "turn_angle",
})


class BlindDevice:
    """정답 접근(box, pile, confirm, meta, track_bodies, 순간 이동 등)을 막는 장치 감싸기."""

    def __init__(self, device) -> None:
        object.__setattr__(self, "_raw", device)

    def __getattr__(self, name: str):
        if name in _DEVICE_METHODS or name in _DEVICE_ATTRS:
            return getattr(object.__getattribute__(self, "_raw"), name)
        raise PermissionError(f"정답을 숨긴 셀에서 장치의 '{name}' 접근은 금지되어 있습니다.")

    def __setattr__(self, name: str, value) -> None:
        if name in ("recorder", "movies", "jobs", "turn_angle"):
            setattr(object.__getattribute__(self, "_raw"), name, value)
            return
        raise PermissionError(f"정답을 숨긴 셀에서 장치의 '{name}' 수정은 금지되어 있습니다.")


def shuffled_box_masks(rng: np.random.Generator) -> Callable[[dict], list[np.ndarray]]:
    """모의 셀의 분할 영상에서 상자 마스크만 이름 없이 추출해 순서를 섞어 돌려준다."""

    def segment(shot: dict) -> list[np.ndarray]:
        ids, labels = shot["seg"]
        masks = [ids == k for k, v in labels.items() if "/Boxes/" in str(v)]
        masks = [m for m in masks if np.count_nonzero(m) >= 15]
        if not masks:
            return []
        order = rng.permutation(len(masks))
        return [masks[int(i)] for i in order]

    return segment


class _TrackedArm:
    """팔 명령을 장치에 넘기며 손 안 자세 갱신과 그리퍼 열기 전 빈손 검사를 장부에 기록한다."""

    def __init__(self, arm: ArmPort, cell: TrackedCell) -> None:
        self._arm = arm
        self._cell = cell

    @property
    def name(self) -> str:
        return self._arm.name

    @property
    def kin(self):
        return self._arm.kin

    @property
    def park_q(self) -> np.ndarray:
        return self._arm.park_q

    @property
    def target(self) -> np.ndarray:
        return self._arm.target

    @target.setter
    def target(self, value) -> None:
        self._arm.target = value

    def joints(self) -> np.ndarray:
        return self._arm.joints()

    def move(self, q, speed: float = 1.0) -> None:
        self._arm.move(q, speed)
        self._cell._after_arm_move(self)

    def follow(self, path: list[np.ndarray], mm_per_s: float, length_mm: float, *, on_tick=None) -> None:
        self._arm.follow(path, mm_per_s, length_mm, on_tick=on_tick)
        self._cell._after_arm_move(self)

    def line(self, solve, start, end, mm_per_s: float = 80.0, *, on_tick=None) -> None:
        self._arm.line(solve, start, end, mm_per_s, on_tick=on_tick)
        self._cell._after_arm_move(self)

    def through(self, solve, points, mm_per_s: float = 80.0) -> None:
        self._arm.through(solve, points, mm_per_s)
        self._cell._after_arm_move(self)

    def hold(self, q, grip: float | None = None) -> None:
        self._arm.hold(q, grip)
        self._cell._after_arm_move(self)

    def gripper(self, angle: float, seconds: float = 0.5) -> None:
        self._cell._before_gripper(self, angle)
        self._arm.gripper(angle, seconds)

    def park(self) -> None:
        self._arm.park()
        self._cell._after_arm_move(self, parked=True)

    def wait(self, seconds: float) -> None:
        self._arm.wait(seconds)


class TrackedCell:
    """LineCellPort 구현. 장치의 정답 상태를 읽지 않고 관측·그리퍼·명령만으로 상자를 추적한다."""

    def __init__(
        self,
        device,
        cfg: dict,
        segment: Callable[[dict], list[np.ndarray]],
        *,
        rng: np.random.Generator | None = None,
        depth_noise: bool = True,
        top_label: Callable[[dict, Box, np.ndarray], str | None] | None = None,
        person: Callable[[str, Box | None, str], None] | None = None,
    ) -> None:
        self._device = device
        self.cfg = cfg
        self._segment = segment
        self._rng = np.random.default_rng(0) if rng is None else rng
        self._depth_noise = bool(depth_noise)
        self._top_label = top_label
        self._person = person  # (이름, 마지막으로 아는 자세, 까닭)을 알리고, 사람이 치웠다고 하면 돌아오는 함수

        self.z0 = float(cfg["plane_height"])
        # 구역마다 상자가 놓이는 바닥이 다르다 (설정에 높이가 없으면 모두 벨트와 같다)
        self._floors = {"belt": self.z0, "plate": self.z0, "table": table_z(cfg), "storage": tray_z(cfg), "spot": spot_z(cfg)}
        self._trim, _ = finger_spec(cfg)
        self._cam = perc.camera(cfg, "top")
        self._min_face_mm2 = float(min(np.prod(sorted(size)[:2]) for size in cfg["box_types"].values()))

        area = input_area(cfg)
        a_lo = float(area["center_x"]) - float(area["length"]) / 2
        a_hi = float(area["center_x"]) + float(area["length"]) / 2
        a_half = float(area["width"]) / 2
        self._work_area = Region(np.array([[a_lo, -a_half], [a_hi, -a_half],
                                           [a_hi, a_half], [a_lo, a_half]], float), self.z0)

        belt = cfg["belt"]
        self._belt_speed = float(belt["speed"])
        self._belt_err_mm = float(belt.get("error_mm", DEFAULT_BELT_ERROR_MM))
        self._belt_err_ratio = float(belt.get("error_ratio", DEFAULT_BELT_ERROR_RATIO))
        belt_end = float(belt_center(belt)) + float(belt["length"]) / 2
        self._exit_x = float(belt.get("exit_x", belt_end))
        strip = float(belt.get("exit_strip_mm", DEFAULT_EXIT_STRIP_MM))
        b_half = float(belt["width"]) / 2
        self._exit_region = Region(np.array([[self._exit_x - strip, -b_half], [self._exit_x, -b_half],
                                             [self._exit_x, b_half], [self._exit_x - strip, b_half]], float), self.z0)

        grasp_cfg = cfg.get("grasp") or {}
        if "empty_jaw_deg" in grasp_cfg:
            self._empty_jaw_rad = math.radians(float(grasp_cfg["empty_jaw_deg"]))
        else:
            self._empty_jaw_rad = JAW_CLOSED + math.radians(DEFAULT_EMPTY_JAW_MARGIN_DEG)

        self._ledger = BoxLedger()
        self._last_ledger_tick = -1
        self._belt_dir = 0
        self._belt_start_tick = 0
        self._belt_goals: dict[str, np.ndarray] = {}
        self._turn_deg = 0.0
        self.turn_angle = 0.0

        self._pending_grip: tuple[str, str] | None = None
        self._held: tuple[str, str, np.ndarray] | None = None
        self._released_pending = False

        self.arms: dict[str, ArmPort] = {name: _TrackedArm(arm, self) for name, arm in device.arms.items()}
        self.meta: dict[str, dict] = {}
        self.park_slot: dict[str, int] = {}
        self.parking_yaw: float = float(getattr(device, "parking_yaw", 90.0))
        self.hidden_names: list[str] = []
        self.observed: dict[str, Box] = {}
        self.track_bodies: dict[str, str] = {}
        self._loaded: list[str] | None = None

    @property
    def ledger(self) -> BoxLedger:
        return self._ledger

    @property
    def ticks(self) -> int:
        return int(self._device.ticks)

    @property
    def recorder(self):
        return self._device.recorder

    @recorder.setter
    def recorder(self, value) -> None:
        self._device.recorder = value

    @property
    def movies(self):
        return self._device.movies

    @movies.setter
    def movies(self, value) -> None:
        self._device.movies = value

    @property
    def jobs(self):
        return self._device.jobs

    @jobs.setter
    def jobs(self, value) -> None:
        self._device.jobs = value

    def _event_tick(self) -> int:
        t = max(self.ticks, self._last_ledger_tick)
        self._last_ledger_tick = t
        return t

    def _belt_delta(self) -> float:
        if not self._belt_dir:
            return 0.0
        return self._belt_dir * (self.ticks - self._belt_start_tick) / 60.0 * self._belt_speed

    def _has_track(self, name: str) -> bool:
        try:
            self._ledger.box(name)
            return True
        except KeyError:
            return False

    # -- 계획 자세 --
    def box(self, name: str) -> Box:
        track = self._ledger.box(name)
        pose = track.pose
        dx = self._belt_delta()
        if dx and track.zone == "belt":
            return replace(pose, center=pose.center + [dx, 0.0, 0.0])
        return pose

    def pile(self) -> list[Box]:
        poses = self._ledger.pile()
        dx = self._belt_delta()
        if dx:
            return [replace(p, center=p.center + [dx, 0.0, 0.0]) for p in poses]
        return poses

    # -- 관측 --
    def _zone_of(self, xy: np.ndarray, top_z: float) -> str | None:
        """작업 구역 안의 검출만 구역 이름으로 분류한다. 구역의 바닥보다 10mm도 높지 않은 것과 책상 구석 치운 상자는 제외한다."""
        zone = self._zone_at(float(xy[0]), float(xy[1]))
        return zone if zone is not None and top_z >= self._floors[zone] + 10.0 else None

    def _zone_at(self, x: float, y: float) -> str | None:
        if in_normal_spot(self.cfg, (x, y)):
            return "spot"
        belt_half = float(self.cfg["belt"]["width"]) / 2
        if iso := self.cfg.get("isolation"):
            sx, sy = iso["size"]
            for tray in iso.get("trays", ()):
                tx, ty = tray["xy"]
                if abs(x - tx) <= sx / 2 + 15.0 and abs(y - ty) <= sy / 2 + 15.0 and y >= belt_half + 5.0:
                    return "storage"
        if table := self.cfg.get("turntable"):
            tx, ty = table["center_xy"]
            if math.hypot(x - tx, y - ty) <= float(table["diameter"]) / 2 + 25.0 and y >= belt_half + 5.0:
                return "table"
        if plate := self.cfg.get("flip_plate"):
            px, py = plate["center_xy"]
            pl, pw = plate["size"]
            if y < -belt_half and abs(x - px) <= pl / 2 + 20.0 and y >= py - pw / 2 - 20.0:
                return "plate"
        area = input_area(self.cfg)
        if abs(x - float(area["center_x"])) <= float(area["length"]) / 2 + 25.0 and abs(y) <= float(area["width"]) / 2 + 25.0:
            return "belt"
        return None

    def _observe_now(self) -> tuple[str, ...]:
        if self.ticks <= self._last_ledger_tick:
            self._device.tick()
        tick = self._event_tick()
        shot = self._device.shoot("top", depth=True, segment=True)
        raw_depth = shot["depth"]
        depth_mm = np.where(np.isfinite(raw_depth) & (raw_depth > 0), raw_depth * 1000.0, 0.0).astype(np.float32)
        sigma = float(self.cfg.get("depth_sigma_scale", 1.0))
        depth = perc.astra_noise(depth_mm, self._rng, sigma) if self._depth_noise and sigma > 0 else depth_mm
        masks = [np.asarray(m, dtype=bool) for m in self._segment(shot)]

        surface = DepthSurface(depth, self._cam, min_box_face_mm2=self._min_face_mm2)
        work_px = surface.region(self._work_area)
        has_surface = work_px is not None and int(np.count_nonzero(work_px & np.isfinite(surface.height))) >= MIN_PIXELS
        valid = has_surface and not perc.insufficient_depth(self.cfg, self._cam, depth, masks)

        detections: list[Detection] = []
        if valid:
            measured = []
            for i, m in enumerate(masks):
                r = perc.measure(self._cam, depth, m, self.z0, rng=self._rng)
                if r is None:
                    continue
                zone = self._zone_of(r["xy"], self.z0 + float(r["top_h"]))
                if zone is None:
                    continue
                r["mask_index"] = i
                r["zone"] = zone
                measured.append(r)
            # 높이와 층은 그 구역의 바닥에서 잰다
            for floor in sorted({self._floors[r["zone"]] for r in measured}, reverse=True):
                group = [r for r in measured if self._floors[r["zone"]] == floor]
                for r in group:
                    r["top_h"] += self.z0 - floor
                perc.classify(group, self.cfg | {"plane_height": floor}, cam=self._cam, depth=depth, masks=masks)
                for f in group:
                    pose = perc.perceived_box(f, "", self.cfg, floor)
                    mask = masks[f["mask_index"]]
                    label = self._top_label(shot, pose, mask) if self._top_label is not None else None
                    detections.append(Detection(f["type"], pose, zone=f["zone"], top_label=label, mask=mask))

        obs = Observation(tick, tuple(detections), surface, self._work_area, valid=valid)
        names = self._ledger.observe(obs)
        self.observed = {n: self._ledger.box(n).pose for n in names} if valid else {}
        return names

    def look(self) -> None:
        self._belt_goals.clear()
        names = self._observe_now()
        if self._loaded is None and names:
            self._loaded = [n for n in names if self._ledger.box(n).zone == "belt"]

    def loaded_boxes(self) -> list[str]:
        """처음 본 벨트 위 상자. 가려져 있던 상자는 나중에 보일 때 흐름이 더한다."""
        return list(self._loaded or ())

    # -- 동작 알림 --
    def _read_jaw(self, arm: ArmPort) -> float | None:
        try:
            joints = arm.joints()
            if joints is None or len(joints) < 6:
                return None
            jaw = float(joints[-1])
            return jaw if math.isfinite(jaw) else None
        except Exception:
            return None

    def _sample_grip_contact(self, arm: ArmPort) -> bool | None:
        jaw = self._read_jaw(arm)
        if jaw is None:
            return None
        empty = jaw <= self._empty_jaw_rad
        if self._held is not None and self._held[0] == arm.name:
            self._ledger.grip_contact(self.ticks, empty_jaw=empty)
        return empty

    def _finalize_abandoned_grip(self, arm: ArmPort) -> None:
        if self._held is None or self._held[0] != arm.name or not self._released_pending:
            return
        _, name, _ = self._held
        pose = self._ledger.box(name).pose
        zone = self._zone_of(pose.center[:2], pose.top) or "belt"
        self._ledger.place(self._event_tick(), name, pose, zone)
        self._held = None
        self._released_pending = False

    def _before_gripper(self, arm: ArmPort, angle: float) -> None:
        if self._held is not None and self._held[0] == arm.name and angle > self._empty_jaw_rad + math.radians(5.0):
            self._sample_grip_contact(arm)
            self._released_pending = True

    def _after_arm_move(self, arm: ArmPort, *, parked: bool = False) -> None:
        if self._held is None or self._held[0] != arm.name:
            return
        if self._released_pending:
            if parked:
                self._finalize_abandoned_grip(arm)
            return
        self._sample_grip_contact(arm)
        _, _, tcp = self._held
        q = arm.joints()[:-1]
        self._ledger.move_hand(self._event_tick(), arm.kin.grip(q, tcp))

    def gripping(self, arm: ArmPort, name: str) -> None:
        self._finalize_abandoned_grip(arm)
        self._belt_goals.clear()
        self._pending_grip = (arm.name, name)

    def gripped(self, arm: ArmPort, name: str, box_in_grip: np.ndarray) -> None:
        self._finalize_abandoned_grip(arm)
        self._belt_goals.clear()
        pose = self._ledger.box(name).pose
        q = arm.joints()[:-1]
        widths = (pose.dims[1], pose.dims[0]) if abs(pose.dims[0] - pose.dims[1]) > 1.0 else (pose.dims[1],)
        best_tcp, best_hand, best_err = None, None, math.inf
        for w in widths:
            tcp = grip_offset(w, trim=self._trim)
            hand = arm.kin.grip(q, tcp)
            pred = (hand @ box_in_grip)[:3, 3]
            err = float(np.linalg.norm(pred[:2] - pose.center[:2]))
            if err < best_err:
                best_tcp, best_hand, best_err = tcp, hand, err
        self._ledger.grip(self._event_tick(), name, best_hand, box_in_grip)
        self._held = (arm.name, name, best_tcp)
        self._released_pending = False
        self._pending_grip = None

    def placed(self, arm: ArmPort, name: str, goal: Box, zone: str) -> None:
        self._belt_goals.clear()
        self._ledger.place(self._event_tick(), name, goal, zone)
        if self._held is not None and self._held[1] == name:
            self._held = None
        self._released_pending = False

    def touched(self, names: tuple[str, ...]) -> None:
        valid = tuple(n for n in names if self._has_track(n))
        for n in valid:
            self._belt_goals.pop(n, None)
        if valid:
            self._ledger.arm_touch(self._event_tick(), valid)

    # -- 확인 --
    def _ready_to_observe(self) -> Verdict | None:
        if self._belt_dir != 0:
            return Verdict(Check.UNKNOWN, "벨트가 움직이는 중에는 관측으로 확인할 수 없습니다.")
        for arm in self.arms.values():
            try:
                q = arm.joints()[:-1]
                if not np.all(np.isfinite(q)):
                    return Verdict(Check.UNKNOWN, f"{arm.name} 관절 각도를 읽을 수 없습니다.")
                if float(np.max(np.abs(q - arm.park_q))) > PARK_TOL_RAD:
                    return Verdict(Check.UNKNOWN, f"{arm.name}이 비키지 않아 관측으로 확인할 수 없습니다.")
            except Exception:
                return Verdict(Check.UNKNOWN, f"{arm.name} 관절 각도를 읽을 수 없습니다.")
        return None

    def _confirm_jaw(self, ask: Ask, name: str, arm: ArmPort | None) -> Verdict:
        target = arm
        if target is None:
            if self._held is not None and self._held[1] == name:
                target = self.arms.get(self._held[0])
            elif self._pending_grip is not None and self._pending_grip[1] == name:
                target = self.arms.get(self._pending_grip[0])
        if target is None:
            return Verdict(Check.UNKNOWN, "그리퍼 각도를 읽을 팔이 지정되지 않았습니다.")
        empty = self._sample_grip_contact(target)
        if empty is None:
            return Verdict(Check.UNKNOWN, "그리퍼 각도를 읽을 수 없습니다.")
        if ask is Ask.HELD and self._held is not None and self._held[0] == target.name and self._held[1] == name:
            _, _, tcp = self._held
            self._ledger.move_hand(self._event_tick(), target.kin.grip(target.joints()[:-1], tcp))
        if empty:
            return Verdict(Check.NO, "그리퍼가 빈손 각까지 닫혔습니다.")
        return Verdict(Check.YES, "닿은 것만 확인, 무엇을 들었는지는 놓은 뒤 확인")

    def confirm(self, ask: Ask, name: str, *, arm: ArmPort | None = None) -> Verdict:
        if ask in (Ask.LIFTED, Ask.HELD):
            return self._confirm_jaw(ask, name, arm)
        blocked = self._ready_to_observe()
        if blocked is not None:
            return blocked

        verdict = Verdict(Check.UNKNOWN, "확인 결과를 얻지 못했습니다.")
        for attempt in range(2):
            if attempt > 0:
                self._device.tick()
            self._observe_now()
            if not self._has_track(name):
                verdict = Verdict(Check.UNKNOWN, "장부에 없는 상자입니다.")
                continue

            if ask is Ask.PLACED:
                lift = self._ledger.confirm_lift(name)
                place = self._ledger.confirm_place(name)
                if lift.check is Check.YES and place.check is Check.YES:
                    return Verdict(Check.YES, f"{lift.reason} {place.reason}", lift.neighbors, self._ledger.box(name).pose)
                if lift.check is Check.NO or place.check is Check.NO:
                    neighbors = lift.neighbors if lift.check is Check.NO else ()
                    reasons = " ".join(v.reason for v in (lift, place) if v.check is Check.NO)
                    return Verdict(Check.NO, reasons, neighbors)
                reasons = " ".join(v.reason for v in (lift, place) if v.check is Check.UNKNOWN)
                verdict = Verdict(Check.UNKNOWN, reasons)
            elif ask is Ask.ARRIVED:
                if name in self._belt_goals:
                    res = self._ledger.confirm_arrival(name, self._belt_goals[name])
                    if res.check is Check.YES:
                        self._belt_goals.pop(name, None)
                        return Verdict(Check.YES, res.reason, res.neighbors, self._ledger.box(name).pose)
                    if res.check is Check.NO:
                        self._belt_goals.pop(name, None)
                        return res
                    verdict = res
                else:
                    pose = self._ledger.box(name).pose
                    res = self._ledger.confirm_arrival(name, pose.center)
                    if res.check is Check.YES:
                        return Verdict(Check.YES, "이름이 확실하고 관측됩니다.", (), pose)
                    verdict = Verdict(Check.UNKNOWN, res.reason)
            elif ask is Ask.ROLLED:
                res = self._ledger.confirm_top_changed(name)
                if res.check is Check.YES:
                    return Verdict(Check.YES, res.reason, res.neighbors, self._ledger.box(name).pose)
                if res.check is Check.NO:
                    pose = self._ledger.box(name).pose
                    seen = self._ledger.confirm_arrival(name, pose.center).check is Check.YES
                    return Verdict(Check.NO, res.reason, res.neighbors, pose if seen else None)
                verdict = res
            elif ask is Ask.EXITED:
                res = self._ledger.remove(self._last_ledger_tick, name, self._exit_region)
                if res.check is Check.YES:
                    self._belt_goals.pop(name, None)
                    return res
                if res.check is Check.NO:
                    return res
                verdict = res
        return verdict

    # -- 벨트 · 턴테이블 · 장치 위임 --
    def _flush_belt(self) -> None:
        if not self._belt_dir:
            return
        distance = self._belt_delta()
        self._belt_dir = 0
        if abs(distance) <= 1e-9:
            return
        uncertainty = self._belt_err_mm + self._belt_err_ratio * abs(distance)
        self._ledger.belt_move(self._event_tick(), distance, uncertainty, exit_x=self._exit_x)
        self._belt_goals = {b.id: b.center.copy() for b in self._ledger.pile()}

    def belt_run(self, direction: int) -> None:
        self._flush_belt()
        self._belt_goals.clear()
        self._belt_dir = int(np.sign(direction))
        self._belt_start_tick = self.ticks
        self._device.belt_run(direction)

    def belt_stop(self) -> None:
        self._device.belt_stop()
        self._flush_belt()

    def turn_to(self, deg: float) -> None:
        self._device.turn_to(deg)
        delta = float(deg) - self._turn_deg
        self._turn_deg = float(deg)
        if abs(delta) > 1e-9 and (table := self.cfg.get("turntable")):
            # 턴테이블 위 상자가 있을 때만 장부에 회전 사건을 기록한다.
            if any(t.zone == "table" for t in self._ledger._tracks.values()):
                pivot = np.array([*table["center_xy"], self._floors["table"]], float)
                self._ledger.turntable_rotate(self._event_tick(), pivot, math.radians(delta))

    def has_camera(self, name: str) -> bool:
        return bool(self._device.has_camera(name))

    def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
        return self._device.shoot(cam, depth=depth, segment=segment, subframes=subframes, res=res)

    def camera_model(self, cam: str) -> dict:
        return self._device.camera_model(cam)

    def tick(self) -> None:
        self._device.tick()

    def wait(self, seconds: float) -> None:
        self._device.wait(seconds)

    def add_fixed_camera(self, name: str, eye, target, hfov: float, resolution, *, up) -> None:
        self._device.add_fixed_camera(name, eye, target, hfov, resolution, up=up)

    def belt_slope(self) -> dict:
        return self._device.belt_slope()

    def close(self, exit_code: int = 0) -> None:
        self._device.close(exit_code)

    # -- 시뮬레이션 전용 작업은 정답 장치를 부르지 않는다 --
    def parking(self, k: int) -> tuple[float, float, float]:
        raise NotImplementedError("TrackedCell은 시뮬레이션 보관 슬롯을 쓰지 않습니다.")

    def teleport(self, name: str, xyz, yaw: float = 0.0, roll: float = 0.0) -> None:
        raise NotImplementedError("TrackedCell은 순간 이동을 지원하지 않습니다.")

    def teleport_pose(self, name: str, xyz, rot: np.ndarray) -> None:
        raise NotImplementedError("TrackedCell은 순간 이동을 지원하지 않습니다.")

    def put_away(self, name: str) -> None:
        """실물 셀은 상자를 순간 이동으로 치울 수 없다."""

    def ask_person(self, name: str, why: str, *, also: tuple[str, ...] = ()) -> None:
        """사람이 상자를 치우면 장부에서 지우고 새로 본다. 치우지 않은 상자는 새 이름으로 다시 나타난다."""
        self._make_safe_for_person(name, why)
        pose, *others = (self.box(n) if self._has_track(n) else None for n in (name, *also))
        self._person(name, pose, why, **({"also": others} if others else {}))
        for n in (name, *also):
            self._forget_removed(n)
        self.look()

    def hand_over(self, arm: ArmPort, name: str, why: str, open_angle: float) -> bool:
        """사람이 상자를 받친 다음에 손을 벌린다. 팔이 아직 상자 곁에 있으므로 새로 보는 것은 팔을 비킨 흐름이 한다."""
        self._make_safe_for_person(name, why)
        self._person(name, self.box(name) if self._has_track(name) else None,
                     f"{why} {arm.name}이 상자를 쥐고 있습니다. 손으로 받친 다음 확인을 누르면 그리퍼를 벌립니다.", holding=arm.name)
        arm.gripper(open_angle, 0.5)
        self._person(name, None, "그리퍼를 벌렸습니다. 상자를 빼고 손을 뺀 다음 확인을 누르세요.", holding=arm.name, opened=True)
        self._forget_removed(name)
        return True

    def _make_safe_for_person(self, name: str, why: str) -> None:
        """사람이 손을 넣기 전에 움직이는 것을 모두 멈춘다."""
        if self._person is None:
            raise RuntimeError(f"사람을 부를 방법이 없습니다 ({name}: {why}).")
        if self._belt_dir:
            self.belt_stop()
        while any(not getattr(job, "done", True) for job in self.jobs):  # 턴테이블을 돌리며 찍는 일은 정해진 시간 안에 끝난다
            self.tick()
        gripping = {grip[0] for grip in (self._held, self._pending_grip) if grip is not None}
        for arm in self.arms.values():
            if arm.name not in gripping and float(np.max(np.abs(arm.joints()[:-1] - arm.park_q))) > PARK_TOL_RAD:
                arm.park()

    def _forget_removed(self, name: str) -> None:
        if self._has_track(name):
            self._ledger.forget(self._event_tick(), name)
        if self._held is not None and self._held[1] == name:
            self._held, self._released_pending = None, False
        if self._pending_grip is not None and self._pending_grip[1] == name:
            self._pending_grip = None

    def clear_pile_for_reference_photos(self):
        raise NotImplementedError("TrackedCell은 시뮬레이션 등록 촬영 숨기기를 지원하지 않습니다.")

    def settle_box(self, name: str) -> None:
        """실물 셀에는 물리 깨우기 호출이 없다."""

    def attach(self, arm: ArmPort, name: str) -> None:
        raise NotImplementedError("TrackedCell은 임시 고정을 지원하지 않습니다.")

    def release(self, name: str) -> None:
        """임시 고정을 쓰지 않으므로 아무 일도 하지 않는다."""
