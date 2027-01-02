"""정답 없이 상부 RGB-D 관측과 그리퍼 각도, 자기 명령만으로 동작하는 셀."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable

import numpy as np

import perception as perc
from box_ledger import BoxLedger, DepthSurface, Detection, MIN_PIXELS, Observation, Region
from cell_logic import Box
from cell_port import CAMERA_DOWN_STREAK, ArmPort, Ask, CameraDown, Check, Verdict
from incline import belt_center, flip_edge_y, in_normal_spot, input_area, spot_z, table_z, tray_z
from so101 import JAW_CLOSED, finger_spec, grip_offset

DEFAULT_BELT_ERROR_MM = 5.0  # 벨트 정지 고정 오차 한계(mm, 실측 전 가정)
DEFAULT_BELT_ERROR_RATIO = 0.05  # 벨트 이동량 비례 오차 한계(실측 전 가정)
DEFAULT_EXIT_STRIP_MM = 20.0  # 출구 앞 확인 띠 폭(mm)
DEFAULT_EMPTY_JAW_MARGIN_DEG = 2.0  # 빈손 각에서 이 안쪽이면 빈손으로 본다(도, 실측 전 가정)
PARK_TOL_RAD = math.radians(5.0)  # 비켜 있는 자세 허용 오차(rad)
TURN_SETTLE_S = 0.5  # 턴테이블 명령이 끝나고 상자가 멈추기까지. 흐름의 턴테이블 촬영과 같은 시간이다.
BELT_BAND_MM = 10.0  # 벨트 면 높이를 잴 때 쓰는 화소의 범위. 가장 낮은 상자(25mm)보다 낮고 보정 오차(2~3mm)보다 넓다.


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

    observes_face_ids = False

    def __init__(
        self,
        device,
        cfg: dict,
        segment: Callable[[dict], list[np.ndarray]],
        *,
        top_label: Callable[[dict, Box, np.ndarray], str | None] | None = None,
        person: Callable[[str, Box | None, str], None] | None = None,
    ) -> None:
        self._device = device
        self.cfg = cfg
        self._segment = segment
        self._rng = np.random.default_rng(0)  # 기운 면 찾기(RANSAC)용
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

        # 검출이 놓일 수 있는 면 (한 점, 법선). 뒤집기 받침은 벨트 앞 가장자리에서 먼 쪽으로 올라가는 경사판이다.
        level = np.array([0.0, 0.0, self.z0]), np.array([0.0, 0.0, 1.0])
        self._planes = {zone: [(np.array([0.0, 0.0, height]), level[1])] for zone, height in self._floors.items()}
        if plate := cfg.get("flip_plate"):
            slope = math.radians(plate.get("incline", 0))
            edge = np.array([0.0, flip_edge_y(cfg), self.z0])
            self._planes["plate"] = [(edge, np.array([0.0, math.sin(slope), math.cos(slope)])), level]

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
        self._turned_tick = -math.inf
        self._loaded: list[str] | None = None  # 처음 본 벨트 위 상자
        self._blind_looks = 0  # 다시 찍어도 쓸 수 없었던 횟수(연속)
        self.turn_angle = 0.0

        self._pending_grip: tuple[str, str] | None = None
        self._held: tuple[str, str, np.ndarray] | None = None
        self._released_pending = False

        self.arms: dict[str, ArmPort] = {name: _TrackedArm(arm, self) for name, arm in device.arms.items()}
        # 위 카메라를 가리지 않게 비켜 있는 자세
        self._clear_q = {name: [arm.park_q] + ([arm.kin.expand(np.radians(view))] if (view := cfg[name].get("view_pose")) else [])
                         for name, arm in device.arms.items()}
        self.meta: dict[str, dict] = {}
        self.park_slot: dict[str, int] = {}
        self.parking_yaw: float = float(getattr(device, "parking_yaw", 90.0))
        self.hidden_names: list[str] = []
        self.observed: dict[str, Box] = {}
        self.track_bodies: dict[str, str] = {}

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

    def _observe_now(self) -> bool:
        """한 장 찍어 장부에 넣는다. 쓸 수 있는 영상이었으면 True."""
        if self.ticks <= self._last_ledger_tick:
            self._device.tick()
        tick = self._event_tick()
        shot = self._device.shoot("top", depth=True, segment=True)
        raw_depth = shot["depth"]
        depth = np.where(np.isfinite(raw_depth) & (raw_depth > 0), raw_depth * 1000.0, 0.0).astype(np.float32)
        masks = [np.asarray(m, dtype=bool) for m in self._segment(shot)]

        surface = DepthSurface(depth, self._cam, min_box_face_mm2=self._min_face_mm2)
        work_px = surface.region(self._work_area)
        has_surface = work_px is not None and int(np.count_nonzero(work_px & np.isfinite(surface.height))) >= MIN_PIXELS
        valid = has_surface and not perc.insufficient_depth(self.cfg, self._cam, depth, masks)

        detections: list[Detection] = []
        if valid:
            # 카메라 높이 보정이 몇 mm 어긋나도 같은 영상의 벨트 면에서 잰 높이로 상자를 잰다.
            belt = surface.height[work_px & (np.abs(surface.height - self.z0) <= BELT_BAND_MM)]
            if len(belt) >= perc.SLOT_DEPTH_MIN_PTS:
                offset = float(np.median(belt)) - self.z0
                depth[depth > 0] += offset
                surface.height -= offset
            measured = []
            for i, m in enumerate(masks):
                r = perc.measure(self._cam, depth, m, self.z0, rng=self._rng, top_median=True)
                if r is None:
                    continue
                zone = self._zone_of(r["xy"], self.z0 + float(r["top_h"]))
                if zone is None:
                    continue
                r["mask_index"] = i
                r["zone"] = zone
                measured.append(r)
            if measured:
                perc.identify(measured, self.cfg, [self._planes[f["zone"]] for f in measured],
                              cam=self._cam, depth=depth, masks=masks)
                for f in measured:
                    pose = perc.perceived_box(f, "", self.cfg, self.z0)
                    mask = masks[f["mask_index"]]
                    label = self._top_label(shot, pose, mask) if self._top_label is not None else None
                    detections.append(Detection(f["type"], pose, zone=f["zone"], top_label=label, mask=mask, sure=f["sure"]))

        obs = Observation(tick, tuple(detections), surface, self._work_area, valid=valid)
        names = self._ledger.observe(obs)
        self.observed = {n: self._ledger.box(n).pose for n in names} if valid else {}
        if names and self._loaded is None:
            self._loaded = [n for n in names if self._ledger.box(n).zone == "belt"]
        return valid

    def _count_blind(self, usable: bool) -> None:
        """다시 찍은 것까지 쓸 수 없는 일이 이어지면 흐름의 다른 카메라와 같은 횟수에서 멈춘다."""
        self._blind_looks = 0 if usable else self._blind_looks + 1
        if self._blind_looks >= CAMERA_DOWN_STREAK:
            raise CameraDown("top", self._blind_looks)

    def look(self) -> None:
        self._belt_goals.clear()
        if self._held is None:
            self._ledger.end_grip()
        self._count_blind(self._observe_now() or self._observe_now())

    def look_from_view(self) -> None:
        """빈 팔을 보는 자세로 비켜 관측한 다음 대기 자세로 돌아간다."""
        held_arm = self._held[0] if self._held is not None else None
        arms = []
        for name, arm in self.arms.items():
            if name == held_arm:
                continue
            if len(self._clear_q[name]) > 1:
                arms.append((arm, self._clear_q[name][1]))
            elif not np.allclose(arm.target[:-1], arm.park_q):
                arms.append((arm, arm.park_q))
        try:
            for arm, q in arms:
                arm.move(q)
            if arms:
                self.wait(0.2)
            self.look()
        finally:
            for arm, _ in arms:
                arm.park()

    def prepare_place_view(self, xy, size_xy, z: float) -> None:
        """팔에 가려지는 놓을 자리가 비어 있음을 아직 모르면 집기 전에 한 번 비켜 본다."""
        if self._held is not None:
            return
        hx, hy = float(size_xy[0]) / 2, float(size_xy[1]) / 2
        cx, cy = float(xy[0]), float(xy[1])
        region = Region(np.array([[cx - hx, cy - hy], [cx + hx, cy - hy],
                                  [cx + hx, cy + hy], [cx - hx, cy + hy]], float), float(z))
        if not self._ledger.area_known_empty(region):
            self.look_from_view()

    def loaded_boxes(self) -> list[str]:
        """처음 본 벨트 위 상자 이름. 아직 본 적이 없으면 지금 본다."""
        if self._loaded is None:
            self.look()
        return list(self._loaded or ())

    def take_identity_changes(self) -> set[str]:
        return self._ledger.take_identity_changes()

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

    def _is_clear(self, arm: ArmPort, q) -> bool:
        return any(float(np.max(np.abs(q - clear))) <= PARK_TOL_RAD for clear in self._clear_q[arm.name])

    def _after_arm_move(self, arm: ArmPort, *, parked: bool = False) -> None:
        if not self._is_clear(arm, arm.target[:-1]):
            self._ledger.disturb()  # 비켜 서는 것 말고 다른 곳으로 간 팔은 상자를 건드렸을 수 있다.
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
    def _ready_to_observe(self, name: str) -> Verdict | None:
        if self._belt_dir != 0:
            return Verdict(Check.UNKNOWN, "벨트가 움직이는 중에는 관측으로 확인할 수 없습니다.")
        if (self._has_track(name) and self._ledger.box(name).zone == "table"
                and self.ticks - self._turned_tick < TURN_SETTLE_S * 60):
            return Verdict(Check.UNKNOWN, "턴테이블이 멈추기 전에는 그 위 상자를 확인할 수 없습니다.")
        for arm in self.arms.values():
            try:
                q = arm.joints()[:-1]
                if not np.all(np.isfinite(q)):
                    return Verdict(Check.UNKNOWN, f"{arm.name} 관절 각도를 읽을 수 없습니다.")
                if not self._is_clear(arm, q):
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
        blocked = self._ready_to_observe(name)
        if blocked is not None:
            return blocked

        verdict, usable = Verdict(Check.UNKNOWN, "확인 결과를 얻지 못했습니다."), False
        for _ in range(2):
            usable |= self._observe_now()
            verdict = self._answer(ask, name)
            if verdict.check is not Check.UNKNOWN:
                break
        self._count_blind(usable)
        return verdict

    def _answer(self, ask: Ask, name: str) -> Verdict:
        """방금 본 것으로 답한다. 장부의 판단에 본 자세를 붙인다."""
        if not self._has_track(name):
            return Verdict(Check.UNKNOWN, "장부에 없는 상자입니다.")
        pose = self._ledger.box(name).pose
        if ask is Ask.PLACED:
            verdict = self._ledger.confirm_placed(name)
            self._ledger.reject_grip_identity(name, verdict)
            return verdict
        if ask is Ask.EXITED:
            return self._ledger.remove(self._last_ledger_tick, name, self._exit_region)
        if ask is Ask.ARRIVED:
            goal = self._belt_goals.get(name)
            res = self._ledger.confirm_arrival(name, pose.center if goal is None else goal)
            if res.check is not Check.UNKNOWN:
                self._belt_goals.pop(name, None)
            return replace(res, pose=pose) if res.check is Check.YES else res
        res = self._ledger.confirm_top_changed(name)
        # 굴렸는지 몰라도 상자가 예상한 자리에 보이면 자세를 붙인다. 흐름은 이 자세로 손목 카메라를 보낸다.
        return replace(res, pose=pose) if self._ledger.seen_near_plan(name) else res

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
        self._turned_tick = self.ticks
        if abs(delta) > 1e-9 and (table := self.cfg.get("turntable")):
            if any(t.zone == "table" for t in self._ledger._tracks.values()):
                pivot = np.array([*table["center_xy"], self._floors["table"]], float)
                self._ledger.turntable_rotate(self._event_tick(), pivot, math.radians(delta))

    def has_camera(self, name: str) -> bool:
        return bool(self._device.has_camera(name))

    def shoot(self, cam: str, depth: bool = False, segment: bool = False, subframes: int = 16, res=None) -> dict:
        """영상만 넘긴다. 시뮬레이션 장치의 분할에는 정답 이름이 들어 있어 빼고 준다."""
        shot = dict(self._device.shoot(cam, depth=depth, segment=segment, subframes=subframes, res=res))
        shot.pop("seg", None)
        return shot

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
        self._ledger.person_identity_changes((name, *also))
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
        self._ledger.person_identity_changes((name,))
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
