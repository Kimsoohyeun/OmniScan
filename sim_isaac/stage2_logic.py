"""Stage 2 순수 판단·흐름 논리. Isaac Sim 없이 단위 시험할 수 있게 분리한다.

- one-grip: 검사 카메라에 면을 보인 뒤 박스를 든 채로 최종 판정하고 다음 목적지를 고른다.
- find_barcode: 사전 스캔(prescan) 결과를 반영한 바코드 면 탐색·돌리기·굴리기 순서 논리.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.append(str(_HERE))
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))

from box_model import FACES  # noqa: E402
from cell_logic import FACE_KO, LOOK, face_normal, face_toward, rollable_faces  # noqa: E402
from prescan import reliable_seen  # noqa: E402
from sim_isaac.handling import (  # noqa: E402
    HandlingCard,
    HandlingPlan,
    new_card,
    record_barcode,
    record_roll,
    save_cards,
)
from sim_isaac.vision.extractors import is_monochrome, normalize_camera_mode  # noqa: E402
from sim_isaac.vision.unknown import UNAVAILABLE_MONOCHROME, AppearanceMatcher, calibrate  # noqa: E402

SIDE_VIEWS = ("far", "near", "plus_x", "minus_x")
INSPECT_MATCH_THRESHOLD = 0.8  # 시뮬레이션 저장 사진 35장 × 밝기 3단계: 같은 상품 최저 0.883, 크기가 맞는 다른 상품 최고 0.726. 실물 사진으로 다시 정한다
UNSURE_ROLL_LIMIT = 3  # 넘어갔는지 확인하지 못한 박스를 굴려 보는 횟수. 굴림 하나가 약 30초라 끝없이 되풀이하지 않는다
_INSPECT_SKIP_RESULTS = ("집게가 닿아 가려짐", "그리퍼 쪽이라 보여 줄 수 없음", "보여 줄 자세 없음", "촬영 실패", "보지 못함", "떨어뜨림")


@dataclass(frozen=True)
class TopGuess:
    """위 top 컬러 카메라로 Arm 2 동작 전 상품을 짐작한 결과 (어느 면부터 볼지 힌트 전용)."""

    product: str | None
    score: float | None
    threshold: float | None
    nearest: str | None
    reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.product is not None and self.reason is None


class TopCameraGuesser:
    """위 top 컬러 카메라에서 자른 상자 영상만으로 상품을 짐작한다.

    턴테이블(table)·손목(wrist) 등록 영상과 섞지 않고, 정상 판정이 난 상자의 top 컬러 영상만
    별도로 쌓아 같은 top 카메라끼리 비교한다. 등록 영상이 없거나 모자라면 짐작하지 않는다.
    짐작 결과는 취급 카드 힌트(어느 면부터 볼지)에만 쓰며 judge 판정에는 들어가지 않는다.
    """

    def __init__(self, *, min_refs: int = 2) -> None:
        if min_refs < 1:
            raise ValueError("min_refs는 1 이상이어야 합니다.")
        self.min_refs = int(min_refs)
        self._features: list[np.ndarray] = []
        self._labels: list[str] = []
        self._sizes: list[tuple[float, float, float]] = []
        self._groups: list[int] = []
        self._next_group = 0

    @property
    def count(self) -> int:
        return len(self._features)

    def count_for(self, product: str) -> int:
        return sum(1 for lbl in self._labels if lbl == product)

    def add_normal(
        self,
        feature: np.ndarray,
        product: str,
        size_mm: tuple[float, float, float],
        *,
        camera: str = "top",
        camera_mode: str = "color",
        verdict: str = "normal",
    ) -> bool:
        """정상 판정이 난 상자의 top 컬러 특징만 등록한다."""
        if camera != "top" or verdict != "normal":
            return False
        if normalize_camera_mode(camera_mode) == "mono":
            return False
        vec = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.size == 0 or not np.isfinite(vec).all() or norm == 0.0:
            return False
        self._features.append(vec / norm)
        self._labels.append(str(product))
        self._sizes.append(tuple(float(v) for v in size_mm))
        self._groups.append(self._next_group)
        self._next_group += 1
        return True

    def guess(
        self,
        feature: np.ndarray | None,
        size_mm: tuple[float, float, float] | None = None,
        *,
        camera: str = "top",
        camera_mode: str = "color",
    ) -> TopGuess:
        """top 컬러 영상 특징으로 상품을 짐작한다. 등록 영상이 없거나 모자라면 거절한다."""
        if camera != "top":
            return TopGuess(None, None, None, None, reason="wrong_camera")
        if normalize_camera_mode(camera_mode) == "mono":
            return TopGuess(None, None, None, None, reason=UNAVAILABLE_MONOCHROME)
        if feature is None or not self._features:
            return TopGuess(None, None, None, None, reason="insufficient_refs")
        classes = tuple(sorted(set(self._labels)))
        class_to_id = {c: idx for idx, c in enumerate(classes)}
        class_ids = np.array([class_to_id[lbl] for lbl in self._labels], dtype=int)
        groups = np.array(self._groups, dtype=int)
        matrix = np.stack(self._features).astype(np.float32)
        threshold, cal_n = calibrate(matrix, class_ids, groups)
        if threshold is None or cal_n == 0:
            return TopGuess(None, None, None, None, reason="insufficient_refs")
        sizes_mm = np.zeros((len(classes), 3), dtype=float)
        for idx, c in enumerate(classes):
            first_i = self._labels.index(c)
            sizes_mm[idx] = self._sizes[first_i]
        matcher = AppearanceMatcher(
            matrix, class_ids, classes, sizes_mm, threshold, uses_color=True
        )
        decision = matcher.predict(feature, size=size_mm, camera_mode=camera_mode)
        if decision.unavailable:
            return TopGuess(None, None, decision.threshold, None, reason=decision.reason)
        if decision.label is None:
            return TopGuess(None, decision.score, decision.threshold, decision.nearest, reason="below_threshold")
        if self.count_for(decision.label) < self.min_refs:
            return TopGuess(None, decision.score, decision.threshold, decision.nearest, reason="insufficient_refs")
        return TopGuess(decision.label, decision.score, decision.threshold, decision.nearest, reason=None)


@dataclass(frozen=True)
class AppearanceResolution:
    """외관 비교 결과와 출처. 흑백 영상만 있으면 unavailable=True(판정 불가)로 남긴다."""

    appearance: tuple[int | None, float | None]
    unavailable: bool
    source: str | None = None
    reason: str | None = None


def _parse_product_int(label: str | None) -> int | None:
    if not label:
        return None
    text = label[len("product:"):] if label.startswith("product:") else label
    return int(text) if text.isdigit() else None


def resolve_color_appearance(
    color_candidates: list[tuple[str, np.ndarray, np.ndarray | None, str]],
    gallery,
    size_mm: tuple[float, float, float] | None,
    *,
    feature_fn,
    top_guesser: TopCameraGuesser | None = None,
    top_feature: np.ndarray | None = None,
    top_camera_mode: str = "color",
    wrist_color_mode: str | None = None,
) -> AppearanceResolution:
    """컬러 영상(검사·턴테이블·손목 컬러·top)으로 외관을 비교한다. 흑백 영상은 쓰지 않는다.

    color_candidates: [(camera_name, image, mask, camera_mode), ...]. 최고 유사도에 동점이면 앞 후보를 쓴다.
    wrist_color_mode='color'이면 갤러리가 손목 사진 기준이므로 기존처럼 첫 손목 컬러 영상만 쓰고
    검사 카메라·top 대체 특징은 섞지 않는다. 검사 카메라 특징은 흑백 손목일 때만 쓴다.
    """
    wrist_mode = normalize_camera_mode(wrist_color_mode)
    best = None
    if gallery is not None and getattr(gallery, "features", None) and feature_fn is not None:
        for cam, image, mask, mode in color_candidates:
            if wrist_mode == "color" and cam != "wrist":
                continue
            if image is None:
                continue
            if is_monochrome(image, camera_mode=mode):
                continue
            m = mask if mask is not None else np.ones(image.shape[:2], dtype=bool)
            feat = feature_fn(image, m)
            nearest, score = gallery.nearest(feat, size_mm)
            result = AppearanceResolution((nearest, score), unavailable=False, source=cam)
            if wrist_mode == "color":
                return result
            if best is None or score > best.appearance[1]:
                best = result
    if best is not None:
        return best
    if wrist_mode != "color" and top_guesser is not None and top_feature is not None:
        guess = top_guesser.guess(top_feature, size_mm, camera="top", camera_mode=top_camera_mode)
        if guess.accepted and guess.score is not None:
            pid = _parse_product_int(guess.product)
            if pid is not None:
                return AppearanceResolution((pid, guess.score), unavailable=False, source="top")
    return AppearanceResolution((None, None), unavailable=True, source=None, reason=UNAVAILABLE_MONOCHROME)


def harvest_normal_views(
    harvester,
    *,
    views: list[tuple[str, str, np.ndarray, np.ndarray | None, str]],
    product: int | str | None,
    barcode: str | None,
    verdict: str,
    damaged: bool,
    damage_kind: str | None = None,
) -> list:
    """정상 판정이 난 상자의 컬러 사진만 BarcodeHarvester로 모은다.

    - harvester가 None(경로 미설정)이면 아무것도 하지 않는다.
    - 파손, 미등록(new_product), 바코드 훼손, 보류(hold)는 모으지 않는다.
    - 흑백 영상(camera_mode='mono' 또는 3채널 동일)은 모으지 않는다.
    """
    if harvester is None:
        return []
    if verdict != "normal" or product is None or damaged or (damage_kind is not None and str(damage_kind).strip()):
        return []
    outcomes = []
    for camera, face, image, mask, camera_mode in views:
        if image is None or is_monochrome(image, camera_mode=camera_mode):
            continue
        inside = mask if mask is not None else np.ones(image.shape[:2], dtype=bool)
        outcomes.append(
            harvester.collect(
                image=image,
                mask=inside,
                product=product,
                barcode=barcode,
                verdict=verdict,
                damaged=False,
                camera=camera,
                face=face,
                camera_mode=camera_mode,
            )
        )
    return outcomes


def barcode_read_face(shown: list[dict], code: str | None) -> str | None:
    """shown 기록에서 code를 실제로 읽은 면 이름을 돌려준다. 없으면 None."""
    if not code:
        return None
    for item in shown:
        face = item.get("face")
        if item.get("result") == code and face in FACES:
            return str(face)
    return None


def update_handling_cards(
    cards: dict[str, HandlingCard],
    *,
    product: str | None,
    barcode_face: str | None,
    rolls: list[tuple[str, float, bool]],
    verdict_result: str,
    save_path: Path | str | None = None,
    now: str | None = None,
) -> dict[str, HandlingCard]:
    """판정 결과를 취급 카드에 반영하고, save_path가 있으면 원자적으로 저장한다.

    - 바코드를 실제로 읽은 면만 근거로 기록한다.
    - 굴림 성공·실패는 기록하되, 파손 판정(item_damage) 상자의 굴림은 남기지 않는다.
    """
    updated = dict(cards)
    if product is not None:
        card = updated.get(product) or new_card(product, now=now)
        if barcode_face is not None:
            card = record_barcode(card, barcode_face, read_ok=True, now=now)
        damaged = verdict_result == "item_damage"
        for direction, depth_mm, ok in rolls:
            card = record_roll(card, direction, depth_mm, success=ok, damaged=damaged, now=now)
        updated[product] = card
    if save_path is not None:
        save_cards(save_path, updated)
    return updated


def _can_roll_box(ops, b, roll_margin: float) -> bool:
    h, w = float(b.dims[2]), float(b.dims[1])
    need = math.degrees(math.atan2(w, h)) + roll_margin
    return ops.roll_limit(h, w) >= need


def run_find_barcode(
    ops,
    name: str,
    *,
    prescan_enabled: bool = False,
    handling_plan: HandlingPlan | None = None,
    roll_margin: float = 8.0,
) -> tuple[str | None, object, list[dict], bool]:
    """스캔 지점 박스의 바코드를 찾고 위로 맞춘다 (flow_line.LineFlow.find_barcode 순수 순서 논리).

    prescan_enabled=False이고 handling_plan이 없으면 기존 탐색과 100% 동일하게 동작한다.
    prescan_enabled=True면 팔이 움직이기 전에 고정 카메라(+거울) 결과를 seen에 먼저 넣고:
      - 윗면에서 이미 읽었으면 바코드 탐색 없이 외관·파손용 손목 윗면 사진 1장만 찍고 끝낸다.
      - 가까운 옆면(+y)을 화질 충족 상태로 이미 봤으면 확인만 하려는 180도 돌리기를 건너뛴다.
      - 화질 미달로 못 읽은 면은 seen에 넣지 않아 기존 탐색이 이어지게 한다.
    handling_plan이 use_hint=True이면 시뮬레이션 정답 자세(정답 자세 사용)를 기준으로:
      - 모든 힌트 경로에서 파손 확인 면과 첫 판독 통계를 유지하기 위해 처음 윗면을 손목으로 먼저 찍는다.
      - 예상 면이 위면 그대로 읽기
      - 옆면이면 그 방향을 먼저 올리기 (굴릴 수 없으면 기존 탐색으로 먼 쪽부터 확인)
      - 바닥이면 먼 옆면을 먼저 손목으로 확인한 뒤, 바코드가 없으면 두 번 굴리기
      - 끝면이면 먼 옆면을 먼저 손목으로 확인한 뒤, 바코드가 없으면 검사 카메라에 먼저 보여 주기
      그 면에서 바코드가 안 나오면 본 면으로 표시하고 기존 탐색을 이어 간다.
    반환: (바코드, 외관 특징, 본 면 목록, code_on_top)
    """
    ops.reset_seen_flats(name)
    is_unusable = getattr(ops, "is_unusable_face", lambda _n, _f: False)

    def _shown_entry(face: str, read_code: str | None, rolls: int, view: str | None = None) -> dict:
        entry: dict = {"face": face, "rolls": rolls}
        if read_code:
            entry["result"] = read_code
        elif is_unusable(name, face):
            entry["result"] = "보지 못함"
            entry["reason"] = "unusable_photo"
        else:
            entry["result"] = "못 읽음"
        if view is not None:
            entry["view"] = view
        return entry

    def _read_unsure_roll(known: str | None, feature) -> tuple[str | None, object, list[dict], bool]:
        """굴렸는데 넘어갔는지 확인하지 못한 박스를 마저 읽는다. 어느 면이 위인지 모르므로 면 이름으로 본 면을 가리지 않고
        윗면과 먼 쪽 면을 새로 찍는다. 바코드가 안 보이면 다시 굴린다."""
        n_rolls = rolled
        for left in range(UNSURE_ROLL_LIMIT - 1, -1, -1):
            code, feature = ops.scan(name)
            shown.append(_shown_entry(face_toward(ops.box(name), (0, 0, 1)), code, n_rolls, "unsure_roll") | {"face": "-"})
            if code:
                ops.inspect_far(name, code)
                return code, feature, shown, True
            if known:
                return known, feature, shown, False
            far = face_toward(ops.box(name), (0, -1, 0))
            known, _, _ = ops.wrist_read(name, "far")
            shown.append(_shown_entry(far, known, n_rolls, "unsure_roll") | {"face": "-"})
            if left == 0:
                break
            ops.log_stage2(name, f"{name}: 굴린 뒤 윗면에서 바코드를 못 읽었다. 먼 쪽 면을 위로 다시 굴린다 (남은 굴리기 {left}번)",
                           left=left, code=known)
            n_rolls += 1
            ops.roll_up(name, far)
        return known, feature, shown, False

    seen: dict[str, str | None] = {}
    shown: list[dict] = []
    known: str | None = None
    known_face: str | None = None
    feature = None
    turned = False
    faced = False
    quartered = False
    code_on_top = False
    rescan = True
    rolled = 0
    scanned_once = False
    prescan_up_code: str | None = None
    hint_used = False

    if prescan_enabled:
        b0 = ops.box(name)
        up0 = face_toward(b0, (0, 0, 1))
        near0 = face_toward(b0, (0, 1, 0))
        pre_results = ops.prescan(name)
        for face, val in reliable_seen(pre_results).items():
            seen[face] = val
            res_obj = pre_results[face]
            shown.append({"face": face, "rolls": 0, "result": val or "못 읽음", "view": f"prescan_{res_obj.source}"})
        if seen.get(up0):
            prescan_up_code = seen[up0]
            ops.record_first_pass(name, prescan_up_code)
            # 외관 특징(gallery)과 윗면 파손 검사(ref_flats)는 손목 윗면 사진에 의존하므로 1장만 찍되 바코드 탐색은 다시 하지 않는다.
            scan_code, feature = ops.scan(name)
            code = prescan_up_code or scan_code
            code_on_top = True
            ops.inspect_far(name, code)
            return code, feature, shown, code_on_top
        if seen.get(near0):
            known, known_face = seen[near0], near0

    if handling_plan is not None and handling_plan.use_hint and not known:
        target = handling_plan.target_face
        if target is not None and target not in seen:
            # 정답 자세 사용: 상자의 어느 면이 위·옆·바닥·끝인지 시뮬레이션 정답 자세로 확인한다.
            b0 = ops.box(name)
            up0 = face_toward(b0, (0, 0, 1))
            far0 = face_toward(b0, (0, -1, 0))
            near0 = face_toward(b0, (0, 1, 0))
            down0 = face_toward(b0, (0, 0, -1))
            rollable0 = rollable_faces(b0)
            hint_used = True

            if target == up0:
                ops.log_stage2(
                    name,
                    f"{name}: 취급 카드 힌트(정답 자세 사용) — 예상 면 {FACE_KO[target]}({target})이 위라 그대로 읽는다",
                    hint_face=target,
                    pose_source="정답 자세 사용",
                )
            elif target in (far0, near0) and target in rollable0:
                ops.log_stage2(
                    name,
                    f"{name}: 취급 카드 힌트(정답 자세 사용) — 예상 면 {FACE_KO[target]}({target})이 옆면이라 처음 윗면 확인 뒤 그 방향을 먼저 올린다",
                    hint_face=target,
                    pose_source="정답 자세 사용",
                )
            elif target == down0 and target in rollable0:
                ops.log_stage2(
                    name,
                    f"{name}: 취급 카드 힌트(정답 자세 사용) — 예상 면 {FACE_KO[target]}({target})이 바닥면이라 처음 윗면·먼 옆면 확인 뒤 두 번 굴린다",
                    hint_face=target,
                    pose_source="정답 자세 사용",
                )
            elif target not in rollable0:
                ops.log_stage2(
                    name,
                    f"{name}: 취급 카드 힌트(정답 자세 사용) — 예상 면 {FACE_KO[target]}({target})이 끝면이라 처음 윗면·먼 옆면 확인 뒤 검사 카메라에 먼저 보여 준다",
                    hint_face=target,
                    pose_source="정답 자세 사용",
                )

            # 파손 확인 면과 첫 판독 통계(record_first_pass)가 빠지지 않게 처음 윗면을 손목으로 먼저 찍는다.
            code, feature = ops.scan(name)
            scanned_once = True
            ops.record_first_pass(name, code)
            seen[up0] = code
            shown.append(_shown_entry(up0, code, rolled))
            rescan = False
            if code:
                code_on_top = True
                ops.inspect_far(name, code)
                return code, feature, shown, code_on_top
            if ops.is_tracked(name):
                ops.log_stage2(name, f"{name}: 턴테이블 판정에서 확정한 바코드 {ops.tracked_code(name)}가 있어 다른 면은 찾지 않는다")
                return None, feature, shown, code_on_top

            if target == up0:
                pass
            elif target in (far0, near0) and target in rollable0:
                if _can_roll_box(ops, b0, roll_margin):
                    ready = True
                    if target == near0:
                        ready = bool(ops.turn_around(name))
                    positioned = ops.placed_pose() if target == near0 and ready else b0
                    if ready and (positioned is None or face_toward(positioned, (0, -1, 0)) == target):
                        rolled += 1
                        ok = ops.roll_up(name, target)
                        if ok is None:
                            return _read_unsure_roll(None, feature)
                        placed = ops.placed_pose()
                        if ok and (placed is None or face_toward(placed, (0, 0, 1)) == target):
                            code, feature = ops.scan(name)
                            seen[target] = code
                            shown.append(_shown_entry(target, code, rolled, "hint"))
                            if code:
                                code_on_top = True
                                ops.inspect_far(name, code)
                                return code, feature, shown, code_on_top
                            rescan = False
                        elif not ok and placed is not None and face_toward(placed, (0, 0, 1)) == up0:
                            # 굴림이 실패해 제자리로 돌아왔으면 이미 먼 쪽에 있는 예상 면을 손목으로 읽어 중복 굴림을 막는다.
                            got, flat, _ = ops.wrist_read(name, "far")
                            if flat is not None or is_unusable(name, target):
                                seen[target] = got
                                shown.append(_shown_entry(target, got, rolled, "hint_far"))
                                if got:
                                    return got, feature, shown, False
                elif target == far0:
                    if face_toward(ops.box(name), (0, -1, 0)) == target:
                        got, flat, _ = ops.wrist_read(name, "far")
                        if flat is not None or is_unusable(name, target):
                            seen[target] = got
                            shown.append(_shown_entry(target, got, rolled, "hint_far"))
                            if got:
                                known, known_face = got, target
                # target == near0이고 굴릴 수 없으면(roll_limit 부족) 180도 돌리기 전에 먼 옆면(far0)을
                # 보도록 기존 탐색으로 넘겨 파손 확인 면이 줄지 않게 한다.
            elif target == down0 and target in rollable0:
                far_code = None
                if far0 not in seen:
                    got, flat, _ = ops.wrist_read(name, "far")
                    if flat is not None or is_unusable(name, far0):
                        seen[far0] = got
                        shown.append(_shown_entry(far0, got, rolled, "far"))
                        if got:
                            far_code = got
                            known, known_face = got, far0
                if far_code is None:
                    first = (
                        handling_plan.roll_order[0]
                        if len(handling_plan.roll_order) >= 2 and handling_plan.roll_order[0] in (far0, near0)
                        else far0
                    )
                    if _can_roll_box(ops, b0, roll_margin):
                        positioned = b0
                        if first == near0:
                            if ops.turn_around(name):
                                positioned = ops.placed_pose()
                            else:
                                first = far0
                                positioned = ops.box(name)  # 다음에 굴릴 면을 계획한다.
                        if positioned is None or face_toward(positioned, (0, -1, 0)) == first:
                            rolled += 1
                            ok1 = ops.roll_up(name, first)
                            if ok1 is None:
                                return _read_unsure_roll(None, feature)
                            placed = ops.placed_pose()
                            b1 = placed if placed is not None else ops.box(name)
                            if ok1 and face_toward(b1, (0, -1, 0)) == target and _can_roll_box(ops, b1, roll_margin):
                                rolled += 1
                                ok2 = ops.roll_up(name, target)
                                if ok2 is None:
                                    return _read_unsure_roll(None, feature)
                                positioned = ops.placed_pose()
                                if ok2 and (positioned is None or face_toward(positioned, (0, 0, 1)) == target):
                                    code, feature = ops.scan(name)
                                    seen[target] = code
                                    shown.append(_shown_entry(target, code, rolled, "hint"))
                                    if code:
                                        code_on_top = True
                                        ops.inspect_far(name, code)
                                        return code, feature, shown, code_on_top
                                    rescan = False
            elif target not in rollable0:
                far_code = None
                if far0 not in seen:
                    got, flat, _ = ops.wrist_read(name, "far")
                    if flat is not None or is_unusable(name, far0):
                        seen[far0] = got
                        shown.append(_shown_entry(far0, got, rolled, "far"))
                        if got:
                            far_code = got
                            known, known_face = got, far0
                if far_code is None and hasattr(ops, "show_at_inspect"):
                    ins_code, ins_face, ins_shown, ins_dropped = ops.show_at_inspect(name)
                    shown.extend(ins_shown)
                    if ins_dropped:
                        return None, feature, shown, False
                    for item in ins_shown:
                        face_i = item.get("face")
                        res_i = item.get("result")
                        if face_i in FACES and res_i not in _INSPECT_SKIP_RESULTS:
                            seen[str(face_i)] = None if res_i == "못 읽음" else str(res_i)
                    if ins_code is not None:
                        read_face = ins_face if ins_face in FACES else barcode_read_face(ins_shown, ins_code)
                        if read_face is not None and read_face not in rollable0:
                            ops.inc_stat("end_reads")
                        label = f"{FACE_KO[read_face]}({read_face})" if read_face in FACE_KO else str(read_face)
                        ops.log_stage2(
                            name,
                            f"{name}: 취급 카드 힌트로 검사 카메라에서 {label} 바코드 {ins_code}를 읽음 (정답 자세 사용)",
                            face=read_face,
                            pose_source="정답 자세 사용",
                        )
                        return ins_code, feature, shown, False

    for _ in range(9):
        b = ops.box(name)
        up = face_toward(b, (0, 0, 1))
        need_scan = rescan or up not in seen or not scanned_once
        if (prescan_enabled or hint_used) and rolled > 0 and not known and up in seen and seen[up] is None and scanned_once:
            # 굴린 뒤 이미 손목/사전스캔/힌트로 확인한 면이 중간에 위로 올라온 경우: 중복 윗면 촬영을 건너뛴다.
            need_scan = False
        if need_scan:
            is_first_shot = (len(shown) == 0) if (not prescan_enabled and not hint_used) else (not scanned_once)
            code, feature = ops.scan(name)
            scanned_once = True
            if is_first_shot:
                ops.record_first_pass(name, code)
            seen[up] = code
            shown.append(_shown_entry(up, code, rolled))
        else:
            code = seen[up]
        rescan = True
        if code:
            code_on_top = True
            ops.inspect_far(name, code)
            return code, feature, shown, code_on_top
        if ops.is_tracked(name) and not known:
            if not getattr(ops, "observes_face_ids", True):
                ops.inspect_far(name, ops.tracked_code(name))
            ops.log_stage2(name, f"{name}: 턴테이블 판정에서 확정한 바코드 {ops.tracked_code(name)}가 있어 다른 면은 찾지 않는다")
            return None, feature, shown, code_on_top
        if known and known_face == up:
            return known, feature, shown, code_on_top
        if not known:
            for which in SIDE_VIEWS:
                face = face_toward(b, LOOK[which])
                if face in seen:
                    continue
                got, flat, _ = ops.wrist_read(name, which)
                if flat is None and not is_unusable(name, face):
                    continue
                seen[face] = got
                shown.append(_shown_entry(face, got, rolled, which))
                if got:
                    known, known_face = got, face
                    break
        far, near = face_toward(b, (0, -1, 0)), face_toward(b, (0, 1, 0))
        if known and known_face not in rollable_faces(b):
            ops.inc_stat("end_reads")
            ops.log_stage2(
                name,
                f"{name}: {FACE_KO[known_face]}({known_face})에서 바코드 {known}를 읽음. 끝면은 굴려 올릴 수 없어 읽은 값으로 판정한다",
                face=known_face,
            )
            return known, feature, shown, code_on_top
        if known and known_face == near and not faced:
            ops.log_stage2(name, f"{name}: 바코드가 Arm 2 쪽 {FACE_KO[near]}({near})에 있다. 제자리에서 180도 돌려 먼 쪽으로 보낸다")
            faced = True
            if ops.turn_around(name):
                if prescan_enabled:
                    rescan = False
                continue
        left = [face for face in rollable_faces(b) if face not in seen]
        ends = [face for face in FACES if face not in seen and face not in left and face not in rollable_faces(b)]
        if not known and not left and ends and abs(float(b.dims[0] - b.dims[1])) < 3 and not quartered:
            ops.log_stage2(
                name,
                f"{name}: 굴려 올릴 수 있는 면에 바코드가 없다. 길이와 폭이 같은 박스라 제자리에서 90도 돌려 "
                f"벨트 방향 끝의 면 {ends}을 먼 쪽과 Arm 2 쪽으로 보낸다",
                unseen=ends,
            )
            quartered = True
            if ops.turn_quarter(name):
                rescan, faced, turned = False, False, False
                continue
        if not known and not left:
            break
        if not known and near in left and not faced:
            ops.log_stage2(
                name,
                f"{name}: 윗면과 먼 쪽 면에 바코드가 없다. 굴리기 전에 제자리에서 180도 돌려 Arm 2 쪽 "
                f"{FACE_KO[near]}({near})을 먼 쪽에서 본다",
                face=near,
            )
            faced = True
            if ops.turn_around(name):
                rescan = False
                continue
        h, w = float(b.dims[2]), float(b.dims[1])
        need, limit = math.degrees(math.atan2(w, h)) + roll_margin, ops.roll_limit(h, w)
        if limit < need:
            ops.inc_stat("unrollable")
            ops.log_stage2(
                name,
                f"{name}: 폭 {w:.0f}, 높이 {h:.0f}mm로 누운 박스는 {need - roll_margin:.0f}도를 넘겨야 넘어가는데 {limit:.0f}도까지만 "
                f"굴릴 수 있다. 굴리지 않고 " + ("읽어 둔 바코드로 판정한다" if known else f"판정한다 (못 본 긴 면 {left})"),
                need=need,
                limit=limit,
                unseen=left,
            )
            break
        ops.log_stage2(
            name,
            f"{name}: " + (
                f"바코드가 먼 쪽 {FACE_KO[far]}({far})에 있다. 그 면이 위로 오게 굴린다"
                if known else
                f"윗면과 본 옆면에 바코드가 없다. 아직 못 본 긴 면 {left}. 먼 쪽 {FACE_KO[far]}({far})을 위로 올린다"
            ),
            target=far,
        )
        rolled += 1
        ok = ops.roll_up(name, far)
        if ok is None:
            return _read_unsure_roll(known, feature)
        if not ok:
            placed = ops.placed_pose()
            now_up = face_toward(placed, (0, 0, 1)) if placed is not None else None
            if known:
                if now_up is not None and now_up != up:
                    code, feature = ops.scan(name)
                    shown.append(_shown_entry(now_up, code, rolled))
                    if code:
                        code_on_top = True
                        return code, feature, shown, code_on_top
                return known, feature, shown, code_on_top
            if now_up == up:
                if turned:
                    ends = [face for face in FACES if face not in seen and face not in rollable_faces(placed)]
                    if ends and abs(float(placed.dims[0] - placed.dims[1])) < 3 and not quartered:
                        ops.log_stage2(
                            name,
                            f"{name}: 반대로도 넘어가지 않았다. 길이와 폭이 같은 박스라 제자리에서 90도 돌려 벨트 방향 끝의 면 "
                            f"{ends}을 먼 쪽과 Arm 2 쪽으로 보낸다",
                            unseen=ends,
                        )
                        quartered = True
                        if ops.turn_quarter(name):
                            rescan, faced, turned = False, False, False
                            continue
                    ops.log_stage2(name, f"{name}: 반대로도 넘어가지 않았다. 못 본 긴 면 {left}을 남기고 판정한다", unseen=left)
                    break
                ops.log_stage2(name, f"{name}: 굴렸지만 넘어가지 않았다. 스캔 지점에서 180도 돌려 반대쪽 면부터 굴린다")
                turned = True
                if not ops.turn_around(name):
                    break
    return known, feature, shown, code_on_top


DEFAULT_TRAY_MAP = {
    "new_product": "new_product",
    "barcode_damage": "barcode_damage",
    "item_damage": "item_damage",
    "hold": "barcode_damage",
}
DEFAULT_TRAY_ARM = {
    "new_product": "arm1",
    "item_damage": "arm2",
    "barcode_damage": "arm2",
}


@dataclass(frozen=True)
class OneGripPlan:
    """검사 카메라 촬영 직후 박스를 든 상태에서 수행할 다음 동작.

    action:
      - "direct_turntable": 내려놓지 않고 바로 턴테이블로 옮겨 Stage 3 시작
      - "direct_tray": 내려놓지 않고 바로 Arm 2 격리 트레이로 옮김 (다시 올린 예외 상자)
      - "direct_exit": 내려놓지 않고 벨트 하류 배출 자리(정상 자리를 켰으면 그 자리)에 바로 놓음 (정상)
      - "place_scan": 스캔 지점에 놓은 뒤 정상 배출 처리
      - "place_scan_then_stage3": 스캔 지점에 내려놓고 기존 stage3 규칙 수행 (턴테이블 사용 중·긴 상자·Arm 1 트레이)
    """

    action: str
    reason: str
    tray_kind: str | None = None


def turntable_fits(dims: tuple[float, float, float], turntable_gap: float, margin: float = 5.0) -> bool:
    """박스가 턴테이블에서 두 팔 받침에 닿지 않고 돌 수 있는 크기인가 (flow_line.stage3와 같은 식)."""
    radius = math.hypot(float(dims[0]), float(dims[1])) / 2.0
    return radius <= turntable_gap - margin


def exit_place_x(
    scan_x: float,
    belt_end_x: float,
    exit_x: float,
    box_length: float,
    edge_margin: float = 2.0,
    min_advance: float = 15.0,
) -> float | None:
    """정상 상자를 바로 내려놓을 벨트 하류 배출 x 좌표. 스캔 지점보다 충분히 앞이지 않으면 None."""
    target = min(float(exit_x), float(belt_end_x) - float(box_length) / 2.0 - float(edge_margin))
    if target <= float(scan_x) + float(min_advance):
        return None
    return target


def plan_one_grip(
    verdict: dict,
    *,
    dims: tuple[float, float, float],
    turntable_gap: float,
    table_busy: bool,
    reinducted: bool,
    code_on_top: bool,
    inspect_code_unrollable: bool,
    inspect_found_new_code: bool,
    can_place_exit: bool,
    exit_to_spot: bool = False,
    tray_map: dict[str, str] | None = None,
    tray_arm: dict[str, str] | None = None,
) -> OneGripPlan:
    """박스를 검사 카메라 위에 들고 판정을 마친 뒤 어디로 옮길지 정한다.

    기존 stage3·정상 배출 규칙을 그대로 유지하되, 불필요한 '스캔 지점 내려놓기 + 다시 집기'를 없앤다.
    """
    result = verdict["result"]
    trays = tray_map or DEFAULT_TRAY_MAP
    arms = tray_arm or DEFAULT_TRAY_ARM

    if result == "normal" and exit_to_spot:
        return OneGripPlan("direct_exit", "정상 상자를 책상 위 정상 자리에 바로 놓음")
    if result == "normal":
        can_direct_exit = code_on_top or (inspect_found_new_code and inspect_code_unrollable)
        if can_direct_exit and can_place_exit:
            return OneGripPlan("direct_exit", "정상 상자이고 하류 배출 자리에 바로 놓을 수 있음")
        if not can_direct_exit:
            return OneGripPlan("place_scan", "검사 카메라에서 굴림 가능 면 바코드를 읽어 기존 규칙대로 스캔 지점에 놓음")
        return OneGripPlan("place_scan", "하류 배출 자리에 닿지 않아 스캔 지점에 놓음")

    if not turntable_fits(dims, turntable_gap):
        return OneGripPlan("place_scan_then_stage3", "턴테이블에 들어가지 않는 긴 상자")

    if reinducted:
        kind = result if result in trays else "hold"
        tray_name = trays[kind]
        if arms.get(tray_name) == "arm2":
            return OneGripPlan("direct_tray", "다시 올린 예외 상자를 Arm 2 트레이로 바로 격리", tray_kind=kind)
        return OneGripPlan("place_scan_then_stage3", "Arm 1 담당 트레이는 스캔 지점에 내려놓고 stage3에 위임", tray_kind=kind)

    if table_busy:
        return OneGripPlan("place_scan_then_stage3", "턴테이블 사용 중이라 스캔 지점에 내려놓고 대기")

    return OneGripPlan("direct_turntable", "예외 상자를 내려놓지 않고 바로 턴테이블로 이동")


def run_one_grip_flow(
    ops,
    name: str,
    *,
    code: str | None,
    appearance: tuple[int | None, float],
    shown: list[dict],
    note: str,
    code_on_top: bool,
    dims: tuple[float, float, float],
    turntable_gap: float,
    reinducted: bool,
    can_place_exit_fn,
    exit_to_spot: bool = False,
) -> dict:
    """one-grip 켜짐 상태에서 검사 카메라 촬영 → 판정 → 직접 이동/내려놓기 전체 분기.

    ops는 LineFlow 또는 단위 시험용 가짜 셀/팔 어댑터다.
    반환: {"dropped": bool, "verdict": dict | None, "plan": OneGripPlan | None}
    """
    ins_code, ins_face, ins_shown, dropped, held = ops.show_at_inspect(
        name, known_code=code, appearance=appearance, keep_held=True
    )
    if dropped:
        ops.clear_seen_flats()
        return {"dropped": True, "verdict": None, "plan": None}

    shown = shown + ins_shown
    inspect_found_new_code = False
    inspect_code_unrollable = False
    if code is None and ins_code is not None:
        code = ins_code
        inspect_found_new_code = True
        inspect_code_unrollable = ops.record_inspect_barcode(name, ins_code, ins_face)

    if held is not None:
        box_in_grip, yaw0, turns = held
        if ops.check_held_dropped(name, box_in_grip, "한 번 집기 판정 직전"):
            ops.clear_seen_flats()
            ops.dropped(name, "한 번 집기 판정 직전")
            return {"dropped": True, "verdict": None, "plan": None}

    verdict, feature, seen_for_table = ops.evaluate_and_record(name, code, appearance, shown, note)

    if held is None:
        # 볼 면이 없었거나 집지 못해 건너뛴 경우: 기존 비-보유 경로로 마무리
        ops.park_arm2()
        ops.finish_unheld(name, verdict, feature, seen_for_table)
        return {"dropped": False, "verdict": verdict, "plan": None}

    box_in_grip, yaw0, turns = held

    table_busy = ops.is_table_busy()
    can_exit = bool(can_place_exit_fn(name, box_in_grip, yaw0, turns)) if verdict["result"] == "normal" and not exit_to_spot else False
    plan = plan_one_grip(
        verdict,
        dims=dims,
        turntable_gap=turntable_gap,
        table_busy=table_busy,
        reinducted=reinducted,
        code_on_top=code_on_top,
        inspect_code_unrollable=inspect_code_unrollable,
        inspect_found_new_code=inspect_found_new_code,
        can_place_exit=can_exit,
        exit_to_spot=exit_to_spot,
    )

    if plan.action == "direct_turntable":
        ops.place_held_to_turntable(name, box_in_grip, verdict, feature, seen_for_table)
    elif plan.action == "direct_tray":
        ops.place_held_to_tray(name, box_in_grip, plan.tray_kind or verdict["result"], verdict)
    elif plan.action == "direct_exit":
        ops.place_held_to_exit(name, box_in_grip, yaw0, turns)
    elif plan.action == "place_scan":
        ops.place_held_to_scan(name, box_in_grip, yaw0, turns)
        ops.finish_normal_on_belt(name)
    else:
        ops.place_held_to_scan(name, box_in_grip, yaw0, turns)
        ops.park_arm2()
        ops.stage3(name, verdict, feature, seen_for_table)

    return {"dropped": False, "verdict": verdict, "plan": plan}
