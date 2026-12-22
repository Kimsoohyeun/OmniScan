"""학습 라이브러리 없이 분류 헤드 묶음을 검증하고 활성 버전을 전환한다."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory

MAX_ABS_DIFF = 1e-4
SCHEMA_VERSION = 4
MIN_NEW_RECALL = 0.8
MIN_OLD_CLASS_RECALL = 0.8
MAX_OLD_DROP = 0.02
MIN_TRT_COSINE = 0.99
INPUT_NAME = "features"
OUTPUT_NAME = "logits"
ONNX_FILENAME = "head.onnx"
PROBE_FILENAME = "ref_probe.npz"
APPEARANCE_FILENAME = "appearance.npz"
ENGINE_FILENAME = "head.engine"


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reasons: tuple[str, ...] = ()
    eval_kind: dict[str, str] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_bundle(bundle: Path, backbone: dict | None = None) -> dict:
    """manifest를 읽고 백본을 먼저 확인한 뒤 보관할 파일들의 해시를 확인한다."""
    manifest = _json(bundle / "manifest.json")
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] not in (3, SCHEMA_VERSION)):
        raise ValueError(f"지원하지 않는 manifest 스키마입니다. 스키마 {SCHEMA_VERSION}로 다시 학습하세요.")
    spec = manifest.get("backbone")
    if not (
        isinstance(spec, dict) and spec.keys() == {"name", "dim", "spec_hash"}
        and isinstance(spec["name"], str) and spec["name"]
        and type(spec["dim"]) is int and spec["dim"] > 0
        and isinstance(spec["spec_hash"], str) and re.fullmatch(r"[0-9a-f]{64}", spec["spec_hash"])
    ):
        raise ValueError("백본 이름·차원·사양 해시 형식이 잘못됐습니다.")
    if backbone is not None and spec != backbone:
        raise ValueError("백본 이름·차원·사양 해시가 활성 백본과 다릅니다.")

    version = manifest.get("model_version")
    if not isinstance(version, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", version):
        raise ValueError("모델 버전 이름이 잘못됐습니다.")
    classes = manifest.get("classes")
    if not (
        isinstance(classes, list) and classes
        and all(isinstance(label, str) and label for label in classes)
        and len(set(classes)) == len(classes)
    ):
        raise ValueError("manifest 클래스 목록이 잘못됐습니다.")
    new = manifest.get("new_labels")
    if (not isinstance(new, list) or not all(isinstance(label, str) and label in classes for label in new)
            or len(set(new)) != len(new)):
        raise ValueError("manifest 신상품 목록이 잘못됐습니다.")
    kinds = manifest.get("eval_kind")
    if (not isinstance(kinds, dict) or kinds.keys() != set(classes)
            or not all(kind in ("none", "independent_trial", "within_session") for kind in kinds.values())):
        raise ValueError("manifest의 클래스별 평가 방식이 잘못됐습니다.")
    assignments = manifest.get("sample_assignments")
    if (not isinstance(assignments, dict) or not assignments
            or not all(re.fullmatch(r"[0-9a-f]{64}", key) and side in ("train", "eval")
                       for key, side in assignments.items())):
        raise ValueError("manifest의 표본별 학습·평가 배정이 잘못됐습니다.")
    for field in ("opset", "train_trials", "eval_trials"):
        if type(manifest.get(field)) is not int or manifest[field] <= 0:
            raise ValueError(f"manifest의 {field} 값은 양의 정수여야 합니다.")
    if manifest.get("onnx_filename") != ONNX_FILENAME:
        raise ValueError(f"ONNX 파일 이름은 {ONNX_FILENAME}이어야 합니다.")
    _check_file(bundle / ONNX_FILENAME, manifest.get("onnx_sha256"))
    policy = manifest.get("appearance_reject")
    _validate_appearance_policy(policy, manifest["schema_version"], len(classes))
    _check_file(bundle / APPEARANCE_FILENAME, policy["sha256"])
    if "probe_sha256" in manifest:
        _check_file(bundle / PROBE_FILENAME, manifest["probe_sha256"])
    if "trt" in manifest:
        trt = manifest["trt"]
        if not (
            isinstance(trt, dict) and "probe_sha256" in manifest
            and _bounded(trt.get("min_cosine"), MIN_TRT_COSINE, 1)
            and _bounded(trt.get("top1_match"), 1, 1)
        ):
            raise ValueError("TensorRT 참조 검증 결과가 기준을 충족하지 않습니다.")
        _check_file(bundle / ENGINE_FILENAME, trt.get("engine_sha256"))
    return manifest


def appearance_threshold(q: float | None, h: float | None) -> float | None:
    """정상 점수와 다른 등록 상품의 최고 유사도로 외관 기준값을 정한다."""
    return (q + h) / 2 if q is not None and h is not None and h < q else q


def _validate_appearance_policy(policy, schema_version, class_count):
    fields = {"threshold", "calibration_views", "sha256"}
    if schema_version == SCHEMA_VERSION:
        fields |= {"q", "h"}
    if not (isinstance(policy, dict) and policy.keys() == fields
            and type(policy["calibration_views"]) is int and policy["calibration_views"] >= 0
            and (policy["threshold"] is None if policy["calibration_views"] == 0
                 else _bounded(policy["threshold"], -1, 1))):
        raise ValueError("외관 판정 기준값 또는 보정 표본 수가 잘못됐습니다.")
    if schema_version == SCHEMA_VERSION:
        q, h = policy["q"], policy["h"]
        if not ((q is None if policy["calibration_views"] == 0 else _bounded(q, -1, 1))
                and (h is None if class_count == 1 else _bounded(h, -1, 1))
                and policy["threshold"] == appearance_threshold(q, h)):
            raise ValueError("외관 판정 기준값이 등록 상품 보정값 q·h와 맞지 않습니다.")


def _check_file(path: Path, digest) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"{path.name} 파일이 없거나 비어 있습니다.")
    if sha256_file(path) != digest:
        raise ValueError(f"{path.name} SHA256이 manifest와 다릅니다.")


def _bounded(value, low, high) -> bool:
    return type(value) in (int, float) and low <= value <= high


def _metrics(manifest: dict) -> dict:
    metrics = manifest.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _equivalent(metrics: dict) -> bool:
    return (_bounded(metrics.get("max_abs_diff"), 0, MAX_ABS_DIFF)
            and _bounded(metrics.get("top1_match"), 1, 1))


def _class_scores(metrics: dict, field: str, classes: set[str]) -> dict | None:
    scores = metrics.get(field)
    if not isinstance(scores, dict) or scores.keys() != classes:
        return None
    for score in scores.values():
        if not isinstance(score, dict):
            return None
        total, correct, recall = score.get("total"), score.get("correct"), score.get("recall")
        if type(total) is not int or type(correct) is not int or not 0 <= correct <= total:
            return None
        if total and (not _bounded(recall, 0, 1) or abs(recall - correct / total) > 1e-12):
            return None
        if not total and recall is not None:
            return None
    return scores


def check_promotion_gate(candidate: dict, active: dict, *,
                         min_new_recall: float = MIN_NEW_RECALL,
                         max_old_drop: float = MAX_OLD_DROP) -> Decision:
    """검증된 두 manifest를 비교한다. 파일 검증과 활성 전환은 promote가 수행한다."""
    if not _bounded(min_new_recall, 0, 1) or not _bounded(max_old_drop, 0, 1):
        raise ValueError("재현율 하한과 정확도 하락 허용치는 0~1이어야 합니다.")
    kinds = candidate["eval_kind"]
    if candidate["backbone"] != active["backbone"]:
        return Decision(False, ("백본이 활성 백본과 다릅니다.",), kinds)

    reasons = []
    if (candidate.get("base_version") != active["model_version"]
            or candidate.get("base_onnx_sha256") != active["onnx_sha256"]):
        reasons.append("후보를 평가한 기준 모델이 활성 버전과 다릅니다.")
    active_classes, candidate_classes = set(active["classes"]), set(candidate["classes"])
    new_classes = candidate_classes - active_classes
    if not active_classes < candidate_classes:
        reasons.append("후보는 기존 클래스 전체를 유지하고 새 클래스를 추가해야 합니다.")
    if set(candidate["new_labels"]) != new_classes:
        reasons.append("manifest 신상품 목록이 후보에 추가된 클래스와 다릅니다.")
    if not active["sample_assignments"].items() <= candidate["sample_assignments"].items():
        reasons.append("후보가 활성 버전의 표본별 학습·평가 배정을 유지하지 않았습니다.")
    if ("trt" in candidate) != ("trt" in active):
        reasons.append("후보의 실행 형식이 활성 버전과 다릅니다.")

    before, after = candidate.get("base_metrics"), _metrics(candidate)
    if not isinstance(before, dict):
        return Decision(False, (*reasons, "후보 평가 집합에서 잰 기준 모델 지표가 없습니다."), kinds)
    if not _equivalent(after):
        reasons.append("PyTorch와 ONNX의 수치 동등성 기준을 충족하지 않습니다.")
    new_before, new_after = before.get("new_recall"), after.get("new_recall")
    if not _bounded(new_after, min_new_recall, 1):
        reasons.append(f"신상품 재현율이 하한({min_new_recall:.1%})을 충족하지 않습니다.")
    elif not _bounded(new_before, 0, 1) or new_after <= new_before:
        reasons.append("신상품 재현율이 활성 버전보다 향상되지 않았습니다.")

    old_before, old_after = before.get("old_accuracy"), after.get("old_accuracy")
    if (not _bounded(old_before, 0, 1) or not _bounded(old_after, 0, 1)
            or old_before - old_after > max_old_drop + 1e-12):
        reasons.append(f"기존 상품 정확도 하락 허용치({100 * max_old_drop:.2f}%p)를 충족하지 않습니다.")

    for field, classes in (("old_by_class", active_classes), ("new_by_class", new_classes)):
        prior = _class_scores(before, field, classes)
        current = _class_scores(after, field, classes)
        if prior is None or current is None:
            reasons.append(f"{field}의 상품별 평가 지표가 잘못됐습니다.")
            continue
        for label in sorted(classes):
            total = current[label]["total"]
            if (prior[label]["total"] != total or (kinds.get(label) == "none") != (total == 0)
                    or (field == "new_by_class" and total == 0)):
                reasons.append(f"{label}: 기준·후보의 평가 표본 수 또는 평가 방식이 잘못됐습니다.")
                continue
            if (field == "old_by_class" and total
                    and prior[label]["recall"] >= MIN_OLD_CLASS_RECALL > current[label]["recall"]):
                reasons.append(f"{label}: 기존 상품 재현율이 {MIN_OLD_CLASS_RECALL:.0%} 아래로 떨어졌습니다 "
                               f"({prior[label]['recall']:.1%} → {current[label]['recall']:.1%}).")
    return Decision(not reasons, tuple(reasons), kinds)


def _atomic_text(path: Path, content: str) -> None:
    file = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_active(root: Path) -> dict:
    try:
        return _json(root / "active.json")
    except FileNotFoundError:
        return {}


def active_version(root: Path) -> str | None:
    """독자는 잠금 없이 한 번 읽어 활성 버전의 경로를 고정할 수 있다."""
    return _read_active(root).get("version")


def _record(root: Path, event: dict, *, recover: bool = False) -> None:
    path = root / "history.jsonl"
    try:
        history = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        history = ""
    line = json.dumps(event, ensure_ascii=False) + "\n"
    if not recover or line not in history.splitlines(keepends=True):
        _atomic_text(path, history + line)


@contextmanager
def _locked(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".deploy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = _read_active(root)
        if "event" in state:
            # 앞선 전환 직후 프로세스가 종료됐다면 포인터를 기준으로 이력을 복구한다.
            _record(root, state["event"], recover=True)
        yield state


def _event(action: str, before: str | None, after: str | None, **details) -> dict:
    return {"time": datetime.now(timezone.utc).isoformat(), "action": action,
            "from": before, "to": after, **details}


def _reject(root: Path, action: str, state: dict, *reasons: str,
            eval_kind: dict[str, str] | None = None) -> Decision:
    version = state.get("version")
    kinds = eval_kind or {}
    _record(root, _event(action, version, version, accepted=False, reasons=reasons, eval_kind=kinds))
    return Decision(False, reasons, kinds)


def _activate(root: Path, action: str, state: dict, manifest: dict) -> Decision:
    before, after = state.get("version"), manifest["model_version"]
    kinds = manifest["eval_kind"]
    event = _event(action, before, after, accepted=True, eval_kind=kinds)
    pointer = {"version": after, "previous": before, "backbone": manifest["backbone"], "event": event}
    _atomic_text(root / "active.json", json.dumps(pointer, ensure_ascii=False) + "\n")
    _record(root, event)
    return Decision(True, eval_kind=kinds)


def _store(root: Path, bundle: Path, manifest: dict) -> None:
    versions = root / "versions"
    versions.mkdir(exist_ok=True)
    target = versions / manifest["model_version"]
    if target.exists():
        if validate_bundle(target, manifest["backbone"]) != manifest:
            raise ValueError("같은 버전 이름에 다른 내용이 이미 보관돼 있습니다.")
        return
    with TemporaryDirectory(dir=versions, prefix=".stage-") as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        files = ["manifest.json", ONNX_FILENAME, APPEARANCE_FILENAME]
        if "probe_sha256" in manifest:
            files.append(PROBE_FILENAME)
        if "trt" in manifest:
            files.append(ENGINE_FILENAME)
        for name in files:
            shutil.copyfile(bundle / name, staged / name)
        if validate_bundle(staged, manifest["backbone"]) != manifest:
            raise ValueError("복사 중 후보 manifest가 변경됐습니다.")
        staged.rename(target)


def initialize(root: Path, bundle: Path) -> Decision:
    """비어 있는 배포 루트에 동등성을 확인한 기준 모델을 한 번 등록한다."""
    with _locked(root) as state:
        if state:
            return _reject(root, "initialize", state, "이미 활성 버전이 있습니다.")
        try:
            manifest = validate_bundle(bundle)
            if manifest["new_labels"]:
                raise ValueError("신상품을 추가한 후보는 기준 모델로 등록할 수 없습니다.")
            if not _equivalent(_metrics(manifest)):
                raise ValueError("기준 모델의 수치 동등성 기준을 충족하지 않습니다.")
            _store(root, bundle, manifest)
        except (OSError, ValueError) as exc:
            return _reject(root, "initialize", state, str(exc))
        return _activate(root, "initialize", state, manifest)


def _archived(root: Path, state: dict, version: str) -> dict:
    manifest = validate_bundle(root / "versions" / version, state["backbone"])
    if manifest["model_version"] != version:
        raise ValueError("보관 경로와 manifest 버전이 다릅니다.")
    return manifest


def promote(root: Path, bundle: Path, *, min_new_recall: float = MIN_NEW_RECALL,
            max_old_drop: float = MAX_OLD_DROP) -> Decision:
    """현재 버전을 기준으로 검증하고 완전히 보관된 버전만 활성화한다."""
    with _locked(root) as state:
        if not state:
            return _reject(root, "promote", state, "기준 모델을 먼저 등록해야 합니다.")
        kinds = {}
        try:
            manifest = validate_bundle(bundle, state["backbone"])
            kinds = manifest["eval_kind"]
            active = _archived(root, state, state["version"])
            decision = check_promotion_gate(manifest, active, min_new_recall=min_new_recall,
                                            max_old_drop=max_old_drop)
            if not decision.accepted:
                return _reject(root, "promote", state, *decision.reasons, eval_kind=kinds)
            _store(root, bundle, manifest)
        except (OSError, ValueError) as exc:
            return _reject(root, "promote", state, str(exc), eval_kind=kinds)
        return _activate(root, "promote", state, manifest)


def rollback(root: Path) -> Decision:
    """직전에 활성화됐던 보관 버전의 무결성을 확인하고 다시 활성화한다."""
    with _locked(root) as state:
        if state.get("previous") is None:
            return _reject(root, "rollback", state, "되돌릴 직전 활성 버전이 없습니다.")
        try:
            manifest = _archived(root, state, state["previous"])
        except (OSError, ValueError) as exc:
            return _reject(root, "rollback", state, str(exc))
        return _activate(root, "rollback", state, manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="배포 루트")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("initialize", help="기준 모델 등록").add_argument("bundle", type=Path)
    promotion = commands.add_parser("promote", help="후보 판정 및 활성화")
    promotion.add_argument("bundle", type=Path)
    promotion.add_argument("--min-new-recall", type=float, default=MIN_NEW_RECALL)
    promotion.add_argument("--max-old-drop", type=float, default=MAX_OLD_DROP)
    commands.add_parser("rollback", help="직전 활성 버전 복구")
    args = parser.parse_args()
    if args.action == "initialize":
        decision = initialize(args.root, args.bundle)
    elif args.action == "promote":
        decision = promote(args.root, args.bundle, min_new_recall=args.min_new_recall, max_old_drop=args.max_old_drop)
    else:
        decision = rollback(args.root)
    print(json.dumps(asdict(decision), ensure_ascii=False))
    return 0 if decision.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
