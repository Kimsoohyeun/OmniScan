"""저장된 턴테이블 임베딩으로 축 2 분류 헤드를 학습하고 ONNX 묶음을 만든다."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .dataset import DEFAULT_ROOT, Trial, load_dataset, trial_groups
from .deploy import (APPEARANCE_FILENAME, INPUT_NAME, MAX_ABS_DIFF, ONNX_FILENAME, OUTPUT_NAME, PROBE_FILENAME,
                     SCHEMA_VERSION, sha256_file, validate_bundle)
from .eval_baseline import nominal_sizes
from .extractors import (BACKBONE_NAMES, DEFAULT_BACKBONE, Embeddings, create_extractor,
                         embed, get_extractor_class, load_cache, sample_metadata, save_cache)
from .harvest import is_harvest_trial, load_harvested_trials
from .unknown import AppearanceMatcher, calibrate


def _linear_head(torch, dim, num_classes):
    class LinearHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(dim, num_classes, device="cpu", dtype=torch.float32)
            torch.nn.init.zeros_(self.linear.weight)
            torch.nn.init.zeros_(self.linear.bias)

        def forward(self, features):
            norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
            return self.linear(features / norm)

    return LinearHead()


def _fit(torch, head, vectors, labels, classes, seed):
    order = np.random.default_rng(seed).permutation(len(labels))
    targets = torch.tensor([classes.index(label) for label in labels[order]], dtype=torch.long)
    # 촬영 건수가 적은 상품도 같은 총 가중치로 학습한다.
    counts = torch.bincount(targets, minlength=len(classes))
    inputs = torch.from_numpy(vectors[order])
    class_weights = counts.float().reciprocal()
    optimizer = torch.optim.Adam(head.parameters(), lr=0.03, weight_decay=1e-4)
    for _ in range(200):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(inputs), targets, weight=class_weights)
        loss.backward()
        optimizer.step()
    return head.eval()


def _score(labels, predictions, old, new) -> dict:
    correct = labels == predictions
    old_views = np.isin(labels, old)
    new_views = np.isin(labels, new)
    def by_class(classes):
        results = {}
        for label in classes:
            views = labels == label
            matched, total = int(correct[views].sum()), int(views.sum())
            results[label] = {"correct": matched, "total": total, "recall": matched / total if total else None}
        return results

    new_by_class = by_class(new)
    return {
        "old_accuracy": float(correct[old_views].mean()),
        "old_correct": int(correct[old_views].sum()),
        "old_views": int(old_views.sum()),
        "old_by_class": by_class(old),
        "new_accuracy": float(correct[new_views].mean()) if new else None,
        "new_recall": float(np.mean([result["recall"] for result in new_by_class.values()])) if new else None,
        "new_by_class": new_by_class,
    }


def _onnx_logits(model: bytes | str, inputs: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    (logits,) = session.run([OUTPUT_NAME], {INPUT_NAME: inputs})
    return logits


def _export(torch, head, directory, inputs, logits, labels, manifest, appearance, *, probe):
    import onnx

    start = perf_counter()
    directory.mkdir()
    path = directory / ONNX_FILENAME
    torch.onnx.export(
        head, torch.from_numpy(inputs[:1]), str(path), dynamo=False,
        input_names=[INPUT_NAME], output_names=[OUTPUT_NAME], opset_version=manifest["opset"],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
    )
    onnx.checker.check_model(str(path))
    actual = _onnx_logits(str(path), inputs)
    if actual.shape != logits.shape or not np.isfinite(actual).all() or not np.isfinite(logits).all():
        raise ValueError(f"{directory.name}: 로짓 차원 또는 유한값 검사에 실패했습니다.")
    diff = float(np.abs(actual - logits).max())
    top1 = float(np.mean(actual.argmax(axis=1) == logits.argmax(axis=1)))
    if diff > MAX_ABS_DIFF or top1 != 1:
        raise ValueError(f"{directory.name}: 수치 동등성 실패 (최대 절대 오차 {diff}, top-1 {top1}).")
    if probe:
        indices = sorted(index for label in sorted(set(labels))
                         for index in np.flatnonzero(labels == label)[:2])
        path_probe = directory / PROBE_FILENAME
        np.savez_compressed(path_probe, features=inputs[indices], logits=logits[indices])
        manifest["probe_sha256"] = sha256_file(path_probe)

    path_appearance = directory / APPEARANCE_FILENAME
    np.savez_compressed(path_appearance, **appearance)
    manifest["appearance_reject"]["sha256"] = sha256_file(path_appearance)
    manifest["onnx_sha256"] = sha256_file(path)
    metrics = manifest["metrics"]
    metrics.update(max_abs_diff=diff, top1_match=top1, equivalence_views=len(inputs),
                   export_verify_seconds=perf_counter() - start)
    metrics["train_export_verify_seconds"] = metrics["train_seconds"] + metrics["export_verify_seconds"]
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def _held_angles(trial: Trial) -> set[str]:
    """한 세션에서 90° 간격의 시점 세 장을 평가로 남긴다."""
    frequency = Counter(view.image_hash for view in trial.views)
    angles = {view.angle % 360: view.image_hash for view in trial.views if frequency[view.image_hash] == 1}
    for start in sorted(angles):
        held = [next((angles[angle] for angle in angles if math.isclose(angle, (start + offset) % 360)),
                     None) for offset in (0, 90, 180)]
        if None not in held and len(trial.views) > 3:
            return set(held)
    raise ValueError(f"{trial.label}: 한 세션 평가에는 90° 간격의 서로 다른 시점 3장과 학습 시점이 필요합니다.")


def _assign_samples(trials, inherited, new, seed, eval_fraction, *, usable_trials=None):
    if not 0 < eval_fraction < 1:
        raise ValueError("eval_fraction은 0보다 크고 1보다 작아야 합니다.")
    counts = Counter(trial.label for trial in trials)
    targets = {label: min(n - 1, max(1, math.floor(n * eval_fraction + 0.5))) for label, n in counts.items()}
    assignments = inherited.copy()
    groups = trial_groups(trials)
    available = {view.image_hash for trial in trials for view in trial.views}
    if not inherited.keys() <= available:
        raise ValueError("기준 모델에 기록된 학습·평가 표본이 빠졌습니다. 기존 촬영 자료를 함께 제공하세요.")

    train, evaluation = Counter(), Counter()
    pending = []
    for group in groups:
        hashes = {view.image_hash for trial in group for view in trial.views}
        sides = {inherited[key] for key in hashes if key in inherited}
        if not sides:
            pending.append(group)
            continue
        # 기존에 나뉜 세션은 평가 시점을 유지하고 새 시점은 학습에만 넣는다.
        side = "train" if "train" in sides else "eval"
        for key in hashes:
            assignments.setdefault(key, side)
        for trial in group:
            trial_sides = {assignments[view.image_hash] for view in trial.views}
            train[trial.label] += "train" in trial_sides
            evaluation[trial.label] += "eval" in trial_sides

    remaining = Counter(trial.label for group in pending for trial in group)
    # 상품이 추가돼도 관계없는 trial 사이의 평가 우선순위가 그대로 유지된다.
    pending.sort(key=lambda group: hashlib.sha256(
        json.dumps([seed, sorted(trial.trial_id for trial in group)]).encode()
    ).digest())
    for group in pending:
        members = Counter(trial.label for trial in group)
        remaining.subtract(members)
        preserves_training = all(train[label] + remaining[label] > 0 for label in members)
        improves_target = sum(
            abs(targets[label] - evaluation[label]) - abs(targets[label] - evaluation[label] - n)
            for label, n in members.items()
        ) > 0
        side = "eval" if preserves_training and improves_target else "train"
        (evaluation if side == "eval" else train).update(members)
        held = set()
        if len(group) == 1 and counts[group[0].label] == 1 and group[0].label in new:
            held = _held_angles(group[0])
        for trial in group:
            for view in trial.views:
                assignments[view.image_hash] = "eval" if view.image_hash in held else side

    return assignments, _eval_kinds(trials if usable_trials is None else usable_trials, groups, assignments)


def _eval_kinds(trials, groups, assignments):
    kinds = dict.fromkeys((trial.label for trial in trials), "none")
    usable = {trial.trial_id: trial for trial in trials}
    for group in groups:
        members = [usable[trial.trial_id] for trial in group if trial.trial_id in usable]
        has_train = any(assignments[view.image_hash] == "train" for trial in members for view in trial.views)
        for trial in members:
            if any(assignments[view.image_hash] == "eval" for view in trial.views):
                if has_train:
                    kinds[trial.label] = "within_session"
                elif kinds[trial.label] == "none":
                    kinds[trial.label] = "independent_trial"
    return kinds


def _labels(trials, base, new_labels):
    available = {trial.label for trial in trials}
    if base is None:
        if new_labels is not None:
            raise ValueError("--new-label은 --base와 함께 지정하세요.")
        return sorted(label for label in available if label.startswith("product:")), []
    old = base["classes"]
    unregistered = available - set(old)
    new = sorted(unregistered if new_labels is None else set(new_labels))
    if not new or not set(new) <= unregistered:
        raise ValueError("자료에 있는 미등록 상품을 하나 이상 지정하세요.")
    return old, new


def _base_parameters(model, inputs, dim, classes):
    import onnx

    # 현재 스키마의 학습기가 내보낸 L2 정규화 + Linear 형태를 이어 학습한다.
    graph = onnx.load_model_from_string(model).graph
    params = {item.name: onnx.numpy_helper.to_array(item) for item in graph.initializer}
    weight, bias = params.get("linear.weight"), params.get("linear.bias")
    if (weight is None or bias is None or weight.shape != (len(classes), dim)
            or bias.shape != (len(classes),) or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
        raise ValueError("기준 ONNX의 분류 헤드 가중치·바이어스 형식이 다릅니다.")
    logits = _onnx_logits(model, inputs)
    if logits.shape != (len(inputs), len(classes)) or not np.isfinite(logits).all():
        raise ValueError("기준 ONNX의 평가 로짓 차원 또는 유한값 검사에 실패했습니다.")
    return weight.copy(), bias.copy(), logits


def train_and_export(trials: tuple[Trial, ...], embeddings: Embeddings, output: Path, *,
                     base: Path | None = None, version: str | None = None,
                     new_labels: list[str] | None = None, seed: int = 42, eval_fraction: float = 0.25,
                     opset: int = 17, probe: bool = True, label_source: dict | None = None,
                     assignment_trials: tuple[Trial, ...] | None = None,
                     harvest_trials: tuple[Trial, ...] = ()) -> dict:
    """첫 기준 모델 또는 활성 묶음에서 이어 학습한 후보 하나를 발행한다.

    harvest_trials(수집 사진)는 분류 헤드 학습 표본에만 추가하며,
    평가 집합과 미등록 거부 기준값(5백분위) 계산에는 턴테이블 등록 사진만 사용한다.
    """
    import torch

    if output.exists():
        raise ValueError("출력 경로가 이미 있습니다. 새 경로를 지정하세요.")
    spec = asdict(embeddings.spec)
    parent = validate_bundle(base, spec) if base is not None else None
    if version is None:
        number = re.fullmatch(r"v([0-9]+)", parent["model_version"]) if parent else None
        if parent and number is None:
            raise ValueError("기준 버전 이름이 v<번호> 형식이 아닙니다. --version을 지정하세요.")
        version = f"v{int(number[1]) + 1}" if number else "v1"
    if parent and version == parent["model_version"]:
        raise ValueError("후보 버전 이름은 기준 버전과 달라야 합니다.")

    # trials 인자에 수집 사진이 직접 섞여 들어와도 턴테이블 등록 사진과 분리한다.
    turntable_trials = tuple(trial for trial in trials if not is_harvest_trial(trial))
    extra_harvest = tuple(trial for trial in trials if is_harvest_trial(trial)) + tuple(harvest_trials)

    old, new = _labels(turntable_trials, parent, new_labels)
    classes = old + new
    selected = tuple(trial for trial in turntable_trials if trial.label in classes)
    inherited = parent["sample_assignments"] if parent else {}
    assignment_pool = selected if assignment_trials is None else tuple(
        trial for trial in assignment_trials if trial.label in classes and not is_harvest_trial(trial)
    )
    assignments, kinds = _assign_samples(assignment_pool, inherited, new, seed, eval_fraction,
                                         usable_trials=selected)

    # 수집 사진 중 현재 클래스에 속하고 기존 평가 집합과 픽셀이 겹치지 않는 표본만 학습에 더한다.
    eval_hashes = {h for h, side in assignments.items() if side == "eval"}
    selected_harvest = tuple(
        trial for trial in extra_harvest
        if trial.label in classes and not (trial.image_hashes & eval_hashes)
    )
    for trial in selected_harvest:
        for view in trial.views:
            assignments.setdefault(view.image_hash, "train")

    samples = sample_metadata(selected)
    harvest_samples = sample_metadata(selected_harvest)
    indices = {sample: index for index, sample in enumerate(embeddings.samples)}
    try:
        vectors = np.ascontiguousarray(embeddings.vectors[[indices[sample] for sample in samples]], dtype=np.float32)
        harvest_vectors = (
            np.ascontiguousarray(embeddings.vectors[[indices[sample] for sample in harvest_samples]], dtype=np.float32)
            if harvest_samples else np.empty((0, embeddings.spec.dim), dtype=np.float32)
        )
    except KeyError as exc:
        raise ValueError("임베딩에 현재 촬영 표본이 빠졌습니다.") from exc

    labels = np.asarray([sample.label for sample in samples], dtype=str)
    held = np.array([assignments[sample.image_hash] == "eval" for sample in samples], dtype=bool)
    turntable_train_x, eval_x = vectors[~held], vectors[held]
    turntable_train_y, eval_y = labels[~held], labels[held]
    if harvest_samples:
        harvest_y = np.asarray([sample.label for sample in harvest_samples], dtype=str)
        train_x = np.ascontiguousarray(np.concatenate([turntable_train_x, harvest_vectors]), dtype=np.float32)
        train_y = np.concatenate([turntable_train_y, harvest_y])
    else:
        train_x, train_y = turntable_train_x, turntable_train_y
    if not set(old) <= set(train_y) or not set(old).intersection(eval_y):
        raise ValueError("기존 상품마다 학습 표본이 필요하며, 평가 가능한 기존 상품이 있어야 합니다.")
    if not set(new) <= set(train_y).intersection(eval_y):
        raise ValueError("지정한 신상품마다 학습 및 평가 표본이 필요합니다.")

    manifest = {
        "schema_version": SCHEMA_VERSION, "backbone": spec, "model_version": version, "classes": classes,
        "new_labels": new, "eval_kind": kinds, "sample_assignments": assignments,
        "onnx_filename": ONNX_FILENAME, "opset": opset,
        "train_trials": sum(any(assignments[v.image_hash] == "train" for v in t.views) for t in selected) + len(selected_harvest),
        "eval_trials": sum(any(assignments[v.image_hash] == "eval" for v in t.views) for t in selected),
        "eval_set_sha256": hashlib.sha256(
            json.dumps([asdict(sample) for sample, keep in zip(samples, held) if keep], sort_keys=True).encode()
            + eval_x.tobytes()
        ).hexdigest(),
    }
    if selected_harvest:
        manifest["harvest_views"] = len(harvest_samples)
    manifest["label_source"] = label_source if label_source is not None else {"method": "background_difference"}

    start = perf_counter()
    head = _linear_head(torch, embeddings.spec.dim, len(classes))
    if parent:
        model = (base / ONNX_FILENAME).read_bytes()
        if hashlib.sha256(model).hexdigest() != parent["onnx_sha256"]:
            raise ValueError("읽는 동안 기준 ONNX의 SHA256이 변경됐습니다.")
        weight, bias, base_logits = _base_parameters(model, eval_x, embeddings.spec.dim, old)
        with torch.no_grad():
            head.linear.weight[:len(old)].copy_(torch.from_numpy(weight))
            head.linear.bias[:len(old)].copy_(torch.from_numpy(bias))
        before = _score(eval_y, np.asarray(old)[base_logits.argmax(axis=1)], old, new)
        manifest.update(base_version=parent["model_version"], base_onnx_sha256=parent["onnx_sha256"],
                        base_metrics=before)
    _fit(torch, head, train_x, train_y, classes, seed)
    train_seconds = perf_counter() - start
    with torch.no_grad():
        logits = head(torch.from_numpy(eval_x)).numpy()
    metrics = _score(eval_y, np.asarray(classes)[logits.argmax(axis=1)], old, new)
    metrics["train_seconds"] = train_seconds
    if parent:
        metrics["old_accuracy_delta_pp"] = 100 * (metrics["old_accuracy"] - before["old_accuracy"])
        metrics["new_recall_delta_pp"] = 100 * (metrics["new_recall"] - before["new_recall"])
    # 미등록 거부 기준값(5백분위)과 외관 참조는 턴테이블 등록 사진으로만 계산한다(수집 사진 제외).
    group_by_trial = {trial.trial_id: index for index, group in enumerate(trial_groups(assignment_pool))
                      for trial in group}
    train_groups = np.array([group_by_trial[sample.trial_id] for sample, is_eval in zip(samples, held, strict=True)
                             if not is_eval])
    class_ids = np.array([classes.index(label) for label in turntable_train_y])
    threshold, n = calibrate(turntable_train_x, class_ids, train_groups)
    sizes = nominal_sizes()
    dimensions = np.array([sizes.get(label, (np.nan,) * 3) for label in classes])
    appearance = {"features": turntable_train_x, "class_ids": class_ids, "sizes_mm": dimensions}
    matcher = AppearanceMatcher(turntable_train_x, class_ids, classes, dimensions, threshold)
    decisions = matcher.predict(eval_x)
    rejected = sum(decision.label is None for decision in decisions)
    metrics["appearance_false_reject"] = {"rejected": rejected, "total": len(decisions),
                                            "rate": rejected / len(decisions)}
    manifest["appearance_reject"] = {"threshold": threshold, "calibration_views": n}
    manifest["metrics"] = metrics

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".head-train-") as temp:
        staged = Path(temp) / "bundle"
        _export(torch, head, staged, eval_x, logits, eval_y, manifest, appearance, probe=probe)
        validate_bundle(staged)
        staged.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--labels", type=Path,
                        help="권장 라벨 묶음 (vision.primary_labels 출력). 생략하면 기존 배경 차이 마스크 사용")
    parser.add_argument("--harvest", type=Path,
                        help="바코드 정답 수집 폴더 (vision.harvest 출력). 분류 헤드 학습에만 추가하고 기준값 보정에는 섞지 않음")
    parser.add_argument("--base", type=Path, help="활성 모델 묶음 경로. 생략하면 기존 product: 상품으로 기준 모델 학습")
    parser.add_argument("--version", help="기본은 v1 또는 기준 버전의 다음 번호. 되돌린 뒤 이름이 겹치면 별도 지정")
    parser.add_argument("--backbone", choices=BACKBONE_NAMES, help="생략하면 기준 모델의 백본 또는 기본 백본 사용")
    parser.add_argument("--cache", type=Path, help="선택한 백본의 NPZ 경로. 누락된 표본의 임베딩을 추가")
    parser.add_argument("--output", type=Path, required=True, help="학습한 모델 묶음을 만들 새 경로")
    parser.add_argument("--new-label", action="append", help="추가할 라벨. 생략하면 미등록 상품 전부, 반복 지정 가능")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-fraction", type=float, default=0.25)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-probe", action="store_true", help="TensorRT 검증용 참조 파일 생략")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads는 1 이상이어야 합니다.")

    import torch

    torch.set_num_threads(args.threads)
    try:
        dataset = load_dataset(args.root, labels=args.labels)
        trials = dataset.trials
        harvest_trials = load_harvested_trials(args.harvest) if args.harvest else ()
        parent = validate_bundle(args.base) if args.base else None
        backbone = args.backbone or (parent["backbone"]["name"] if parent else DEFAULT_BACKBONE)
        old, new = _labels(trials, parent, args.new_label)
        classes = old + new
        selected = tuple(trial for trial in trials if trial.label in classes)
        harvest_selected = tuple(trial for trial in harvest_trials if trial.label in classes)
        embed_targets = selected + harvest_selected
        if args.cache and args.cache.is_file():
            embeddings = load_cache(args.cache, get_extractor_class(backbone))
            cached = set(embeddings.samples)
            missing = []
            for trial in embed_targets:
                views = tuple(view for view, sample in zip(trial.views, sample_metadata((trial,)))
                              if sample not in cached)
                if views:
                    missing.append(replace(trial, views=views))
            if missing:
                extra = embed(tuple(missing), create_extractor(backbone))
                embeddings = Embeddings(embeddings.spec, embeddings.samples + extra.samples,
                                        np.concatenate((embeddings.vectors, extra.vectors)))
                save_cache(args.cache, embeddings)
        else:
            embeddings = embed(embed_targets, create_extractor(backbone))
            if args.cache:
                save_cache(args.cache, embeddings)
        manifest = train_and_export(
            trials, embeddings, args.output, base=args.base, version=args.version, new_labels=args.new_label,
            seed=args.seed, eval_fraction=args.eval_fraction, opset=args.opset, probe=not args.no_probe,
            label_source=dataset.label_source, assignment_trials=dataset.assignment_trials,
            harvest_trials=harvest_selected,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
