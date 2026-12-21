"""저장된 턴테이블 임베딩으로 축 2 분류 헤드를 학습하고 ONNX 묶음을 만든다."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .dataset import DEFAULT_ROOT, TrialSplit, load_dataset, split_trials
from .deploy import (INPUT_NAME, MAX_ABS_DIFF, ONNX_FILENAME, OUTPUT_NAME, PROBE_FILENAME,
                     sha256_file)
from .extractors import (BACKBONE_NAMES, DEFAULT_BACKBONE, Embeddings, create_extractor,
                         embed, get_extractor_class, load_cache, sample_metadata, save_cache)


def _fit(torch, head, vectors, labels, classes, seed):
    included = np.isin(labels, classes)
    order = np.random.default_rng(seed).permutation(np.flatnonzero(included))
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
    per_class = {}
    for label in new:
        views = labels == label
        matched, total = int(correct[views].sum()), int(views.sum())
        per_class[label] = {"correct": matched, "total": total, "recall": matched / total}
    return {
        "old_accuracy": float(correct[old_views].mean()),
        "old_correct": int(correct[old_views].sum()),
        "old_views": int(old_views.sum()),
        "new_accuracy": float(correct[new_views].mean()),
        "new_recall": float(np.mean([result["recall"] for result in per_class.values()])),
        "new_by_class": per_class,
    }


def _export(torch, head, directory, inputs, logits, labels, manifest, *, probe):
    import onnx
    import onnxruntime as ort

    start = perf_counter()
    directory.mkdir()
    path = directory / ONNX_FILENAME
    torch.onnx.export(
        head, torch.from_numpy(inputs[:1]), str(path), dynamo=False,
        input_names=[INPUT_NAME], output_names=[OUTPUT_NAME], opset_version=manifest["opset"],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    (actual,) = session.run([OUTPUT_NAME], {INPUT_NAME: inputs})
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

    manifest["onnx_sha256"] = sha256_file(path)
    metrics = manifest["metrics"]
    metrics.update(max_abs_diff=diff, top1_match=top1, equivalence_views=len(inputs),
                   export_verify_seconds=perf_counter() - start)
    metrics["train_export_verify_seconds"] = metrics["train_seconds"] + metrics["export_verify_seconds"]
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def train_and_export(split: TrialSplit, embeddings: Embeddings, output: Path, *,
                     new_labels: list[str] | None = None, seed: int = 42,
                     opset: int = 17, probe: bool = True) -> tuple[dict, dict]:
    """새 출력 경로에 v1과 v2를 함께 발행한다. 평가는 이미지별이며 분할은 trial별이다."""
    import torch

    if output.exists():
        raise ValueError("출력 경로가 이미 있습니다. 새 경로를 지정하세요.")
    if embeddings.samples != sample_metadata(split.train + split.evaluation):
        raise ValueError("임베딩 캐시 표본이 현재 학습·평가 trial 분할과 다릅니다.")
    n = sum(len(trial.views) for trial in split.train)
    train_x, eval_x = np.split(np.ascontiguousarray(embeddings.vectors, dtype=np.float32), [n])
    train_y, eval_y = np.split(np.array([sample.label for sample in embeddings.samples]), [n])
    old = sorted({label for label in train_y if label.startswith("product:")})
    available = {label for label in train_y if label.startswith("code:")}
    new = sorted(available if new_labels is None else set(new_labels))
    if not old or not set(old).intersection(eval_y):
        raise ValueError("등록 상품의 학습 및 평가 표본이 필요합니다.")
    if not new or not set(new) <= available.intersection(eval_y):
        raise ValueError("지정한 신상품마다 학습 및 평가 표본이 필요합니다.")

    class LinearHead(torch.nn.Module):
        def __init__(self, classes):
            super().__init__()
            self.linear = torch.nn.Linear(embeddings.spec.dim, len(classes), device="cpu", dtype=torch.float32)
            torch.nn.init.zeros_(self.linear.weight)
            torch.nn.init.zeros_(self.linear.bias)

        def forward(self, features):
            norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
            return self.linear(features / norm)

    common = {
        "schema_version": 1, "backbone": asdict(embeddings.spec),
        "onnx_filename": ONNX_FILENAME, "opset": opset, "eval_trials": len(split.evaluation),
        "eval_set_sha256": hashlib.sha256(
            json.dumps([asdict(sample) for sample in embeddings.samples[n:]], sort_keys=True).encode()
            + eval_x.tobytes()
        ).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".head-train-") as temp:
        pair = Path(temp) / "models"
        pair.mkdir()

        def run(version, classes, head, start, **extra):
            _fit(torch, head, train_x, train_y, classes, seed)
            train_seconds = perf_counter() - start
            with torch.no_grad():
                logits = head(torch.from_numpy(eval_x)).numpy()
            metrics = _score(eval_y, np.asarray(classes)[logits.argmax(axis=1)], old, new)
            metrics["train_seconds"] = train_seconds
            if version == "v2":
                metrics["old_accuracy_delta_pp"] = 100 * (metrics["old_accuracy"] - before["metrics"]["old_accuracy"])
                metrics["new_recall_delta_pp"] = 100 * (metrics["new_recall"] - before["metrics"]["new_recall"])
            manifest = {**common, **extra, "model_version": version, "classes": classes,
                        "train_trials": sum(trial.label in classes for trial in split.train), "metrics": metrics}
            return _export(torch, head, pair / version, eval_x, logits, eval_y, manifest, probe=probe)

        start = perf_counter()
        baseline = LinearHead(old)
        before = run("v1", old, baseline, start)
        start = perf_counter()
        candidate = LinearHead(old + new)
        with torch.no_grad():
            candidate.linear.weight[:len(old)].copy_(baseline.linear.weight)
            candidate.linear.bias[:len(old)].copy_(baseline.linear.bias)
        after = run("v2", old + new, candidate, start, base_version=before["model_version"],
                    base_onnx_sha256=before["onnx_sha256"])
        pair.rename(output)
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--backbone", choices=BACKBONE_NAMES, default=DEFAULT_BACKBONE)
    parser.add_argument("--cache", type=Path, help="선택한 백본의 NPZ 경로. 파일이 없으면 생성")
    parser.add_argument("--output", type=Path, required=True, help="v1·v2 묶음을 만들 새 경로")
    parser.add_argument("--new-label", action="append", help="추가할 code: 라벨. 생략하면 전부, 반복 지정 가능")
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
        split = split_trials(load_dataset(args.root), seed=args.seed, eval_fraction=args.eval_fraction)
        if args.cache and args.cache.is_file():
            embeddings = load_cache(args.cache, get_extractor_class(args.backbone))
        else:
            embeddings = embed(split.train + split.evaluation, create_extractor(args.backbone))
            if args.cache:
                save_cache(args.cache, embeddings)
        manifests = train_and_export(split, embeddings, args.output, new_labels=args.new_label,
                                     seed=args.seed, opset=args.opset, probe=not args.no_probe)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifests, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
