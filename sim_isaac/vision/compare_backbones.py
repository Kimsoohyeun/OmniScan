"""Stage 3 저장 자료의 백본 비교와 DINOv2-small 고정 224 ONNX 검증."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .dataset import DEFAULT_ROOT, TrialSplit, load_dataset, read_pixels, split_trials
from .eval_baseline import GalleryEvaluation, evaluate_gallery, nominal_sizes
from .extractors import (BACKBONE_NAMES, DEFAULT_BACKBONE, DinoV2SmallExtractor,
                         create_extractor, embed, get_extractor_class, load_cache, save_cache)
from .head_train import train_and_export


MIN_ONNX_COSINE = 0.9999
_SAMPLE_COUNT = 24
_WARMUP_COUNT = 12


def cosine_margins(same: np.ndarray, different: np.ndarray) -> dict:
    if not same.size or not different.size:
        raise ValueError("유사도 마진에는 같은 상품과 다른 상품 쌍이 모두 필요합니다.")
    return {
        "median_gap": float(np.median(same) - np.median(different)),
        "worst_margin": float(same.min() - different.max()),
    }


def trial_scores(split: TrialSplit, gallery: GalleryEvaluation) -> dict:
    """각 평가 시점과 동일 상품 등록 표본의 최고 유사도 중 trial별 최솟값을 쓴다."""
    scores = {}
    offset = 0
    for trial in split.evaluation:
        rows = slice(offset, offset + len(trial.views))
        best_correct = gallery.best_correct_similarity[rows]
        if not np.isfinite(best_correct).all():
            raise ValueError(f"정답 상품의 등록 표본이 없습니다. {trial.trial_id}")
        scores[trial.trial_id] = {
            "accuracy": float(gallery.correct_without_size[rows].mean()),
            "accuracy_with_size": float(gallery.correct_with_size[rows].mean()),
            "min_correct_similarity": float(best_correct.min()),
        }
        offset = rows.stop
    return scores


def pair_trials(baseline: dict, candidate: dict) -> dict:
    if baseline.keys() != candidate.keys():
        raise ValueError("짝 비교를 하려면 평가 trial ID가 일치해야 합니다.")
    totals = {}
    for metric in ("accuracy", "accuracy_with_size", "min_correct_similarity"):
        totals[metric] = {"wins": 0, "losses": 0, "ties": 0}
        for trial_id in baseline:
            difference = candidate[trial_id][metric] - baseline[trial_id][metric]
            if abs(difference) <= 1e-6:
                outcome = "ties"
            else:
                outcome = "wins" if difference > 0 else "losses"
            totals[metric][outcome] += 1
    return totals


def export_verify_dinov2(extractor: DinoV2SmallExtractor, path: Path,
                         pixels: list[tuple[np.ndarray, np.ndarray]], *, threads: int = 4) -> dict:
    """정규화된 [batch, 3, 224, 224]에서 L2 CLS [batch, 384]를 내보낸다."""
    import onnx
    import onnxruntime as ort

    torch = extractor.torch
    inputs = torch.stack([extractor.prepare(rgb, mask) for rgb, mask in pixels])
    model = deepcopy(extractor.model)
    embeddings = model.backbone.embeddings
    with torch.no_grad():
        # 원본 모델에서 16×16 패치의 위치 인코딩을 계산해 ONNX 입력 크기에 맞춰 고정한다.
        tokens = inputs.new_empty((1, 1 + 16 * 16, extractor.dim))
        positions = embeddings.interpolate_pos_encoding(tokens, 224, 224).detach()
        embeddings.register_buffer("positions_224", positions)

        def fixed_positions(_tokens, _height, _width):
            return embeddings.positions_224

        embeddings.interpolate_pos_encoding = fixed_positions
        torch.onnx.export(
            model, inputs[:1], str(path), dynamo=False, opset_version=17,
            input_names=["pixel_values"], output_names=["features"],
            dynamic_axes={"pixel_values": {0: "batch"}, "features": {0: "batch"}},
        )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if any(node.op_type == "Resize" for node in graph.graph.node):
        raise ValueError("고정 입력 ONNX에 위치 인코딩 보간 연산이 남았습니다.")

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_inputs()[0].shape != ["batch", 3, 224, 224]:
        raise ValueError("ONNX 입력 사양이 [batch, 3, 224, 224]와 다릅니다.")
    expected_parts, actual_parts = [], []
    for batch in inputs.split(4):
        with torch.no_grad():
            expected_parts.append(extractor.model(batch).numpy())
        (actual,) = session.run(["features"], {"pixel_values": batch.numpy()})
        actual_parts.append(actual)
    expected = np.concatenate(expected_parts).astype(np.float64)
    actual = np.concatenate(actual_parts).astype(np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("DINOv2 ONNX 출력 차원 또는 유한값 검사에 실패했습니다.")
    norms = np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
    if np.any(norms == 0):
        raise ValueError("DINOv2 출력에 영벡터가 있습니다.")
    cosine = np.clip(np.sum(actual * expected, axis=1) / norms, -1, 1)
    result = {"samples": len(inputs), "max_abs_diff": float(np.abs(actual - expected).max()),
              "min_cosine": float(cosine.min())}
    if result["min_cosine"] < MIN_ONNX_COSINE:
        raise ValueError(f"DINOv2 ONNX 특징 동등성 검사에 실패했습니다. {result}")
    return result


def _latency(extractor, pixels: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    for item in pixels[:_WARMUP_COUNT]:
        extractor.extract(*item)
    elapsed = []
    for item in pixels:
        start = perf_counter()
        extractor.extract(*item)
        elapsed.append((perf_counter() - start) * 1000)
    return {"p50_ms": float(np.median(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)),
            "warmup_images": min(_WARMUP_COUNT, len(pixels)), "images": len(pixels)}


def _plot(path: Path, font: Path, report: dict, galleries: dict[str, GalleryEvaluation]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12.4, 8.8), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1.25, 0.13])
    plots = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(2)]
    colors = ("#006d77", "#d45136")
    edges = np.linspace(-1, 1, 101)
    models = report["backbones"]
    for ax, (name, gallery) in zip(plots, galleries.items(), strict=True):
        for values, label, color in zip((gallery.same, gallery.different),
                                        ("같은 상품", "다른 상품"), colors, strict=True):
            counts, _ = np.histogram(values, bins=edges)
            ax.stairs(counts / len(values) * 100, edges, fill=True, alpha=0.45, color=color, label=label)
        ax.set(title=name, xlim=(-0.2, 1), xlabel="코사인 유사도", ylabel="쌍의 비율 (%)")
    plots[0].legend(frameon=False, loc="upper left")
    margins, latency = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    for ax, keys, scope, labels, fmt in (
        (margins, ("median_gap", "worst_margin"), "margins", ("중앙 간격", "최악 마진"), "+.2f"),
        (latency, ("p50_ms", "p95_ms"), "latency", ("중앙값", "p95"), ".1f"),
    ):
        for index, (key, label, color) in enumerate(zip(keys, labels, colors, strict=True)):
            values = [row[scope][key] for row in models.values()]
            bars = ax.barh(np.arange(len(models)) + (index - 0.5) * 0.34, values,
                           height=0.31, color=color, label=label)
            ax.bar_label(bars, labels=[format(value, fmt) for value in values], padding=3, fontsize=9)
        ax.set_yticks(range(len(models)), models)
        ax.invert_yaxis()
        ax.margins(x=0.20)
    margins.axvline(0, color="#333333", linewidth=0.8)
    margins.set_title("같은 상품과 다른 상품의 유사도 간격")
    latency.set_title("CPU 특징 추출 지연 (ms/장)")
    for ax in (margins, latency):
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=2)
    fig.suptitle("시뮬레이션 Stage 3 · 상품 외관 백본 비교", fontsize=19, fontweight="bold")
    footer = fig.add_subplot(grid[3, :])
    footer.axis("off")
    footer.text(0.5, 0.5, f'저장 시뮬레이션 이미지 · 학습 {report["train_views"]}장 / 평가 {report["eval_views"]}장'
                f' · CPU {report["threads"]}스레드, 웜업 후 전처리와 특징 추출 포함',
                ha="center", va="center", color="#333333")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True, help="ONNX 및 비교 JSON을 만들 새 경로")
    parser.add_argument("--cache-dir", type=Path, help="백본 이름별 NPZ 캐시 폴더")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-fraction", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--font", type=Path, help="비교 그림에 사용할 한글 폰트 파일")
    args = parser.parse_args()
    if args.threads < 1 or (args.figure and not args.font):
        parser.error("--threads는 1 이상, --figure 사용 시 --font가 필요합니다.")
    if args.output.exists():
        parser.error("출력 경로가 이미 있습니다. 새 경로를 지정하세요.")

    import torch

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    split = split_trials(load_dataset(args.root), seed=args.seed, eval_fraction=args.eval_fraction)
    trials = split.train + split.evaluation
    eval_views = [view for trial in split.evaluation for view in trial.views]
    if not split.train or len(eval_views) < 16:
        parser.error("학습 trial과 ONNX 검증에 사용할 평가 이미지 16장 이상이 필요합니다.")
    pixel_data = [read_pixels(view.image, view.mask) for view in eval_views]
    subset = np.linspace(0, len(pixel_data) - 1, min(_SAMPLE_COUNT, len(pixel_data)), dtype=int)
    sizes = nominal_sizes()
    args.output.mkdir(parents=True)
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": args.seed, "eval_fraction": args.eval_fraction, "device": "CPU", "threads": args.threads,
        "train_trials": len(split.train), "eval_trials": len(split.evaluation),
        "train_views": sum(len(trial.views) for trial in split.train), "eval_views": len(eval_views),
        "backbones": {},
    }
    galleries = {}
    for name in BACKBONE_NAMES:
        extractor = create_extractor(name)
        cache = args.cache_dir / f"{name}.npz" if args.cache_dir else None
        if cache and cache.is_file():
            features = load_cache(cache, get_extractor_class(name))
        else:
            features = embed(trials, extractor)
            if cache:
                save_cache(cache, features)
        gallery = evaluate_gallery(split, features, sizes)
        galleries[name] = gallery
        latency = _latency(extractor, pixel_data)
        models = args.output / name
        v1 = train_and_export(trials, features, models / "v1", seed=args.seed, eval_fraction=args.eval_fraction)
        v2 = train_and_export(trials, features, models / "v2", base=models / "v1",
                              seed=args.seed, eval_fraction=args.eval_fraction)
        scores = trial_scores(split, gallery)
        head = {"v1": v1["metrics"], "v2": v2["metrics"], "v1_on_v2_eval": v2["base_metrics"],
                "forgetting_pp": -v2["metrics"]["old_accuracy_delta_pp"]}
        row = {**gallery.report, "margins": cosine_margins(gallery.same, gallery.different),
               "latency": latency, "head": head, "trials": scores}
        if name != DEFAULT_BACKBONE:
            row["paired_vs_resnet18_hsv"] = pair_trials(report["backbones"][DEFAULT_BACKBONE]["trials"], scores)
        report["backbones"][name] = row
        if name == DinoV2SmallExtractor.name:
            report["dinov2_onnx"] = export_verify_dinov2(
                extractor, args.output / "dinov2_small.onnx", [pixel_data[i] for i in subset], threads=args.threads,
            )
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / "comparison.json").write_text(output + "\n", encoding="utf-8")
    if args.figure:
        _plot(args.figure, args.font, report, galleries)
    print(output)


if __name__ == "__main__":
    main()
