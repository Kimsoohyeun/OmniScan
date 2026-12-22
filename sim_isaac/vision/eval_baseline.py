"""저장된 턴테이블 촬영의 오프라인 Gallery 기준선.

레포 루트에서 python -m sim_isaac.vision.eval_baseline --cache <경로> 로 실행한다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..box_model import ean13
from ..cell_logic import SIZE_TOL, Gallery
from ..config import load_config
from .dataset import DEFAULT_ROOT, TrialSplit, load_dataset, split_trials
from .extractors import (BACKBONE_NAMES, DEFAULT_BACKBONE, Embeddings, create_extractor,
                         embed, embed_grayscale, get_extractor_class, load_cache, sample_metadata, save_cache)


def nominal_sizes() -> dict[str, tuple[float, ...]]:
    """과거 관측의 실측값이 없어 일렬 배치 설정의 상품 규격을 참조한다."""
    config = load_config("workcell_line.yaml")
    sizes = {}
    for product, spec in config["products"].items():
        label = f"product:{product}" if spec["db"] else f"code:{ean13(product)[0]}"
        sizes[label] = tuple(config["box_types"][spec["type"]])
    return sizes


def _distribution(values: np.ndarray) -> dict:
    if not values.size:
        return {"pairs": 0, "min": None, "median": None, "max": None}
    return {"pairs": int(values.size), "min": float(values.min()),
            "median": float(np.median(values)), "max": float(values.max())}


@dataclass(frozen=True)
class GalleryEvaluation:
    report: dict
    same: np.ndarray
    different: np.ndarray
    correct_without_size: np.ndarray
    correct_with_size: np.ndarray
    best_correct_similarity: np.ndarray


def evaluate_gallery(split: TrialSplit, embeddings: Embeddings,
                     sizes: dict[str, tuple[float, ...]]) -> GalleryEvaluation:
    """학습 trial의 전체 시점을 등록하고 평가 trial의 시점별 top-1을 잰다."""
    if embeddings.samples != sample_metadata(split.train + split.evaluation):
        raise ValueError("임베딩 메타데이터와 학습·평가 표본이 일치하지 않습니다.")
    if not split.train or not split.evaluation:
        raise ValueError("평가하려면 학습·평가에 배정 가능한 trial이 모두 필요합니다.")

    train_count = sum(len(t.views) for t in split.train)
    train_vectors, eval_vectors = np.split(embeddings.vectors, [train_count])
    train_labels = np.array([row.label for row in embeddings.samples[:train_count]])
    eval_labels = np.array([row.label for row in embeddings.samples[train_count:]])
    class_ids = {label: index for index, label in enumerate(sorted(set(train_labels)))}
    gallery = Gallery()
    for vector, label in zip(train_vectors, train_labels, strict=True):
        gallery.add(vector, class_ids[label], sizes.get(label))

    def top1(use_size):
        correct = []
        no_candidate = 0
        for vector, label in zip(eval_vectors, eval_labels, strict=True):
            found, _ = gallery.nearest(vector, sizes.get(label) if use_size else None)
            correct.append(found is not None and found == class_ids.get(label))
            no_candidate += found is None
        count = sum(correct)
        return ({"correct": count, "total": len(eval_labels),
                 "accuracy": count / len(eval_labels), "no_candidate": no_candidate},
                np.asarray(correct))

    cosine = (eval_vectors / np.linalg.norm(eval_vectors, axis=1, keepdims=True)) @ np.stack(gallery.features).T
    cosine = np.clip(cosine, -1, 1)
    same = eval_labels[:, None] == train_labels[None, :]
    without_size, correct_without_size = top1(False)
    with_size, correct_with_size = top1(True)
    same_values, different_values = cosine[same], cosine[~same]
    best_correct = np.max(cosine, axis=1, where=same, initial=-np.inf)
    report = {
        "train_views": train_count,
        "eval_views": len(eval_labels),
        "size_tolerance_mm": SIZE_TOL,
        "missing_nominal_sizes": sorted((set(train_labels) | set(eval_labels)) - sizes.keys()),
        "top1_without_size": without_size,
        "top1_with_size": with_size,
        "cosine_same_class": _distribution(same_values),
        "cosine_different_class": _distribution(different_values),
    }
    return GalleryEvaluation(report, same_values, different_values, correct_without_size,
                             correct_with_size, best_correct)


def evaluate(split: TrialSplit, embeddings: Embeddings, sizes: dict[str, tuple[float, ...]]) -> dict:
    return evaluate_gallery(split, embeddings, sizes).report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="촬영이 저장된 out 루트")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-fraction", type=float, default=0.25)
    parser.add_argument("--backbone", choices=BACKBONE_NAMES, default=DEFAULT_BACKBONE)
    parser.add_argument("--cache", type=Path, help="특징 캐시 경로. 기존 파일이 없으면 생성")
    parser.add_argument("--query-grayscale", action="store_true",
                        help="컬러로 등록하고 평가(질의) 영상만 흑백으로 바꿔 재현한다")
    parser.add_argument("--threads", type=int, default=4, help="CPU 추론 스레드 수")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads는 1 이상이어야 합니다.")

    cv2.setNumThreads(args.threads)
    dataset = load_dataset(args.root)
    split = split_trials(dataset, seed=args.seed, eval_fraction=args.eval_fraction)
    trials = split.train + split.evaluation
    if not split.train or not split.evaluation:
        parser.error("평가하려면 학습·평가에 배정 가능한 trial이 모두 필요합니다.")
    if args.query_grayscale:
        import torch

        torch.set_num_threads(args.threads)
        extractor = create_extractor(args.backbone)
        if args.cache and args.cache.is_file():
            cached = load_cache(args.cache, get_extractor_class(args.backbone))
            index = {sample: i for i, sample in enumerate(cached.samples)}
            train_samples = sample_metadata(split.train)
            train_vectors = cached.vectors[[index[s] for s in train_samples]]
            train_embeddings = Embeddings(cached.spec, train_samples, train_vectors)
        else:
            train_embeddings = embed(split.train, extractor)
        eval_embeddings = embed_grayscale(split.evaluation, extractor)
        embeddings = Embeddings(
            train_embeddings.spec,
            train_embeddings.samples + eval_embeddings.samples,
            np.concatenate([train_embeddings.vectors, eval_embeddings.vectors]),
        )
    elif args.cache and args.cache.is_file():
        embeddings = load_cache(args.cache, get_extractor_class(args.backbone))
    else:
        import torch

        torch.set_num_threads(args.threads)
        extractor = create_extractor(args.backbone)
        embeddings = embed(trials, extractor)
        if args.cache:
            save_cache(args.cache, embeddings)

    mapped = [t for t in dataset.trials if t.wrist is not None]
    report = {
        "seed": args.seed,
        "eval_fraction": args.eval_fraction,
        "scanned_trials": dataset.scanned,
        "excluded_trials": dataset.excluded,
        "unusable_views": dataset.unusable_views,
        "trials_before_dedup": len(trials) + dataset.duplicates,
        "duplicate_trials": dataset.duplicates,
        "identical_content_duplicates": dataset.identical_content_duplicates,
        "unique_trials": len(trials),
        "class_trials": dataset.class_counts,
        "train_class_trials": dict(sorted(Counter(t.label for t in split.train).items())),
        "eval_class_trials": dict(sorted(Counter(t.label for t in split.evaluation).items())),
        "train_only_classes": split.train_only_classes,
        "mask_labelers": dict(sorted(Counter(t.mask_kind for t in trials).items())),
        "train_trials": len(split.train),
        "eval_trials": len(split.evaluation),
        "trial_id_overlap": len({t.trial_id for t in split.train} & {t.trial_id for t in split.evaluation}),
        "rgb_hash_overlap": len(frozenset().union(*(t.image_hashes for t in split.train))
                                & frozenset().union(*(t.image_hashes for t in split.evaluation))),
        "wrist_mapped_trials": len(mapped),
        "wrist_unmapped_trials": len(trials) - len(mapped),
        "wrist_jpg_trials": sum(any(p.suffix == ".jpg" for p in t.wrist) for t in mapped),
        "wrist_flat_trials": sum(any(p.name.endswith("_flat.png") for p in t.wrist) for t in mapped),
        "backbone": {"name": embeddings.spec.name, "hash": embeddings.spec.spec_hash,
                     "dim": embeddings.spec.dim},
        "query_grayscale": bool(args.query_grayscale),
        **evaluate(split, embeddings, nominal_sizes()),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
