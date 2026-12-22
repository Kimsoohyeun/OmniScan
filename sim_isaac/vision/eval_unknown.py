"""저장한 턴테이블 촬영에서 미등록 상품 거부 규칙을 세션 단위로 비교한다."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations, product
import json
from pathlib import Path

import cv2
import numpy as np

from ..cell_logic import SIZE_TOL
from .dataset import DEFAULT_ROOT, load_dataset, split_trials, trial_groups
from .eval_baseline import nominal_sizes
from .extractors import (DinoV2SmallHsvExtractor, ResNet18HsvExtractor, embed, load_cache,
                         sample_metadata, save_cache)
from .head_train import _fit, _held_angles, _linear_head
from .unknown import AppearanceMatcher


SEEDS = range(42, 62)
CHUNKS = (1, 3, 12)


@dataclass
class Rows:
    labels: np.ndarray
    ids: np.ndarray
    angles: np.ndarray
    hashes: np.ndarray
    groups: np.ndarray
    features: np.ndarray
    sizes: np.ndarray


def samples_for(dataset, embeddings):
    """같은 이미지나 원본 촬영을 공유하는 세션에 같은 그룹 번호를 준다."""
    trials = dataset.trials
    samples = sample_metadata(trials)
    by_sample = dict(zip(embeddings.samples, embeddings.vectors, strict=True))
    features = np.stack([by_sample[s] for s in samples]).astype(np.float32)
    source = dataset.assignment_trials or trials
    groups = {t.trial_id: i for i, group in enumerate(trial_groups(source)) for t in group}
    sizes = nominal_sizes()
    return Rows(
        np.array([s.label for s in samples]), np.array([s.trial_id for s in samples]),
        np.array([s.angle for s in samples]), np.array([s.image_hash for s in samples]),
        np.array([groups[s.trial_id] for s in samples]),
        features / np.linalg.norm(features, axis=1, keepdims=True),
        np.array([sorted(sizes[s.label]) for s in samples]),
    )


def candidate_scores(cosines, references, queries, classes, labels, compatible, available=None):
    """클래스별 최고 코사인 점수를 계산한다. 가로축은 정렬된 클래스다."""
    scores = cosines[np.ix_(queries, references)]
    if compatible is not None:
        scores = np.where(compatible[np.ix_(queries, references)], scores, -np.inf)
    if available is not None:
        scores = np.where(available, scores, -np.inf)
    return np.column_stack([
        scores[:, labels[references] == label].max(axis=1, initial=-np.inf)
        for label in classes
    ])


def aggregates(values, query, rows, count):
    """각도 순서대로 묶어 상품별 중앙값을 구하고 동일 묶음의 모든 장에 적용한다."""
    if count == 1:
        return values
    result = np.empty_like(values)
    ids = rows.ids[query]
    for sid in np.unique(ids):
        indices = np.flatnonzero(ids == sid)
        indices = indices[np.argsort(rows.angles[query[indices]], kind="stable")]
        for start in range(0, len(indices), count):
            chunk = indices[start:start + count]
            result[chunk] = np.median(values[chunk], axis=0)
    return result


def winner(scores):
    top = scores.argmax(axis=1)
    return top, scores[np.arange(len(scores)), top]


def runner_up(scores, first):
    alternate = scores.copy()
    alternate[np.arange(len(scores)), first] = -np.inf
    # 호환 상품이 1개면 코사인 이론 최솟값과 비교한다.
    return np.maximum(-1, alternate.max(axis=1))


def head_confidence(logits, method):
    """제외된 클래스는 -inf, 호환 클래스가 없으면 신뢰도도 -inf."""
    first, best = winner(logits)
    safe = np.where(np.isfinite(best), best, 0)
    total = np.exp(logits - safe[:, None]).sum(axis=1)
    if method == "softmax":
        score = np.divide(1, total, out=np.full_like(best, -np.inf), where=total > 0)
    else:
        score = np.full_like(best, -np.inf)
        has_candidate = total > 0
        score[has_candidate] = best[has_candidate] + np.log(total[has_candidate])
    return first, score


def fit_head_jackknife(rows, train, query, classes):
    """보정 세션을 뺀 헤드를 각각 기존 학습기로 다시 적합한다."""
    import torch

    def scores(fit, target):
        available = np.isin(classes, rows.labels[fit])
        head = _linear_head(torch, rows.features.shape[1], int(available.sum()))
        _fit(torch, head, rows.features[fit], rows.labels[fit], classes[available].tolist(), 42)
        with torch.no_grad():
            logits = head(torch.from_numpy(rows.features[target])).numpy()
        result = np.full((len(target), len(classes)), -np.inf, dtype=np.float32)
        result[:, available] = logits
        return result

    loo = np.empty((len(train), len(classes)), dtype=np.float32)
    for group in np.unique(rows.groups[train]):
        held = rows.groups[train] == group
        if held.all():
            loo[held] = -np.inf
        else:
            loo[held] = scores(train[~held], train[held])
    return loo, scores(train, query)


def threshold(scores, tail=0.05):
    finite = scores[np.isfinite(scores)]
    if not len(finite):
        raise ValueError("자기 상품이 학습에 남아 있는 독립 보정 시점이 없습니다.")
    return float(np.quantile(finite, tail, method="higher"))


def rules(loo, scores, actual, *, family):
    """각 후보의 1위, 판정 여백 및 기준값을 반환한다."""
    index = np.arange(len(loo))
    correct = loo[index, actual]
    usable = np.isfinite(correct)
    if family == "head":
        for method in ("softmax", "energy"):
            _, calibration = head_confidence(loo, method)
            cut = threshold(calibration[usable])
            top, value = head_confidence(scores, method)
            yield method, top, value, value - cut, cut
        return
    top, value = winner(scores)
    if np.all(np.isneginf(loo)):
        raise ValueError("보정할 학습 특징이 없습니다.")
    cut = threshold(correct)
    yield "global", top, value, value - cut, cut
    cuts = np.array([
        threshold(correct[actual == j]) if np.any(usable & (actual == j)) else cut
        for j in range(loo.shape[1])
    ])
    yield "class", top, value, value - cuts[top], cuts.tolist()
    gap_cut = threshold((correct - runner_up(loo, actual))[usable], 0.025)
    sim_cut = threshold(correct, 0.025)
    margin = np.minimum(value - sim_cut, value - runner_up(scores, top) - gap_cut)
    yield "gap", top, value, margin, [sim_cut, gap_cut]


def split_for(dataset, registered, seed):
    subset = replace(dataset, trials=tuple(t for t in dataset.trials if t.label in registered),
                     assignment_trials=tuple(t for t in dataset.assignment_trials or dataset.trials
                                             if t.label in registered))
    return split_trials(subset, seed=seed)


def fold_inputs(rows, dataset, registered, seed):
    split = split_for(dataset, registered, seed)
    train = np.flatnonzero(np.isin(rows.ids, [t.trial_id for t in split.train]))
    query = np.flatnonzero(np.isin(rows.ids, [t.trial_id for t in split.evaluation]) |
                           ~np.isin(rows.labels, registered))
    if np.intersect1d(rows.groups[train], rows.groups[query]).size:
        raise ValueError("학습과 평가에 같은 촬영 그룹이 있습니다.")
    return train, query


def comparison_calibration(cosines, rows, train):
    """평가 전용. 같은 코사인 행렬에서 정상 점수와 상품 간 최고 점수를 구한다."""
    pair = cosines[np.ix_(train, train)]
    same = rows.labels[train, None] == rows.labels[train]
    independent = rows.groups[train, None] != rows.groups[train]
    normal = np.max(pair, axis=1, where=same & independent, initial=-np.inf)
    count = int(np.isfinite(normal).sum())
    q = threshold(normal) if count else None
    h = float(np.max(pair[~same])) if not same.all() else None
    midpoint = (q + h) / 2 if q is not None and h is not None and h < q else q
    return {"q": q, "h": h, "threshold": midpoint, "calibration_views": count}


def comparison_cuts(calibration):
    return {"fixed": 0.7, "global": calibration["q"], "midpoint": calibration["threshold"]}


def score_margin(scores, cutoff):
    return scores - cutoff if cutoff is not None else np.full_like(scores, -np.inf)


class Experiment:
    def __init__(self, rows, family):
        self.rows = rows
        self.family = family
        self.cosines = np.clip(rows.features @ rows.features.T, -1, 1) if family == "gallery" else None
        self.compatible = (np.abs(rows.sizes[:, None] - rows.sizes[None, :]) <= SIZE_TOL).all(axis=2)

    def fold(self, train, query, classes):
        rows = self.rows
        classes = np.asarray(classes)
        actual = np.searchsorted(classes, rows.labels[train])
        result = {}
        if self.family == "head":
            loo_logits, logits = fit_head_jackknife(rows, train, query, classes)
        else:
            independent = rows.groups[train, None] != rows.groups[train]
            midpoint = comparison_calibration(self.cosines, rows, train)["threshold"]
        for flag in (False, True):
            if self.family == "head":
                # 클래스마다 규격은 하나이며 보정 때도 같은 필터를 적용한다.
                keep = np.array([train[np.flatnonzero(actual == j)[0]] for j in range(len(classes))])
                loo = np.where(self.compatible[np.ix_(train, keep)], loo_logits, -np.inf) if flag else loo_logits
                score = np.where(self.compatible[np.ix_(query, keep)], logits, -np.inf) if flag else logits
            else:
                compatible = self.compatible if flag else None
                loo = candidate_scores(self.cosines, train, train, classes, rows.labels, compatible, independent)
                score = candidate_scores(self.cosines, train, query, classes, rows.labels, compatible)
            for count in CHUNKS:
                by_train = aggregates(loo, train, rows, count)
                by_query = aggregates(score, query, rows, count)
                for method, top, value, margin, cut in rules(by_train, by_query, actual, family=self.family):
                    result[flag, method, count] = (classes[top], value, margin, cut)
                if self.family == "gallery" and count == 1:
                    top, value = winner(by_query)
                    result[flag, "fixed", count] = (classes[top], value, value - 0.7, 0.7)
                    margin = score_margin(value, midpoint)
                    result[flag, "midpoint", count] = (classes[top], value, margin, midpoint)
        return result

    def compare(self, train, query):
        """한 장 코사인 비교. 크기 필터는 평가 점수에만 적용한다."""
        rows = self.rows
        if np.intersect1d(rows.groups[train], rows.groups[query]).size:
            raise ValueError("학습과 평가에 같은 촬영 그룹이 있습니다.")
        calibration = comparison_calibration(self.cosines, rows, train)
        pairs = self.cosines[np.ix_(query, train)]
        compatible = self.compatible[np.ix_(query, train)]
        for flag, scores in ((False, pairs), (True, np.where(compatible, pairs, -np.inf))):
            top, value = winner(scores)
            labels = rows.labels[train[top]]
            for rule, cutoff in comparison_cuts(calibration).items():
                yield flag, rule, calibration, (labels, value, score_margin(value, cutoff), cutoff)


def registration_combinations(experiment, dataset, seeds):
    """각 등록 상품 부분집합을 독립 분할하고 두 크기 모드의 장당 오류를 기록한다."""
    rows = experiment.rows
    labels = np.unique(rows.labels)
    for seed in seeds:
        for count in range(1, len(labels)):
            for classes in combinations(labels, count):
                train, query = fold_inputs(rows, dataset, classes, seed)
                known = np.isin(rows.labels[query], classes)
                by_class = {label: rows.labels[query] == label for label in classes}
                training = {label: train[rows.labels[train] == label] for label in classes}
                training_counts = {label: {"train_sessions": len(np.unique(rows.ids[indices])),
                                           "train_groups": len(np.unique(rows.groups[indices]))}
                                   for label, indices in training.items()}
                for flag, rule, calibration, (_, value, margin, cutoff) in experiment.compare(train, query):
                    accepted = margin >= 0
                    highest = float(value[~known].max())
                    yield {
                        "seed": seed, "registered": list(classes), "size": flag, "rule": rule,
                        "threshold": cutoff, "calibration": calibration,
                        "frr": int((known & ~accepted).sum()), "known": int(known.sum()),
                        "far": int((~known & accepted).sum()), "unknown": int((~known).sum()),
                        "margin": cutoff - highest if cutoff is not None and np.isfinite(highest) else None,
                        "by_class": {label: {"rejected": int((use & ~accepted).sum()),
                                             "evaluated": int(use.sum()), **training_counts[label]}
                                     for label, use in by_class.items()},
                    }


# 각 상품의 바코드 면이 위인 세션과 다른 면이 위인 세션.
POSE_SESSIONS = {
    "product:2": (
        ("flow_trial_02/stage3/pile4", "flow_trial_16/stage3/pile1"),
        ("flow_trial_05/stage3/pile4", "flow_trial_12/stage3/pile2",
         "flow_trial_17/stage3/pile3", "runs/full_nomovie_1/stage3/pile2"),
    ),
    "product:5": (
        ("flow_trial_04/stage3/pile1", "flow_trial_15/stage3/pile1"),
        ("flow_trial_04/stage3/pile2", "flow_trial_17/stage3/pile4", "flow_trial_18/stage3/pile2",
         "trials/code_caf5ac3/flow_trial_00/stage3/pile1", "trials/code_caf5ac3/flow_trial_07/stage3/pile1",
         "trials/code_caf5ac3/flow_trial_11/stage3/pile4", "trials/code_caf5ac3/flow_trial_13/stage3/pile1",
         "trials/code_caf5ac3/flow_trial_14/stage3/pile1"),
    ),
    "product:6": (
        ("flow_trial_00/stage3/pile2", "flow_trial_07/stage3/pile0"),
        ("flow_trial_11/stage3/pile1", "trials/code_caf5ac3/flow_trial_06/stage3/pile1"),
    ),
    "product:7": (
        ("flow_trial_06/stage3/pile2", "flow_trial_10/stage3/pile2",
         "flow_trial_10/stage3/pile5", "flow_trial_17/stage3/pile0"),
        ("flow_trial_02/stage3/pile3", "trials/code_caf5ac3/flow_trial_14/stage3/pile0"),
    ),
    "code:2000000000084": (
        ("flow_trial_11/stage3/pile0", "flow_trial_14/stage3/pile4"),
        ("flow_trial_09/stage3/pile3", "flow_trial_18/stage3/pile3"),
    ),
}


@dataclass
class PoseRegistration:
    sessions: tuple[str, ...]
    groups: frozenset[int]
    normal: np.ndarray
    scores: np.ndarray


def pose_choices(experiment, dataset):
    rows = experiment.rows
    trials = {t.trial_id: t for t in dataset.trials}
    filtered = np.where(experiment.compatible, experiment.cosines, -np.inf)
    choices = {}
    for label, (up, side) in POSE_SESSIONS.items():
        if set(rows.ids[rows.labels == label]) != set(up + side):
            raise ValueError(f"{label}: 저장 촬영의 자세 식별자가 다릅니다.")
        indices = {sid: np.flatnonzero(rows.ids == sid) for sid in up + side}
        groups = {sid: int(rows.groups[index[0]]) for sid, index in indices.items()}

        def best_scores(index):
            return np.stack([matrix[:, index].max(axis=1)
                             for matrix in (experiment.cosines, filtered)])

        best = {sid: best_scores(index) for sid, index in indices.items()}
        selections = {
            "single": combinations(up + side, 1),
            "one_each": product(up, side),
            "same_face": (*combinations(up, 2), *combinations(side, 2)),
            "two_each": (a + b for a, b in product(combinations(up, 2), combinations(side, 2))),
        }
        choices[label] = {}
        for mode, selections_for_mode in selections.items():
            registrations = choices[label][mode] = []
            for sessions in selections_for_mode:
                used = frozenset(groups[sid] for sid in sessions)
                if len(used) != len(sessions):
                    continue
                if mode == "single":
                    sid, = sessions
                    index = indices[sid]
                    held = list(_held_angles(trials[sid]))
                    normal = np.empty(0, dtype=np.float32)
                    scores = best_scores(index[~np.isin(rows.hashes[index], held)])
                else:
                    # 각 학습 사진에서 같은 상품의 다른 등록 세션과만 비교한다.
                    normal = np.concatenate([
                        np.maximum.reduce([best[ref][0, indices[sid]] for ref in sessions if ref != sid])
                        for sid in sessions
                    ])
                    scores = np.maximum.reduce([best[sid] for sid in sessions])
                registrations.append(PoseRegistration(sessions, used, normal, scores))
    return choices


def pose_metrics(rows, old, added, cutoffs, scores, groups):
    independent = ~np.isin(rows.groups, list(groups))
    old_images = np.isin(rows.labels, old)
    new_images = rows.labels == added if added is not None else np.zeros_like(old_images)
    populations = {"unknown": independent & ~(old_images | new_images)}
    if added is None:
        populations["known"] = independent & old_images
    else:
        populations.update(old=independent & old_images, new=independent & new_images)
    return {
        rule: {
            size: {
                target: {"errors": int(np.count_nonzero(mask & (accepted if target == "unknown" else ~accepted))),
                         "total": int(mask.sum())}
                for target, mask in populations.items()
            }
            for size, accepted in zip(("no-size", "size"), scores >= cut, strict=True)
        }
        for rule, cut in cutoffs.items()
    }


def pose_baselines(choices, mode, max_count):
    for count in range(1, max_count + 1):
        for labels in combinations(choices, count):
            for selected in product(*(choices[label][mode] for label in labels)):
                groups = frozenset.union(*(choice.groups for choice in selected))
                if len(groups) != sum(len(choice.groups) for choice in selected):
                    continue
                registered = {label: list(choice.sessions) for label, choice in zip(labels, selected, strict=True)}
                normal = np.concatenate([choice.normal for choice in selected])
                scores = np.maximum.reduce([choice.scores for choice in selected])
                yield registered, groups, normal, scores


def pose_comparison(experiment, choices):
    """같은 방식으로 등록한 상품 부분집합의 독립 세션 조합을 전수 평가한다."""
    for mode in ("one_each", "same_face", "two_each"):
        for registered, groups, normal, scores in pose_baselines(choices, mode, len(choices)):
            cutoffs = {"recalculated": threshold(normal)}
            yield {"mode": mode, "registered": registered, "thresholds": cutoffs,
                   "metrics": pose_metrics(experiment.rows, list(registered), None, cutoffs, scores, groups)}


def pose_additions(experiment, choices):
    """면마다 두 번씩 등록한 갤러리에 한 상품을 더한다."""
    for registered, groups, normal, scores in pose_baselines(choices, "two_each", len(choices) - 1):
        old = list(registered)
        kept = threshold(normal)
        for label in sorted(choices.keys() - registered.keys()):
            for mode in ("single", "one_each", "two_each"):
                for new in choices[label][mode]:
                    if new.groups & groups:
                        continue
                    recalculated = threshold(np.concatenate((normal, new.normal)))
                    cutoffs = {"recalculated": recalculated, "kept": kept}
                    yield {"mode": mode, "registered": {**registered, label: list(new.sessions)},
                           "new_label": label, "thresholds": cutoffs,
                           "metrics": pose_metrics(experiment.rows, old, label, cutoffs,
                                                   np.maximum(scores, new.scores), groups | new.groups)}


def session_records(rows, query, registered, predictions):
    label, score, margin, cut = predictions
    queries = rows.ids[query]
    sessions = []
    for sid in np.unique(queries):
        use = queries == sid
        indices = query[use]
        actual = rows.labels[indices[0]]
        excess = margin[use]
        accepted = excess >= 0
        # 짝수일 때 아래 중앙값을 쓰면 수용 판정이 엄격한 과반과 같다.
        session_margin = np.sort(excess)[(len(excess) - 1) // 2]
        sessions.append({
            "group": int(rows.groups[indices[0]]), "session": str(sid), "actual": str(actual),
            "known": actual in registered, "accepted": int(accepted.sum()), "n": len(indices),
            "correct": int(np.count_nonzero(accepted & (label[use] == actual))),
            "pairs": dict(Counter(label[use][accepted].tolist())),
            "session_accepted": bool(session_margin >= 0), "session_margin": float(session_margin),
            "margins": excess.tolist(), "scores": score[use].tolist(), "threshold": cut,
        })
    return sessions


def auc(known, unknown):
    """동점에 0.5를 주는 AUROC. 후보가 없으면 -inf는 순서상 최솟값이다."""
    unknown = np.sort(unknown)
    left = np.searchsorted(unknown, known, side="left")
    right = np.searchsorted(unknown, known, side="right")
    return float((left + right).mean() / (2 * len(unknown)))


def rates(records, known, unit):
    groups = defaultdict(lambda: [0, 0])
    for record in records:
        if record["known"] != known:
            continue
        if unit == "image":
            n, n_accept = record["n"], record["accepted"]
        else:
            n, n_accept = 1, record["session_accepted"]
        group = groups[record["group"]]
        group[0] += n - n_accept if known else n_accept
        group[1] += n
    return groups


def bootstrap(groups, *, keys=None):
    keys = sorted(groups) if keys is None else keys
    counts = np.array([groups[key] for key in keys])
    draws = np.random.default_rng(2026).integers(0, len(keys), (2000, len(keys)))
    sampled = counts[draws].sum(axis=1)
    return sampled[:, 0] / sampled[:, 1]


def summarize(records):
    result = {}
    for unit in ("image", "session"):
        summary = result[unit] = {}
        for known, key in ((True, "frr"), (False, "far")):
            groups = rates(records, known, unit)
            n, total = np.array(list(groups.values())).sum(axis=0)
            summary[key] = {"errors": int(n), "total": int(total), "rate": float(n / total),
                            "ci95": np.quantile(bootstrap(groups), (0.025, 0.975)).tolist()}
        if unit == "image":
            positives = [x for r in records if r["known"] for x in r["margins"]]
            negatives = [x for r in records if not r["known"] for x in r["margins"]]
        else:
            positives = [r["session_margin"] for r in records if r["known"]]
            negatives = [r["session_margin"] for r in records if not r["known"]]
        summary["auroc"] = auc(positives, negatives)
    return result


def tag(key):
    flag, method, count = key
    return f"{'size' if flag else 'no-size'}/{method}/{count}"


def one_session_trials(rows, dataset, registered):
    """7종의 학습 세션에서 보정하고 신상품 한 세션(9장)을 27번 따로 등록한다."""
    train, query = fold_inputs(rows, dataset, registered, 42)
    cosines = np.clip(rows.features @ rows.features.T, -1, 1)
    baseline = comparison_calibration(cosines, rows, train)
    nominal = nominal_sizes()
    result = []
    for trial in dataset.trials:
        if trial.label in registered:
            continue
        held_hashes = _held_angles(trial)
        within = rows.ids == trial.trial_id
        held = np.isin(rows.hashes, list(held_hashes))
        add = np.flatnonzero(within & ~held)
        classes = sorted([*registered, trial.label])
        registered_query = np.isin(rows.labels[query], registered)
        independent = ~np.isin(rows.groups[query], rows.groups[add])
        use = query[registered_query | independent]
        eval_query = np.sort(np.r_[use, np.flatnonzero(within & held)])
        extended = np.sort(np.r_[train, add])
        class_ids = np.searchsorted(classes, rows.labels[extended])
        sizes = np.array([nominal[label] for label in classes])
        calibration = comparison_calibration(cosines, rows, extended)
        matcher = AppearanceMatcher(rows.features[extended], class_ids, classes, sizes, baseline["q"])
        for use_size in (False, True):
            if use_size:
                decisions = [matcher.predict(rows.features[index], rows.sizes[index]) for index in eval_query]
            else:
                decisions = matcher.predict(rows.features[eval_query])
            labels = np.array([d.nearest for d in decisions])
            scores = np.array([d.score if d.score is not None else -np.inf for d in decisions])
            for rule, cutoff in {**comparison_cuts(calibration), "global": baseline["q"]}.items():
                margin = score_margin(scores, cutoff)
                sessions = session_records(rows, eval_query, classes, (labels, scores, margin, cutoff))
                result.append({"registration": trial.trial_id, "label": trial.label, "size": use_size,
                               "rule": rule, "before_registration": baseline,
                               "after_registration": calibration, "sessions": sessions})
    return result


def _json_value(value):
    """JSON에 이론상 후보 없음 점수를 유한한 점수와 구별해 기록한다."""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def write_json(path, data):
    path.write_text(json.dumps(_json_value(data), ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--backbone", choices=("resnet", "dino"), required=True)
    parser.add_argument("--family", choices=("gallery", "head"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--seed", action="append", type=int,
                        help="지정한 분할만 평가. 기본 42~61, 전체 등록 조합은 42~44")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--single-session", action="store_true", help="신상품 한 세션 등록 27건 평가")
    modes.add_argument("--registration-combinations", action="store_true", help="등록 상품 부분집합 전수 평가")
    modes.add_argument("--pose-comparison", action="store_true", help="자세별 등록과 기존 상품에 새 상품을 추가하는 조합 전수 평가")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads는 1 이상이어야 합니다.")
    if args.family != "gallery" and (args.single_session or args.registration_combinations or args.pose_comparison):
        parser.error("등록 평가 옵션에는 --family gallery가 필요합니다.")
    cv2.setNumThreads(1)
    if args.family == "head" or not args.cache.is_file():
        import torch

        torch.set_num_threads(args.threads)
    dataset = load_dataset(args.root, labels=args.labels)
    extractor = ResNet18HsvExtractor if args.backbone == "resnet" else DinoV2SmallHsvExtractor
    if args.cache.is_file():
        embeddings = load_cache(args.cache, extractor)
    else:
        embeddings = embed(dataset.trials, extractor())
        save_cache(args.cache, embeddings)
    rows = samples_for(dataset, embeddings)
    all_labels = sorted(set(rows.labels))
    initial = [label for label in all_labels if label.startswith("product:")]
    print(dataset.class_counts, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.single_session:
        write_json(args.output / "single-session.json", one_session_trials(rows, dataset, initial))
        return
    experiment = Experiment(rows, args.family)
    if args.registration_combinations:
        for seed in args.seed or range(42, 45):
            results = list(registration_combinations(experiment, dataset, [seed]))
            write_json(args.output / f"registration-combinations-{seed}.json", results)
            print(f"등록 상품 조합 seed {seed}: {len(results) // 6}건", flush=True)
        return
    if args.pose_comparison:
        choices = pose_choices(experiment, dataset)
        for name, evaluate in (("pose-comparison", pose_comparison), ("pose-mixed", pose_additions)):
            results = list(evaluate(experiment, choices))
            write_json(args.output / f"{name}.json", results)
            print(f"{name}: {len(results)}건", flush=True)
        return
    for seed in args.seed or SEEDS:
        for condition in ("leave-one-product", "7+3"):
            folds = [initial] if condition == "7+3" else [[label for label in all_labels if label != missing]
                                                         for missing in all_labels]
            records = defaultdict(list)
            for classes in folds:
                train, query = fold_inputs(rows, dataset, classes, seed)
                for key, predictions in experiment.fold(train, query, classes).items():
                    records[tag(key)].extend(session_records(rows, query, classes, predictions))
            summary = {key: summarize(data) for key, data in records.items()}
            name = args.output / f"{condition}-{seed}.json"
            output = {"summary": summary}
            if seed == 42:
                output["records"] = records
            write_json(name, output)
        print(f"{args.backbone}/{args.family} seed {seed} 완료", flush=True)


if __name__ == "__main__":
    main()
