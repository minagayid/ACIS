"""Subject-disjoint evaluation on the real canine corpus.

Three ideas keep this honest:

* every fold holds out whole dogs, never clips, because clips from one dog share
  identity, room, phone and household;
* every model is compared against the majority-class baseline on the same fold;
* abstention is reported, because a bark unit that lands far from anything the
  model saw should say so instead of guessing.

Reported numbers come from real WAV files measured by ``acis.audio`` and from
pretrained YAMNet embeddings, not from hand-written fixtures.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from acis.dataset.canine import CanineUnit, read_manifest
from acis.evaluation.metrics import balanced_accuracy, brier_score, macro_f1
from acis.features.store import load_embeddings, read_feature_records
from acis.models.linear import RidgeRegression, SoftmaxRegression, spearman_correlation


@dataclass(frozen=True)
class CorpusDataset:
    segment_ids: list[str]
    units: list[CanineUnit]
    dsp: "np.ndarray"
    dsp_names: list[str]
    embeddings: "np.ndarray"
    audioset_scores: "np.ndarray"
    audioset_names: list[str]
    embedding_model: str

    def subset(self, indices: "np.ndarray | list[int]") -> "CorpusDataset":
        index = np.asarray(indices, dtype=int)
        return CorpusDataset(
            segment_ids=[self.segment_ids[i] for i in index],
            units=[self.units[i] for i in index],
            dsp=self.dsp[index],
            dsp_names=self.dsp_names,
            embeddings=self.embeddings[index],
            audioset_scores=self.audioset_scores[index],
            audioset_names=self.audioset_names,
            embedding_model=self.embedding_model,
        )


def load_corpus(manifest_path: str | Path, features_dir: str | Path) -> CorpusDataset:
    """Join the manifest with measured features, and with embeddings when they exist.

    Embeddings need a TFLite runtime and a 16 MB model, so they are optional: the
    26 measured features are enough to run the evaluation, and requiring YAMNet
    meant nothing could be scored on a machine without it.
    """

    units = {unit.segment_id: unit for unit in read_manifest(manifest_path)}
    records = read_feature_records(Path(features_dir) / "features.jsonl")
    try:
        ids, matrix, scores, meta = load_embeddings(features_dir)
    except FileNotFoundError:
        ids, matrix, scores, meta = [], None, None, {}
    ordered_ids: list[str] = []
    ordered_units: list[CanineUnit] = []
    dsp_rows: list[list[float]] = []
    embedding_rows: list[int] = []
    feature_names: list[str] = []
    pairs = ([(row, segment_id) for row, segment_id in enumerate(ids)] if matrix is not None
             else [(None, segment_id) for segment_id in sorted(records)])
    for row, segment_id in pairs:
        record = records.get(segment_id)
        unit = units.get(segment_id)
        if record is None or unit is None:
            continue
        if not feature_names:
            feature_names = sorted(record.features)
        ordered_ids.append(segment_id)
        ordered_units.append(unit)
        dsp_rows.append([record.features[name] for name in feature_names])
        if row is not None:
            embedding_rows.append(row)
    if not ordered_ids:
        raise ValueError("no overlapping rows between manifest and feature store")
    width = 0 if matrix is None else matrix.shape[1]
    return CorpusDataset(
        segment_ids=ordered_ids,
        units=ordered_units,
        dsp=np.asarray(dsp_rows, dtype=np.float64),
        dsp_names=feature_names,
        embeddings=(np.zeros((len(ordered_ids), width)) if matrix is None
                    else np.asarray(matrix[embedding_rows], dtype=np.float64)),
        audioset_scores=(np.zeros((len(ordered_ids), 0)) if scores is None
                         else np.asarray(scores[embedding_rows], dtype=np.float64)),
        audioset_names=list(meta.get("class_names", [])),
        embedding_model=str(meta.get("embedding_model", "none")),
    )


def dog_folds(units: Iterable[CanineUnit], *, folds: int = 5) -> list[list[str]]:
    """Deterministic dog-disjoint folds.

    Dogs are ordered by a hash of their id, so the split does not depend on file
    order and can be reproduced by anyone reading the code.
    """

    dogs = sorted({unit.dog_id for unit in units})
    if len(dogs) < folds:
        raise ValueError(f"need at least {folds} dogs for {folds} folds, found {len(dogs)}")
    ranked = sorted(dogs, key=lambda dog: hashlib.sha256(dog.encode("utf-8")).hexdigest())
    buckets: list[list[str]] = [[] for _ in range(folds)]
    for index, dog in enumerate(ranked):
        buckets[index % folds].append(dog)
    return [sorted(bucket) for bucket in buckets]


def _labels_for(units: list[CanineUnit], task: str) -> list[str]:
    if task == "age_group":
        return [unit.age_group for unit in units]
    if task == "breed":
        return [unit.breed for unit in units]
    if task == "sequence_position":
        # Where in its bark sequence the unit sits. This label varies within a
        # dog, so a dog-disjoint split still leaves signal to learn.
        return [
            "start" if unit.position_ratio < 0.34 else ("end" if unit.position_ratio > 0.66 else "middle")
            for unit in units
        ]
    if task == "context":
        # Operational context labels as the corpus defines them (for the
        # Yin & McCowan recordings: aggression, play, contact). This is a
        # behavioural label, so a dog-disjoint split is the only honest one.
        missing = [unit.segment_id for unit in units if not unit.context_label]
        if missing:
            raise ValueError(f"{len(missing)} units carry no context label, first: {missing[0]}")
        return [unit.context_label for unit in units]
    if task == "vocalization_type":
        # Every clip in this corpus is an annotated bark unit.
        return ["bark" for _ in units]
    raise ValueError(f"unknown task: {task}")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    blocks: tuple[str, ...]
    description: str


MODEL_SPECS = (
    ModelSpec("majority_baseline", (), "predict the most frequent training label"),
    ModelSpec("dsp_only", ("dsp",), "26 measured acoustic features"),
    ModelSpec("audioset_concepts", ("audioset",), "521 AudioSet concept scores (pretrained)"),
    ModelSpec("yamnet_embedding", ("embedding",), "1024-d YAMNet penultimate embedding (pretrained)"),
    ModelSpec("fusion", ("dsp", "embedding"), "measured features + YAMNet embedding"),
)


def _block(dataset: CorpusDataset, names: tuple[str, ...]) -> "np.ndarray":
    blocks = []
    for name in names:
        if name == "dsp":
            blocks.append(dataset.dsp)
        elif name == "embedding":
            blocks.append(dataset.embeddings)
        elif name == "audioset":
            blocks.append(dataset.audioset_scores)
        else:  # pragma: no cover - guarded by MODEL_SPECS
            raise ValueError(f"unknown feature block: {name}")
    return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(dataset.segment_ids), 0))


def _majority(labels: list[str]) -> str:
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(counts, key=counts.get)


def _summarise(
    truth: list[str],
    predicted: list[str],
    probabilities: "np.ndarray",
    label_names: list[str],
    *,
    threshold: float,
    columns: list[str] | None = None,
) -> dict[str, float]:
    confidence = probabilities.max(axis=1) if probabilities.size else np.zeros(len(truth))
    abstained = confidence < threshold
    kept = ~abstained
    metrics = {
        "count": len(truth),
        "accuracy": float(np.mean([a == b for a, b in zip(truth, predicted)])) if truth else 0.0,
        "macro_f1": macro_f1(truth, predicted, label_names),
        "balanced_accuracy": balanced_accuracy(truth, predicted, label_names),
        "abstention_rate": float(abstained.mean()) if len(abstained) else 0.0,
        "selective_accuracy": float(np.mean([a == b for a, b, keep in zip(truth, predicted, kept) if keep])) if kept.any() else 0.0,
    }
    if probabilities.size:
        # A fold whose training dogs miss a class produces fewer probability columns
        # than there are labels; the column names come from the model, not the corpus,
        # or the Brier rows misalign and the call raises. Same fault as the one fixed
        # in the multispecies evaluator.
        names = columns if columns is not None else label_names
        rows = [{label: float(probabilities[index, column]) for column, label in enumerate(names)} for index in range(len(truth))]
        metrics["brier_score"] = brier_score(truth, rows)
    else:
        metrics["brier_score"] = 0.0
    per_class: dict[str, float] = {}
    for label in label_names:
        total = sum(1 for value in truth if value == label)
        if total:
            hits = sum(1 for actual, guess in zip(truth, predicted) if actual == label and guess == label)
            per_class[label] = round(hits / total, 6)
    metrics["per_class_recall"] = per_class
    return {key: (round(value, 6) if isinstance(value, float) else value) for key, value in metrics.items()}


def _dog_level(
    units: list[CanineUnit],
    truth: list[str],
    probabilities: "np.ndarray",
    label_names: list[str],
    *,
    columns: list[str] | None = None,
) -> dict[str, float]:
    """Aggregate unit probabilities per dog, then score the dog once.

    Age group is a property of the dog, not of a single bark, so this is the
    honest way to read the same model: average its beliefs across a dog's units.
    """

    if not probabilities.size:
        return {"dog_level_accuracy": 0.0, "dog_level_macro_f1": 0.0, "dogs_evaluated": 0.0}
    names = columns if columns is not None else label_names
    grouped: dict[str, list[int]] = {}
    for index, unit in enumerate(units):
        grouped.setdefault(unit.dog_id, []).append(index)
    dog_truth: list[str] = []
    dog_predicted: list[str] = []
    for dog, indices in grouped.items():
        averaged = probabilities[indices].mean(axis=0)
        dog_predicted.append(names[int(averaged.argmax())])
        dog_truth.append(truth[indices[0]])
    return {
        "dog_level_accuracy": float(np.mean([a == b for a, b in zip(dog_truth, dog_predicted)])),
        "dog_level_macro_f1": macro_f1(dog_truth, dog_predicted, label_names),
        "dogs_evaluated": float(len(grouped)),
    }


def evaluate_classification(
    dataset: CorpusDataset,
    *,
    task: str = "age_group",
    folds: int = 5,
    epochs: int = 150,
    learning_rate: float = 0.08,
    l2: float = 1e-3,
    abstention_threshold: float = 0.6,
    seed: int = 20261222,
) -> dict[str, object]:
    """Dog-disjoint cross-validation of every model spec on one label task."""

    labels = _labels_for(dataset.units, task)
    label_names = sorted(set(labels))
    fold_dogs = dog_folds(dataset.units, folds=folds)
    dog_index: dict[str, list[int]] = {}
    for index, unit in enumerate(dataset.units):
        dog_index.setdefault(unit.dog_id, []).append(index)

    available = {
        "dsp": dataset.dsp.shape[1] > 0,
        "embedding": dataset.embeddings.shape[1] > 0,
        "audioset": dataset.audioset_scores.shape[1] > 0,
    }
    specs = [spec for spec in MODEL_SPECS if all(available[block] for block in spec.blocks)]
    per_model: dict[str, list[dict[str, float]]] = {spec.name: [] for spec in specs}
    fold_reports: list[dict[str, object]] = []
    for fold_number, held_out_dogs in enumerate(fold_dogs, start=1):
        test_index = sorted(index for dog in held_out_dogs for index in dog_index[dog])
        train_index = sorted(index for dog in dog_index if dog not in set(held_out_dogs) for index in dog_index[dog])
        train_set, test_set = dataset.subset(train_index), dataset.subset(test_index)
        train_truth = _labels_for(train_set.units, task)
        test_truth = _labels_for(test_set.units, task)
        majority = _majority(train_truth)
        majority_pred = [majority] * len(test_truth)
        majority_summary = _summarise(test_truth, majority_pred, np.zeros((len(test_truth), 0)), label_names, threshold=0.0)
        dog_truth = []
        for dog in sorted({unit.dog_id for unit in test_set.units}):
            indices = [index for index, unit in enumerate(test_set.units) if unit.dog_id == dog]
            dog_truth.append(test_truth[indices[0]])
        majority_summary["dog_level_accuracy"] = float(np.mean([value == majority for value in dog_truth])) if dog_truth else 0.0
        majority_summary["dog_level_macro_f1"] = macro_f1(dog_truth, [majority] * len(dog_truth), label_names)
        majority_summary["dogs_evaluated"] = float(len(dog_truth))
        per_model["majority_baseline"].append(majority_summary)
        fold_entry: dict[str, object] = {
            "fold": fold_number,
            "held_out_dogs": len(held_out_dogs),
            "train_units": len(train_index),
            "test_units": len(test_index),
            "majority_label": majority,
        }
        for spec in specs:
            if not spec.blocks:
                continue
            train_x, test_x = _block(train_set, spec.blocks), _block(test_set, spec.blocks)
            model = SoftmaxRegression(epochs=epochs, learning_rate=learning_rate, l2=l2, seed=seed + fold_number)
            model.fit(train_x.tolist(), train_truth)
            probabilities = model.predict_proba(test_x.tolist())
            predicted = [model.labels[int(index)] for index in probabilities.argmax(axis=1)]
            summary = _summarise(
                test_truth, predicted, probabilities, label_names,
                threshold=abstention_threshold, columns=list(model.labels),
            )
            summary.update(_dog_level(test_set.units, test_truth, probabilities, label_names, columns=list(model.labels)))
            per_model[spec.name].append(summary)
            fold_entry[spec.name] = {
                "macro_f1": summary["macro_f1"],
                "accuracy": summary["accuracy"],
                "dog_level_accuracy": summary["dog_level_accuracy"],
            }
        fold_reports.append(fold_entry)

    aggregate: dict[str, dict[str, float]] = {}
    for name, summaries in per_model.items():
        if not summaries:
            continue
        aggregate[name] = {
            "macro_f1_mean": round(float(np.mean([item["macro_f1"] for item in summaries])), 6),
            "macro_f1_std": round(float(np.std([item["macro_f1"] for item in summaries])), 6),
            "accuracy_mean": round(float(np.mean([item["accuracy"] for item in summaries])), 6),
            "balanced_accuracy_mean": round(float(np.mean([item["balanced_accuracy"] for item in summaries])), 6),
            "brier_mean": round(float(np.mean([item["brier_score"] for item in summaries])), 6),
            "abstention_rate_mean": round(float(np.mean([item["abstention_rate"] for item in summaries])), 6),
            "selective_accuracy_mean": round(float(np.mean([item["selective_accuracy"] for item in summaries])), 6),
            "dog_level_accuracy_mean": round(float(np.mean([item.get("dog_level_accuracy", 0.0) for item in summaries])), 6),
            "dog_level_macro_f1_mean": round(float(np.mean([item.get("dog_level_macro_f1", 0.0) for item in summaries])), 6),
            "dogs_evaluated_mean": round(float(np.mean([item.get("dogs_evaluated", 0.0) for item in summaries])), 3),
        }
    return {
        "task": task,
        "labels": label_names,
        "units": len(dataset.segment_ids),
        "dogs": len(dog_index),
        "folds": folds,
        "abstention_threshold": abstention_threshold,
        "embedding_model": dataset.embedding_model,
        "aggregate": aggregate,
        "per_fold": fold_reports,
        "model_descriptions": {spec.name: spec.description for spec in MODEL_SPECS},
    }


def evaluate_age_regression(
    dataset: CorpusDataset,
    *,
    folds: int = 5,
    alpha: float = 10.0,
) -> dict[str, object]:
    """Predict age in months on unseen dogs; compare against predicting the mean."""

    fold_dogs = dog_folds(dataset.units, folds=folds)
    dog_index: dict[str, list[int]] = {}
    for index, unit in enumerate(dataset.units):
        dog_index.setdefault(unit.dog_id, []).append(index)
    ages = np.asarray([unit.age_months for unit in dataset.units], dtype=np.float64)
    results: list[dict[str, float]] = []
    for held_out_dogs in fold_dogs:
        test_index = sorted(index for dog in held_out_dogs for index in dog_index[dog])
        train_index = sorted(index for dog in dog_index if dog not in set(held_out_dogs) for index in dog_index[dog])
        train_ages, test_ages = ages[train_index], ages[test_index]
        model = RidgeRegression(alpha=alpha).fit(dataset.embeddings[train_index].tolist(), train_ages.tolist())
        predicted = model.predict(dataset.embeddings[test_index].tolist())
        mean_baseline = np.full_like(test_ages, float(train_ages.mean()))
        results.append(
            {
                "mae_months": float(np.mean(np.abs(predicted - test_ages))),
                "baseline_mae_months": float(np.mean(np.abs(mean_baseline - test_ages))),
                "spearman": spearman_correlation(predicted.tolist(), test_ages.tolist()),
                "test_units": float(len(test_index)),
            }
        )
    return {
        "task": "age_months_regression",
        "folds": folds,
        "alpha": alpha,
        "mae_months_mean": round(float(np.mean([row["mae_months"] for row in results])), 3),
        "baseline_mae_months_mean": round(float(np.mean([row["baseline_mae_months"] for row in results])), 3),
        "spearman_mean": round(float(np.mean([row["spearman"] for row in results])), 4),
        "per_fold": [{key: round(value, 4) for key, value in row.items()} for row in results],
    }


def evaluate_identity_control(
    dataset: CorpusDataset,
    *,
    heldout_fraction: float = 0.25,
    epochs: int = 120,
    learning_rate: float = 0.08,
    l2: float = 1e-3,
    seed: int = 20261222,
    block: str = "auto",
) -> dict[str, object]:
    """Can the representation tell individual dogs apart?

    This is the shortcut diagnostic the repository's roadmap asks for. If the
    representation cannot separate dogs at all, every cross-dog result is noise.
    Whole bark sequences (sessions) are held out, never single clips, so the
    score is not a near-duplicate lookup.

    ``block`` picks the representation. It used to read the YAMNet embedding
    unconditionally, which meant that on a machine without a TFLite runtime the
    probe fitted an empty matrix and returned chance by construction - a chance
    result about nothing. It now uses the embedding when one is loaded and the
    measured features otherwise, and the payload names which one ran.
    """

    units = dataset.units
    if block == "auto":
        block = "embedding" if dataset.embeddings.shape[1] > 0 else "dsp"
    if block == "embedding":
        features = dataset.embeddings
    elif block == "dsp":
        features = dataset.dsp
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(f"unknown feature block: {block}")
    if features.shape[1] == 0:
        raise ValueError(f"the {block} block is empty, so an identity probe on it would be chance by construction")
    labels = [unit.dog_id for unit in units]
    dogs = sorted(set(labels))
    sessions = sorted({unit.recording_id for unit in units})
    held_out_sessions = {
        session for index, session in enumerate(sessions) if (index * 7919) % 100 < int(heldout_fraction * 100)
    }
    test_index = [index for index, unit in enumerate(units) if unit.recording_id in held_out_sessions]
    train_index = [index for index, unit in enumerate(units) if unit.recording_id not in held_out_sessions]
    if len(test_index) < len(dogs) or len(train_index) < len(dogs):
        raise ValueError("not enough held-out sessions for the identity control")
    model = SoftmaxRegression(epochs=epochs, learning_rate=learning_rate, l2=l2, seed=seed)
    model.fit(features[train_index].tolist(), [labels[i] for i in train_index])
    probabilities = model.predict_proba(features[test_index].tolist())
    truth = [labels[i] for i in test_index]
    predicted = [model.labels[int(row.argmax())] for row in probabilities]
    top5 = np.argsort(probabilities, axis=1)[:, -5:]
    top5_hits = sum(truth[row] in {model.labels[int(column)] for column in top5[row]} for row in range(len(truth)))
    return {
        "task": "dog_identity_control",
        "feature_block": block,
        "feature_width": int(features.shape[1]),
        "dogs": len(dogs),
        "train_units": len(train_index),
        "test_units": len(test_index),
        "held_out_sequences": len(held_out_sessions),
        "top1_accuracy": round(float(np.mean([a == b for a, b in zip(truth, predicted)])), 6),
        "top5_accuracy": round(top5_hits / len(truth), 6),
        "chance_top1": round(1.0 / len(dogs), 6),
        "chance_top5": round(min(1.0, 5.0 / len(dogs)), 6),
        "macro_f1": round(macro_f1(truth, predicted, dogs), 6),
    }


def evaluate_longitudinal_age(
    dataset: CorpusDataset,
    *,
    train_fraction: float = 0.6,
    alpha: float = 10.0,
) -> dict[str, object]:
    """Track a dog's age over its own life, training on its earlier recordings.

    Cross-dog age prediction is hard; within-dog tracking is the question the
    corpus was collected for. For each dog, the earliest recordings train the
    model and the later ones are scored, so the test is extrapolation forward in
    that dog's life, not a random clip split.
    """

    ages = np.asarray([unit.age_months for unit in dataset.units], dtype=np.float64)
    per_dog: dict[str, list[int]] = {}
    for index, unit in enumerate(dataset.units):
        per_dog.setdefault(unit.dog_id, []).append(index)
    pooled_truth: list[float] = []
    pooled_predicted: list[float] = []
    per_dog_scores: list[dict[str, float]] = []
    for dog, indices in sorted(per_dog.items()):
        ordered = sorted(indices, key=lambda index: (ages[index], dataset.units[index].recording_id, index))
        cut = max(1, int(len(ordered) * train_fraction))
        if len(ordered) - cut < 3:
            continue
        train, test = ordered[:cut], ordered[cut:]
        if len({ages[i] for i in train}) < 2:
            continue
        model = RidgeRegression(alpha=alpha).fit(dataset.embeddings[train].tolist(), ages[train].tolist())
        predicted = model.predict(dataset.embeddings[test].tolist())
        truth = ages[test]
        pooled_truth.extend(truth.tolist())
        pooled_predicted.extend(predicted.tolist())
        if len(test) >= 10 and len({truth.tolist()[0]}) >= 1:
            per_dog_scores.append(
                {
                    "dog_index": float(len(per_dog_scores)),
                    "mae_months": float(np.mean(np.abs(predicted - truth))),
                    "spearman": spearman_correlation(predicted.tolist(), truth.tolist()),
                    "test_units": float(len(test)),
                    "age_span_months": float(truth.max() - truth.min()),
                }
            )
    if not pooled_truth:
        return {"task": "longitudinal_age_tracking", "dogs_scored": 0}
    baseline = np.full(len(pooled_truth), float(np.mean(pooled_truth)))
    return {
        "task": "longitudinal_age_tracking",
        "dogs_scored": len(per_dog_scores),
        "test_units": len(pooled_truth),
        "pooled_spearman": round(spearman_correlation(pooled_predicted, pooled_truth), 4),
        "pooled_mae_months": round(float(np.mean(np.abs(np.asarray(pooled_predicted) - np.asarray(pooled_truth)))), 3),
        "pooled_mean_baseline_mae_months": round(float(np.mean(np.abs(baseline - np.asarray(pooled_truth)))), 3),
        "median_dog_spearman": round(float(np.median([row["spearman"] for row in per_dog_scores])), 4) if per_dog_scores else 0.0,
        "dogs_with_positive_spearman": sum(1 for row in per_dog_scores if row["spearman"] > 0),
        "per_dog": [
            {key: round(value, 4) for key, value in row.items()} for row in per_dog_scores[:50]
        ],
    }


def render_real_report(payload: dict[str, object]) -> str:
    """Markdown report for a real-audio evaluation run."""

    classification = payload["classification"]
    regression = payload["regression"]
    corpus = payload["corpus"]
    aggregate = classification["aggregate"]
    order = [
        "majority_baseline",
        "dsp_only",
        "audioset_concepts",
        "yamnet_embedding",
        "fusion",
    ]
    rows = []
    for name in order:
        if name not in aggregate:
            continue
        stats = aggregate[name]
        rows.append(
            "| `{name}` | {f1:.3f} ± {std:.3f} | {acc:.3f} | {bal:.3f} | {brier:.3f} | {abst:.3f} | {sel:.3f} |".format(
                name=name,
                f1=stats["macro_f1_mean"],
                std=stats["macro_f1_std"],
                acc=stats["accuracy_mean"],
                bal=stats["balanced_accuracy_mean"],
                brier=stats["brier_mean"],
                abst=stats["abstention_rate_mean"],
                sel=stats["selective_accuracy_mean"],
            )
        )
    fold_lines = [
        "| {fold} | {dogs} | {train} | {test} | {majority} | {dsp} | {concepts} | {embedding} | {fusion} |".format(
            fold=entry["fold"],
            dogs=entry["held_out_dogs"],
            train=entry["train_units"],
            test=entry["test_units"],
            majority=entry["majority_label"],
            dsp=entry.get("dsp_only", {}).get("macro_f1", 0.0),
            concepts=entry.get("audioset_concepts", {}).get("macro_f1", 0.0),
            embedding=entry.get("yamnet_embedding", {}).get("macro_f1", 0.0),
            fusion=entry.get("fusion", {}).get("macro_f1", 0.0),
        )
        for entry in classification["per_fold"]
    ]
    identity = payload.get("identity_control", {})
    longitudinal = payload.get("longitudinal", {})
    regression_lines = "\n".join(
        f"| {row['test_units']:.0f} | {row['mae_months']:.1f} | {row['baseline_mae_months']:.1f} | {row['spearman']:.3f} |"
        for row in regression["per_fold"]
    )
    identity_top1 = identity.get("top1_accuracy", 0.0)
    identity_top5 = identity.get("top5_accuracy", 0.0)
    identity_chance1 = identity.get("chance_top1", 0.0)
    identity_chance5 = identity.get("chance_top5", 0.0)
    identity_dogs = identity.get("dogs", 0)
    long_spearman = longitudinal.get("pooled_spearman", 0.0)
    long_median = longitudinal.get("median_dog_spearman", 0.0)
    long_positive = longitudinal.get("dogs_with_positive_spearman", 0)
    long_dogs = longitudinal.get("dogs_scored", 0)
    long_mae = longitudinal.get("pooled_mae_months", 0.0)
    return f"""# ACIS real-audio evaluation

Dataset: {corpus['dataset_id']} ({corpus['license']})
Task: predict `{classification['task']}` for a bark unit, with whole dogs held out.
Corpus: {corpus['units']} bark units from {corpus['dogs']} dogs, {corpus['dogs_with_audio']} of them with audio on disk.
Audio: 16 kHz mono, measured with `acis.audio.dsp` ({corpus['feature_set_version']}).
Pretrained representation: `{corpus['embedding_model']}` (YAMNet, AudioSet, 1024-d).
Folds: {classification['folds']} dog-disjoint folds, deterministic by hashed dog id.

## Interpretation boundary

These are predictive associations between acoustics and recorded metadata. They are not evidence of meaning, intent, emotion, or translation.

## Classification ({classification['units']} units, {len(classification['labels'])} labels)

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Brier | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Abstention uses a confidence threshold of {classification['abstention_threshold']}; selective accuracy is accuracy on the clips the model did not abstain on.

## Per-fold macro-F1

| Fold | Held-out dogs | Train units | Test units | Majority label | DSP only | AudioSet concepts | YAMNet embedding | Fusion |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
{chr(10).join(fold_lines)}

## Age regression (months, unseen dogs)

| Test units | MAE (months) | Mean-predictor MAE | Spearman |
| ---: | ---: | ---: | ---: |
{regression_lines}

Mean over folds: MAE {regression['mae_months_mean']:.1f} months vs {regression['baseline_mae_months_mean']:.1f} for predicting the training mean; Spearman {regression['spearman_mean']:.3f}.

## Controls

Dog identity control (whole recordings held out, {identity_dogs}-way): top-1 {identity_top1:.3f}, top-5 {identity_top5:.3f} against chance {identity_chance1:.3f} / {identity_chance5:.3f} over {identity_dogs} dogs. This is the shortcut diagnostic: without it, a cross-dog result could be noise.

Longitudinal age tracking (train on a dog's earlier recordings, score its later ones): pooled Spearman {long_spearman:.3f}, median per-dog Spearman {long_median:.3f}, {long_positive} of {long_dogs} dogs positive; pooled MAE {long_mae:.1f} months.

## What would change the conclusion

- More dogs per age group, so a fold cannot lose an entire developmental stage.
- Session and device holdouts, not only dog holdouts.
- A second annotator for the age metadata and a documented collection protocol.
- A preregistered playback study before any functional claim.
"""


def write_json(path: str | Path, payload: dict[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
