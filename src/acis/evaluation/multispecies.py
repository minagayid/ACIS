"""Labelled evaluation on the multi-species manifest.

One species with a verified licence and functional labels is a baseline, not a
cross-species result. This module measures that baseline honestly: stratified
folds over clips, the majority baseline on the same folds, abstention reported,
and a shuffled-label control so a reader can see what chance looks like on this
exact split.

A caveat that belongs in the numbers, not in a footnote: the otter collection
carries no session or individual key, so folds cannot hold out a caller or a
recording session the way the canine corpus could. Clip-level folds overstate
generalisation, and the report says so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from acis.audio.dsp import measure_features
from acis.audio.embedding import YamNetEmbedder
from acis.audio.wav import read_wav
from acis.evaluation.metrics import balanced_accuracy, brier_score, macro_f1
from acis.models.linear import SoftmaxRegression


@dataclass(frozen=True)
class ClipSet:
    clip_ids: list[str]
    labels: list[str]
    licences: list[str]
    dsp: "np.ndarray"
    dsp_names: list[str]
    embeddings: "np.ndarray"
    audioset_scores: "np.ndarray"

    def subset(self, indices) -> "ClipSet":
        index = np.asarray(indices, dtype=int)
        return ClipSet(
            clip_ids=[self.clip_ids[i] for i in index],
            labels=[self.labels[i] for i in index],
            licences=[self.licences[i] for i in index],
            dsp=self.dsp[index],
            dsp_names=self.dsp_names,
            embeddings=self.embeddings[index],
            audioset_scores=self.audioset_scores[index],
        )


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def embed_manifest(manifest_path: str | Path, audio_root: str | Path, embedder: YamNetEmbedder) -> ClipSet:
    """Measure and embed every clip in a manifest (no caching: the sets are small)."""

    rows = read_manifest(manifest_path)
    audio_root = Path(audio_root)
    clip_ids: list[str] = []
    labels: list[str] = []
    licences: list[str] = []
    dsp_rows: list[list[float]] = []
    embeddings: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    feature_names: list[str] = []
    for row in rows:
        path = audio_root / str(row["audio_path"])
        if not path.exists():
            continue
        clip = read_wav(path)
        features = measure_features(clip.samples, clip.sample_rate_hz)
        if not feature_names:
            feature_names = sorted(features)
        result = embedder.embed(clip.samples, clip.sample_rate_hz)
        clip_ids.append(str(row["clip_id"]))
        labels.append(str(row["label"]))
        licences.append(str(row["licence"]))
        dsp_rows.append([features[name] for name in feature_names])
        embeddings.append(np.asarray(result.embedding, dtype=np.float64))
        scores.append(np.asarray(result.class_scores, dtype=np.float64))
    return ClipSet(
        clip_ids=clip_ids,
        labels=labels,
        licences=licences,
        dsp=np.asarray(dsp_rows, dtype=np.float64),
        dsp_names=feature_names,
        embeddings=np.vstack(embeddings) if embeddings else np.zeros((0, 0)),
        audioset_scores=np.vstack(scores) if scores else np.zeros((0, 0)),
    )


def stratified_folds(labels: list[str], *, folds: int, seed: int) -> list[list[int]]:
    """Round-robin within each label so every fold sees every class."""

    rng = np.random.default_rng(seed)
    by_label: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)
    buckets: list[list[int]] = [[] for _ in range(folds)]
    offset = 0
    for label in sorted(by_label):
        indices = by_label[label]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            buckets[(position + offset) % folds].append(index)
        offset += len(indices)
    return [sorted(bucket) for bucket in buckets]


def _blocks(clipset: ClipSet, names: tuple[str, ...]) -> "np.ndarray":
    parts = []
    for name in names:
        if name == "dsp":
            parts.append(clipset.dsp)
        elif name == "embedding":
            parts.append(clipset.embeddings)
        elif name == "audioset":
            parts.append(clipset.audioset_scores)
    return np.concatenate(parts, axis=1)


def _score(truth: list[str], predicted: list[str], probabilities, label_names: list[str], threshold: float) -> dict[str, float]:
    confidence = probabilities.max(axis=1) if probabilities.size else np.zeros(len(truth))
    abstained = confidence < threshold
    kept = ~abstained
    rows = [{label: float(probabilities[i, c]) for c, label in enumerate(label_names)} for i in range(len(truth))] if probabilities.size else []
    return {
        "count": len(truth),
        "accuracy": round(float(np.mean([a == b for a, b in zip(truth, predicted)])), 6),
        "macro_f1": round(macro_f1(truth, predicted, label_names), 6),
        "balanced_accuracy": round(balanced_accuracy(truth, predicted, label_names), 6),
        "brier_score": round(brier_score(truth, rows), 6) if rows else 0.0,
        "abstention_rate": round(float(abstained.mean()), 6),
        "selective_accuracy": round(float(np.mean([a == b for a, b, keep in zip(truth, predicted, kept) if keep])), 6) if kept.any() else 0.0,
    }


MODELS = {
    "majority_baseline": (),
    "dsp_only": ("dsp",),
    "audioset_concepts": ("audioset",),
    "yamnet_embedding": ("embedding",),
    "fusion": ("dsp", "embedding"),
}


def evaluate_labels(
    clipset: ClipSet,
    *,
    folds: int = 5,
    epochs: int = 120,
    abstention_threshold: float = 0.6,
    seed: int = 20261222,
    shuffled_control: bool = True,
) -> dict[str, object]:
    label_names = sorted(set(clipset.labels))
    fold_indices = stratified_folds(clipset.labels, folds=folds, seed=seed)
    per_model: dict[str, list[dict[str, float]]] = {name: [] for name in MODELS}
    fold_reports: list[dict[str, object]] = []
    for fold_number, held_out in enumerate(fold_indices, start=1):
        train_index = [index for index in range(len(clipset.labels)) if index not in set(held_out)]
        train, test = clipset.subset(train_index), clipset.subset(held_out)
        majority = max(set(train.labels), key=train.labels.count)
        per_model["majority_baseline"].append(
            _score(test.labels, [majority] * len(test.labels), np.zeros((len(test.labels), 0)), label_names, 0.0)
        )
        entry: dict[str, object] = {"fold": fold_number, "train": len(train.labels), "test": len(test.labels), "majority_label": majority}
        for name, blocks in MODELS.items():
            if not blocks:
                continue
            model = SoftmaxRegression(epochs=epochs, seed=seed + fold_number).fit(_blocks(train, blocks).tolist(), train.labels)
            probabilities = model.predict_proba(_blocks(test, blocks).tolist())
            predicted = [model.labels[int(row.argmax())] for row in probabilities]
            summary = _score(test.labels, predicted, probabilities, label_names, abstention_threshold)
            per_model[name].append(summary)
            entry[name] = summary["macro_f1"]
        fold_reports.append(entry)

    aggregate = {
        name: {
            "macro_f1_mean": round(float(np.mean([row["macro_f1"] for row in rows])), 6),
            "macro_f1_std": round(float(np.std([row["macro_f1"] for row in rows])), 6),
            "accuracy_mean": round(float(np.mean([row["accuracy"] for row in rows])), 6),
            "balanced_accuracy_mean": round(float(np.mean([row["balanced_accuracy"] for row in rows])), 6),
            "brier_mean": round(float(np.mean([row["brier_score"] for row in rows])), 6),
            "abstention_rate_mean": round(float(np.mean([row["abstention_rate"] for row in rows])), 6),
            "selective_accuracy_mean": round(float(np.mean([row["selective_accuracy"] for row in rows])), 6),
        }
        for name, rows in per_model.items() if rows
    }

    control: dict[str, float] = {}
    if shuffled_control:
        rng = np.random.default_rng(seed)
        shuffled_labels = list(clipset.labels)
        rng.shuffle(shuffled_labels)
        shuffled_set = ClipSet(clipset.clip_ids, shuffled_labels, clipset.licences, clipset.dsp, clipset.dsp_names, clipset.embeddings, clipset.audioset_scores)
        control_result = evaluate_labels(shuffled_set, folds=folds, epochs=epochs, abstention_threshold=abstention_threshold, seed=seed + 7, shuffled_control=False)
        control = {
            "yamnet_embedding_macro_f1_mean": control_result["aggregate"]["yamnet_embedding"]["macro_f1_mean"],
            "dsp_only_macro_f1_mean": control_result["aggregate"]["dsp_only"]["macro_f1_mean"],
        }
    return {
        "clips": len(clipset.clip_ids),
        "labels": label_names,
        "folds": folds,
        "licences": sorted(set(clipset.licences)),
        "abstention_threshold": abstention_threshold,
        "aggregate": aggregate,
        "per_fold": fold_reports,
        "shuffled_label_control": control,
    }


def render_report(payload: dict[str, object]) -> str:
    aggregate = payload["aggregate"]
    order = ["majority_baseline", "dsp_only", "audioset_concepts", "yamnet_embedding", "fusion"]
    rows = "\n".join(
        "| `{}` | {:.3f} ± {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
            name,
            aggregate[name]["macro_f1_mean"],
            aggregate[name]["macro_f1_std"],
            aggregate[name]["accuracy_mean"],
            aggregate[name]["balanced_accuracy_mean"],
            aggregate[name]["abstention_rate_mean"],
            aggregate[name]["selective_accuracy_mean"],
        )
        for name in order if name in aggregate
    )
    control = payload.get("shuffled_label_control", {})
    folds = "\n".join(
        "| {fold} | {train} | {test} | {majority_label} | {dsp_only:.3f} | {yamnet_embedding:.3f} |".format(**entry)
        for entry in payload["per_fold"]
    )
    return f"""# Multi-species baseline: giant otter function labels

Corpus: {payload['clips']} unique recordings, {len(payload['labels'])} function labels, licence {', '.join(payload['licences'])}.
Evaluation: {payload['folds']} stratified folds over clips.

## What this is not

This is **not** a cross-species result. Only one species in the verified set carries
functional labels, so the cross-species question stays open and is reported as
blocked in the README. The otter collection also has no session or individual key,
so folds cannot hold out a caller or a recording session: clip-level folds overstate
generalisation and the numbers below should be read with that in mind.

## Results

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
{rows}

Shuffled-label control on the same split: YAMNet embedding macro-F1 {control.get('yamnet_embedding_macro_f1_mean', 0):.3f}, measured features {control.get('dsp_only_macro_f1_mean', 0):.3f}. That is what chance looks like here.

## Per fold

| Fold | Train | Test | Majority label | DSP only | YAMNet embedding |
| ---: | ---: | ---: | --- | ---: | ---: |
{folds}

## Interpretation boundary

A prediction is an association between acoustics and a label someone else assigned
to a call. It is not a translation, and the labels are the authors' vocalization
types, not verified communicative function.
"""
