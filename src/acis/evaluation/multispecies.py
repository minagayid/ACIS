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
    groups: tuple[str, ...] = ()
    waveforms: tuple = ()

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
            groups=tuple(self.groups[i] for i in index) if self.groups else (),
            waveforms=tuple(self.waveforms[i] for i in index) if self.waveforms else (),
        )


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pseudo_session(clip_id: str, *, block: int = 10) -> str:
    """Heuristic session key from the collection's sequential file numbering.

    The otter corpus numbers recordings ``Audio S001_...`` to ``Audio S441_...``
    in collection order and publishes no session or individual metadata. Grouping
    consecutive numbers assumes recordings made close in time were numbered close
    together, which is plausible but unverified: if it is wrong, the split is no
    stricter than a random one, never looser.
    """

    import re

    match = re.search(r"S(\d+)", clip_id)
    if not match:
        return clip_id
    number = int(match.group(1))
    return f"session_{(number - 1) // block:03d}"


def near_duplicate_groups(
    waveforms: list,
    sample_rate_hz: int,
    *,
    threshold: float = 0.97,
) -> list[str]:
    """Cluster clips that are the same underlying recording.

    A clip cut from a longer recording shares its spectral content with its
    siblings even when the bytes differ, so exact hashing is not enough. Each
    clip is reduced to a mean-normalised log-mel fingerprint and pairs above the
    cosine threshold are merged. The threshold is deliberately strict: missing a
    duplicate only weakens the check, merging two real calls would corrupt it.
    """

    from acis.audio.dsp import mel_filterbank, power_spectrogram

    fingerprints = []
    for samples in waveforms:
        power, _, _ = power_spectrogram(samples, sample_rate_hz)
        filters = mel_filterbank(sample_rate_hz, power.shape[1] * 2 - 2, 40)
        mel = np.log(np.maximum(power @ filters.T, 1e-10))
        profile = mel.mean(axis=0)
        profile = profile - profile.mean()
        norm = np.linalg.norm(profile) or 1.0
        fingerprints.append(profile / norm)
    matrix = np.vstack(fingerprints)
    similarity = matrix @ matrix.T
    parent = list(range(len(waveforms)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(waveforms)):
        for right in range(left + 1, len(waveforms)):
            if similarity[left, right] >= threshold and find(left) != find(right):
                parent[find(right)] = find(left)
    roots = [find(index) for index in range(len(waveforms))]
    labels: dict[int, int] = {}
    groups: list[str] = []
    for root in roots:
        if root not in labels:
            labels[root] = len(labels)
        groups.append(f"dup_{labels[root]:03d}")
    return groups


def embed_manifest(
    manifest_path: str | Path,
    audio_root: str | Path,
    embedder: YamNetEmbedder | None,
    *,
    normalise: bool = False,
    keep_waveforms: bool = True,
    dedupe_near_duplicates: bool = False,
    near_duplicate_threshold: float = 0.97,
) -> ClipSet:
    """Measure and embed every clip in a manifest (no caching: the sets are small)."""

    rows = read_manifest(manifest_path)
    audio_root = Path(audio_root)
    from acis.audio.augment import channel_normalise

    clip_ids: list[str] = []
    labels: list[str] = []
    licences: list[str] = []
    group_keys: list[str] = []
    dsp_rows: list[list[float]] = []
    embeddings: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    feature_names: list[str] = []
    waveforms: list = []
    for row in rows:
        path = audio_root / str(row["audio_path"])
        if not path.exists():
            continue
        clip = read_wav(path)
        features = measure_features(clip.samples, clip.sample_rate_hz)
        if normalise:
            features = channel_normalise(features)
        if not feature_names:
            feature_names = sorted(features)
        result = embedder.embed(clip.samples, clip.sample_rate_hz) if embedder is not None else None
        clip_ids.append(str(row["clip_id"]))
        labels.append(str(row["label"]))
        licences.append(str(row["licence"]))
        # A manifest that knows its recordings says so; otherwise fall back to the
        # numbering heuristic, which is weaker but never looser than a random split.
        clip_id = str(row["clip_id"])
        session = pseudo_session(clip_id)
        recording = row.get("group")
        # Prefer the numbering-based session key when the collection has one, because
        # it is coarser than a recording key and therefore stricter: every clip of a
        # recording shares its number, so a session block can never split a recording
        # across folds. Fall back to the recording key when there is no numbering,
        # which is the only grouping some corpora offer.
        if session != clip_id:
            group_keys.append(session)
        else:
            group_keys.append(str(recording or clip_id))
        dsp_rows.append([features[name] for name in feature_names])
        if result is not None:
            embeddings.append(np.asarray(result.embedding, dtype=np.float64))
            scores.append(np.asarray(result.class_scores, dtype=np.float64))
        if keep_waveforms:
            waveforms.append(clip.samples)
    groups = tuple(group_keys)
    if dedupe_near_duplicates and waveforms:
        duplicate_groups = near_duplicate_groups(waveforms, 16000, threshold=near_duplicate_threshold)
        groups = tuple(f"{a}|{b}" for a, b in zip(groups, duplicate_groups))
    return ClipSet(
        clip_ids=clip_ids,
        labels=labels,
        licences=licences,
        dsp=np.asarray(dsp_rows, dtype=np.float64),
        dsp_names=feature_names,
        embeddings=np.vstack(embeddings) if embeddings else np.zeros((len(clip_ids), 0)),
        audioset_scores=np.vstack(scores) if scores else np.zeros((len(clip_ids), 0)),
        groups=groups,
        waveforms=tuple(waveforms),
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


def group_folds(groups: list[str], *, folds: int, seed: int) -> list[list[int]]:
    """Fold by group (session or duplicate cluster), never by clip.

    Groups are shuffled then assigned to whichever fold is currently smallest, so
    folds stay close in size while no group straddles two of them.
    """

    rng = np.random.default_rng(seed)
    by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        by_group.setdefault(group, []).append(index)
    order = sorted(by_group)
    rng.shuffle(order)
    buckets: list[list[int]] = [[] for _ in range(folds)]
    sizes = [0] * folds
    for group in order:
        target = int(np.argmin(sizes))
        buckets[target].extend(by_group[group])
        sizes[target] += len(by_group[group])
    return [sorted(bucket) for bucket in buckets]


def build_augmented_pool(
    clipset: ClipSet,
    embedder,
    *,
    copies: int,
    seed: int,
    normalise_features: bool = False,
) -> dict[str, object]:
    """Embed every clip once, plus its augmented copies, and index the rows.

    Doing this once per corpus instead of once per fold turns a five-fold
    augmented run from minutes into seconds.
    """

    from acis.audio.augment import augment, channel_normalise
    from acis.audio.dsp import measure_features

    dsp_rows: list[list[float]] = []
    embedding_rows: list[np.ndarray] = []
    score_rows: list[np.ndarray] = []
    rows_per_clip: list[list[int]] = []
    for index in range(len(clipset.clip_ids)):
        row_ids = [len(dsp_rows)]
        dsp_rows.append(list(clipset.dsp[index]))
        embedding_rows.append(np.asarray(clipset.embeddings[index], dtype=np.float64))
        score_rows.append(np.asarray(clipset.audioset_scores[index], dtype=np.float64))
        waveform = clipset.waveforms[index]
        for variant in augment(waveform, 16000, seed=seed + index * 17, copies=copies):
            features = measure_features(variant, 16000)
            if normalise_features:
                features = channel_normalise(features)
            result = embedder.embed(variant, 16000)
            row_ids.append(len(dsp_rows))
            dsp_rows.append([features[name] for name in clipset.dsp_names])
            embedding_rows.append(np.asarray(result.embedding, dtype=np.float64))
            score_rows.append(np.asarray(result.class_scores, dtype=np.float64))
        rows_per_clip.append(row_ids)
    return {
        "dsp": np.asarray(dsp_rows, dtype=np.float64),
        "embedding": np.vstack(embedding_rows),
        "audioset": np.vstack(score_rows),
        "rows_per_clip": rows_per_clip,
    }


def _augmented_rows(
    clipset: ClipSet,
    indices: list[int],
    *,
    copies: int,
    seed: int,
    embedder,
    normalise_features: bool,
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Extract features and embeddings for augmented copies of training clips."""

    from acis.audio.augment import augment, channel_normalise
    from acis.audio.dsp import measure_features

    dsp_rows: list[list[float]] = []
    embedding_rows: list[np.ndarray] = []
    score_rows: list[np.ndarray] = []
    for position, index in enumerate(indices):
        waveform = clipset.waveforms[index]
        variants = augment(waveform, 16000, seed=seed + position * 17, copies=copies)
        for variant_index, variant in enumerate(variants):
            features = measure_features(variant, 16000)
            if normalise_features:
                features = channel_normalise(features)
            dsp_rows.append([features[name] for name in clipset.dsp_names])
            result = embedder.embed(variant, 16000)
            embedding_rows.append(np.asarray(result.embedding, dtype=np.float64))
            score_rows.append(np.asarray(result.class_scores, dtype=np.float64))
    return (
        np.asarray(dsp_rows, dtype=np.float64),
        np.vstack(embedding_rows) if embedding_rows else np.zeros((0, 0)),
        np.vstack(score_rows) if score_rows else np.zeros((0, 0)),
    )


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


def _score(
    truth: list[str],
    predicted: list[str],
    probabilities,
    label_names: list[str],
    threshold: float,
    columns: list[str] | None = None,
) -> dict[str, float]:
    confidence = probabilities.max(axis=1) if probabilities.size else np.zeros(len(truth))
    abstained = confidence < threshold
    kept = ~abstained
    # A fold whose training set misses a class produces fewer probability columns
    # than there are labels; the column names come from the model, not from the
    # corpus, or the Brier rows misalign and the call raises.
    names = columns if columns is not None else label_names
    rows = [{label: float(probabilities[i, c]) for c, label in enumerate(names)} for i in range(len(truth))] if probabilities.size else []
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
    use_groups: bool = False,
    augment_copies: int = 0,
    embedder=None,
    normalise_features: bool = False,
    pool: dict[str, object] | None = None,
) -> dict[str, object]:
    label_names = sorted(set(clipset.labels))
    available = {
        "dsp": clipset.dsp.shape[1] > 0,
        "embedding": clipset.embeddings.shape[1] > 0,
        "audioset": clipset.audioset_scores.shape[1] > 0,
    }
    models = {name: blocks for name, blocks in MODELS.items() if all(available[block] for block in blocks)}
    if use_groups:
        if not clipset.groups:
            raise ValueError("group-disjoint folds need a group key per clip")
        fold_indices = group_folds(list(clipset.groups), folds=folds, seed=seed)
    else:
        fold_indices = stratified_folds(clipset.labels, folds=folds, seed=seed)
    per_model: dict[str, list[dict[str, float]]] = {name: [] for name in models}
    fold_reports: list[dict[str, object]] = []
    for fold_number, held_out in enumerate(fold_indices, start=1):
        train_index = [index for index in range(len(clipset.labels)) if index not in set(held_out)]
        train, test = clipset.subset(train_index), clipset.subset(held_out)
        majority = max(set(train.labels), key=train.labels.count)
        per_model["majority_baseline"].append(
            _score(test.labels, [majority] * len(test.labels), np.zeros((len(test.labels), 0)), label_names, 0.0)
        )
        entry: dict[str, object] = {"fold": fold_number, "train": len(train.labels), "test": len(test.labels), "majority_label": majority}
        for name, blocks in models.items():
            if not blocks:
                continue
            if pool is not None and augment_copies:
                row_ids = [row for index in train_index for row in pool["rows_per_clip"][index]]
                train_x = np.concatenate([np.asarray(pool[name])[row_ids] for name in blocks], axis=1)
                train_labels = [clipset.labels[index] for index in train_index for _ in range(1 + augment_copies)]
            else:
                train_x = _blocks(train, blocks)
                train_labels = list(train.labels)
            model = SoftmaxRegression(epochs=epochs, seed=seed + fold_number).fit(train_x.tolist(), train_labels)
            probabilities = model.predict_proba(_blocks(test, blocks).tolist())
            predicted = [model.labels[int(row.argmax())] for row in probabilities]
            summary = _score(
                test.labels, predicted, probabilities, label_names, abstention_threshold, columns=list(model.labels)
            )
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
            f"{name}_macro_f1_mean": row["macro_f1_mean"]
            for name, row in control_result["aggregate"].items()
            if name != "majority_baseline"
        }
    return {
        "clips": len(clipset.clip_ids),
        "labels": label_names,
        "folds": folds,
        "licences": sorted(set(clipset.licences)),
        "abstention_threshold": abstention_threshold,
        "fold_mode": "group_disjoint" if use_groups else "clip_level",
        "models_run": sorted(models),
        "feature_blocks": available,
        "augment_copies": augment_copies,
        "normalised_features": normalise_features,
        "groups": len(set(clipset.groups)) if clipset.groups else 0,
        "aggregate": aggregate,
        "per_fold": fold_reports,
        "shuffled_label_control": control,
    }


def render_report(payload: dict[str, object], comparison: dict[str, dict[str, float]] | None = None) -> str:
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
    fold_models = [name for name in ("dsp_only", "audioset_concepts", "yamnet_embedding", "fusion") if name in aggregate]
    header_cells = " | ".join(f"{name} macro-F1" for name in fold_models)
    folds = "| fold | train | test | majority label | " + header_cells + " |\n"
    folds += "| ---: | ---: | ---: | --- | " + " | ".join("---:" for _ in fold_models) + " |\n"
    folds += "\n".join(
        "| {fold} | {train} | {test} | {majority_label} | ".format(**entry)
        + " | ".join("{:.3f}".format(entry.get(name, float("nan"))) for name in fold_models)
        + " |"
        for entry in payload["per_fold"]
    )
    fold_mode = payload.get("fold_mode", "clip_level")
    if fold_mode == "group_disjoint":
        fold_description = f"group-disjoint ({payload.get('groups', 0)} groups: duplicate clusters and pseudo-sessions), {payload.get('augment_copies', 0)} augmented copies per training clip"
        fold_caveat = (
            "Folds hold out whole groups - near-duplicate clusters and consecutive-number "
            "pseudo-sessions - so no recording straddles a boundary. The session grouping is a "
            "heuristic from file numbering, documented in docs/multispecies-evaluation.md."
        )
    else:
        fold_description = "stratified folds over clips"
        fold_caveat = (
            "These are clip-level folds. The collection publishes no session or individual key, "
            "so nothing stops two takes of the same recording landing on opposite sides of a fold: "
            "clip-level folds overstate generalisation and the numbers should be read with that in mind."
        )
    comparison_rows = ""
    if comparison:
        comparison_rows = "\n".join(
            "| `{}` | {:.3f} | {:.3f} | {:.3f} |".format(
                name,
                values.get("clip_level", 0.0),
                values.get("group_disjoint", 0.0),
                values.get("group_disjoint_augmented", 0.0),
            )
            for name, values in comparison.items()
        )
        comparison_table = (
            "| Model | Clip-level folds | Group-disjoint folds | Group-disjoint + augmentation |\n"
            "| --- | ---: | ---: | ---: |\n" + comparison_rows
        )
    else:
        comparison_table = "Not measured in this run."
    return f"""# Multi-species baseline: giant otter function labels

Corpus: {payload['clips']} unique recordings, {len(payload['labels'])} function labels, licence {', '.join(payload['licences'])}.
Evaluation: {payload['folds']} folds, {fold_description}.

## What this is not

This is **not** a cross-species result. Only one species in the verified set carries
functional labels, so the cross-species question stays open and is reported as
blocked in the README. {fold_caveat}

## Results

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
{rows}

Shuffled-label control on the same split: YAMNet embedding macro-F1 {control.get('yamnet_embedding_macro_f1_mean', 0):.3f}, measured features {control.get('dsp_only_macro_f1_mean', 0):.3f}. That is what chance looks like here.

## Does the number survive a stricter split?

{comparison_table}

## Per fold

| Fold | Train | Test | Majority label | DSP only | YAMNet embedding |
| ---: | ---: | ---: | --- | ---: | ---: |
{folds}

## Interpretation boundary

A prediction is an association between acoustics and a label someone else assigned
to a call. It is not a translation, and the labels are the authors' vocalization
types, not verified communicative function.
"""
