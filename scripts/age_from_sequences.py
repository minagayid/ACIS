"""Are subject-level labels predictable from the shape of dog bark sequences?

The canine corpus answers its central question negatively when each bark unit is
judged on its own acoustics: dog-level accuracy 0.200 against 0.280 for always
answering the commonest training label. The one strong signal in the same corpus
is sequence structure - a trigram model reaches perplexity 2.88 against 13.33 for
a unigram - so this asks whether the label lives there instead.

The unit of prediction is the dog, because age and breed labels refer to the animal, not
of a single bark. Each dog is described by statistics of its own symbol sequences
(symbol frequencies, transitions, lengths), models are trained on some dogs and
scored on dogs they never saw, and the report carries the things a 25-dog sample
demands: the majority baseline on the same folds, an interval from resampling
dogs, a permutation test, and leave-one-dog-out.

    python scripts/age_from_sequences.py --manifest data/canine/manifest.jsonl \
        --output evaluations/age-from-sequences.md --metrics evaluations/age-from-sequences-metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from acis.evaluation.real_audio import dog_folds
from acis.models.linear import SoftmaxRegression


def unit_features(sequence: list[str], vocabulary: list[str]) -> list[float]:
    """A handful of sequence statistics for one bark unit."""

    length = len(sequence)
    counts = Counter(sequence)
    frequencies = [counts.get(symbol, 0) / length for symbol in vocabulary] if length else [0.0] * len(vocabulary)
    distinct = len(counts) / length if length else 0.0
    bigrams = Counter(zip(sequence, sequence[1:]))
    total = sum(bigrams.values())
    entropy = 0.0
    for count in bigrams.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    normalised_entropy = entropy / math.log2(max(2, total)) if total > 1 else 0.0
    repeat_rate = sum(1 for left, right in zip(sequence, sequence[1:]) if left == right) / max(1, length - 1)
    return [float(length), distinct, normalised_entropy, repeat_rate] + frequencies


def subject_sequences(rows: list[dict], task: str = "age_group") -> tuple[list[str], list[str], dict[str, list[list[str]]]]:
    """Validate one label per subject; no feature vocabulary is fitted here."""
    if task not in {"age_group", "breed"}:
        raise ValueError("unsupported subject label task")
    by_dog: dict[str, list[list[str]]] = {}
    age_of: dict[str, str] = {}
    segment_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("manifest row must be an object")
        # Full corpus manifests carry segment IDs. Reject reused IDs, but do
        # not mistake repeated symbols or multiple units of one dog for duplicates.
        if "segment_id" in row:
            segment = row["segment_id"]
            if not isinstance(segment, str) or not segment.strip():
                raise ValueError("invalid manifest segment ID")
            if segment.strip() in segment_ids:
                raise ValueError("duplicate manifest segment ID")
            segment_ids.add(segment.strip())
        dog, age, sequence = row.get("dog_id"), row.get(task), row.get("transcript")
        if not isinstance(dog, str) or not dog.strip() or not isinstance(age, str) or not age.strip():
            raise ValueError("missing subject ID or task label")
        if not isinstance(sequence, list) or not sequence or any(not isinstance(s, str) or not s.strip() for s in sequence):
            raise ValueError("invalid or empty sequence")
        if dog in age_of and age_of[dog] != age:
            raise ValueError("conflicting task labels for one subject; adjudicate manifest first")
        age_of[dog] = age
        by_dog.setdefault(dog, []).append(sequence)
    dogs = sorted(by_dog)
    if len(dogs) < 2:
        raise ValueError("need at least two distinct subjects")
    return dogs, [age_of[dog] for dog in dogs], by_dog


def prepare_fold(by_dog: dict, train: list[str], test: list[str]) -> dict:
    """Fit only on training-subject symbols, then transform both groups."""
    if not train or not test or len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError("nonempty unique subject lists required")
    if set(train) & set(test):
        raise ValueError("subject overlap between training and holdout")
    vocabulary = sorted({symbol for dog in train for sequence in by_dog[dog] for symbol in sequence})
    def transform(dogs):
        vectors = []
        for dog in dogs:
            matrix = np.asarray([unit_features(seq, vocabulary) for seq in by_dog[dog]], dtype=float)
            vectors.append(np.concatenate([matrix.mean(axis=0), matrix.std(axis=0)]))
        return np.asarray(vectors)
    names = [f"mean_{name}" for name in ("length", "distinct", "entropy", "repeat")] + [
        f"mean_freq_{symbol}" for symbol in vocabulary
    ] + [f"std_{name}" for name in ("length", "distinct", "entropy", "repeat")] + [
        f"std_freq_{symbol}" for symbol in vocabulary
    ]
    known = set(vocabulary)
    holdout_symbols = [symbol for dog in test for seq in by_dog[dog] for symbol in seq]
    return {"train": train, "test": test, "x_train": transform(train), "x_test": transform(test),
            "feature_names": names, "vocabulary": vocabulary,
            "heldout_unknown_fraction": (sum(s not in known for s in holdout_symbols) / len(holdout_symbols)
                                         if holdout_symbols else 0.0)}


def make_folds(dogs: list[str], by_dog: dict, folds: int) -> list[dict]:
    if not 2 <= folds <= len(dogs):
        raise ValueError("fold count must be between two and the number of subjects")
    # Use actual stable subject IDs (rather than positional aliases).
    stubs = [type("Unit", (), {"dog_id": dog})() for dog in dogs]
    buckets = dog_folds(stubs, folds=folds)
    return [prepare_fold(by_dog, [dog for dog in dogs if dog not in set(test)], test) for test in buckets]


def score_folds(plans: list[dict], label_of: dict[str, str], *, epochs: int = 200, l2: float = 1e-2,
                loo: bool = False) -> dict:
    predictions, truth, baselines, evaluated = [], [], [], []
    missing_class_count, one_class_folds = 0, 0
    for fold_number, plan in enumerate(plans):
        y_train = [label_of[dog] for dog in plan["train"]]
        counts = Counter(y_train)
        majority = max(counts, key=counts.get)
        if len(counts) == 1:
            guesses = [majority] * len(plan["test"])
            one_class_folds += 1
        else:
            model = SoftmaxRegression(epochs=epochs, learning_rate=0.1, l2=l2,
                                      seed=7 if loo else 20261225 + fold_number)
            model.fit(plan["x_train"].tolist(), y_train)
            probabilities = np.asarray(model.predict_proba(plan["x_test"].tolist()), dtype=float)
            guesses = [model.labels[int(row.argmax())] for row in probabilities]
        for dog, guess in zip(plan["test"], guesses):
            actual = label_of[dog]
            missing_class_count += int(actual not in counts)
            predictions.append(guess)
            truth.append(actual)
            baselines.append(majority)
            evaluated.append(dog)
    if sorted(evaluated) != sorted(label_of):
        raise ValueError("each subject must be evaluated exactly once")
    return {
        "accuracy": float(np.mean([a == b for a, b in zip(truth, predictions)])),
        "majority_accuracy": float(np.mean([a == b for a, b in zip(truth, baselines)])),
        "n": len(truth), "truth": truth, "predicted": predictions, "baselines": baselines,
        "subject_ids": evaluated, "heldout_class_absent_from_train": missing_class_count,
        "single_class_training_folds": one_class_folds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-label", help="Optional caller-declared corpus label; this evaluator does not verify provenance or rights")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--task", default="age_group", choices=["age_group", "breed"],
                        help="the per-dog label to predict from its sequence statistics")
    parser.add_argument("--output")
    parser.add_argument("--metrics")
    args = parser.parse_args()
    stem = "age" if args.task == "age_group" else "breed"
    args.output = args.output or f"evaluations/{stem}-from-sequences.md"
    args.metrics = args.metrics or f"evaluations/{stem}-from-sequences-metrics.json"

    manifest_bytes = Path(args.manifest).read_bytes()
    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    corpus_label = args.corpus_label.strip() if args.corpus_label else "Unspecified caller-supplied manifest"
    if not corpus_label or len(corpus_label) > 250 or any(c in corpus_label for c in "\r\n"):
        parser.error("--corpus-label must be a nonempty single line of at most 250 characters")
    if args.permutations < 1:
        parser.error('--permutations must be positive')
    dogs, labels, by_dog = subject_sequences(rows, args.task)
    label_of = dict(zip(dogs, labels))
    plans = make_folds(dogs, by_dog, args.folds)
    observed = score_folds(plans, label_of)

    # Interval on the difference, resampling dogs as pairs (model and baseline scored on
    # the same animal), so the interval is about the effect rather than about two accuracies.
    rng = np.random.default_rng(20261225)
    model_hits = np.asarray([truth == guess for truth, guess in zip(observed["truth"], observed["predicted"])])
    baseline_hits = np.asarray(
        [truth == baseline for truth, baseline in zip(observed["truth"], observed["baselines"])]
    )
    differences = []
    for _ in range(args.permutations):
        picks = rng.integers(0, len(model_hits), len(model_hits))
        differences.append(float(model_hits[picks].mean() - baseline_hits[picks].mean()))
    lower, upper = np.percentile(differences, [2.5, 97.5])

    # Permutation test on the label-to-dog assignment, full cross-validation each time.
    hits = 0
    for _ in range(args.permutations):
        shuffled = list(rng.permutation(labels))
        result = score_folds(plans, dict(zip(dogs, shuffled)))
        if result["accuracy"] >= observed["accuracy"] - 1e-12:
            hits += 1
    p_value = (hits + 1) / (args.permutations + 1)

    loo_plans = [prepare_fold(by_dog, [other for other in dogs if other != dog], [dog]) for dog in dogs]
    loo = score_folds(loo_plans, label_of, loo=True)
    loo['dogs'] = loo['n']
    # Subject IDs are internal coverage checks, not report fields.
    observed.pop('subject_ids')
    loo.pop('subject_ids')
    payload = {
        "corpus": corpus_label,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_bytes": len(manifest_bytes),
        "segment_id_metadata_complete": all("segment_id" in row for row in rows),
        "exact_audio_duplicates_verified": False,
        "corpus_provenance_verified": False,
        "corpus_reuse_rights_verified": False,
        "task": args.task,
        "dogs": len(dogs),
        "units": len(rows),
        "classes": dict(Counter(labels)),
        "features": max(len(plan["feature_names"]) for plan in plans),
        "feature_count_by_fold": [len(plan["feature_names"]) for plan in plans],
        "fold_protocol": "train-only-vocabulary; actual-subject-hash-v2",
        "folds": args.folds,
        "dog_disjoint": observed,
        "difference": round(observed["accuracy"] - observed["majority_accuracy"], 4),
        "difference_interval_over_dogs": [round(float(lower), 4), round(float(upper), 4)],
        "permutation_p_value": round(p_value, 4),
        "permutations": args.permutations,
        "leave_one_dog_out": loo,
        "feature_names_by_fold": [plan["feature_names"] for plan in plans],
        "heldout_unknown_fraction_by_fold": [plan["heldout_unknown_fraction"] for plan in plans],
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(render(payload), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("dogs", "classes", "difference", "difference_interval_over_dogs", "permutation_p_value")}, indent=2))
    print(json.dumps({"cv": {k: observed[k] for k in ("accuracy", "majority_accuracy", "n")}, "loo": loo}, indent=2))
    return 0


def render(payload: dict) -> str:
    cv = payload["dog_disjoint"]
    loo = payload["leave_one_dog_out"]
    gain = payload["difference"]
    interval = payload["difference_interval_over_dogs"]
    p_value = payload["permutation_p_value"]
    reliable = p_value <= 0.05 and interval[0] > 0 and loo["accuracy"] > loo["majority_accuracy"]
    if gain <= 0:
        first = (
            f"**Sequence statistics do not beat the baseline.** Dog-level accuracy "
            f"{cv['accuracy']:.3f} against {cv['majority_accuracy']:.3f} for always answering the "
            f"commonest training label, on {cv['n']} held-out dogs."
        )
    elif reliable:
        first = (
            f"**Sequence statistics beat the baseline.** Dog-level accuracy {cv['accuracy']:.3f} "
            f"against {cv['majority_accuracy']:.3f} for the majority label, on {cv['n']} held-out dogs, "
            f"a difference of {gain:+.3f} with a 95% interval of {interval[0]:+.3f} to {interval[1]:+.3f}."
        )
    else:
        first = (
            f"**No reliable gain over the baseline.** {payload['folds']} dog-disjoint folds give {cv['accuracy']:.3f} "
            f"against {cv['majority_accuracy']:.3f} for the majority label on {cv['n']} dogs, a "
            f"difference of {gain:+.3f}; 95% interval {interval[0]:+.3f} to {interval[1]:+.3f}, "
            f"permutation p {p_value:.3f}, and leave-one-dog-out "
            f"{loo['accuracy']:.3f} against {loo['majority_accuracy']:.3f}."
        )
    lines = [
        f"# {payload['task'].replace('_', ' ').capitalize()} from bark-sequence statistics, dog-disjoint",
        "",
        first,
        "",
        f"Corpus: {payload['corpus']}. {payload['dogs']} dogs, {payload['units']} bark units, "
        f"up to {payload['features']} per-dog sequence statistics. Split: {payload['folds']} dog-disjoint "
        "folds, with vocabulary fitted on training subjects only. Actual subject IDs determine folds; "
        "results are not directly comparable to older globally fitted positional splits.",
        f"Manifest SHA-256: `{payload['manifest_sha256']}` ({payload['manifest_bytes']} bytes). "
        "Corpus identification is caller-declared; provenance and reuse rights are not verified by this evaluator.",
        f"Segment ID metadata complete: {payload['segment_id_metadata_complete']}. "
        "Duplicate supplied segment IDs are refused; audio identity and near-duplicates are not verified.",
        f"Held-out subjects whose class was absent in training: {cv['heldout_class_absent_from_train']}. "
        f"Single-class training folds use the majority baseline: {cv['single_class_training_folds']}.",
        "",
        "## The numbers",
        "",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| dog-level accuracy ({payload['folds']}-fold, dog-disjoint) | {cv['accuracy']:.3f} |",
        f"| majority baseline, same folds | {cv['majority_accuracy']:.3f} |",
        f"| difference | {gain:+.3f} |",
        f"| 95% interval on that difference, resampling dogs | {payload['difference_interval_over_dogs'][0]:+.3f} to {payload['difference_interval_over_dogs'][1]:+.3f} |",
        f"| permutation test ({payload['permutations']} shuffles of the labels across dogs) | p = {payload['permutation_p_value']:.3f} |",
        f"| leave-one-dog-out accuracy | {loo['accuracy']:.3f} (baseline {loo['majority_accuracy']:.3f}, {loo['dogs']} dogs) |",
        "",
        "## What the sample can and cannot support",
        "",
        "There are "
        + ", ".join(f"{count} {name}" for name, count in sorted(payload["classes"].items(), key=lambda item: -item[1]))
        + " dogs. The largest class contains "
        + f"{max(payload['classes'].values())} of {payload['dogs']} animals. "
        + f"The model scores {round(cv['accuracy'] * cv['n'])} of {cv['n']} dogs, versus "
        + f"{round(cv['majority_accuracy'] * cv['n'])} for the same-fold baseline. "
        + "A fold may have no examples of a held-out class. Those subjects remain in the denominator; "
        "this limits what the result can mean.",
        "",
        "The interval is wide for the same reason: it resamples the dogs that were scored, and there "
        "are only a couple of dozen of them. A p value from this sample can be clean while the effect "
        "is still too small to use, which is why the effect size and the interval are above it rather "
        "than behind it.",
        "",
        "## Reading it",
        "",
        (
            f"This evaluation has not established reliable {payload['task'].replace('_', ' ')} prediction "
            "across dogs using the tested representations and sample. No language or translation claim."
            if not reliable
            else "The gain survives the interval and the leave-one-dog-out row, so it is worth "
            "building on; the sample is still small enough that a second corpus should confirm it "
            "before any claim is made outside this dataset."
        ),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
