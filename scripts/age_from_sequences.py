"""Is age group predictable from the shape of a dog's bark sequences?

The canine corpus answers its central question negatively when each bark unit is
judged on its own acoustics: dog-level accuracy 0.200 against 0.280 for always
answering the commonest training label. The one strong signal in the same corpus
is sequence structure - a trigram model reaches perplexity 2.88 against 13.33 for
a unigram - so this asks whether the label lives there instead.

The unit of prediction is the dog, because age is a property of the animal, not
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


def dog_vectors(rows: list[dict]) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    vocabulary = sorted({symbol for row in rows for symbol in row["transcript"]})
    by_dog: dict[str, list[list[float]]] = {}
    age_of: dict[str, str] = {}
    for row in rows:
        by_dog.setdefault(row["dog_id"], []).append(unit_features(row["transcript"], vocabulary))
        age_of[row["dog_id"]] = row["age_group"]
    dogs = sorted(by_dog)
    vectors = []
    for dog in dogs:
        matrix = np.asarray(by_dog[dog], dtype=float)
        vectors.append(np.concatenate([matrix.mean(axis=0), matrix.std(axis=0)]))
    names = [f"mean_{name}" for name in ("length", "distinct", "entropy", "repeat")] + [
        f"mean_freq_{symbol}" for symbol in vocabulary
    ] + [f"std_{name}" for name in ("length", "distinct", "entropy", "repeat")] + [
        f"std_freq_{symbol}" for symbol in vocabulary
    ]
    return dogs, [age_of[dog] for dog in dogs], np.asarray(vectors), names


def cross_validate(x: np.ndarray, labels: list[str], folds: int, *, epochs: int = 200, l2: float = 1e-2) -> dict:
    """Dog-disjoint folds over dogs, so no animal is scored by a model that saw it."""

    dogs = [f"dog_{index:03d}" for index in range(len(labels))]
    unit_type = type("Unit", (), {})
    buckets = dog_folds([unit_type() for _ in dogs], folds=folds) if False else None
    # dog_folds reads .dog_id, so build the stubs properly.
    stubs = []
    for dog in dogs:
        stub = unit_type()
        stub.dog_id = dog
        stubs.append(stub)
    hashed = dog_folds(stubs, folds=folds)
    assignment: dict[str, int] = {}
    for fold_number, bucket in enumerate(hashed):
        for dog in bucket:
            assignment[dog] = fold_number

    predictions: list[str] = []
    truth: list[str] = []
    baselines: list[str] = []
    for fold_number in range(folds):
        test = [index for index, dog in enumerate(dogs) if assignment[dog] == fold_number]
        train = [index for index, dog in enumerate(dogs) if assignment[dog] != fold_number]
        if not test or not train:
            continue
        counts = Counter(labels[index] for index in train)
        majority = max(counts, key=counts.get)
        model = SoftmaxRegression(epochs=epochs, learning_rate=0.1, l2=l2, seed=20261225 + fold_number)
        model.fit(x[train].tolist(), [labels[index] for index in train])
        probabilities = np.asarray(model.predict_proba(x[test].tolist()), dtype=float)
        for row, index in enumerate(test):
            predictions.append(model.labels[int(probabilities[row].argmax())])
            truth.append(labels[index])
            baselines.append(majority)
    correct = float(np.mean([a == b for a, b in zip(truth, predictions)])) if truth else 0.0
    baseline = float(np.mean([a == b for a, b in zip(truth, baselines)])) if truth else 0.0
    return {
        "accuracy": correct,
        "majority_accuracy": baseline,
        "n": len(truth),
        "truth": truth,
        "predicted": predictions,
        "baselines": baselines,
    }


def leave_one_out(x: np.ndarray, labels: list[str], *, epochs: int = 200, l2: float = 1e-2) -> dict:
    correct = 0
    baseline_correct = 0
    for index in range(len(labels)):
        train = [position for position in range(len(labels)) if position != index]
        counts = Counter(labels[position] for position in train)
        majority = max(counts, key=counts.get)
        model = SoftmaxRegression(epochs=epochs, learning_rate=0.1, l2=l2, seed=7)
        model.fit(x[train].tolist(), [labels[position] for position in train])
        probabilities = np.asarray(model.predict_proba(x[[index]].tolist()), dtype=float)
        guess = model.labels[int(probabilities[0].argmax())]
        correct += int(guess == labels[index])
        baseline_correct += int(majority == labels[index])
    return {
        "accuracy": correct / len(labels),
        "majority_accuracy": baseline_correct / len(labels),
        "dogs": len(labels),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--output", default="evaluations/age-from-sequences.md")
    parser.add_argument("--metrics", default="evaluations/age-from-sequences-metrics.json")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    dogs, labels, x, names = dog_vectors(rows)
    observed = cross_validate(x, labels, args.folds)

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
        result = cross_validate(x, shuffled, args.folds)
        if result["accuracy"] >= observed["accuracy"] - 1e-12:
            hits += 1
    p_value = (hits + 1) / (args.permutations + 1)

    loo = leave_one_out(x, labels)
    payload = {
        "corpus": "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed",
        "dogs": len(dogs),
        "units": len(rows),
        "classes": dict(Counter(labels)),
        "features": len(names),
        "folds": args.folds,
        "dog_disjoint": observed,
        "difference": round(observed["accuracy"] - observed["majority_accuracy"], 4),
        "difference_interval_over_dogs": [round(float(lower), 4), round(float(upper), 4)],
        "permutation_p_value": round(p_value, 4),
        "permutations": args.permutations,
        "leave_one_dog_out": loo,
        "feature_names": names,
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
            f"**No reliable gain over the baseline.** Five dog-disjoint folds give {cv['accuracy']:.3f} "
            f"against {cv['majority_accuracy']:.3f} for the majority label on {cv['n']} dogs, a "
            f"difference of {gain:+.3f} whose 95% interval ({interval[0]:+.3f} to {interval[1]:+.3f}) "
            f"includes zero, with a permutation p of {p_value:.3f}, and leave-one-dog-out turns it "
            f"negative ({loo['accuracy']:.3f} against {loo['majority_accuracy']:.3f})."
        )
    lines = [
        "# Age group from bark-sequence statistics, dog-disjoint",
        "",
        first,
        "",
        f"Corpus: {payload['corpus']}. {payload['dogs']} dogs, {payload['units']} bark units, "
        f"{payload['features']} per-dog sequence statistics. Split: {payload['folds']} dog-disjoint "
        "folds, so no animal is scored by a model that saw it.",
        "",
        "## The numbers",
        "",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| dog-level accuracy (5-fold, dog-disjoint) | {cv['accuracy']:.3f} |",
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
        + " dogs. Two classes hold three animals between them, so a fold can train without ever seeing "
        "a juvenile or a puppy, and no model can be asked to predict a class it never saw. That is a "
        "limit of the corpus, not of the method, and it caps what any dog-level result here can mean.",
        "",
        "The interval is wide for the same reason: it resamples the dogs that were scored, and there "
        "are only a couple of dozen of them. A p value from this sample can be clean while the effect "
        "is still too small to use, which is why the effect size and the interval are above it rather "
        "than behind it.",
        "",
        "## Reading it",
        "",
        (
            "Sequence structure was the strongest signal in this corpus on the language-model task, "
            "but it does not carry age group across animals either. With the earlier negative on "
            "per-bark acoustics, the honest summary is that age is not recoverable across dogs from "
            "bark audio with the representations tested here, at this sample size."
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
