"""What the abstention threshold actually buys, on real labelled audio.

The service abstains when its top probability falls below a threshold: 0.55 in
the shipped artifact, 0.6 as the CLI default. Nobody has measured what that
costs. On the canine corpus the age-group model abstains on about 95% of units
at 0.6, which is either the honest behaviour of a model that does not know these
animals or a default set without evidence.

This script answers that with real, licensed, labelled audio: dog-disjoint folds,
one model per fold, probabilities kept, then every threshold scored on the same
probabilities. It reports coverage (how many units get an answer), selective
accuracy (how often that answer is right), and the same two numbers for the
majority baseline at identical coverage, so a reader can see whether the model's
confidences carry any information beyond "I am often wrong".

    python scripts/abstention_sweep.py \
        --manifest data/canine/manifest.jsonl --features-dir data/canine/features \
        --output evaluations/abstention-sweep.md --metrics evaluations/abstention-sweep-metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acis.evaluation.metrics import macro_f1
from acis.evaluation.real_audio import _labels_for, dog_folds, load_corpus
from acis.models.linear import SoftmaxRegression

THRESHOLDS = [round(0.05 * step, 2) for step in range(0, 20)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--task", default="age_group", choices=["age_group", "breed", "sequence_position"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--output", default="evaluations/abstention-sweep.md")
    parser.add_argument("--metrics", default="evaluations/abstention-sweep-metrics.json")
    args = parser.parse_args()

    dataset = load_corpus(args.manifest, args.features_dir)
    if dataset.dsp.shape[1] == 0:
        raise SystemExit("no measured features in this feature store")
    labels = _labels_for(dataset.units, args.task)
    label_names = sorted(set(labels))
    fold_dogs = dog_folds(dataset.units, folds=args.folds)

    fold_results = []
    for fold_number, held_out in enumerate(fold_dogs, start=1):
        held = set(held_out)
        train = [index for index, unit in enumerate(dataset.units) if unit.dog_id not in held]
        test = [index for index, unit in enumerate(dataset.units) if unit.dog_id in held]
        if not train or not test:
            continue
        model = SoftmaxRegression(epochs=args.epochs, learning_rate=0.08, l2=1e-3, seed=20261222 + fold_number)
        model.fit(dataset.dsp[train].tolist(), [labels[index] for index in train])
        probabilities = np.asarray(model.predict_proba(dataset.dsp[test].tolist()), dtype=np.float64)
        truth = [labels[index] for index in test]
        dogs = [dataset.units[index].dog_id for index in test]
        # The majority label of the training dogs, scored at the same coverage.
        counts: dict[str, int] = {}
        for index in train:
            counts[labels[index]] = counts.get(labels[index], 0) + 1
        majority = max(counts, key=counts.get)
        fold_results.append(
            {
                "fold": fold_number,
                "truth": truth,
                "dogs": dogs,
                "probabilities": probabilities,
                "majority": majority,
                "model_labels": list(model.labels),
                "label_names": label_names,
            }
        )

    sweep = []
    for threshold in THRESHOLDS:
        kept = 0
        correct = 0
        majority_correct = 0
        kept_truth: list[str] = []
        kept_predicted: list[str] = []
        for result in fold_results:
            probabilities = result["probabilities"]
            confidence = probabilities.max(axis=1)
            predicted = [result["model_labels"][int(index)] for index in probabilities.argmax(axis=1)]
            for index, truth in enumerate(result["truth"]):
                if confidence[index] < threshold:
                    continue
                kept += 1
                correct += int(predicted[index] == truth)
                majority_correct += int(result["majority"] == truth)
                kept_truth.append(truth)
                kept_predicted.append(predicted[index])
        total = sum(len(result["truth"]) for result in fold_results)
        sweep.append(
            {
                "threshold": threshold,
                "coverage": round(kept / total, 4) if total else 0.0,
                "answered": kept,
                "selective_accuracy": round(correct / kept, 4) if kept else None,
                "majority_accuracy_at_same_coverage": round(majority_correct / kept, 4) if kept else None,
                "selective_macro_f1": round(macro_f1(kept_truth, kept_predicted, label_names), 4) if kept else None,
            }
        )

    payload = {
        "corpus": "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed",
        "task": args.task,
        "labels": label_names,
        "units": len(dataset.segment_ids),
        "dogs": len({unit.dog_id for unit in dataset.units}),
        "folds": len(fold_results),
        "model": "SoftmaxRegression over 26 measured features, one model per fold",
        "sweep": sweep,
        "current_defaults": {"cli_default": 0.6, "shipped_artifact": 0.55},
    }

    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(render(payload), encoding="utf-8")
    print(json.dumps({row["threshold"]: row["coverage"] for row in sweep}, indent=0))
    print(json.dumps([row for row in sweep if row["threshold"] in (0.55, 0.6)], indent=2))
    return 0


def render(payload: dict) -> str:
    rows = payload["sweep"]
    usable = [row for row in rows if row["selective_accuracy"] is not None]
    best = max(usable, key=lambda row: (row["selective_accuracy"], row["coverage"])) if usable else None
    at_default = next((row for row in rows if row["threshold"] == 0.6), None)
    lines = [
        "# What the abstention threshold buys",
        "",
        f"Corpus: {payload['corpus']}. {payload['units']} units from {payload['dogs']} dogs, "
        f"{payload['folds']} dog-disjoint folds, task `{payload['task']}`. "
        f"Model: {payload['model']}.",
        "",
        "Every row is the same set of held-out probabilities, cut at a different threshold. "
        "Coverage is the share of held-out units the model answers; selective accuracy is how "
        "often those answers are right; the majority column is what a model that always said the "
        "commonest training label would score on exactly the same units.",
        "",
        "| Threshold | Coverage | Answered | Selective accuracy | Majority at same coverage | Selective macro-F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["selective_accuracy"] is None:
            lines.append(f"| {row['threshold']:.2f} | {row['coverage'] * 100:.1f}% | 0 | - | - | - |")
            continue
        lines.append(
            f"| {row['threshold']:.2f} | {row['coverage'] * 100:.1f}% | {row['answered']} | "
            f"{row['selective_accuracy'] * 100:.1f}% | {row['majority_accuracy_at_same_coverage'] * 100:.1f}% | "
            f"{row['selective_macro_f1']:.3f} |"
        )
    lines += ["", "## Reading it", ""]
    if best:
        lines.append(
            f"The best selective accuracy in the sweep is {best['selective_accuracy'] * 100:.1f}% at "
            f"threshold {best['threshold']:.2f}, answering {best['coverage'] * 100:.1f}% of units "
            f"({best['answered']} of them)."
        )
    if at_default and at_default["selective_accuracy"] is not None:
        lines.append(
            f"At the CLI default of 0.60 the model answers {at_default['coverage'] * 100:.1f}% of units "
            f"and is right {at_default['selective_accuracy'] * 100:.1f}% of the time, against "
            f"{at_default['majority_accuracy_at_same_coverage'] * 100:.1f}% for the majority label on "
            "the same units."
        )
    lines += [
        "",
        "A threshold is only worth tuning if confidence tracks correctness. Where the selective "
        "column sits at or below the majority column, the confidences are not carrying information "
        "about this task and the threshold is not the thing to fix - the features are.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
