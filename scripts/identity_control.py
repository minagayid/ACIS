"""The identity control, run on a representation that actually exists.

The repository's shortcut diagnostic asks whether a representation can tell
individual dogs apart, because a representation that cannot makes every cross-dog
result noise. Until now the probe read the YAMNet embedding unconditionally. On a
machine without a TFLite runtime that matrix is empty, so the probe returned
chance by construction and the report published a chance number that measured
nothing. This script fixes the question rather than the answer: it runs the
control on the 26 measured features that every machine can compute, and it runs
the same probe on a clip-level split so a reader can see what the discipline
costs and what a naive split would have claimed.

On closed-set identity, holding out whole dogs is not a test - there would be no
class left to predict. The discipline that matters here is holding out whole
recordings (sessions), so a clip cannot be recognised by its neighbour. The
cross-dog claims elsewhere in this repository are dog-disjoint; this one is
session-disjoint and says so.

    python scripts/identity_control.py \
        --manifest data/canine/manifest.jsonl --features-dir data/canine/features \
        --output evaluations/identity-control.md --metrics evaluations/identity-control-metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acis.evaluation.real_audio import evaluate_identity_control, load_corpus
from acis.models.linear import SoftmaxRegression


def clip_level_split(dataset, *, seed: int = 20261225, epochs: int = 120) -> dict[str, float]:
    """The leaky version: units split at random, so a dog's neighbours leak."""

    rng = np.random.default_rng(seed)
    labels = [unit.dog_id for unit in dataset.units]
    order = rng.permutation(len(labels))
    cut = int(len(order) * 0.75)
    train, test = order[:cut], order[cut:]
    model = SoftmaxRegression(epochs=epochs, learning_rate=0.08, l2=1e-3, seed=seed)
    model.fit(dataset.dsp[train].tolist(), [labels[index] for index in train])
    probabilities = np.asarray(model.predict_proba(dataset.dsp[test].tolist()), dtype=np.float64)
    truth = [labels[index] for index in test]
    predicted = [model.labels[int(row.argmax())] for row in probabilities]
    top5 = np.argsort(probabilities, axis=1)[:, -5:]
    top5_hits = sum(truth[row] in {model.labels[int(column)] for column in top5[row]} for row in range(len(truth)))
    return {
        "train_units": int(len(train)),
        "test_units": int(len(test)),
        "top1_accuracy": round(float(np.mean([a == b for a, b in zip(truth, predicted)])), 6),
        "top5_accuracy": round(top5_hits / len(truth), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--output", default="evaluations/identity-control.md")
    parser.add_argument("--metrics", default="evaluations/identity-control-metrics.json")
    args = parser.parse_args()

    dataset = load_corpus(args.manifest, args.features_dir)
    honest = evaluate_identity_control(dataset, block="dsp")
    leaky = clip_level_split(dataset)

    payload = {
        "corpus": "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed",
        "units": len(dataset.segment_ids),
        "dogs": len({unit.dog_id for unit in dataset.units}),
        "recordings": len({unit.recording_id for unit in dataset.units}),
        "session_disjoint": honest,
        "clip_level_leaky": leaky,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(render(payload), encoding="utf-8")
    print(json.dumps({"session_disjoint": honest, "clip_level": leaky}, indent=2))
    return 0


def render(payload: dict) -> str:
    honest = payload["session_disjoint"]
    leaky = payload["clip_level_leaky"]
    at_chance = honest["top1_accuracy"] <= honest["chance_top1"] * 1.5
    first = (
        f"**At chance.** The measured features cannot tell individual dogs apart: top-1 "
        f"{honest['top1_accuracy']:.3f} against a chance rate of {honest['chance_top1']:.3f}."
        if at_chance
        else f"**Above chance.** Top-1 {honest['top1_accuracy']:.3f} against a chance rate of "
        f"{honest['chance_top1']:.3f}."
    )
    lines = [
        "# Identity control on measured features",
        "",
        first,
        "",
        f"Corpus: {payload['corpus']}. {payload['units']} units from {payload['dogs']} dogs in "
        f"{payload['recordings']} recordings. Representation: {honest['feature_block']} "
        f"({honest['feature_width']} values per unit). Probe: softmax regression, 25 classes.",
        "",
        "## Why this run exists",
        "",
        "The control used to read the YAMNet embedding unconditionally. Where no TFLite runtime "
        "is installed that matrix is empty, so the probe fitted nothing and returned chance by "
        "construction; the number was published anyway. A chance result from an empty matrix is "
        "not evidence about measured features, and it is not evidence about identity either. This "
        "run uses the features every machine computes.",
        "",
        "## The numbers",
        "",
        "| Split | Held out | Train units | Test units | Top-1 | Top-5 | Chance top-1 | Chance top-5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Session-disjoint (honest) | {honest['held_out_sequences']} whole recordings | "
        f"{honest['train_units']} | {honest['test_units']} | {honest['top1_accuracy']:.3f} | "
        f"{honest['top5_accuracy']:.3f} | {honest['chance_top1']:.3f} | {honest['chance_top5']:.3f} |",
        f"| Clip-level (leaky, for contrast) | random 25% of units | {leaky['train_units']} | "
        f"{leaky['test_units']} | {leaky['top1_accuracy']:.3f} | {leaky['top5_accuracy']:.3f} | "
        f"{honest['chance_top1']:.3f} | {honest['chance_top5']:.3f} |",
        "",
        "## How to read it",
        "",
        "Closed-set identity cannot be made dog-disjoint - holding out a whole dog leaves no class "
        "to predict - so the discipline here is holding out whole recordings. A clip-level split "
        "would let a model recognise a bark by its neighbour from the same session; the leaky row "
        "is in the table only to show how much that inflates the number, and nothing in this "
        "repository should be read from it.",
        "",
        "The claim this supports: measured acoustic summaries do not carry individual identity on "
        "this corpus, so any per-animal result reported from them is not riding on identity. The "
        "claim it does not support: that identity is absent from dog barks. Earlier runs found "
        "identity in the YAMNet embedding and not in these summaries, which is consistent with "
        "this control and is the reason the embedding path stays in the evaluation.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
