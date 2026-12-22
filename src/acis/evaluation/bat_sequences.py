"""Sequence analysis of Egyptian fruit bat calls.

Two questions, both answerable without pretending the syllables mean anything:

1. Do call sequences have structure a language model can learn and carry to
   recordings it never saw? (n-gram perplexity against a unigram model, with the
   same order-shuffled control used for bark units.)
2. Does the *order* of syllables carry information beyond how often each one
   appears? (emitter prediction from unigram counts versus unigram + bigram
   counts, on identical folds.)

The corpus is licensed CC BY-ND 4.0, so nothing computed from the audio is
committed: this module returns aggregate numbers and per-clip metadata only.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from acis.audio.syllables import segment_syllables, symbolise
from acis.audio.wav import read_wav
from acis.evaluation.metrics import macro_f1
from acis.evaluation.multispecies import stratified_folds
from acis.models.linear import SoftmaxRegression
from acis.nlp.ngram import NGramLanguageModel
from acis.nlp.transcripts import shuffled

LICENCE = "CC-BY-ND-4.0"


@dataclass(frozen=True)
class BatClip:
    clip_id: str
    emitter: str
    syllables: int
    duration_s: float
    sequence: tuple[str, ...] = ()


def load_subset(subset_json: str | Path, audio_dir: str | Path) -> list[BatClip]:
    rows = json.loads(Path(subset_json).read_text(encoding="utf-8"))
    audio_dir = Path(audio_dir)
    clips: list[BatClip] = []
    for row in rows:
        path = audio_dir / row["file"]
        if not path.exists():
            continue
        clip = read_wav(path, target_rate_hz=None)
        syllables = segment_syllables(clip.samples, clip.sample_rate_hz)
        clips.append(
            BatClip(
                clip_id=row["file"],
                emitter=str(row["emitter"]),
                syllables=len(syllables),
                duration_s=len(clip.samples) / clip.sample_rate_hz,
            )
        )
    return clips


def analyse(
    subset_json: str | Path,
    audio_dir: str | Path,
    *,
    symbols: int = 8,
    folds: int = 5,
    order: int = 2,
    bigram_min_count: int = 1,
    l2: float = 1e-3,
    seed: int = 20261222,
) -> dict[str, object]:
    rows = json.loads(Path(subset_json).read_text(encoding="utf-8"))
    audio_dir = Path(audio_dir)
    keep: list[dict[str, str]] = []
    syllable_lists = []
    durations: list[float] = []
    for row in rows:
        path = audio_dir / row["file"]
        if not path.exists():
            continue
        clip = read_wav(path, target_rate_hz=None)
        syllables = segment_syllables(clip.samples, clip.sample_rate_hz)
        if not syllables:
            continue
        syllable_lists.append(syllables)
        durations.append(len(clip.samples) / clip.sample_rate_hz)
        keep.append(row)
    if not keep:
        raise ValueError("no clips with syllables; check the audio directory")

    sequences, _ = symbolise(syllable_lists, k=symbols, seed=seed)
    emitters = [str(row["emitter"]) for row in keep]
    lengths = [len(sequence) for sequence in sequences]
    vocabulary = sorted({symbol for sequence in sequences for symbol in sequence})

    fold_indices = stratified_folds(emitters, folds=folds, seed=seed)
    lm_rows: list[dict[str, float]] = []
    prediction_rows: list[dict[str, float]] = []
    for fold_number, held_out in enumerate(fold_indices, start=1):
        held = set(held_out)
        train_sequences = [sequences[i] for i in range(len(sequences)) if i not in held]
        test_sequences = [sequences[i] for i in held_out]
        unigram = NGramLanguageModel(order=1).fit(train_sequences)
        model = NGramLanguageModel(order=order).fit(train_sequences)
        shuffled_test = [shuffled(sequence, seed=seed + index) for index, sequence in enumerate(test_sequences)]
        lm_rows.append(
            {
                "fold": float(fold_number),
                "unigram_perplexity": unigram.perplexity(test_sequences),
                "ngram_perplexity": model.perplexity(test_sequences),
                "ngram_perplexity_shuffled": model.perplexity(shuffled_test),
            }
        )

        bag_features, order_features = _features(sequences, vocabulary, bigram_min_count=bigram_min_count)
        train_index = [i for i in range(len(sequences)) if i not in held]
        test_index = sorted(held)
        majority = Counter(emitters[i] for i in train_index).most_common(1)[0][0]
        majority_hits = float(np.mean([emitters[i] == majority for i in test_index]))
        bag_model = SoftmaxRegression(epochs=120, l2=l2, seed=seed + fold_number).fit(
            bag_features[train_index].tolist(), [emitters[i] for i in train_index]
        )
        order_model = SoftmaxRegression(epochs=120, l2=l2, seed=seed + fold_number).fit(
            order_features[train_index].tolist(), [emitters[i] for i in train_index]
        )
        bag_predicted = bag_model.predict(bag_features[test_index].tolist())
        order_predicted = order_model.predict(order_features[test_index].tolist())
        truth = [emitters[i] for i in test_index]
        prediction_rows.append(
            {
                "fold": float(fold_number),
                "majority_accuracy": majority_hits,
                "bag_macro_f1": macro_f1(truth, bag_predicted, sorted(set(emitters))),
                "bag_accuracy": float(np.mean([a == b for a, b in zip(truth, bag_predicted)])),
                "order_macro_f1": macro_f1(truth, order_predicted, sorted(set(emitters))),
                "order_accuracy": float(np.mean([a == b for a, b in zip(truth, order_predicted)])),
            }
        )

    def mean(rows: list[dict[str, float]], key: str) -> float:
        return round(float(np.mean([row[key] for row in rows])), 4)

    return {
        "clips": len(keep),
        "emitters": len(set(emitters)),
        "licence": LICENCE,
        "symbols": symbols,
        "vocabulary": vocabulary,
        "folds": folds,
        "order": order,
        "bigram_min_count": bigram_min_count,
        "l2": l2,
        "syllables_per_clip_mean": round(float(np.mean(lengths)), 2),
        "syllables_per_clip_median": float(np.median(lengths)),
        "clips_with_one_syllable": int(sum(1 for length in lengths if length == 1)),
        "language_model": {
            "unigram_perplexity": mean(lm_rows, "unigram_perplexity"),
            "ngram_perplexity": mean(lm_rows, "ngram_perplexity"),
            "ngram_perplexity_shuffled": mean(lm_rows, "ngram_perplexity_shuffled"),
            "per_fold": [{key: round(value, 4) for key, value in row.items()} for row in lm_rows],
        },
        "emitter_prediction": {
            "majority_accuracy": mean(prediction_rows, "majority_accuracy"),
            "bag_macro_f1": mean(prediction_rows, "bag_macro_f1"),
            "bag_accuracy": mean(prediction_rows, "bag_accuracy"),
            "order_macro_f1": mean(prediction_rows, "order_macro_f1"),
            "order_accuracy": mean(prediction_rows, "order_accuracy"),
            "order_gain_macro_f1": round(mean(prediction_rows, "order_macro_f1") - mean(prediction_rows, "bag_macro_f1"), 4),
            "per_fold": [{key: round(value, 4) for key, value in row.items()} for row in prediction_rows],
        },
        "per_clip": [
            {"clip_id": keep[i]["file"], "emitter": emitters[i], "syllables": lengths[i], "sequence": " ".join(sequences[i])}
            for i in range(len(keep))
        ],
    }


def _features(
    sequences: list[list[str]],
    vocabulary: list[str],
    *,
    bigram_min_count: int = 1,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Unigram counts (bag) and unigram + bigram counts (order).

    ``bigram_min_count`` drops rare pairs. With a few hundred short sequences the
    bigram block is mostly singletons, and a sparse feature that appears once in
    training can only add noise; the option exists so that can be measured rather
    than assumed.
    """

    index = {symbol: position for position, symbol in enumerate(vocabulary)}
    counts: dict[tuple[str, str], int] = {}
    for sequence in sequences:
        for left, right in zip(sequence, sequence[1:]):
            counts[(left, right)] = counts.get((left, right), 0) + 1
    bigram_index: dict[tuple[str, str], int] = {}
    for pair, count in counts.items():
        if count >= bigram_min_count:
            bigram_index[pair] = len(bigram_index)
    bag = np.zeros((len(sequences), len(vocabulary)), dtype=np.float64)
    order = np.zeros((len(sequences), len(vocabulary) + len(bigram_index)), dtype=np.float64)
    for row, sequence in enumerate(sequences):
        for symbol in sequence:
            bag[row, index[symbol]] += 1.0
        for symbol in sequence:
            order[row, index[symbol]] += 1.0
        for left, right in zip(sequence, sequence[1:]):
            position = bigram_index.get((left, right))
            if position is not None:
                order[row, len(vocabulary) + position] += 1.0
    return bag, order


def render_report(payload: dict[str, object]) -> str:
    lm = payload["language_model"]
    prediction = payload["emitter_prediction"]
    return f"""# Egyptian fruit bat: call sequences as language

Corpus: {payload['clips']} clips from {payload['emitters']} emitters, licence {payload['licence']}.
Segmentation: adaptive energy threshold; {payload['syllables_per_clip_mean']} syllables per call on average (median {payload['syllables_per_clip_median']}), {payload['clips_with_one_syllable']} calls with a single syllable.
Symbols: {payload['symbols']} syllable clusters, {len(payload['vocabulary'])} observed in this subset.
Folds: {payload['folds']}, stratified by emitter; every fold holds out whole clips, not emitters.

## Interpretation boundary

Nothing here claims the syllables are words or that the calls carry meaning. It asks whether the
sequence of syllables is more predictable, and more informative, than the set of syllables alone.

## Language model over syllable sequences

| Model | Held-out perplexity |
| --- | ---: |
| unigram (order ignored) | {lm['unigram_perplexity']:.3f} |
| {payload['order']}-gram | {lm['ngram_perplexity']:.3f} |
| {payload['order']}-gram, order shuffled | {lm['ngram_perplexity_shuffled']:.3f} |

## Emitter prediction: does order add anything?

| Features | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| majority baseline | - | {prediction['majority_accuracy']:.3f} |
| syllable counts (bag) | {prediction['bag_macro_f1']:.3f} | {prediction['bag_accuracy']:.3f} |
| syllable counts + bigrams (order) | {prediction['order_macro_f1']:.3f} | {prediction['order_accuracy']:.3f} |

Order adds {prediction['order_gain_macro_f1']:+.3f} macro-F1 over the bag of syllables.

## What this corpus cannot show

- Ten emitters from one colony: a result here is about these bats, not bats.
- No context or behaviour labels in this release (the 10k subset carries emitter only),
  so this cannot test whether a sequence predicts what the caller was doing.
- Segmentation is a threshold on energy, not a phonetic segmentation: a different
  threshold would change the symbol strings, and the numbers should be read as
  sensitive to that choice.
"""
