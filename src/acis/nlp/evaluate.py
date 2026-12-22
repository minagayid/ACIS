"""Dog-disjoint evaluation of language models over bark-unit transcripts.

The question is not "does the dog speak English". It is the narrower, testable
one: do bark-unit symbol sequences have structure that a language model can
learn and carry to dogs it never saw? Three comparisons answer it:

* a unigram model ignores order entirely;
* a trigram model and a small neural model use context;
* a shuffled control destroys order inside each held-out sequence, so if the
  contextual models beat the unigram model only on real sequences and lose that
  advantage on shuffled ones, the structure is in the sequence, not in the
  token frequencies.
"""

from __future__ import annotations

import numpy as np

from acis.dataset.canine import CanineUnit
from acis.evaluation.real_audio import dog_folds
from acis.nlp.ngram import NGramLanguageModel, NeuralLanguageModel
from acis.nlp.transcripts import corpus_statistics, shuffled


def evaluate_transcript_lm(
    units: list[CanineUnit],
    *,
    folds: int = 5,
    order: int = 3,
    epochs: int = 30,
    seed: int = 20261222,
) -> dict[str, object]:
    sequences = [list(unit.transcript) for unit in units]
    statistics = corpus_statistics(sequences)
    fold_dogs = dog_folds(units, folds=folds)
    dog_index: dict[str, list[int]] = {}
    for index, unit in enumerate(units):
        dog_index.setdefault(unit.dog_id, []).append(index)

    per_fold: list[dict[str, float]] = []
    for fold_number, held_out in enumerate(fold_dogs, start=1):
        held = set(held_out)
        train_sequences = [sequences[i] for i, unit in enumerate(units) if unit.dog_id not in held]
        test_sequences = [sequences[i] for i, unit in enumerate(units) if unit.dog_id in held]
        unigram = NGramLanguageModel(order=1, smoothing=0.1).fit(train_sequences)
        trigram = NGramLanguageModel(order=order, smoothing=0.1).fit(train_sequences)
        neural = NeuralLanguageModel(epochs=epochs, seed=seed + fold_number).fit(train_sequences)
        shuffled_sequences = [shuffled(sequence, seed=seed + fold_number + index) for index, sequence in enumerate(test_sequences)]
        per_fold.append(
            {
                "fold": float(fold_number),
                "train_units": float(len(train_sequences)),
                "test_units": float(len(test_sequences)),
                "held_out_dogs": float(len(held_out)),
                "unigram_perplexity": unigram.perplexity(test_sequences),
                "ngram_perplexity": trigram.perplexity(test_sequences),
                "neural_perplexity": neural.perplexity(test_sequences),
                "ngram_perplexity_shuffled": trigram.perplexity(shuffled_sequences),
                "neural_perplexity_shuffled": neural.perplexity(shuffled_sequences),
                "unigram_perplexity_shuffled": unigram.perplexity(shuffled_sequences),
            }
        )

    def mean(key: str) -> float:
        return round(float(np.mean([row[key] for row in per_fold])), 4)

    return {
        "task": "bark_unit_transcript_language_modelling",
        "order": order,
        "folds": folds,
        "vocabulary": statistics.vocabulary,
        "units": statistics.units,
        "tokens": statistics.tokens,
        "mean_sequence_length": statistics.mean_length,
        "median_sequence_length": statistics.median_length,
        "distinct_bigrams": statistics.distinct_bigrams,
        "distinct_trigrams": statistics.distinct_trigrams,
        "top_tokens": statistics.top_tokens,
        "aggregate": {
            "unigram_perplexity": mean("unigram_perplexity"),
            "ngram_perplexity": mean("ngram_perplexity"),
            "neural_perplexity": mean("neural_perplexity"),
            "unigram_perplexity_shuffled": mean("unigram_perplexity_shuffled"),
            "ngram_perplexity_shuffled": mean("ngram_perplexity_shuffled"),
            "neural_perplexity_shuffled": mean("neural_perplexity_shuffled"),
        },
        "per_fold": [
            {key: (round(value, 4) if isinstance(value, float) else value) for key, value in row.items()}
            for row in per_fold
        ],
    }


def render_lm_report(payload: dict[str, object]) -> str:
    aggregate = payload["aggregate"]
    folds = "\n".join(
        "| {fold:.0f} | {train_units:.0f} | {test_units:.0f} | {unigram_perplexity:.2f} | {ngram_perplexity:.2f} | {neural_perplexity:.2f} | {ngram_perplexity_shuffled:.2f} |".format(**row)
        for row in payload["per_fold"]
    )
    return f"""# Bark-unit transcript language models

Corpus: {payload['units']} bark units, {payload['tokens']} tokens, vocabulary of {payload['vocabulary']} elemental symbols.
Mean sequence length {payload['mean_sequence_length']} tokens (median {payload['median_sequence_length']}); {payload['distinct_bigrams']} distinct bigrams, {payload['distinct_trigrams']} distinct trigrams.
Evaluation: {payload['folds']} dog-disjoint folds; models are trained on some dogs and scored on dogs they never saw.

## Interpretation boundary

Perplexity measures how predictable the symbol sequence is. It says nothing about meaning, and the symbols are the dataset authors' acoustic segmentation, not a lexicon.

## Perplexity per token (lower is better)

| Model | Held-out perplexity |
| --- | ---: |
| Unigram (order ignored) | {aggregate['unigram_perplexity']:.3f} |
| {payload['order']}-gram | {aggregate['ngram_perplexity']:.3f} |
| Neural MLP | {aggregate['neural_perplexity']:.3f} |
| {payload['order']}-gram, order shuffled | {aggregate['ngram_perplexity_shuffled']:.3f} |
| Neural MLP, order shuffled | {aggregate['neural_perplexity_shuffled']:.3f} |

## Per fold

| Fold | Train units | Test units | Unigram | {payload['order']}-gram | Neural | {payload['order']}-gram (shuffled) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{folds}

## Reading the numbers

A contextual model that beats the unigram model on real sequences and loses
that edge once the order is shuffled is evidence of sequential structure that
generalises across dogs. A model that does equally well on shuffled input is
only learning token frequencies.
"""
