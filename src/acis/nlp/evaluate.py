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
from acis.nlp.ensemble import InterpolatedLanguageModel, bootstrap_perplexity, identify_group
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
        # Fit mixture weights on a slice of the training dogs, never on the test dogs.
        split = max(1, int(len(train_sequences) * 0.8))
        interpolated = InterpolatedLanguageModel().fit(train_sequences[:split], train_sequences[split:])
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
                "interpolated_perplexity": interpolated.perplexity(test_sequences),
                "ngram_perplexity_shuffled": trigram.perplexity(shuffled_sequences),
                "neural_perplexity_shuffled": neural.perplexity(shuffled_sequences),
                "unigram_perplexity_shuffled": unigram.perplexity(shuffled_sequences),
            }
        )

    def mean(key: str) -> float:
        return round(float(np.mean([row[key] for row in per_fold])), 4)

    # Bootstrap over held-out dogs for the final fold's models, so the intervals
    # reflect how few animals there are rather than how many tokens.
    last_held = set(fold_dogs[-1])
    groups: dict[str, list[Sequence[str]]] = {}
    for index, unit in enumerate(units):
        if unit.dog_id in last_held and sequences[index]:
            groups.setdefault(unit.dog_id, []).append(sequences[index])
    train_for_bootstrap = [sequences[i] for i, unit in enumerate(units) if unit.dog_id not in last_held]
    bootstrap_models = {
        "unigram": NGramLanguageModel(order=1).fit(train_for_bootstrap),
        "ngram": NGramLanguageModel(order=order).fit(train_for_bootstrap),
        "interpolated": InterpolatedLanguageModel().fit(train_for_bootstrap),
    }
    intervals = bootstrap_perplexity(bootstrap_models, groups, seed=seed)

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
        "bootstrap_over_dogs": intervals,
        "aggregate": {
            "interpolated_perplexity": mean("interpolated_perplexity"),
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


def render_lm_report(payload: dict[str, object], style: dict[str, object] | None = None) -> str:
    aggregate = payload["aggregate"]
    folds = "\n".join(
        "| {fold:.0f} | {train_units:.0f} | {test_units:.0f} | {unigram_perplexity:.2f} | {ngram_perplexity:.2f} | {neural_perplexity:.2f} | {ngram_perplexity_shuffled:.2f} |".format(**row)
        for row in payload["per_fold"]
    )
    bootstrap = payload.get("bootstrap_over_dogs", {})
    if bootstrap:
        bootstrap_section = (
            "Perplexity with a 95% interval from resampling whole held-out dogs, so the interval "
            "reflects how few animals there are rather than how many tokens.\n\n"
            "| Model | Mean | 95% interval |\n| --- | ---: | --- |\n"
            + "\n".join(
                f"| {name} | {values['mean']:.2f} | {values['low']:.2f} - {values['high']:.2f} |"
                for name, values in bootstrap.items()
            )
        )
    else:
        bootstrap_section = "Not measured in this run."
    if style:
        style_section = (
            "Closed-set identification: every dog keeps a language model of its own sequences, each dog's "
            "sequences are split into folds, and a held-out sequence is assigned to the dog whose model finds "
            "it most likely.\n\n"
            f"Mean over folds: bigram {style['aggregate']['order_top1']:.3f}, unigram "
            f"{style['aggregate']['unigram_top1']:.3f}, chance {style['aggregate']['chance']:.3f} over "
            f"{style.get('dogs', 0)} dogs."
        )
    else:
        style_section = "Not measured in this run."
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
| Interpolated unigram + bigram + trigram (weights fit on training dogs) | {aggregate.get('interpolated_perplexity', 0):.3f} |
| Neural MLP | {aggregate['neural_perplexity']:.3f} |
| {payload['order']}-gram, order shuffled | {aggregate['ngram_perplexity_shuffled']:.3f} |
| Neural MLP, order shuffled | {aggregate['neural_perplexity_shuffled']:.3f} |

## Bootstrap over dogs

{bootstrap_section}

## Identity from sequence shape

{style_section}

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


def evaluate_style_identification(
    units: list[CanineUnit],
    *,
    folds: int = 5,
    order: int = 2,
    seed: int = 20261222,
) -> dict[str, object]:
    """Can a dog be recognised from the shape of its bark-unit sequences?

    Closed-set identification: every dog keeps a language model of its own
    sequences, each dog's sequences are split into folds, and a held-out sequence
    is assigned to whichever dog's model finds it most likely. The unigram model
    per dog is the control - if it scores as well, the signature is the syllable
    repertoire rather than the order.
    """

    import numpy as np

    from acis.evaluation.multispecies import stratified_folds

    sequences = [list(unit.transcript) for unit in units]
    by_dog: dict[str, list[int]] = {}
    for index, unit in enumerate(units):
        if sequences[index]:
            by_dog.setdefault(unit.dog_id, []).append(index)
    dogs = sorted(by_dog)
    if len(dogs) < 2:
        raise ValueError("style identification needs at least two dogs")
    fold_indices = {dog: stratified_folds([dog] * len(by_dog[dog]), folds=folds, seed=seed) for dog in dogs}

    results: list[dict[str, float]] = []
    for fold_number in range(folds):
        train: dict[str, list[list[str]]] = {}
        held: dict[str, list[list[str]]] = {}
        for dog in dogs:
            indices = by_dog[dog]
            test_local = set(fold_indices[dog][fold_number])
            train[dog] = [sequences[indices[i]] for i in range(len(indices)) if i not in test_local]
            held[dog] = [sequences[indices[i]] for i in range(len(indices)) if i in test_local]
        order_models = {dog: NGramLanguageModel(order=order).fit(items) for dog, items in train.items() if items}
        unigram_models = {dog: NGramLanguageModel(order=1).fit(items) for dog, items in train.items() if items}
        held_for_scoring = {
            dog: [sequence for sequence in items if sequence]
            for dog, items in held.items()
            if dog in order_models
        }
        if not held_for_scoring:
            continue
        order_score = identify_group(order_models, held_for_scoring)
        unigram_score = identify_group(unigram_models, held_for_scoring)
        results.append(
            {
                "fold": float(fold_number + 1),
                "order_top1": order_score["top1_accuracy"],
                "unigram_top1": unigram_score["top1_accuracy"],
                "chance": order_score["chance"],
                "sequences": float(order_score["sequences"]),
            }
        )
    return {
        "task": "style_identification_from_transcripts",
        "folds": folds,
        "order": order,
        "dogs": len(dogs),
        "aggregate": {
            "order_top1": round(float(np.mean([row["order_top1"] for row in results])), 4),
            "unigram_top1": round(float(np.mean([row["unigram_top1"] for row in results])), 4),
            "chance": round(float(np.mean([row["chance"] for row in results])), 4),
            "sequences": round(float(np.mean([row["sequences"] for row in results])), 1),
        },
        "per_fold": [{key: round(value, 4) for key, value in row.items()} for row in results],
    }
