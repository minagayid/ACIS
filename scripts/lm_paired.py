"""Paired dog-level bootstrap of the transformer against the strongest n-gram.

The report's main table averages five folds, and its bootstrap intervals are
built per model, so two overlapping intervals do not answer the question a
reader actually has: is the transformer better than the 5-gram on the same
animals? This resamples whole held-out dogs and looks at the *difference*, which
is a paired quantity and therefore much tighter than comparing two intervals by
eye.

Refits both models once on the training dogs of the last fold, scores each
held-out dog separately, then resamples dogs with replacement.

    python scripts/lm_paired.py --manifest data/canine/manifest.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from acis.dataset.canine import read_manifest
from acis.evaluation.real_audio import dog_folds
from acis.nlp.ngram import NGramLanguageModel


def perplexity_from(total_nll: float, tokens: int) -> float:
    """Perplexity from a summed negative log-likelihood, which is positive."""

    if not tokens:
        return float("inf")
    return math.exp(total_nll / tokens)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--resamples", type=int, default=400)
    parser.add_argument("--output", default="evaluations/language-model-paired.json")
    args = parser.parse_args()

    from acis.nlp.transformer import TransformerLanguageModel

    units = read_manifest(args.manifest)
    sequences = [list(unit.transcript) for unit in units]
    held_out = set(dog_folds(units, folds=args.folds)[-1])
    train = [sequences[i] for i, unit in enumerate(units) if unit.dog_id not in held_out]
    by_dog: dict[str, list[list[str]]] = {}
    for index, unit in enumerate(units):
        if unit.dog_id in held_out and sequences[index]:
            by_dog.setdefault(unit.dog_id, []).append(sequences[index])

    ngram = NGramLanguageModel(order=args.order, smoothing=0.1).fit(train)
    transformer = TransformerLanguageModel(epochs=3).fit(train)

    per_dog: dict[str, tuple[float, int, float, int]] = {}
    for dog, items in by_dog.items():
        ngram_scores = [score for sequence in items for score in ngram.log_probabilities(sequence)]
        ngram_total = -math.fsum(ngram_scores)  # summed NLL, positive
        transformer_total, transformer_tokens = transformer._nll(items)
        per_dog[dog] = (ngram_total, len(ngram_scores), transformer_total, transformer_tokens)

    dogs = sorted(per_dog)
    rng = np.random.default_rng(20261222)
    differences: list[float] = []
    ngram_perplexities: list[float] = []
    transformer_perplexities: list[float] = []
    for _ in range(args.resamples):
        pick = rng.integers(0, len(dogs), len(dogs))
        rows = [per_dog[dogs[i]] for i in pick]
        ngram_ppl = perplexity_from(sum(row[0] for row in rows), sum(row[1] for row in rows))
        transformer_ppl = perplexity_from(sum(row[2] for row in rows), sum(row[3] for row in rows))
        ngram_perplexities.append(ngram_ppl)
        transformer_perplexities.append(transformer_ppl)
        differences.append(ngram_ppl - transformer_ppl)

    point_ngram = perplexity_from(sum(row[0] for row in per_dog.values()), sum(row[1] for row in per_dog.values()))
    point_transformer = perplexity_from(sum(row[2] for row in per_dog.values()), sum(row[3] for row in per_dog.values()))
    payload = {
        "fold": args.folds,
        "dogs": len(dogs),
        "sequences": sum(len(items) for items in by_dog.values()),
        "models": {"ngram_order": args.order, "transformer_epochs": 3},
        "point": {
            "ngram": round(point_ngram, 4),
            "transformer": round(point_transformer, 4),
            "difference": round(point_ngram - point_transformer, 4),
        },
        "difference_95_interval": [
            round(float(np.percentile(differences, 2.5)), 4),
            round(float(np.percentile(differences, 97.5)), 4),
        ],
        "resamples": args.resamples,
        "resamples_favouring_transformer": int(sum(1 for value in differences if value > 0)),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
