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
    parser.add_argument("--fold", type=int, default=0, help="compute one fold only and cache it; 0 runs every fold")
    parser.add_argument("--cache-dir", default="/tmp/lm-paired", help="where per-fold scores are cached")
    parser.add_argument("--output", default="evaluations/language-model-paired.json")
    args = parser.parse_args()

    from acis.nlp.transformer import TransformerLanguageModel

    units = read_manifest(args.manifest)
    sequences = [list(unit.transcript) for unit in units]
    splits = dog_folds(units, folds=args.folds)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    fold_numbers = [args.fold] if args.fold else list(range(1, len(splits) + 1))

    fold_scores: dict[int, dict[str, tuple[float, int, float, int]]] = {}
    by_dog: dict[str, list[list[str]]] = {}
    for number in fold_numbers:
        cached = cache / f"fold{number}.json"
        if cached.exists():
            fold_scores[number] = {dog: tuple(values) for dog, values in json.loads(cached.read_text()).items()}
            continue
        held_out = set(splits[number - 1])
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
            per_dog[dog] = (
                -math.fsum(ngram_scores),  # summed NLL, positive
                len(ngram_scores),
                *transformer._nll(items),
            )
        cached.write_text(json.dumps(per_dog))
        fold_scores[number] = per_dog
        print(f"fold {number}: {len(per_dog)} held-out dogs", flush=True)

    if args.fold:
        return 0

    per_dog = {}
    for number, scores in fold_scores.items():
        for dog, values in scores.items():
            per_dog[f"{number}:{dog}"] = values

    dogs = sorted(per_dog)
    rng = np.random.default_rng(20261222)
    differences: list[float] = []
    ngram_perplexities: list[float] = []
    transformer_perplexities: list[float] = []
    fold_of = {dog: int(dog.split(":")[0]) for dog in dogs}
    for _ in range(args.resamples):
        ngram_per_fold: list[float] = []
        transformer_per_fold: list[float] = []
        for number in fold_scores:
            members = [dog for dog in dogs if fold_of[dog] == number]
            pick = [members[i] for i in rng.integers(0, len(members), len(members))]
            rows = [per_dog[dog] for dog in pick]
            ngram_per_fold.append(perplexity_from(sum(row[0] for row in rows), sum(row[1] for row in rows)))
            transformer_per_fold.append(perplexity_from(sum(row[2] for row in rows), sum(row[3] for row in rows)))
        ngram_ppl = float(np.mean(ngram_per_fold))
        transformer_ppl = float(np.mean(transformer_per_fold))
        ngram_perplexities.append(ngram_ppl)
        transformer_perplexities.append(transformer_ppl)
        differences.append(ngram_ppl - transformer_ppl)

    point_ngram = perplexity_from(sum(row[0] for row in per_dog.values()), sum(row[1] for row in per_dog.values()))
    point_transformer = perplexity_from(sum(row[2] for row in per_dog.values()), sum(row[3] for row in per_dog.values()))
    payload = {
        "fold": args.folds,
        "dogs": len(dogs),
        "dogs_per_fold": {str(number): len(scores) for number, scores in fold_scores.items()},
        "sequences": sum(
            1
            for split in splits
            for index, unit in enumerate(units)
            if unit.dog_id in set(split) and sequences[index]
        ),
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
