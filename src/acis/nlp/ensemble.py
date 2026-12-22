"""Interpolated n-gram mixture and bootstrap comparisons for sequence models.

A fixed back-off schedule is a guess about how much each context order deserves.
This fits the mixture weights on held-out dogs instead, which is the standard fix
and costs a grid search over a simplex.

The bootstrap is there because "the trigram beats the unigram" is a claim about
dogs, not about tokens: resampling whole dogs shows whether the ordering of
models survives a different draw of animals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from acis.nlp.ngram import NGramLanguageModel


@dataclass
class InterpolatedLanguageModel:
    """Linear mixture of unigram, bigram and trigram estimates."""

    name: str = "interpolated-ngram"
    orders: tuple[int, ...] = (1, 2, 3)

    def __post_init__(self) -> None:
        self.models: list[NGramLanguageModel] = []
        self.weights: tuple[float, ...] = ()

    def fit(
        self,
        train: Sequence[Sequence[str]],
        validation: Sequence[Sequence[str]] | None = None,
    ) -> "InterpolatedLanguageModel":
        self.models = [NGramLanguageModel(order=order).fit(train) for order in self.orders]
        if validation:
            self.weights = self._fit_weights(validation)
        else:
            self.weights = tuple(1.0 / len(self.models) for _ in self.models)
        return self

    def _fit_weights(self, validation: Sequence[Sequence[str]], *, step: float = 0.1) -> tuple[float, ...]:
        """Grid search the mixture weights with the per-model scores cached.

        Scoring every candidate from scratch is quadratic in candidates; computing
        each model's log-probabilities once and combining them is linear.
        """

        if not validation:
            return tuple(1.0 / len(self.models) for _ in self.models)
        sample = list(validation)[:400]
        per_model = []
        for model in self.models:
            scores = []
            for sequence in sample:
                values = model.log_probabilities(sequence)
                if values:
                    scores.append(np.asarray(values, dtype=np.float64))
            per_model.append(scores)
        if not per_model or not per_model[0]:
            return tuple(1.0 / len(self.models) for _ in self.models)
        grid = np.arange(0.0, 1.0 + 1e-9, step)
        if len(self.models) == 2:
            candidates = [(weight, 1.0 - weight) for weight in grid]
        else:
            candidates = [(a, b, max(0.0, 1.0 - a - b)) for a in grid for b in grid if a + b <= 1.0 + 1e-9]
        best_weights = tuple(1.0 / len(self.models) for _ in self.models)
        best = math.inf
        for candidate in candidates:
            total = sum(candidate)
            if total <= 0:
                continue
            weights = tuple(value / total for value in candidate)
            log_likelihood = 0.0
            tokens = 0
            for position in range(len(per_model[0])):
                mixed = sum(weight * np.exp(scores[position]) for weight, scores in zip(weights, per_model))
                log_likelihood += float(np.sum(np.log(np.maximum(mixed, 1e-12))))
                tokens += len(mixed)
            if tokens:
                perplexity = math.exp(-log_likelihood / tokens)
                if perplexity < best:
                    best = perplexity
                    best_weights = weights
        return best_weights

    def _log_probabilities_with(self, sequence: Sequence[str], weights: Sequence[float]) -> list[float]:
        per_model = [model.log_probabilities(sequence) for model in self.models]
        if not per_model or not per_model[0]:
            return []
        scores: list[float] = []
        for position in range(len(per_model[0])):
            probability = 0.0
            for weight, model_scores in zip(weights, per_model):
                if position < len(model_scores):
                    probability += weight * math.exp(model_scores[position])
            scores.append(math.log(max(probability, 1e-12)))
        return scores

    def _perplexity_with(self, sequences: Sequence[Sequence[str]], weights: Sequence[float]) -> float:
        total = 0.0
        tokens = 0
        for sequence in sequences:
            scores = self._log_probabilities_with(sequence, weights)
            total += sum(scores)
            tokens += len(scores)
        return math.exp(-total / tokens) if tokens else math.inf

    def log_probabilities(self, sequence: Sequence[str]) -> list[float]:
        return self._log_probabilities_with(sequence, self.weights)

    def perplexity(self, sequences: Sequence[Sequence[str]]) -> float:
        return self._perplexity_with(sequences, self.weights)


def bootstrap_perplexity(
    models: dict[str, object],
    groups: dict[str, list[Sequence[str]]],
    *,
    resamples: int = 400,
    seed: int = 20261222,
) -> dict[str, dict[str, float]]:
    """Perplexity per model with a dog-level bootstrap interval.

    Per-sequence log-likelihoods are computed once, then resampled by group, so
    the interval reflects how few animals there are without rescoring the corpus
    hundreds of times.
    """

    keys = sorted(groups)
    if not keys:
        return {}
    per_group: dict[str, dict[str, tuple[float, int]]] = {}
    for name, model in models.items():
        per_group[name] = {}
        for key in keys:
            total = 0.0
            tokens = 0
            for sequence in groups[key]:
                scores = model.log_probabilities(sequence)
                total += sum(scores)
                tokens += len(scores)
            per_group[name][key] = (total, tokens)
    rng = np.random.default_rng(seed)
    summary: dict[str, dict[str, float]] = {}
    for name in models:
        draws: list[float] = []
        for _ in range(resamples):
            sample = rng.choice(len(keys), size=len(keys), replace=True)
            total = sum(per_group[name][keys[index]][0] for index in sample)
            tokens = sum(per_group[name][keys[index]][1] for index in sample)
            if tokens:
                draws.append(math.exp(-total / tokens))
        if not draws:
            continue
        array = np.asarray(draws, dtype=np.float64)
        summary[name] = {
            "mean": round(float(array.mean()), 4),
            "low": round(float(np.percentile(array, 2.5)), 4),
            "high": round(float(np.percentile(array, 97.5)), 4),
        }
    return summary


def identify_group(
    models: dict[str, object],
    held_out: dict[str, list[Sequence[str]]],
) -> dict[str, float]:
    """Rank groups by how likely they are to have produced each held-out sequence.

    Each group gets a language model trained on its own sequences; a held-out
    sequence is then scored under every group's model and the best score wins.
    That is a likelihood-based identification test: it asks whether a caller's
    sequences carry a signature strong enough to recognise, not just whether the
    sequences are predictable.
    """

    keys = sorted(held_out)
    hits = 0
    total = 0
    for key in keys:
        for sequence in held_out[key]:
            if not sequence:
                continue
            scores = {candidate: models[candidate].perplexity([sequence]) for candidate in keys}
            best = min(scores, key=scores.get)
            hits += int(best == key)
            total += 1
    return {
        "sequences": total,
        "groups": len(keys),
        "top1_accuracy": round(hits / total, 6) if total else 0.0,
        "chance": round(1.0 / len(keys), 6) if keys else 0.0,
    }
