"""N-gram and neural language models over bark-unit tokens.

Two models, same interface, so the comparison is a fair one:

* ``NGramLanguageModel`` - interpolated back-off counts with add-k smoothing.
  Transparent, instant to fit, and the reference any neural model must beat.
* ``NeuralLanguageModel`` - a small embedding + MLP next-token predictor trained
  with Adam in numpy. It is the "stronger" model in the usual sense: it shares
  statistical strength across contexts instead of counting each one separately.

Both score a sequence with mean negative log-likelihood, reported as perplexity
per token. Nothing here assumes the tokens are words.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from acis.nlp.transcripts import BOS, EOS, Vocabulary


class LanguageModel:
    name = "language-model"

    def fit(self, sequences: Sequence[Sequence[str]]) -> "LanguageModel":  # pragma: no cover - interface
        raise NotImplementedError

    def log_probabilities(self, sequence: Sequence[str]) -> list[float]:  # pragma: no cover - interface
        raise NotImplementedError

    def perplexity(self, sequences: Sequence[Sequence[str]]) -> float:
        total_log_probability = 0.0
        total_tokens = 0
        for sequence in sequences:
            scores = self.log_probabilities(sequence)
            total_log_probability += sum(scores)
            total_tokens += len(scores)
        if not total_tokens:
            return float("inf")
        return math.exp(-total_log_probability / total_tokens)


class NGramLanguageModel(LanguageModel):
    """Back-off n-gram model with add-k smoothing.

    ``self._counts[o - 1]`` holds the counts for order ``o`` keyed by the
    preceding ``o - 1`` tokens, so order 1 is the unigram distribution stored
    under the empty context. Unseen contexts fall back to shorter contexts and
    finally to the uniform distribution.
    """

    name = "ngram"

    def __init__(self, *, order: int = 3, smoothing: float = 0.1) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.order = order
        self.smoothing = smoothing
        self.vocabulary = Vocabulary(itos=())
        self._counts: list[dict[tuple[str, ...], dict[str, int]]] = []
        self._totals: list[dict[tuple[str, ...], int]] = []
        self._vocabulary_size = 1

    def _padded(self, sequence: Sequence[str]) -> list[str]:
        return [BOS] * (self.order - 1) + list(sequence) + [EOS]

    def fit(self, sequences: Sequence[Sequence[str]]) -> "NGramLanguageModel":
        self.vocabulary = Vocabulary.build(sequences)
        self._vocabulary_size = max(1, self.vocabulary.size)
        self._counts = [dict() for _ in range(self.order)]
        self._totals = [dict() for _ in range(self.order)]
        for sequence in sequences:
            tokens = self._padded(sequence)
            for position in range(self.order - 1, len(tokens)):
                for order in range(1, self.order + 1):
                    context = tuple(tokens[position - order + 1 : position]) if order > 1 else ()
                    token = tokens[position]
                    row = self._counts[order - 1].setdefault(context, {})
                    row[token] = row.get(token, 0) + 1
                    self._totals[order - 1][context] = self._totals[order - 1].get(context, 0) + 1
        return self

    def _probability(self, context: tuple[str, ...], token: str) -> float:
        for order in range(min(len(context) + 1, self.order), 0, -1):
            sub_context = tuple(context[len(context) - (order - 1) :]) if order > 1 else ()
            row = self._counts[order - 1].get(sub_context)
            if row:
                total = self._totals[order - 1][sub_context]
                return (row.get(token, 0) + self.smoothing) / (total + self.smoothing * self._vocabulary_size)
        return 1.0 / self._vocabulary_size

    def log_probabilities(self, sequence: Sequence[str]) -> list[float]:
        tokens = self._padded(sequence)
        scores: list[float] = []
        for position in range(self.order - 1, len(tokens)):
            context = tuple(tokens[max(0, position - self.order + 1) : position])
            probability = self._probability(context, tokens[position])
            scores.append(math.log(max(probability, 1e-12)))
        return scores

    def generate(self, *, max_tokens: int = 40, seed: int = 0) -> list[str]:
        rng = np.random.default_rng(seed)
        tokens = [BOS] * (self.order - 1)
        produced: list[str] = []
        candidates = [token for token in self.vocabulary.itos if token not in (BOS, EOS)] or list(self.vocabulary.itos)
        for _ in range(max_tokens):
            context = tuple(tokens[-(self.order - 1) :]) if self.order > 1 else ()
            weights = np.array([self._probability(context, token) for token in candidates], dtype=np.float64)
            weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(candidates), 1.0 / len(candidates))
            token = candidates[int(rng.choice(len(candidates), p=weights))]
            produced.append(token)
            tokens.append(token)
        return produced


@dataclass
class NeuralLanguageModel(LanguageModel):
    """Embedding + MLP next-token model trained with Adam."""

    name: str = "neural-mlp"
    context: int = 2
    embedding_dim: int = 24
    hidden_dim: int = 64
    epochs: int = 30
    learning_rate: float = 0.02
    batch_size: int = 256
    seed: int = 20261222

    def __post_init__(self) -> None:
        self.vocabulary = Vocabulary(itos=())
        self._parameters: dict[str, np.ndarray] = {}

    def _rows(self, sequences: Sequence[Sequence[str]]) -> tuple[np.ndarray, np.ndarray]:
        index = self.vocabulary.stoi
        contexts: list[list[int]] = []
        targets: list[int] = []
        pad = index[BOS]
        for sequence in sequences:
            tokens = [BOS] * (self.context) + list(sequence) + [EOS]
            ids = [index[token] for token in tokens if token in index]
            for position in range(self.context, len(ids)):
                contexts.append(ids[position - self.context : position])
                targets.append(ids[position])
        if not contexts:
            return np.zeros((0, self.context), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        return np.asarray(contexts, dtype=np.int64), np.asarray(targets, dtype=np.int64)

    def _forward(self, contexts: np.ndarray) -> np.ndarray:
        embedding = self._parameters["embedding"]
        w1, b1 = self._parameters["w1"], self._parameters["b1"]
        w2, b2 = self._parameters["w2"], self._parameters["b2"]
        vectors = embedding[contexts].reshape(len(contexts), -1)
        hidden = np.tanh(vectors @ w1 + b1)
        logits = hidden @ w2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        exponentials = np.exp(logits)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def fit(self, sequences: Sequence[Sequence[str]]) -> "NeuralLanguageModel":
        self.vocabulary = Vocabulary.build(sequences)
        vocabulary_size = max(1, self.vocabulary.size)
        rng = np.random.default_rng(self.seed)
        self._parameters = {
            "embedding": rng.normal(scale=0.1, size=(vocabulary_size, self.embedding_dim)),
            "w1": rng.normal(scale=0.1, size=(self.embedding_dim * self.context, self.hidden_dim)),
            "b1": np.zeros(self.hidden_dim),
            "w2": rng.normal(scale=0.1, size=(self.hidden_dim, vocabulary_size)),
            "b2": np.zeros(vocabulary_size),
        }
        contexts, targets = self._rows(sequences)
        if len(targets) == 0:
            return self
        moments = {name: np.zeros_like(value) for name, value in self._parameters.items()}
        velocities = {name: np.zeros_like(value) for name, value in self._parameters.items()}
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(targets))
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                batch_contexts, batch_targets = contexts[batch], targets[batch]
                embedding = self._parameters["embedding"]
                w1, b1 = self._parameters["w1"], self._parameters["b1"]
                w2 = self._parameters["w2"]
                vectors = embedding[batch_contexts].reshape(len(batch), -1)
                pre_hidden = vectors @ w1 + b1
                hidden = np.tanh(pre_hidden)
                probabilities = self._forward(batch_contexts)
                gradient_logits = probabilities.copy()
                gradient_logits[np.arange(len(batch_targets)), batch_targets] -= 1.0
                gradient_logits /= len(batch_targets)
                gradient_w2 = hidden.T @ gradient_logits
                gradient_b2 = gradient_logits.sum(axis=0)
                gradient_hidden = gradient_logits @ w2.T
                gradient_pre = gradient_hidden * (1 - hidden ** 2)
                gradient_w1 = vectors.T @ gradient_pre
                gradient_b1 = gradient_pre.sum(axis=0)
                gradient_vectors = gradient_pre @ w1.T
                gradient_embedding = np.zeros_like(embedding)
                reshaped = gradient_vectors.reshape(len(batch), self.context, self.embedding_dim)
                for position in range(self.context):
                    np.add.at(gradient_embedding, batch_contexts[:, position], reshaped[:, position, :])
                gradients = {
                    "embedding": gradient_embedding,
                    "w1": gradient_w1,
                    "b1": gradient_b1,
                    "w2": gradient_w2,
                    "b2": gradient_b2,
                }
                step += 1
                for name, gradient in gradients.items():
                    moments[name] = beta1 * moments[name] + (1 - beta1) * gradient
                    velocities[name] = beta2 * velocities[name] + (1 - beta2) * gradient ** 2
                    corrected1 = 1 - beta1 ** step
                    corrected2 = 1 - beta2 ** step
                    self._parameters[name] -= self.learning_rate * (moments[name] / corrected1) / (
                        np.sqrt(velocities[name] / corrected2) + epsilon
                    )
        return self

    def log_probabilities(self, sequence: Sequence[str]) -> list[float]:
        index = self.vocabulary.stoi
        if not index or "embedding" not in self._parameters:
            return []
        tokens = [BOS] * self.context + list(sequence) + [EOS]
        ids = [index[token] for token in tokens if token in index]
        rows = [
            ids[position - self.context : position]
            for position in range(self.context, len(ids))
        ]
        targets = ids[self.context :]
        if not rows:
            return []
        probabilities = self._forward(np.asarray(rows, dtype=np.int64))
        return [math.log(max(float(probabilities[i, target]), 1e-12)) for i, target in enumerate(targets)]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.name,
            "context": self.context,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "epochs": self.epochs,
            "vocabulary": list(self.vocabulary.itos),
            "parameters": {name: value.tolist() for name, value in self._parameters.items()},
        }
