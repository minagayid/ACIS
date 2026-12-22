"""Small numpy models for high-dimensional audio representations.

The transparent nearest-centroid baseline stays the reference model: it is what
a reader can check by hand. When the input is a 1024-dimensional pretrained
embedding, a regularized linear model is the honest next step - it is still
linear, still auditable, and it trains in seconds on a CPU.

Everything here is numpy only and serializes to plain JSON so an artifact can be
reviewed in a diff.
"""

from __future__ import annotations

import math

try:  # optional dependency
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError(
        "acis.models.linear requires numpy; install the audio extra: pip install -e '.[audio]'"
    ) from exc


def _as_matrix(rows: list[list[float]]) -> "np.ndarray":
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("expected a 2-D matrix of feature rows")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("feature matrix contains non-finite values")
    return matrix


class SoftmaxRegression:
    """Multinomial logistic regression trained with Adam.

    Class weights are balanced by default, because every interesting label set
    here is imbalanced (age groups, breeds) and plain accuracy would reward the
    majority class.
    """

    name = "softmax-regression"
    version = "0.1.0"
    artifact_schema_version = "1.0"

    def __init__(
        self,
        *,
        epochs: int = 240,
        learning_rate: float = 0.05,
        l2: float = 1e-3,
        class_weight: str = "balanced",
        seed: int = 20261222,
    ) -> None:
        if epochs < 1:
            raise ValueError("epochs must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if class_weight not in {"balanced", "none"}:
            raise ValueError("class_weight must be 'balanced' or 'none'")
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.class_weight = class_weight
        self.seed = seed
        self.labels: list[str] = []
        self.weights: "np.ndarray | None" = None
        self.bias: "np.ndarray | None" = None
        self.means: "np.ndarray | None" = None
        self.stds: "np.ndarray | None" = None

    def _standardize(self, matrix: "np.ndarray") -> "np.ndarray":
        return (matrix - self.means) / self.stds

    def fit(self, rows: list[list[float]], labels: list[str]) -> "SoftmaxRegression":
        matrix = _as_matrix(rows)
        if len(matrix) != len(labels):
            raise ValueError("rows and labels must have the same length")
        if len(set(labels)) < 2:
            raise ValueError("at least two classes are required")
        self.labels = sorted(set(labels))
        index_of = {label: index for index, label in enumerate(self.labels)}
        targets = np.array([index_of[label] for label in labels], dtype=np.int64)

        self.means = matrix.mean(axis=0)
        stds = matrix.std(axis=0)
        stds[stds < 1e-8] = 1.0
        self.stds = stds
        standardized = self._standardize(matrix)

        counts = np.bincount(targets, minlength=len(self.labels)).astype(np.float64)
        if self.class_weight == "balanced":
            weights_per_class = np.where(counts > 0, len(targets) / (len(self.labels) * np.maximum(counts, 1.0)), 0.0)
        else:
            weights_per_class = np.ones(len(self.labels))
        sample_weights = weights_per_class[targets]
        sample_weights = sample_weights / sample_weights.mean()

        rng = np.random.default_rng(self.seed)
        n_features = standardized.shape[1]
        weights = rng.normal(scale=1e-3, size=(n_features, len(self.labels)))
        bias = np.zeros(len(self.labels), dtype=np.float64)
        one_hot = np.zeros((len(targets), len(self.labels)), dtype=np.float64)
        one_hot[np.arange(len(targets)), targets] = 1.0

        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        weight_moment = np.zeros_like(weights)
        weight_velocity = np.zeros_like(weights)
        bias_moment = np.zeros_like(bias)
        bias_velocity = np.zeros_like(bias)
        for step in range(1, self.epochs + 1):
            logits = standardized @ weights + bias
            logits -= logits.max(axis=1, keepdims=True)
            exponentials = np.exp(logits)
            probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
            error = (probabilities - one_hot) * sample_weights[:, None] / len(targets)
            weight_gradient = standardized.T @ error + self.l2 * weights
            bias_gradient = error.sum(axis=0)
            weight_moment = beta1 * weight_moment + (1 - beta1) * weight_gradient
            weight_velocity = beta2 * weight_velocity + (1 - beta2) * weight_gradient ** 2
            bias_moment = beta1 * bias_moment + (1 - beta1) * bias_gradient
            bias_velocity = beta2 * bias_velocity + (1 - beta2) * bias_gradient ** 2
            correction1 = 1 - beta1 ** step
            correction2 = 1 - beta2 ** step
            weights -= self.learning_rate * (weight_moment / correction1) / (np.sqrt(weight_velocity / correction2) + epsilon)
            bias -= self.learning_rate * (bias_moment / correction1) / (np.sqrt(bias_velocity / correction2) + epsilon)
        self.weights = weights
        self.bias = bias
        return self

    def predict_proba(self, rows: list[list[float]]) -> "np.ndarray":
        if self.weights is None or self.bias is None:
            raise RuntimeError("model is not fitted")
        matrix = self._standardize(_as_matrix(rows))
        logits = matrix @ self.weights + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        exponentials = np.exp(logits)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def predict(self, rows: list[list[float]]) -> list[str]:
        probabilities = self.predict_proba(rows)
        return [self.labels[int(index)] for index in probabilities.argmax(axis=1)]

    def to_dict(self) -> dict[str, object]:
        if self.weights is None or self.bias is None or self.means is None or self.stds is None:
            raise RuntimeError("model is not fitted")
        return {
            "artifact_schema_version": self.artifact_schema_version,
            "model_name": self.name,
            "model_version": self.version,
            "labels": list(self.labels),
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "class_weight": self.class_weight,
            "seed": self.seed,
            "means": [round(float(value), 8) for value in self.means],
            "stds": [round(float(value), 8) for value in self.stds],
            "bias": [round(float(value), 8) for value in self.bias],
            "weights": [[round(float(value), 8) for value in row] for row in self.weights],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "SoftmaxRegression":
        if data.get("artifact_schema_version") != cls.artifact_schema_version:
            raise ValueError("unsupported linear model artifact version")
        if data.get("model_name") != cls.name:
            raise ValueError("unsupported linear model artifact")
        model = cls(
            epochs=int(data.get("epochs", 240)),
            learning_rate=float(data.get("learning_rate", 0.05)),
            l2=float(data.get("l2", 1e-3)),
            class_weight=str(data.get("class_weight", "balanced")),
            seed=int(data.get("seed", 0)),
        )
        model.labels = [str(label) for label in data["labels"]]
        model.means = np.asarray(data["means"], dtype=np.float64)
        model.stds = np.asarray(data["stds"], dtype=np.float64)
        model.bias = np.asarray(data["bias"], dtype=np.float64)
        model.weights = np.asarray(data["weights"], dtype=np.float64)
        if model.weights.shape != (len(model.means), len(model.labels)):
            raise ValueError("linear model weight matrix has the wrong shape")
        return model


class RidgeRegression:
    """Closed-form ridge regression for a continuous target (age in months)."""

    name = "ridge-regression"
    version = "0.1.0"
    artifact_schema_version = "1.0"

    def __init__(self, *, alpha: float = 10.0) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = alpha
        self.means: "np.ndarray | None" = None
        self.stds: "np.ndarray | None" = None
        self.coefficients: "np.ndarray | None" = None
        self.intercept: float = 0.0

    def fit(self, rows: list[list[float]], targets: list[float]) -> "RidgeRegression":
        matrix = _as_matrix(rows)
        values = np.asarray(targets, dtype=np.float64)
        if len(matrix) != len(values):
            raise ValueError("rows and targets must have the same length")
        self.means = matrix.mean(axis=0)
        stds = matrix.std(axis=0)
        stds[stds < 1e-8] = 1.0
        self.stds = stds
        standardized = (matrix - self.means) / self.stds
        self.intercept = float(values.mean())
        centred = values - self.intercept
        gram = standardized.T @ standardized
        gram[np.diag_indices_from(gram)] += self.alpha
        self.coefficients = np.linalg.solve(gram, standardized.T @ centred)
        return self

    def predict(self, rows: list[list[float]]) -> "np.ndarray":
        if self.coefficients is None:
            raise RuntimeError("model is not fitted")
        matrix = (_as_matrix(rows) - self.means) / self.stds
        return matrix @ self.coefficients + self.intercept

    def to_dict(self) -> dict[str, object]:
        if self.coefficients is None:
            raise RuntimeError("model is not fitted")
        return {
            "artifact_schema_version": self.artifact_schema_version,
            "model_name": self.name,
            "model_version": self.version,
            "alpha": self.alpha,
            "intercept": self.intercept,
            "means": [round(float(value), 8) for value in self.means],
            "stds": [round(float(value), 8) for value in self.stds],
            "coefficients": [round(float(value), 8) for value in self.coefficients],
        }


def spearman_correlation(left: list[float], right: list[float]) -> float:
    """Rank correlation without scipy."""

    if len(left) != len(right) or len(left) < 3:
        return 0.0

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        index = 0
        while index < len(order):
            end = index
            while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
                end += 1
            average = (index + end) / 2.0 + 1.0
            for position in range(index, end + 1):
                result[order[position]] = average
            index = end + 1
        return result

    left_ranks = ranks(left)
    right_ranks = ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left_ranks, right_ranks))
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left_ranks) * sum((b - right_mean) ** 2 for b in right_ranks)
    )
    return numerator / denominator if denominator else 0.0
