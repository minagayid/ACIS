"""Pretrained audio embeddings (YAMNet / AudioSet) behind a small interface.

YAMNet is a MobileNet-style convolutional model trained on AudioSet: 521 sound
classes including Dog, Bark, Howl, Growling and Whimper (dog). Its penultimate
layer is a 1024-dimensional embedding that is a much stronger representation
than hand-written summaries, and at 16 MB it runs on a laptop CPU with no GPU,
no account and no API key.

The model file and its label map are fetched by ``scripts/fetch_models.py``; they
are not vendored here. When they are missing, callers fall back to measured DSP
features and the rest of the pipeline still runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

try:  # optional dependency
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError(
        "acis.audio.embedding requires numpy; install the audio extra: pip install -e '.[audio]'"
    ) from exc


EMBEDDING_MODEL_NAME = "yamnet-audioset-v1"
EMBEDDING_DIMENSION = 1024
YAMNET_SAMPLE_RATE_HZ = 16000
# YAMNet's analysis window. Feeding exactly one window keeps a single tensor
# shape for the whole corpus, so the interpreter is allocated once instead of
# once per clip.
YAMNET_WINDOW_SECONDS = 0.96


@dataclass(frozen=True)
class EmbeddingResult:
    model_name: str
    embedding: tuple[float, ...]
    class_names: tuple[str, ...]
    class_scores: tuple[float, ...]
    windows: int

    def score(self, name: str) -> float:
        """Score for one AudioSet class name (0.0 when the model has no such class)."""

        for index, candidate in enumerate(self.class_names):
            if candidate == name:
                return float(self.class_scores[index])
        return 0.0

    def top_classes(self, k: int = 5) -> list[tuple[str, float]]:
        if not self.class_scores:
            return []
        order = np.argsort(np.asarray(self.class_scores))[::-1][:k]
        return [(self.class_names[int(index)], round(float(self.class_scores[int(index)]), 6)) for index in order]


def load_label_map(path: str | Path) -> dict[str, str]:
    """Read YAMNet's label file (a JSON object of index -> display name)."""

    parsed = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("YAMNet label file must be a JSON object")
    return {str(key): str(value) for key, value in parsed.items()}


def _interpreter_classes() -> list[type]:
    classes: list[type] = []
    for module_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            module = __import__(module_name, fromlist=["Interpreter"])
        except ModuleNotFoundError:
            continue
        classes.append(module.Interpreter)
    if not classes:
        raise ModuleNotFoundError(
            "audio embeddings need ai-edge-litert or tflite-runtime; "
            "install the audio extra: pip install -e '.[audio]'"
        )
    return classes


def _create_interpreter(model_path: str):
    """Build an interpreter, skipping a runtime that is ABI-incompatible.

    A ``tflite_runtime`` wheel compiled against numpy 1.x fails at construction
    on numpy 2.x, so the newer ``ai_edge_litert`` runtime is tried first and a
    construction error falls through to the next candidate.
    """

    errors: list[str] = []
    for interpreter_class in _interpreter_classes():
        try:
            return interpreter_class(model_path=model_path, num_threads=1)
        except Exception as exc:  # pragma: no cover - depends on local wheels
            errors.append(f"{interpreter_class.__module__}: {exc}")
    raise RuntimeError("no usable TFLite runtime: " + "; ".join(errors))


class YamNetEmbedder:
    """Thin wrapper around a TFLite YAMNet export.

    Long clips are represented by up to ``max_windows`` analysis windows (the
    start, the loudest region, and the end), averaged in embedding space. That
    keeps one fixed input shape per run and still covers a multi-bark clip.
    """

    name = EMBEDDING_MODEL_NAME
    sample_rate_hz = YAMNET_SAMPLE_RATE_HZ

    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path | None = None,
        *,
        max_windows: int = 3,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"YAMNet model not found at {model_path}; run `python scripts/fetch_models.py`"
            )
        self._interpreter = _create_interpreter(str(model_path))
        self._inputs = self._interpreter.get_input_details()
        self._outputs = self._interpreter.get_output_details()
        self._labels = load_label_map(labels_path) if labels_path else {}
        self.max_windows = max(1, max_windows)
        self.window_samples = int(round(YAMNET_WINDOW_SECONDS * self.sample_rate_hz))
        self._scores_index = self._find_output(len(self._labels)) if self._labels else None
        self._embeddings_index = self._find_output(EMBEDDING_DIMENSION)
        self._input_index = self._inputs[0]["index"]
        self._fixed_input = self._allocate()

    def _find_output(self, dimension: int) -> int | None:
        for index, detail in enumerate(self._outputs):
            shape = [int(value) for value in detail.get("shape", [])]
            if shape and shape[-1] == dimension:
                return index
        return None

    def _allocate(self) -> bool:
        """Reserve the input tensor; return True when the shape had to be fixed."""

        shape = [int(value) for value in self._inputs[0].get("shape", [])]
        self._input_rank = 1 if len(shape) <= 1 else 2
        dynamic = (len(shape) == 1 and shape[0] == 1) or (len(shape) == 2 and shape == [1, 1])
        if dynamic:
            self._interpreter.resize_tensor_input(self._input_index, [self.window_samples], strict=False)
        self._interpreter.allocate_tensors()
        return dynamic or int(np.prod(shape)) > 1

    @property
    def class_names(self) -> list[str]:
        """AudioSet display names in model output order."""

        if not self._labels:
            return []
        return [self._labels[str(index)] for index in range(len(self._labels))]

    @property
    def score_dimension(self) -> int:
        return len(self._labels)

    @property
    def embedding_dimension(self) -> int:
        return EMBEDDING_DIMENSION if self._embeddings_index is not None else self.score_dimension

    def _windows(self, waveform: "np.ndarray") -> list["np.ndarray"]:
        window = self.window_samples
        if waveform.size <= window:
            padded = np.zeros(window, dtype=np.float32)
            padded[: waveform.size] = waveform
            return [padded]
        candidates = [0, max(0, waveform.size - window)]
        if waveform.size > 2 * window:
            # Loudest window: coarse energy over 10 ms frames.
            hop = 160
            count = max(1, (waveform.size - window) // hop)
            energies = np.array(
                [float(np.mean(waveform[start : start + window] ** 2)) for start in range(0, count * hop, hop)]
            )
            best = int(np.argmax(energies)) * hop
            candidates.insert(1, min(best, waveform.size - window))
        unique: list[np.ndarray] = []
        seen: set[int] = set()
        for start in candidates:
            if start in seen:
                continue
            seen.add(start)
            unique.append(waveform[start : start + window])
            if len(unique) >= self.max_windows:
                break
        return unique

    def embed(self, samples: "np.ndarray", sample_rate_hz: int = YAMNET_SAMPLE_RATE_HZ) -> EmbeddingResult:
        if sample_rate_hz != self.sample_rate_hz:
            raise ValueError(f"YAMNet expects {self.sample_rate_hz} Hz audio, got {sample_rate_hz}")
        waveform = np.asarray(samples, dtype=np.float32)
        if waveform.ndim != 1:
            raise ValueError("expected a mono waveform")
        if waveform.size == 0:
            raise ValueError("cannot embed an empty waveform")
        embedding_rows: list[np.ndarray] = []
        score_rows: list[np.ndarray] = []
        windows = self._windows(waveform)
        for chunk in windows:
            shaped = chunk.reshape(-1) if self._input_rank == 1 else chunk.reshape(1, -1)
            self._interpreter.set_tensor(self._input_index, shaped.astype(np.float32))
            self._interpreter.invoke()
            if self._scores_index is not None:
                scores = np.asarray(
                    self._interpreter.get_tensor(self._outputs[self._scores_index]["index"]), dtype=np.float64
                )
                score_rows.append(scores.reshape(-1, scores.shape[-1]).mean(axis=0))
            if self._embeddings_index is not None:
                values = np.asarray(
                    self._interpreter.get_tensor(self._outputs[self._embeddings_index]["index"]), dtype=np.float64
                )
                embedding_rows.append(values.reshape(-1, values.shape[-1]).mean(axis=0))
        scores_array = np.mean(np.vstack(score_rows), axis=0) if score_rows else np.zeros(0)
        if embedding_rows:
            embedding_array = np.mean(np.vstack(embedding_rows), axis=0)
        else:
            # A classification-only export has no penultimate layer; the AudioSet
            # concept activations are still a usable semantic representation.
            embedding_array = scores_array
        return EmbeddingResult(
            model_name=self.name,
            embedding=tuple(float(value) for value in embedding_array),
            class_names=tuple(self.class_names),
            class_scores=tuple(float(value) for value in scores_array),
            windows=len(windows),
        )


def embedder_available(model_path: str | Path) -> tuple[bool, str]:
    """Report whether embeddings can run here, with a human-readable reason."""

    if not Path(model_path).exists():
        return False, f"model file missing: {model_path}"
    try:
        _interpreter_classes()
    except ModuleNotFoundError as exc:
        return False, str(exc)
    return True, "ready"
