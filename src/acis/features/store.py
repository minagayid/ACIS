"""Append-only storage for per-clip features and embeddings.

Two files hold one row per clip:

* ``features.jsonl`` - readable, diffable measured features plus provenance;
* ``embeddings.bin`` - raw float32 pretrained embeddings, with the row order
  recorded in ``embedding_ids.txt``.

Raw binary keeps a 13k-clip corpus at a few tens of megabytes instead of a
gigabyte of JSON, while every number a reviewer needs to check stays in text.
Appending makes extraction resumable: a killed run keeps the rows it finished.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:  # optional dependency
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError(
        "acis.features.store requires numpy; install the audio extra: pip install -e '.[audio]'"
    ) from exc


FEATURES_FILENAME = "features.jsonl"
EMBEDDINGS_FILENAME = "embeddings.bin"
SCORES_FILENAME = "audioset_scores.bin"
IDS_FILENAME = "embedding_ids.txt"
META_FILENAME = "meta.json"


@dataclass(frozen=True)
class ClipFeatures:
    segment_id: str
    recording_id: str
    duration_ms: int
    features: dict[str, float]
    audio_sha256: str
    embedding_model: str | None = None
    top_classes: tuple[tuple[str, float], ...] = ()

    def to_json(self) -> str:
        return json.dumps(
            {
                "segment_id": self.segment_id,
                "recording_id": self.recording_id,
                "duration_ms": self.duration_ms,
                "features": {key: round(float(value), 6) for key, value in self.features.items()},
                "audio_sha256": self.audio_sha256,
                "embedding_model": self.embedding_model,
                "top_classes": [[name, round(float(score), 6)] for name, score in self.top_classes],
            },
            sort_keys=True,
        )


def append_feature_record(path: str | Path, record: ClipFeatures) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.to_json() + "\n")


def read_feature_records(path: str | Path) -> dict[str, ClipFeatures]:
    path = Path(path)
    records: dict[str, ClipFeatures] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            records[payload["segment_id"]] = ClipFeatures(
                segment_id=payload["segment_id"],
                recording_id=payload["recording_id"],
                duration_ms=int(payload["duration_ms"]),
                features={str(key): float(value) for key, value in payload["features"].items()},
                audio_sha256=payload["audio_sha256"],
                embedding_model=payload.get("embedding_model"),
                top_classes=tuple((str(name), float(score)) for name, score in payload.get("top_classes", [])),
            )
    return records


class EmbeddingWriter:
    """Append embeddings and AudioSet scores, keeping row order recoverable."""

    def __init__(self, directory: str | Path, *, dimension: int, score_dimension: int, model_name: str, class_names: list[str]) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self.score_dimension = score_dimension
        self.meta = {
            "embedding_model": model_name,
            "dimension": dimension,
            "score_dimension": score_dimension,
            "class_names": class_names,
        }
        (self.directory / META_FILENAME).write_text(json.dumps(self.meta, indent=2) + "\n", encoding="utf-8")
        self._ids = self.directory / IDS_FILENAME
        self._embeddings = self.directory / EMBEDDINGS_FILENAME
        self._scores = self.directory / SCORES_FILENAME

    def existing_ids(self) -> set[str]:
        if not self._ids.exists():
            return set()
        return {line.strip() for line in self._ids.read_text(encoding="utf-8").splitlines() if line.strip()}

    def append(self, segment_id: str, embedding: "np.ndarray", scores: "np.ndarray | None" = None) -> None:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size != self.dimension:
            raise ValueError(f"embedding has {vector.size} values, expected {self.dimension}")
        with self._embeddings.open("ab") as handle:
            handle.write(vector.tobytes())
        if scores is not None and self.score_dimension:
            score_vector = np.asarray(scores, dtype=np.float32).reshape(-1)
            if score_vector.size != self.score_dimension:
                raise ValueError(f"scores have {score_vector.size} values, expected {self.score_dimension}")
            with self._scores.open("ab") as handle:
                handle.write(score_vector.tobytes())
        with self._ids.open("a", encoding="utf-8") as handle:
            handle.write(segment_id + "\n")


def load_embeddings(directory: str | Path) -> tuple[list[str], "np.ndarray", "np.ndarray", dict[str, Any]]:
    directory = Path(directory)
    meta = json.loads((directory / META_FILENAME).read_text(encoding="utf-8"))
    ids = [line.strip() for line in (directory / IDS_FILENAME).read_text(encoding="utf-8").splitlines() if line.strip()]
    dimension = int(meta["dimension"])
    matrix = np.fromfile(directory / EMBEDDINGS_FILENAME, dtype=np.float32)
    if matrix.size != len(ids) * dimension:
        raise ValueError("embedding file does not match the recorded id count; re-run extraction")
    matrix = matrix.reshape(len(ids), dimension)
    score_dimension = int(meta.get("score_dimension") or 0)
    if score_dimension:
        scores = np.fromfile(directory / SCORES_FILENAME, dtype=np.float32).reshape(len(ids), score_dimension)
    else:  # pragma: no cover - only when scores were not requested
        scores = np.zeros((len(ids), 0), dtype=np.float32)
    return ids, matrix, scores, meta
