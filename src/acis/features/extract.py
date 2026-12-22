"""Turn a manifest of real recordings into measured features and embeddings."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from acis.audio.dsp import FEATURE_SET_VERSION, measure_features
from acis.audio.embedding import YamNetEmbedder
from acis.audio.wav import read_wav
from acis.dataset.canine import CanineUnit
from acis.features.store import (
    ClipFeatures,
    EmbeddingWriter,
    append_feature_record,
    read_feature_records,
)


def sha256_file(path: str | Path, *, chunk_bytes: int = 1 << 16) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def extract_corpus(
    units: list[CanineUnit],
    audio_root: str | Path,
    output_dir: str | Path,
    *,
    embedder: YamNetEmbedder | None = None,
    limit: int | None = None,
    progress: bool = True,
    progress_every: int = 500,
) -> dict[str, object]:
    """Measure every clip that has audio and has not been processed yet.

    The run is resumable: rows already present in ``features.jsonl`` and
    ``embedding_ids.txt`` are skipped, so an interrupted extraction continues
    where it stopped.
    """

    audio_root = Path(audio_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "features.jsonl"
    done = read_feature_records(features_path)
    writer: EmbeddingWriter | None = None
    if embedder is not None:
        writer = EmbeddingWriter(
            output_dir,
            dimension=embedder.embedding_dimension,
            score_dimension=embedder.score_dimension,
            model_name=embedder.name,
            class_names=embedder.class_names,
        )
        done_ids = writer.existing_ids()
    else:
        done_ids = set(done)
    processed = 0
    skipped_missing = 0
    skipped_done = 0
    failures: list[dict[str, str]] = []
    started = time.time()
    for unit in units:
        if limit is not None and processed >= limit:
            break
        if unit.segment_id in done and unit.segment_id in done_ids:
            skipped_done += 1
            continue
        path = audio_root / unit.audio_path
        if not path.exists():
            skipped_missing += 1
            continue
        try:
            clip = read_wav(path)
            features = measure_features(clip.samples, clip.sample_rate_hz)
            result = embedder.embed(clip.samples, clip.sample_rate_hz) if embedder is not None else None
            if result is not None and writer is not None:
                scores = (
                    np.asarray(result.class_scores, dtype=np.float32) if result.class_scores else None
                )
                writer.append(unit.segment_id, np.asarray(result.embedding, dtype=np.float32), scores)
            append_feature_record(
                features_path,
                ClipFeatures(
                    segment_id=unit.segment_id,
                    recording_id=unit.recording_id,
                    duration_ms=int(features["duration_ms"]),
                    features=features,
                    audio_sha256=sha256_file(path),
                    embedding_model=result.model_name if result else None,
                    top_classes=tuple(result.top_classes(5)) if result else (),
                ),
            )
            processed += 1
        except (ValueError, OSError) as exc:
            failures.append({"segment_id": unit.segment_id, "error": str(exc)})
        if progress and processed and processed % progress_every == 0:
            elapsed = time.time() - started
            rate = processed / elapsed if elapsed else 0.0
            print(f"  extracted {processed} clips ({rate:.1f}/s)", flush=True)
    elapsed = time.time() - started
    return {
        "processed": processed,
        "skipped_already_done": skipped_done,
        "skipped_missing_audio": skipped_missing,
        "failures": failures[:20],
        "failure_count": len(failures),
        "seconds": round(elapsed, 2),
        "clips_per_second": round(processed / elapsed, 2) if elapsed else 0.0,
        "feature_set_version": FEATURE_SET_VERSION,
        "output_dir": str(output_dir),
    }
