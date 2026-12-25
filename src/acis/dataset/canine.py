"""Adapter for the public Canine Age Transition Vocalization Dataset.

Source: https://huggingface.co/datasets/ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset
License: CC BY-NC-SA 4.0. The audio is *not* redistributed here; fetch it with
`scripts/fetch_canine.py`, which keeps it outside version control.

The corpus supplies real dog bark units with per-dog metadata: breed, age in
months, developmental age group, the parent bark sequence, and a symbolic
"Elemental Dog Bark Unit" (EDBU) transcript produced by the authors' GMM. That
gives this repository something the fixture corpus could not: real audio, real
labels, and real grouping keys for subject-disjoint evaluation.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

DATASET_ID = "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
DATASET_LICENSE = "CC BY-NC-SA 4.0"
DATASET_CITATION = (
    "A Data-driven Approach to the Longitudinal Study of Canine Vocal Pattern Development "
    "(ACM Multimedia 2025), https://dl.acm.org/doi/10.1145/3746027.3758175"
)

AGE_GROUPS = ("juvenile", "puppy", "adolescent", "adult", "senior")


@dataclass(frozen=True)
class CanineUnit:
    """One bark unit: the audio clip plus the metadata attached to it."""

    segment_id: str
    recording_id: str
    dog_id: str
    breed: str
    age_months: float
    age_group: str
    transcript: tuple[str, ...]
    transcript_collapsed: tuple[str, ...]
    audio_path: str
    duration_ms: int
    has_barkseq_audio: bool
    # Where the unit sits inside its parent bark sequence, 0.0 = first.
    position_ratio: float = 0.0
    # Operational context label, when the corpus supplies one. Empty for corpora
    # that annotate only age, breed or emitter.
    context_label: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "segment_id": self.segment_id,
            "recording_id": self.recording_id,
            "dog_id": self.dog_id,
            "breed": self.breed,
            "age_months": self.age_months,
            "age_group": self.age_group,
            "transcript": list(self.transcript),
            "transcript_collapsed": list(self.transcript_collapsed),
            "audio_path": self.audio_path,
            "duration_ms": self.duration_ms,
            "has_barkseq_audio": self.has_barkseq_audio,
            "position_ratio": round(self.position_ratio, 6),
            "context_label": self.context_label,
            "dataset_id": DATASET_ID,
            "dataset_license": DATASET_LICENSE,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "CanineUnit":
        return cls(
            segment_id=str(data["segment_id"]),
            recording_id=str(data["recording_id"]),
            dog_id=str(data["dog_id"]),
            breed=str(data["breed"]),
            age_months=float(data["age_months"]),
            age_group=str(data["age_group"]),
            transcript=tuple(str(token) for token in data.get("transcript", [])),
            transcript_collapsed=tuple(str(token) for token in data.get("transcript_collapsed", [])),
            audio_path=str(data["audio_path"]),
            duration_ms=int(data["duration_ms"]),
            has_barkseq_audio=bool(data.get("has_barkseq_audio", False)),
            position_ratio=float(data.get("position_ratio", 0.0)),
            context_label=str(data.get("context_label", "")),
        )


def _segment_id(audio_path: str) -> str:
    name = Path(audio_path).name
    return name[:-4] if name.lower().endswith(".wav") else name


def build_manifest(
    metadata_tsv: str | Path,
    output_jsonl: str | Path,
    *,
    dog_range: tuple[int, int] | None = None,
    limit: int | None = None,
) -> dict[str, object]:
    """Convert the dataset's metadata table into this repository's manifest.

    ``dog_range`` selects an inclusive slice of the numeric part of ``dog_id`` so
    a run can use only the shards that were actually downloaded.
    """

    metadata_tsv = Path(metadata_tsv)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    dogs: set[str] = set()
    age_counts: dict[str, int] = {}
    with metadata_tsv.open("r", encoding="utf-8", newline="") as source, output_jsonl.open("w", encoding="utf-8") as sink:
        reader = csv.DictReader(source, delimiter="\t")
        for row in reader:
            dog_id = row["dog_id"]
            if dog_range is not None:
                try:
                    number = int(dog_id.split("_")[-1])
                except ValueError:  # pragma: no cover - defensive
                    continue
                if not dog_range[0] <= number <= dog_range[1]:
                    continue
            unit = CanineUnit(
                segment_id=_segment_id(row["barkunit_audio"]),
                recording_id=Path(row["barkseq_audio"]).stem,
                dog_id=dog_id,
                breed=row["breed"],
                age_months=float(row["age_months"]),
                age_group=row["age_group"],
                transcript=tuple(row["gmm_transcript_full"].split()),
                transcript_collapsed=tuple(row["gmm_transcript_collapsed"].split()),
                audio_path=row["barkunit_audio"],
                duration_ms=int(round(float(row["barkunit_duration_seconds"]) * 1000)),
                has_barkseq_audio=row["has_barkseq_audio"] == "1",
                position_ratio=(
                    float(row["sub_bark_start_seconds"]) / float(row["barkseq_duration_seconds"])
                    if float(row.get("barkseq_duration_seconds") or 0) > 0 else 0.0
                ),
            )
            sink.write(json.dumps(unit.to_dict(), sort_keys=True) + "\n")
            written += 1
            dogs.add(dog_id)
            age_counts[unit.age_group] = age_counts.get(unit.age_group, 0) + 1
            if limit is not None and written >= limit:
                break
    summary = {"units": written, "dogs": len(dogs), "age_groups": age_counts, "manifest": str(output_jsonl)}
    return summary


def read_manifest(path: str | Path) -> list[CanineUnit]:
    path = Path(path)
    units: list[CanineUnit] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                units.append(CanineUnit.from_dict(json.loads(line)))
    return units


def missing_audio(units: list[CanineUnit], audio_root: str | Path) -> list[str]:
    root = Path(audio_root)
    return [unit.segment_id for unit in units if not (root / unit.audio_path).exists()]
