"""Multi-species corpus manifest with a licence recorded per clip.

The repository already evaluates one corpus. This module generalises the
adapter so several species can share one manifest, with two rules that are not
negotiable:

* **the licence is recorded per clip**, not per collection, because a collection
  tag can be wider than what an upstream source allows;
* **every clip carries a SHA-256**, so a reported number can be traced to the
  exact bytes it came from.

Audio is fetched by ``scripts/fetch_multispecies.py`` and never committed.
A source whose licence could not be verified is declared here with
``redistribution="unverified"`` and is excluded from manifests by default: it is
better to lose coverage than to commit something we cannot justify.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SourceSpec:
    key: str
    common_name: str
    species: str
    hf_config: str
    licence: str
    licence_url: str
    licence_evidence: str
    redistribution: str  # allowed | verbatim_only | unverified
    commercial: str
    label_kind: str  # function | identity | species
    label_note: str
    enabled: bool = True
    citation: str = ""


SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        key="giant_otter",
        common_name="Giant otter",
        species="Pteronura brasiliensis",
        hf_config="giant_otter",
        licence="CC-BY-4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
        licence_evidence="PLOS ONE 10.1371/journal.pone.0112562 states the article and its files are CC BY",
        redistribution="allowed",
        commercial="allowed",
        label_kind="function",
        label_note="22 vocalization types from the recording filenames (contact call, isolation call, begging call, growl, whistle, ...)",
        citation="Mumm & Knornschild (2016), PLOS ONE 11(4): e0112562",
    ),
    SourceSpec(
        key="macaque",
        common_name="Macaque",
        species="Macaca mulatta",
        hf_config="macaque",
        licence="CC0-1.0",
        licence_url="https://creativecommons.org/publicdomain/zero/1.0/",
        licence_evidence="archive.org item macaque_coo_calls metadata licenseurl is CC0 1.0",
        redistribution="allowed",
        commercial="allowed",
        label_kind="unresolved",
        label_note=(
            "the filename prefix does not resolve to the 8 individuals (999 of 1000 clips share 'AL'), "
            "so identity needs the upstream annotation file; audio is clean but unusable for a labelled task yet"
        ),
        enabled=False,
        citation="Earth Species Project library, macaques",
    ),
    SourceSpec(
        key="egyptian_fruit_bat",
        common_name="Egyptian fruit bat",
        species="Rousettus aegyptiacus",
        hf_config="egyptian_fruit_bat",
        licence="CC-BY-ND-4.0",
        licence_url="https://creativecommons.org/licenses/by-nd/4.0/",
        licence_evidence="archive.org item egyptian_fruit_bats_10k metadata licenseurl is CC BY-ND 4.0",
        redistribution="verbatim_only",
        commercial="allowed",
        label_kind="identity",
        label_note="emitter id from annotations.csv in the same archive; the 10k subset carries emitter only, not context",
        citation="Prat, Taub, Pratt & Yovel (2017), figshare collection 3666502",
    ),
    SourceSpec(
        key="dogs",
        common_name="Dog",
        species="Canis lupus familiaris",
        hf_config="dogs",
        licence="unverified",
        licence_url="",
        licence_evidence="archive.org items dog_barks and dog-barks-raw carry no licenceurl and the 2004 paper grants no explicit data licence",
        redistribution="unverified",
        commercial="unknown",
        label_kind="function",
        label_note="three contexts (aggression, play, contact) - the labels we want most, with the least clear licence",
        enabled=False,
        citation="Yin & McCowan (2004), Animal Behaviour 68: 343-355",
    ),
    SourceSpec(
        key="zebra_finch",
        common_name="Zebra finch",
        species="Taeniopygia guttata",
        hf_config="zebra_finch",
        licence="unverified",
        licence_url="",
        licence_evidence="figshare article 11905533 returns no licence (default: all rights reserved)",
        redistribution="unverified",
        commercial="unknown",
        label_kind="function",
        label_note="11 call types (distance call, aggressive call, begging sequence, nest call, ...)",
        enabled=False,
        citation="Elie & Theunissen (2016, 2018)",
    ),
    SourceSpec(
        key="birds",
        common_name="Birds",
        species="Aves (87 species)",
        hf_config="birds",
        licence="unverified",
        licence_url="",
        licence_evidence="NIPS4B challenge data; no licence stated on the archive.org item or the challenge pages read",
        redistribution="unverified",
        commercial="unknown",
        label_kind="species",
        label_note="87 species labels from metadata.csv",
        enabled=False,
        citation="NIPS4B bird challenge",
    ),
    SourceSpec(
        key="orca",
        common_name="Orca",
        species="Orcinus orca",
        hf_config="orca",
        licence="unverified",
        licence_url="",
        licence_evidence="archive.org item orcas_classification carries no licenceurl; Orcasound terms not read",
        redistribution="unverified",
        commercial="unknown",
        label_kind="function",
        label_note="call present / absent only",
        enabled=False,
        citation="Orcasound project",
    ),
)

SOURCES_BY_KEY = {source.key: source for source in SOURCES}


def normalise_label(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")


def otter_label(filename: str) -> str | None:
    match = re.search(r"Audio[ _]S\d+_(.+)\.wav$", filename)
    return normalise_label(match.group(1)) if match else None


def otter_recording(filename: str) -> str | None:
    """The recording a clip came from: ``Audio S007_bark.wav`` -> ``S007``.

    The otter collection holds several vocalisation clips per recording, so a
    clip-level split lets the same recording appear on both sides of a fold. This
    key is the thing a grouped split must hold out.
    """
    match = re.search(r"Audio[ _](S\d+)_", filename)
    return match.group(1) if match else None


def macaque_label(filename: str) -> str | None:
    match = re.match(r"([A-Za-z]+)\d+\.wav$", filename)
    return normalise_label(match.group(1)) if match else None


def bat_label(filename: str, emitter_by_file: dict[str, str]) -> str | None:
    value = emitter_by_file.get(filename)
    return f"emitter_{value}" if value else None


def read_bat_emitters(annotations_csv: str | Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with Path(annotations_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = (row.get("File Name") or "").strip()
            emitter = (row.get("Emitter") or "").strip()
            if name and emitter:
                mapping[name] = emitter
    return mapping


def sha256_file(path: str | Path, *, chunk_bytes: int = 1 << 16) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ManifestStats:
    clips: int = 0
    per_source: dict[str, int] = field(default_factory=dict)
    per_label: dict[str, int] = field(default_factory=dict)
    missing_labels: int = 0
    duplicates_dropped: int = 0
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "clips": self.clips,
            "per_source": self.per_source,
            "per_label": dict(sorted(self.per_label.items(), key=lambda item: -item[1])),
            "missing_labels": self.missing_labels,
            "duplicates_dropped": self.duplicates_dropped,
            "sources": self.sources,
        }


def build_manifest(
    audio_root: str | Path,
    output_jsonl: str | Path,
    *,
    bat_annotations_csv: str | Path | None = None,
    include_unverified: bool = False,
) -> ManifestStats:
    """Write one manifest row per clip, licence and hash included."""

    audio_root = Path(audio_root)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    emitters = read_bat_emitters(bat_annotations_csv) if bat_annotations_csv else {}
    stats = ManifestStats()
    seen_hashes: dict[str, str] = {}
    with output_jsonl.open("w", encoding="utf-8") as sink:
        for source in SOURCES:
            if not source.enabled and not include_unverified:
                continue
            directory = audio_root / source.hf_config
            if not directory.is_dir():
                continue
            files = sorted(path for path in directory.iterdir() if path.suffix.lower() in {".wav", ".aif", ".aiff", ".flac"})
            written_for_source = 0
            for path in files:
                name = path.name
                if source.key == "giant_otter":
                    label = otter_label(name)
                    group = otter_recording(name) or name
                elif source.key == "macaque":
                    label = macaque_label(name)
                    group = name
                elif source.key == "egyptian_fruit_bat":
                    label = bat_label(name, emitters)
                    group = name
                else:
                    label = None
                    group = name
                if label is None:
                    stats.missing_labels += 1
                    continue
                digest = sha256_file(path)
                if digest in seen_hashes:
                    # The otter collection ships every recording twice, once with
                    # spaces and once with underscores in the filename. Identical
                    # bytes under two names would leak the same clip into both
                    # sides of a split, so the duplicate is dropped and counted.
                    stats.duplicates_dropped += 1
                    continue
                seen_hashes[digest] = name
                row = {
                    "clip_id": f"{source.key}:{name}",
                    "source": source.key,
                    "species": source.species,
                    "common_name": source.common_name,
                    "label": label,
                    "group": group,
                    "label_kind": source.label_kind,
                    "licence": source.licence,
                    "licence_url": source.licence_url,
                    "licence_evidence": source.licence_evidence,
                    "redistribution": source.redistribution,
                    "audio_path": f"{source.hf_config}/{name}",
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                }
                sink.write(json.dumps(row, sort_keys=True) + "\n")
                written_for_source += 1
                stats.per_label[label] = stats.per_label.get(label, 0) + 1
            if written_for_source:
                stats.per_source[source.key] = written_for_source
                stats.sources.append(source.key)
                stats.clips += written_for_source
    return stats


def read_manifest(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def licence_table() -> list[dict[str, str]]:
    """Rows for the audit document: one per source, verified or not."""

    return [
        {
            "source": source.common_name,
            "species": source.species,
            "licence": source.licence,
            "redistribution": source.redistribution,
            "commercial": source.commercial,
            "labels": source.label_kind,
            "evidence": source.licence_evidence,
        }
        for source in SOURCES
    ]
