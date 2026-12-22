"""Fetch the public canine bark-unit corpus used for real-audio evaluation.

Source: https://huggingface.co/datasets/ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset
License: CC BY-NC-SA 4.0 (research use; check the licence before any other use).
The audio is large and is never committed; this script downloads the metadata
table and the shards for the dog ids you ask for, then extracts them.

    python scripts/fetch_canine.py --output-dir data/canine --dogs 76-125
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

DATASET_ID = "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset"
BASE = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main"
SHARDS = (
    (1, 25, "audio_barkunits_dogs_000001_000025.tar"),
    (26, 50, "audio_barkunits_dogs_000026_000050.tar"),
    (51, 75, "audio_barkunits_dogs_000051_000075.tar"),
    (76, 100, "audio_barkunits_dogs_000076_000100.tar"),
    (101, 125, "audio_barkunits_dogs_000101_000125.tar"),
)


def fetch(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"exists: {destination.name}")
        return destination
    print(f"downloading {destination.name}")
    urllib.request.urlretrieve(url, destination)
    return destination


def parse_range(value: str) -> tuple[int, int]:
    low, _, high = value.partition("-")
    return int(low), int(high or low)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/canine")
    parser.add_argument("--dogs", default="76-125", help="inclusive dog id range, e.g. 76-125")
    args = parser.parse_args()
    output = Path(args.output_dir)
    low, high = parse_range(args.dogs)
    fetch(f"{BASE}/barkunit_metadata.tsv", output / "metadata.tsv")
    audio_root = output / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    for start, end, name in SHARDS:
        if end < low or start > high:
            continue
        archive = fetch(f"{BASE}/shards/{name}", output / name)
        with tarfile.open(archive) as tar:
            tar.extractall(audio_root)
        print(f"extracted {name}")
    print(f"audio root: {audio_root}")
    print("next: python -m acis.cli extract --build-manifest --metadata "
          f"{output / 'metadata.tsv'} --manifest {output / 'manifest.jsonl'} "
          f"--dog-range {low} {high} --audio-root {audio_root} "
          f"--features-dir {output / 'features'} --model data/models/yamnet/yamnet.tflite "
          f"--labels data/models/yamnet/labels.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
