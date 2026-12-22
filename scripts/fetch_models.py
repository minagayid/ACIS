"""Fetch the pretrained audio model this repository uses.

YAMNet is trained on AudioSet and released under Apache-2.0. The tflite export
used here keeps the 1024-d penultimate embedding; it is 16 MB and runs on a CPU.

    python scripts/fetch_models.py --output-dir data/models/yamnet
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

MODEL_URL = "https://huggingface.co/thelou1s/yamnet/resolve/main/lite-model_yamnet_tflite_1.tflite"
LABELS_URL = "https://huggingface.co/thelou1s/yamnet/resolve/main/labels_yamnet.txt"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"exists: {destination}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, destination)
    print(f"wrote {destination} ({destination.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/models/yamnet")
    args = parser.parse_args()
    directory = Path(args.output_dir)
    download(MODEL_URL, directory / "yamnet.tflite")
    download(LABELS_URL, directory / "labels.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
