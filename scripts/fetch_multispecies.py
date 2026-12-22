"""Fetch licence-verified multi-species audio. Nothing here is committed.

Only sources whose licence was verified from a primary source are fetched by
default; see ``acis.dataset.multispecies.SOURCES`` and ``docs/licence-audit.md``.

    python scripts/fetch_multispecies.py --output-dir data/multispecies --per-source 400
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "cgeorgiaw/animal-sounds"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/main"
API = f"https://huggingface.co/api/datasets/{DATASET}/tree/main"


def list_config(config: str) -> list[str]:
    with urllib.request.urlopen(f"{API}/{config}", timeout=60) as response:
        entries = json.load(response)
    return [urllib.parse.unquote(entry["path"]) for entry in entries if entry.get("type") == "file"]


def download(path: str, destination: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return False
    url = f"{BASE}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as handle:
        handle.write(response.read())
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/multispecies")
    parser.add_argument("--configs", nargs="*", default=["giant_otter", "macaque", "egyptian_fruit_bat"])
    parser.add_argument("--per-source", type=int, default=0, help="0 fetches everything")
    args = parser.parse_args()
    output = Path(args.output_dir)
    summary: dict[str, dict[str, int]] = {}
    for config in args.configs:
        paths = [path for path in list_config(config) if path.lower().endswith((".wav", ".aif", ".aiff"))]
        if args.per_source:
            paths = paths[: args.per_source]
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda path: download(path, output / path), paths))
        fetched = sum(1 for result in results if result)
        summary[config] = {"listed": len(paths), "fetched": fetched, "cached": len(paths) - fetched}
        print(f"{config}: {summary[config]}", flush=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
