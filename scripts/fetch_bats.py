"""Fetch a bounded subset of the Egyptian fruit bat corpus by HTTP range reads.

The archive.org release is a single 5.2 GB zip holding 10,000 wavs plus
``annotations.csv``. Downloading all of it to study a few hundred calls is
wasteful, so this script reads the zip's central directory, then pulls only the
members it needs with range requests.

Licence: CC BY-ND 4.0. The audio may be used for research and redistributed
verbatim with attribution, but derivatives may not be distributed, so this
repository commits neither the audio nor anything computed from it - only code,
per-clip metadata and aggregate metrics.

    python scripts/fetch_bats.py --output-dir data/bats --per-emitter 40
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARCHIVE = "https://archive.org/download/egyptian_fruit_bats_10k/egyptian_fruit_bats.zip"
BLOCK = 1 << 20


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests with a block cache."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _block(self, index: int) -> bytes:
        if index in self._cache:
            return self._cache[index]
        start = index * BLOCK
        end = min(start + BLOCK, self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        self._cache[index] = data
        return data

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size)
        chunks = []
        position = self.pos
        while position < end:
            index = position // BLOCK
            offset = position % BLOCK
            block = self._block(index)
            take = min(end - position, len(block) - offset)
            chunks.append(block[offset : offset + take])
            position += take
        self.pos = position
        return b"".join(chunks)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def select_members(annotations_csv: Path, per_emitter: int) -> list[tuple[str, str, str]]:
    """Pick a balanced subset: (member path, file name, emitter)."""

    by_emitter: dict[str, list[str]] = {}
    with annotations_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            by_emitter.setdefault(row["Emitter"].strip(), []).append(row["File Name"].strip())
    chosen: list[tuple[str, str, str]] = []
    for emitter in sorted(by_emitter):
        for name in sorted(by_emitter[emitter])[:per_emitter]:
            chosen.append((f"audio/{name}", name, emitter))
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/bats")
    parser.add_argument("--annotations", default="data/bats/annotations.csv")
    parser.add_argument("--per-emitter", type=int, default=40)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = Path(args.output_dir)
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    chosen = select_members(Path(args.annotations), args.per_emitter)
    wanted = {member for member, _, _ in chosen}
    print(f"selected {len(chosen)} clips across {len({emitter for _, _, emitter in chosen})} emitters")

    remote = HttpRangeFile(ARCHIVE)
    archive = zipfile.ZipFile(remote)
    present = {info.filename: info for info in archive.infolist() if info.filename in wanted}
    print(f"{len(present)} of {len(wanted)} members found in the archive")

    def extract(member: str) -> tuple[str, int]:
        info = present[member]
        destination = audio_dir / Path(member).name
        if destination.exists() and destination.stat().st_size == info.file_size:
            return member, info.file_size
        data = archive.read(info)
        destination.write_bytes(data)
        return member, len(data)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(extract, sorted(present)))
    total = sum(size for _, size in results)
    manifest = [
        {"file": name, "emitter": emitter, "member": member}
        for member, name, emitter in chosen
        if member in present
    ]
    (output / "subset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest)} clips, {total / 1e6:.1f} MB, to {audio_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
