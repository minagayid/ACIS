"""Manifest and label-parsing tests for the multi-species adapter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from acis.dataset.multispecies import (
    SOURCES,
    SOURCES_BY_KEY,
    build_manifest,
    macaque_label,
    normalise_label,
    otter_label,
    read_manifest,
    read_bat_emitters,
)


class LabelParsingTests(unittest.TestCase):
    def test_otter_labels_handle_both_separators(self) -> None:
        self.assertEqual(otter_label("Audio S001_bark.wav"), "bark")
        self.assertEqual(otter_label("Audio_S286_isolation_call.wav"), "isolation_call")
        self.assertEqual(otter_label("Audio S075_begging scream gradation.wav"), "begging_scream_gradation")
        self.assertIsNone(otter_label("README.md"))

    def test_macaque_and_normalisation(self) -> None:
        self.assertEqual(macaque_label("AL12.wav"), "al")
        self.assertIsNone(macaque_label("12.wav"))
        self.assertEqual(normalise_label("  Begging  Scream "), "begging_scream")

    def test_unverified_sources_are_declared_not_hidden(self) -> None:
        dogs = SOURCES_BY_KEY["dogs"]
        self.assertEqual(dogs.redistribution, "unverified")
        self.assertFalse(dogs.enabled)
        self.assertTrue(all(source.licence_evidence for source in SOURCES))


class ManifestTests(unittest.TestCase):
    def test_manifest_records_licence_and_hash_per_clip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            otter_dir = root / "giant_otter"
            otter_dir.mkdir()
            (otter_dir / "Audio S001_bark.wav").write_bytes(b"RIFFfake")
            (otter_dir / "Audio S002_growl.wav").write_bytes(b"RIFFfake2")
            stats = build_manifest(root, root / "manifest.jsonl")
            rows = read_manifest(root / "manifest.jsonl")
        self.assertEqual(stats.clips, 2)
        self.assertEqual(stats.per_source, {"giant_otter": 2})
        self.assertEqual({row["licence"] for row in rows}, {"CC-BY-4.0"})
        self.assertEqual(len({row["sha256"] for row in rows}), 2)
        self.assertTrue(all(len(row["sha256"]) == 64 for row in rows))

    def test_bat_emitters_join_by_file_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "annotations.csv"
            csv_path.write_text("Emitter,File Name\n216,69809.wav\n215,71889.wav\n", encoding="utf-8")
            mapping = read_bat_emitters(csv_path)
        self.assertEqual(mapping["69809.wav"], "216")


if __name__ == "__main__":
    unittest.main()


class RecordingGroupTest(unittest.TestCase):
    """A grouped split must hold out recordings, not just clips."""

    def test_otter_recording_key_comes_from_the_filename(self):
        from acis.dataset.multispecies import otter_recording

        self.assertEqual(otter_recording("Audio S007_bark.wav"), "S007")
        self.assertEqual(otter_recording("Audio S441_contact call.wav"), "S441")
        self.assertIsNone(otter_recording("metadata.csv"))

    def test_manifest_rows_carry_a_group(self):
        import json
        import tempfile
        from pathlib import Path

        from acis.dataset.multispecies import build_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "giant_otter").mkdir()
            # Two clips from one recording, so the recording key has to group them.
            for index, name in enumerate(("Audio S001_bark.wav", "Audio S001_whistle.wav")):
                (root / "giant_otter" / name).write_bytes(f"not audio {index}, hashed only".encode())
            output = root / "manifest.jsonl"
            build_manifest(root, output)
            rows = [json.loads(line) for line in output.open(encoding="utf-8")]
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["group"] for row in rows}, {"S001"})
