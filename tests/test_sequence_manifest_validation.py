"""Synthetic CLI validation for manifest structure and identity; no real audio."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
try:
    import numpy
    HAVE_NUMPY = True
except ModuleNotFoundError:
    HAVE_NUMPY = False

@unittest.skipUnless(HAVE_NUMPY, "numpy optional extra not installed")
class SequenceManifestValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.manifest = self.directory / "manifest.jsonl"
        self.metrics = self.directory / "metrics.json"
        self.output = self.directory / "report.md"
        self.command = [sys.executable, str(ROOT / "scripts/age_from_sequences.py"),
                        "--manifest", str(self.manifest), "--folds", "2", "--permutations", "1",
                        "--metrics", str(self.metrics), "--output", str(self.output)]
        self.env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        self.rows = [{"segment_id": "s-%d" % i, "dog_id": "fixture-%d" % i,
                      "age_group": ("A" if i % 2 else "B"), "transcript": ["x", "y"]}
                     for i in range(6)]

    def run_cli(self):
        return subprocess.run(self.command, capture_output=True, text=True, env=self.env)

    def write(self, rows):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def rejects(self, rows, expectation):
        self.write(rows)
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(expectation, result.stderr)
        self.assertFalse(self.metrics.exists())
        self.assertFalse(self.output.exists())

    def test_duplicate_segment(self):
        self.rejects(self.rows + [dict(self.rows[0], dog_id="other")], "duplicate manifest segment ID")

    def test_invalid_segment(self):
        self.rejects(self.rows + [dict(self.rows[0], segment_id="  ")], "invalid manifest segment ID")

    def test_empty_transcript(self):
        self.rejects(self.rows + [dict(self.rows[0], segment_id="new", transcript=[])], "invalid or empty sequence")

    def test_non_object(self):
        self.rejects(self.rows + [None], "manifest row must be an object")

    def test_missing_subject(self):
        self.rejects(self.rows + [dict(self.rows[0], segment_id="new", dog_id=None)], "missing subject ID or task label")

    def test_missing_label(self):
        self.rejects(self.rows + [dict(self.rows[0], segment_id="new", age_group=None)], "missing subject ID or task label")

    def test_conflicting_subject_label(self):
        self.rejects(self.rows + [dict(self.rows[0], segment_id="new", age_group="C")], "conflicting task labels")

    def test_missing_manifest(self):
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FileNotFoundError", result.stderr)
        self.assertFalse(self.metrics.exists())

    def test_invalid_json(self):
        self.manifest.write_text("{broken\n")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("JSONDecodeError", result.stderr)
        self.assertFalse(self.metrics.exists())

    def test_same_symbols_and_multiple_units_per_subject_valid(self):
        self.write(self.rows + [dict(self.rows[0], segment_id="new")])
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(self.metrics.read_text())
        self.assertEqual(payload["units"], 7)
        self.assertEqual(payload["dogs"], 6)
        self.assertIs(payload["segment_id_metadata_complete"], True)
        self.assertIs(payload["exact_audio_duplicates_verified"], False)

    def test_legacy_unlabeled_ids_flagged_without_claim(self):
        rows = [{k:v for k,v in row.items() if k != "segment_id"} for row in self.rows]
        self.write(rows)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(self.metrics.read_text())
        self.assertIs(payload["segment_id_metadata_complete"], False)
        self.assertIs(payload["exact_audio_duplicates_verified"], False)

if __name__ == "__main__":
    unittest.main()
