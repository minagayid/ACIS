"""CLI regression tests using synthetic transcript metadata only."""
import hashlib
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
class ManifestProvenance(unittest.TestCase):
    def test_default_and_declared_labels_report_actual_bytes_not_rights(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            manifest = d / "fixture.jsonl"
            rows = [
                {"dog_id": "fixture-%d" % i, "age_group": ("A" if i % 2 else "B"),
                 "transcript": ["x" if i % 2 else "y", "x", "y"]}
                for i in range(6)
            ]
            data = ("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n").encode()
            manifest.write_bytes(data)
            metrics = d / "metrics.json"
            report = d / "report.md"
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            command = [sys.executable, str(ROOT / "scripts/age_from_sequences.py"),
                       "--manifest", str(manifest), "--folds", "2", "--permutations", "1",
                       "--output", str(report), "--metrics", str(metrics)]
            def invoke(extra):
                subprocess.run(command + extra, env=env, check=True, capture_output=True)
                result = json.loads(metrics.read_text())
                self.assertEqual(result["manifest_sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(result["manifest_bytes"], len(data))
                self.assertIs(result["corpus_provenance_verified"], False)
                self.assertIs(result["corpus_reuse_rights_verified"], False)
                rendered = report.read_text()
                self.assertIn(result["manifest_sha256"], rendered)
                self.assertIn("provenance and reuse rights are not verified", rendered)
                self.assertNotIn("CC BY-NC-SA", rendered)
                return result
            default = invoke([])
            self.assertEqual(default["corpus"], "Unspecified caller-supplied manifest")
            declared = invoke(["--corpus-label", "Synthetic transcript fixture"])
            self.assertEqual(declared["corpus"], "Synthetic transcript fixture")
            self.assertEqual(default["dog_disjoint"], declared["dog_disjoint"])
            self.assertEqual(default["leave_one_dog_out"], declared["leave_one_dog_out"])
            invalid = subprocess.run(command + ["--corpus-label", "bad\nlabel"], env=env, capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)

if __name__ == "__main__":
    unittest.main()
