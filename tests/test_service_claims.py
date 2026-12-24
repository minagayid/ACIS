"""Start the service the documented way and assert what the README promises.

The README says /health reports training_dataset and that every prediction carries
trained_on and context_claim. This test starts the service with the documented
command - the fixture corpus, --allow-synthetic, no artifact - and checks the three
fields on the wire. It is the test that would have caught the service reporting
"unknown" while the README claimed otherwise.
"""

import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.request


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ServiceClaimsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.process = subprocess.Popen(
            [sys.executable, "-m", "acis.cli", "serve",
             "--recordings", "data/examples/recordings.jsonl",
             "--annotations", "data/examples/annotations.jsonl",
             "--allow-synthetic", "--port", str(cls.port)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        cls.base = f"http://127.0.0.1:{cls.port}"
        for _ in range(80):
            time.sleep(0.1)
            try:
                urllib.request.urlopen(cls.base + "/health", timeout=1).read()
                return
            except Exception:
                continue
        cls.process.kill()
        raise AssertionError("service did not start")

    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        try:
            cls.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.process.kill()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as response:
            return json.loads(response.read())

    def post(self, path, payload):
        request = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read())

    def test_health_reports_the_training_dataset(self):
        health = self.get("/health")
        self.assertEqual(health["training_dataset"], "synthetic_fixture")
        self.assertEqual(health["inference_mode"], "in_sample_demo")

    def test_prediction_carries_trained_on_and_the_context_claim(self):
        prediction = self.post("/v1/predict", {"segment_id": "seg_0001"})
        self.assertEqual(prediction["trained_on"], "synthetic_fixture")
        self.assertIn("contract demonstration only", prediction["context_claim"])
        self.assertEqual(prediction["claim_scope"],
                         "context-associated hypothesis; not a translation or intent claim")


if __name__ == "__main__":
    unittest.main()
