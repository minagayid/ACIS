"""The audio route: a WAV in the request body, features measured from its samples.

This is the test for the gap the README used to admit - the service used to read
acoustic summaries out of the annotation file and never opened a WAV. The signal
below is a generated tone, so the test asserts mechanics and one number that a
tone makes unambiguous (a 440 Hz sine must measure a 440 Hz centroid). The real
recordings used for the reported numbers are not committed: see
docs/real-audio.md.
"""

import http.client
import json
import math
import struct
import tempfile
import threading
import unittest
import wave

from acis.api.service import ACISStore, create_server
from acis.dataset.loaders import join_training_examples
from acis.ingest.manifest import validate_dataset
from acis.models.baseline import ContextBaseline

try:
    import numpy  # noqa: F401
    HAVE_AUDIO = True
except ModuleNotFoundError:  # pragma: no cover - the standard-library run
    HAVE_AUDIO = False


def tone_wav(path, *, hz=440.0, seconds=1.0, rate=16000, amplitude=12000):
    frames = int(seconds * rate)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"".join(
            struct.pack("<h", int(amplitude * math.sin(2 * math.pi * hz * index / rate)))
            for index in range(frames)
        ))


@unittest.skipUnless(HAVE_AUDIO, "the audio route needs the audio extra (numpy)")
class AudioRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        recordings, annotations = validate_dataset(
            "data/examples/recordings.jsonl", "data/examples/annotations.jsonl"
        )
        cls.store = ACISStore()
        for recording in recordings:
            cls.store.add_recording(recording)
        for annotation in annotations:
            cls.store.add_annotation(annotation)
        cls.store.model = ContextBaseline().fit(join_training_examples(recordings, annotations))
        cls.store.inference_mode = "in_sample_demo"
        cls.store.training_segment_ids = set(item.annotation.segment_id for item in cls.store.model.training_examples)
        cls.server = create_server(cls.store, port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]
        cls.tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        cls.tmp.close()
        tone_wav(cls.tmp.name)
        with open(cls.tmp.name, "rb") as handle:
            cls.wav_bytes = handle.read()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def post(self, path, body, content_type="audio/wav"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request("POST", path, body=body, headers={"Content-Type": content_type})
        response = connection.getresponse()
        payload = json.loads(response.read())
        connection.close()
        return response.status, payload

    def test_health_reports_the_audio_route(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        connection.request("GET", "/health")
        health = json.loads(connection.getresponse().read())
        connection.close()
        self.assertEqual(health["audio_route"], "measured")

    def test_features_come_from_the_samples(self):
        status, payload = self.post("/v1/audio", self.wav_bytes)
        self.assertEqual(status, 200)
        self.assertEqual(payload["feature_source"], "measured")
        self.assertEqual(payload["feature_set_version"], "measured-audio-v1")
        self.assertEqual(payload["sample_rate_hz"], 16000)
        self.assertAlmostEqual(payload["duration_ms"], 1000.0, places=1)
        features = payload["features"]
        # A 440 Hz tone must land on 440 Hz, and it is voiced end to end.
        self.assertAlmostEqual(features["spectral_centroid_hz"], 440.0, delta=6.0)
        self.assertAlmostEqual(features["peak_frequency_hz"], 440.0, delta=12.0)
        self.assertAlmostEqual(features["f0_median_hz"], 440.0, delta=12.0)
        self.assertGreater(features["voiced_fraction"], 0.9)

    def test_prediction_uses_the_measurement_and_can_abstain(self):
        status, payload = self.post("/v1/audio?recording_id=rec_0001", self.wav_bytes)
        self.assertEqual(status, 200)
        prediction = payload["prediction"]
        self.assertEqual(prediction["claim_scope"], "context-associated hypothesis; not a translation or intent claim")
        self.assertEqual(prediction["evidence"]["query_in_training_set"], False)
        # A pure tone is nothing like the fixture corpus, so the honest answer is
        # an abstention rather than a label.
        self.assertTrue(prediction["abstained"])

    def test_unknown_recording_is_rejected(self):
        status, payload = self.post("/v1/audio?recording_id=nope", self.wav_bytes)
        self.assertEqual(status, 400)
        self.assertIn("unknown recording", payload["error"])

    def test_non_wav_body_is_rejected(self):
        status, payload = self.post("/v1/audio", b"not a wav file at all, no RIFF header here")
        self.assertEqual(status, 400)
        self.assertIn("RIFF/WAVE", payload["error"])


if __name__ == "__main__":
    unittest.main()
