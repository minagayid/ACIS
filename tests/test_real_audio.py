"""Tests for the real-audio front-end.

The standard-library suite must keep passing without numpy, so every test here
skips cleanly when the optional audio extra is not installed.
"""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

try:
    import numpy as np

    HAVE_NUMPY = True
except ModuleNotFoundError:  # pragma: no cover
    HAVE_NUMPY = False


def write_tone(path: Path, *, seconds: float = 0.25, frequency: float = 440.0, sample_rate: int = 16000) -> None:
    frames = int(seconds * sample_rate)
    samples = [
        int(0.6 * 32767 * math.sin(2 * math.pi * frequency * index / sample_rate))
        for index in range(frames)
    ]
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"".join(struct.pack("<h", value) for value in samples))


@unittest.skipUnless(HAVE_NUMPY, "audio extra (numpy) is not installed")
class RealAudioTests(unittest.TestCase):
    def test_measure_features_from_a_real_wav(self) -> None:
        from acis.audio.dsp import EXTENDED_FEATURE_NAMES, FEATURE_NAMES, measure_features
        from acis.audio.wav import read_wav

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            write_tone(path)
            clip = read_wav(path)
            self.assertEqual(clip.sample_rate_hz, 16000)
            self.assertAlmostEqual(clip.duration_ms, 250, delta=5)
            features = measure_features(clip.samples, clip.sample_rate_hz)

        self.assertEqual(set(features), set(EXTENDED_FEATURE_NAMES))
        for name in FEATURE_NAMES:
            self.assertTrue(math.isfinite(features[name]), name)
        # A 440 Hz tone must show up in the spectrum near 440 Hz.
        self.assertAlmostEqual(features["spectral_centroid_hz"], 440, delta=40)
        self.assertGreater(features["energy_db"], -40)

    def test_resampling_and_mono_mixdown(self) -> None:
        from acis.audio.wav import read_wav

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            frames = 8000
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"".join(struct.pack("<hh", 1000, 1000) for _ in range(frames)))
            clip = read_wav(path)
        self.assertEqual(clip.sample_rate_hz, 16000)
        self.assertAlmostEqual(clip.duration_ms, 1000, delta=20)

    def test_softmax_regression_learns_a_separable_problem(self) -> None:
        from acis.models.linear import SoftmaxRegression

        rng = np.random.default_rng(7)
        rows = []
        labels = []
        for label, centre in (("left", -3.0), ("right", 3.0)):
            for _ in range(60):
                rows.append([float(centre + rng.normal(scale=0.5)), float(rng.normal())])
                labels.append(label)
        model = SoftmaxRegression(epochs=120, learning_rate=0.05).fit(rows, labels)
        self.assertGreaterEqual(model.predict(rows).count("left"), 55)

    def test_ridge_regression_beats_the_mean_on_a_linear_signal(self) -> None:
        from acis.models.linear import RidgeRegression

        rng = np.random.default_rng(11)
        rows = [[float(value), float(rng.normal())] for value in rng.uniform(-1, 1, size=200)]
        targets = [3.0 * row[0] + 12.0 for row in rows]
        model = RidgeRegression(alpha=1e-6).fit(rows, targets)
        predicted = model.predict(rows)
        error = float(np.mean(np.abs(predicted - np.asarray(targets))))
        self.assertLess(error, 0.5)


class TranscriptTests(unittest.TestCase):
    """Tokenization and corpus statistics need no optional dependency."""

    def test_transcript_statistics_and_shuffle_control(self) -> None:
        from acis.nlp.transcripts import corpus_statistics, shuffled

        statistics = corpus_statistics([["1", "1", "3"], ["2", "3"]])
        self.assertEqual(statistics.units, 2)
        self.assertEqual(statistics.tokens, 5)
        self.assertEqual(statistics.vocabulary, 3)
        tokens = ["1", "2", "3", "4", "5"]
        self.assertEqual(sorted(shuffled(tokens, seed=3)), sorted(tokens))

    def test_canine_manifest_round_trip(self) -> None:
        from acis.dataset.canine import CanineUnit

        unit = CanineUnit(
            segment_id="dog_000001_video_1_barkseq_1_bu_1",
            recording_id="dog_000001_video_1_barkseq_1",
            dog_id="dog_000001",
            breed="husky",
            age_months=52.0,
            age_group="adult",
            transcript=("1", "3", "3"),
            transcript_collapsed=("1", "3"),
            audio_path="audio_barkunits/dog_000001/clip.wav",
            duration_ms=148,
            has_barkseq_audio=True,
        )
        self.assertEqual(CanineUnit.from_dict(unit.to_dict()), unit)


@unittest.skipUnless(HAVE_NUMPY, "audio extra (numpy) is not installed")
class LanguageModelTests(unittest.TestCase):
    def test_ngram_prefers_structure_over_uniform(self) -> None:
        from acis.nlp.ngram import NGramLanguageModel

        sequences = [["1", "1", "3", "3"], ["1", "1", "3", "3"], ["2", "9", "2", "9"]]
        unigram = NGramLanguageModel(order=1).fit(sequences)
        trigram = NGramLanguageModel(order=3).fit(sequences)
        held_out = [["1", "1", "3", "3"]]
        self.assertLess(trigram.perplexity(held_out), unigram.perplexity(held_out))



if __name__ == "__main__":
    unittest.main()


class ContextLabelTest(unittest.TestCase):
    """The context task reads the corpus's own labels and refuses to guess."""

    def _unit(self, segment_id: str, label: str):
        from acis.dataset.canine import CanineUnit

        return CanineUnit(
            segment_id=segment_id,
            recording_id="rec",
            dog_id="dog_1",
            breed="husky",
            age_months=12.0,
            age_group="adult",
            transcript=(),
            transcript_collapsed=(),
            audio_path=f"{segment_id}.wav",
            duration_ms=200,
            has_barkseq_audio=False,
            context_label=label,
        )

    def test_context_labels_round_trip_through_the_manifest(self):
        from acis.dataset.canine import CanineUnit

        unit = self._unit("seg_a", "play_context")
        restored = CanineUnit.from_dict(unit.to_dict())
        self.assertEqual(restored.context_label, "play_context")

    def test_context_task_returns_the_corpus_labels(self):
        from acis.evaluation.real_audio import _labels_for

        units = [self._unit("seg_a", "play_context"), self._unit("seg_b", "alert_context")]
        self.assertEqual(_labels_for(units, "context"), ["play_context", "alert_context"])

    def test_context_task_refuses_a_corpus_without_labels(self):
        from acis.evaluation.real_audio import _labels_for

        with self.assertRaises(ValueError):
            _labels_for([self._unit("seg_a", "")], "context")
