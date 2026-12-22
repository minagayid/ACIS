"""Tests for syllable segmentation and symbolisation."""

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


def write_bursts(path: Path, *, bursts: int = 3, sample_rate: int = 16000) -> None:
    """Three tone bursts separated by silence."""

    def burst(frequency: float, seconds: float) -> list[int]:
        return [int(0.5 * 32767 * math.sin(2 * math.pi * frequency * i / sample_rate)) for i in range(int(seconds * sample_rate))]

    def silence(seconds: float) -> list[int]:
        return [0] * int(seconds * sample_rate)

    samples: list[int] = []
    for index in range(bursts):
        samples += burst(300 + 200 * index, 0.05)
        samples += silence(0.06)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"".join(struct.pack("<h", value) for value in samples))


@unittest.skipUnless(HAVE_NUMPY, "audio extra (numpy) is not installed")
class SyllableTests(unittest.TestCase):
    def test_segmentation_finds_separated_bursts(self) -> None:
        from acis.audio.syllables import segment_syllables
        from acis.audio.wav import read_wav

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bursts.wav"
            write_bursts(path)
            clip = read_wav(path)
            syllables = segment_syllables(clip.samples, clip.sample_rate_hz)
        self.assertEqual(len(syllables), 3)
        self.assertTrue(all(syllable.duration_s > 0.02 for syllable in syllables))
        self.assertLess(syllables[0].start_s, syllables[-1].start_s)

    def test_symbolisation_returns_one_symbol_per_syllable(self) -> None:
        from acis.audio.syllables import segment_syllables, symbolise
        from acis.audio.wav import read_wav

        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(3):
                path = Path(directory) / f"clip{index}.wav"
                write_bursts(path, bursts=2 + index)
                paths.append(path)
            syllable_lists = []
            for path in paths:
                clip = read_wav(path)
                syllable_lists.append(segment_syllables(clip.samples, clip.sample_rate_hz))
            sequences, matrix = symbolise(syllable_lists, k=2)
        self.assertEqual(len(sequences), 3)
        for sequence, syllables in zip(sequences, syllable_lists):
            self.assertEqual(len(sequence), len(syllables))
        self.assertEqual(matrix.shape[1], 4)

    def test_bag_and_order_features_have_expected_widths(self) -> None:
        from acis.evaluation.bat_sequences import _features

        sequences = [["s0", "s1", "s1"], ["s1", "s2"], ["s0", "s2", "s1"]]
        vocabulary = ["s0", "s1", "s2"]
        bag, order = _features(sequences, vocabulary, bigram_min_count=1)
        self.assertEqual(bag.shape, (3, 3))
        self.assertGreater(order.shape[1], bag.shape[1])
        bag_filtered, order_filtered = _features(sequences, vocabulary, bigram_min_count=2)
        self.assertEqual(bag_filtered.shape, (3, 3))
        self.assertLessEqual(order_filtered.shape[1], order.shape[1])


if __name__ == "__main__":
    unittest.main()
