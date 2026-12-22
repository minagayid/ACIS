"""Split a call into syllables and turn them into a symbolic sequence.

A bat call is not one sound: it is a short sequence of syllables separated by
gaps. Treating each call as a sequence of symbols lets the language models in
``acis.nlp`` be applied to it, and lets a classifier be asked the question that
matters: does the order of the syllables carry information, or only how often
each one appears?

The segmentation is deliberately simple and reproducible: an adaptive energy
threshold over short frames, a minimum syllable length, and a minimum gap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_MS = 5.0
MIN_SYLLABLE_MS = 15.0
MIN_GAP_MS = 12.0


@dataclass(frozen=True)
class Syllable:
    start_s: float
    end_s: float
    duration_s: float
    peak_frequency_hz: float
    centroid_hz: float
    slope_hz_per_s: float

    def to_vector(self) -> list[float]:
        return [self.duration_s, self.peak_frequency_hz, self.centroid_hz, self.slope_hz_per_s]


def _frame_energy(samples: "np.ndarray", frame: int, hop: int) -> "np.ndarray":
    if len(samples) < frame:
        padded = np.zeros(frame, dtype=np.float32)
        padded[: len(samples)] = samples
        return np.array([float(np.mean(padded ** 2))])
    count = 1 + (len(samples) - frame) // hop
    index = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    return np.mean(samples[index].astype(np.float64) ** 2, axis=1)


def segment_syllables(samples: "np.ndarray", sample_rate_hz: int) -> list[Syllable]:
    """Return the syllables in one recording, in time order."""

    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < int(0.01 * sample_rate_hz):
        return []
    frame = max(16, int(sample_rate_hz * FRAME_MS / 1000))
    hop = max(8, frame // 2)
    energy = _frame_energy(samples, frame, hop)
    if energy.size == 0:
        return []
    energy_db = 10.0 * np.log10(np.maximum(energy, 1e-12))
    floor = float(np.percentile(energy_db, 20))
    peak = float(np.max(energy_db))
    if peak - floor < 8.0:
        return []
    threshold = floor + 0.45 * (peak - floor)
    active = energy_db > threshold
    min_frames = max(1, int(MIN_SYLLABLE_MS / FRAME_MS))
    min_gap = max(1, int(MIN_GAP_MS / FRAME_MS))

    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(active):
        if not active[index]:
            index += 1
            continue
        end = index
        while end + 1 < len(active) and active[end + 1]:
            end += 1
        spans.append((index, end))
        index = end + 1
    merged: list[tuple[int, int]] = []
    for span in spans:
        if merged and span[0] - merged[-1][1] <= min_gap:
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    syllables: list[Syllable] = []
    for start_frame, end_frame in merged:
        if end_frame - start_frame + 1 < min_frames:
            continue
        start = start_frame * hop
        end = min(len(samples), (end_frame + 1) * hop + frame)
        chunk = samples[start:end]
        if chunk.size < 32:
            continue
        window = np.hanning(chunk.size)
        spectrum = np.abs(np.fft.rfft(chunk * window)) ** 2
        freqs = np.fft.rfftfreq(chunk.size, d=1.0 / sample_rate_hz)
        total = float(spectrum.sum()) or 1e-12
        centroid = float(np.dot(freqs, spectrum) / total)
        peak_frequency = float(freqs[int(np.argmax(spectrum))])
        half = max(1, chunk.size // 2)

        def _centroid(segment: "np.ndarray") -> float:
            if segment.size < 32:
                return 0.0
            spec = np.abs(np.fft.rfft(segment * np.hanning(segment.size))) ** 2
            axis = np.fft.rfftfreq(segment.size, d=1.0 / sample_rate_hz)
            return float(np.dot(axis, spec) / (float(spec.sum()) or 1e-12))

        early = _centroid(chunk[:half])
        late = _centroid(chunk[half:])
        duration = chunk.size / sample_rate_hz
        slope = (late - early) / max(duration, 1e-3)
        syllables.append(
            Syllable(
                start_s=start / sample_rate_hz,
                end_s=end / sample_rate_hz,
                duration_s=duration,
                peak_frequency_hz=peak_frequency,
                centroid_hz=centroid,
                slope_hz_per_s=slope,
            )
        )
    return syllables


def kmeans(vectors: "np.ndarray", k: int, *, iterations: int = 40, seed: int = 20261222) -> tuple["np.ndarray", "np.ndarray"]:
    """Plain k-means (numpy) so syllable symbols are reproducible without scipy."""

    rng = np.random.default_rng(seed)
    n = len(vectors)
    k = max(1, min(k, n))
    centres = vectors[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        distances = ((vectors[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for index in range(k):
            members = vectors[labels == index]
            if len(members):
                centres[index] = members.mean(axis=0)
    return labels, centres


def symbolise(
    syllable_lists: list[list[Syllable]],
    *,
    k: int = 8,
    seed: int = 20261222,
) -> tuple[list[list[str]], "np.ndarray"]:
    """Cluster syllables across the corpus, then rewrite every call as symbols."""

    flat = [syllable for syllables in syllable_lists for syllable in syllables]
    if not flat:
        return [[] for _ in syllable_lists], np.zeros((0, 4))
    matrix = np.asarray([syllable.to_vector() for syllable in flat], dtype=np.float64)
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds[stds < 1e-9] = 1.0
    standardised = (matrix - means) / stds
    labels, _ = kmeans(standardised, k, seed=seed)
    sequences: list[list[str]] = []
    cursor = 0
    for syllables in syllable_lists:
        count = len(syllables)
        sequences.append([f"s{int(label)}" for label in labels[cursor : cursor + count]])
        cursor += count
    return sequences, matrix
