"""Waveform augmentation for small, unbalanced acoustic corpora.

Small labelled sets (441 clips over 21 classes) overfit a classifier to the
recording conditions of the clips it saw. Augmenting the training side only -
never the test side - teaches the model to ignore gain, small timing shifts and
mild resampling, which is exactly what a stricter, group-disjoint split exposes.

Every transform is deterministic given its seed, so a run reproduces.
"""

from __future__ import annotations

import numpy as np

from acis.audio.wav import resample_linear


def _gain(samples: "np.ndarray", rng: np.random.Generator) -> "np.ndarray":
    return samples * float(rng.uniform(0.5, 1.6))


def _shift(samples: "np.ndarray", rng: np.random.Generator) -> "np.ndarray":
    max_shift = min(len(samples) // 5, 1600)
    if max_shift <= 0:
        return samples
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift == 0:
        return samples
    if shift > 0:
        return np.concatenate([np.zeros(shift, dtype=samples.dtype), samples[:-shift]])
    return np.concatenate([samples[-shift:], np.zeros(-shift, dtype=samples.dtype)])


def _noise(samples: "np.ndarray", rng: np.random.Generator) -> "np.ndarray":
    rms = float(np.sqrt(np.mean(samples ** 2))) or 1e-6
    snr_db = float(rng.uniform(12.0, 30.0))
    scale = rms / (10 ** (snr_db / 20.0))
    return samples + rng.normal(scale=scale, size=samples.shape).astype(samples.dtype)


def _stretch(samples: "np.ndarray", rng: np.random.Generator, sample_rate_hz: int) -> "np.ndarray":
    factor = float(rng.uniform(0.9, 1.1))
    target_rate = int(round(sample_rate_hz * factor))
    stretched = resample_linear(samples, sample_rate_hz, target_rate)
    return stretched


TRANSFORMS = {
    "gain": _gain,
    "shift": _shift,
    "noise": _noise,
}


def augment(samples: "np.ndarray", sample_rate_hz: int, *, seed: int, copies: int = 2) -> list["np.ndarray"]:
    """Return ``copies`` augmented variants of one waveform (originals excluded)."""

    rng = np.random.default_rng(seed)
    variants: list[np.ndarray] = []
    for _ in range(copies):
        current = np.asarray(samples, dtype=np.float32).copy()
        name = str(rng.choice(list(TRANSFORMS)))
        current = TRANSFORMS[name](current, rng)
        if rng.random() < 0.4:
            current = _stretch(current, rng, sample_rate_hz)
        variants.append(np.ascontiguousarray(current, dtype=np.float32))
    return variants


def channel_normalise(features: dict[str, float]) -> dict[str, float]:
    """Remove per-recording gain and channel colour.

    Band energies and overall level carry the microphone and the distance to the
    animal as much as the call. Subtracting each clip's own mean band energy and
    its own energy offset keeps the shape and drops the channel.
    """

    normalised = dict(features)
    band_keys = [key for key in features if key.startswith("band_energy_")]
    if band_keys:
        mean_band = sum(features[key] for key in band_keys) / len(band_keys)
        for key in band_keys:
            normalised[key] = features[key] - mean_band
    normalised["energy_db"] = 0.0
    normalised["hnr_db"] = features.get("hnr_db", 0.0) - features.get("hnr_db", 0.0)
    return normalised
