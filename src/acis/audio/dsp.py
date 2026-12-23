"""Measured acoustic features computed from audio samples.

The fixture corpus used to supply hand-written acoustic summaries. This module
measures the same six canonical features (plus a wider descriptive set) from a
real waveform, so the model, prediction, and evaluation contracts keep working
while the numbers now come from audio.

Everything here is plain numpy: no compiled DSP dependency, no network, and no
hidden state. Definitions are deliberately simple and documented so a reader can
reproduce or replace any single measurement.
"""

from __future__ import annotations

import math

try:  # optional dependency
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without numpy
    raise ModuleNotFoundError(
        "acis.audio.dsp requires numpy; install the audio extra: pip install -e '.[audio]'"
    ) from exc


# Canonical six features required by configs/*.json and the baseline contract.
FEATURE_NAMES = (
    "duration_ms",
    "peak_frequency_hz",
    "spectral_centroid_hz",
    "energy_db",
    "repetition_count",
    "voiced_fraction",
)

# Wider descriptive set used by the real-audio models. Names are stable and are
# written into every feature record so a model artifact can be audited.
EXTENDED_FEATURE_NAMES = FEATURE_NAMES + (
    "spectral_bandwidth_hz",
    "spectral_rolloff_hz",
    "spectral_flatness",
    "spectral_flux",
    "zero_crossing_rate",
    "crest_factor_db",
    "f0_median_hz",
    "f0_iqr_hz",
    "hnr_db",
    "band_energy_1",
    "band_energy_2",
    "band_energy_3",
    "band_energy_4",
    "band_energy_5",
    "band_energy_6",
    "band_energy_7",
    "band_energy_8",
)

FEATURE_SET_VERSION = "measured-audio-v1"

_N_FFT = 512
_HOP = 160
_N_MELS = 40
_FMIN_HZ = 40.0
_FMAX_HZ = 7800.0
_F0_MIN_HZ = 60.0
_F0_MAX_HZ = 1200.0


def _frames(samples: "np.ndarray", frame_length: int, hop: int) -> "np.ndarray":
    """A read-only view of the frames.

    The previous version built an (frames x frame_length) integer index matrix and
    gathered through it: for a 4 s clip at 16 kHz that is a 164 MB int64 array and
    a 164 MB copy before any maths happens. A strided view costs nothing; the one
    unavoidable copy is the float64 conversion the spectrogram needs anyway.
    """
    if len(samples) < frame_length:
        padded = np.zeros(frame_length, dtype=np.float32)
        padded[: len(samples)] = samples
        return padded.reshape(1, frame_length)
    return np.lib.stride_tricks.sliding_window_view(samples, frame_length)[::hop]


def mel_filterbank(sample_rate_hz: int, n_fft: int = _N_FFT, n_mels: int = _N_MELS) -> "np.ndarray":
    """HTK-style triangular mel filterbank over the rfft bins."""

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    top = min(_FMAX_HZ, sample_rate_hz / 2.0)
    mel_points = np.linspace(hz_to_mel(_FMIN_HZ), hz_to_mel(top), n_mels + 2)
    hz_points = np.array([mel_to_hz(value) for value in mel_points])
    bins = np.floor((n_fft + 1) * hz_points / sample_rate_hz).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for index in range(n_mels):
        left, centre, right = bins[index], bins[index + 1], bins[index + 2]
        if centre == left:
            centre = min(centre + 1, n_fft // 2)
        if right == centre:
            right = min(right + 1, n_fft // 2)
        for bin_index in range(left, centre):
            filters[index, bin_index] = (bin_index - left) / max(1, centre - left)
        for bin_index in range(centre, right):
            filters[index, bin_index] = (right - bin_index) / max(1, right - centre)
    return filters


def power_spectrogram(samples: "np.ndarray", sample_rate_hz: int) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Hann-windowed power spectrogram plus frame energies and the rfft bins."""

    frame_length = min(_N_FFT, max(64, 1 << int(math.log2(max(64, min(len(samples), _N_FFT))))))
    hop = max(1, frame_length // 4)
    frames = _frames(samples, frame_length, hop).astype(np.float64)
    window = np.hanning(frame_length)
    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, n=frame_length, axis=1)
    power = (np.abs(spectrum) ** 2) / max(1e-12, float(np.sum(window ** 2)) * frame_length)
    freqs = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate_hz)
    frame_energy = power.sum(axis=1)
    return power, freqs, frame_energy


def _autocorrelation_pitch(frame: "np.ndarray", sample_rate_hz: int) -> tuple[float, float]:
    """Return (f0_hz, harmonicity) for one time-domain frame via autocorrelation."""

    centred = frame - float(np.mean(frame))
    energy = float(np.dot(centred, centred))
    if energy <= 1e-10:
        return 0.0, 0.0
    correlation = np.correlate(centred, centred, mode="full")[len(centred) - 1 :]
    min_lag = max(1, int(sample_rate_hz / _F0_MAX_HZ))
    max_lag = min(len(correlation) - 1, int(sample_rate_hz / _F0_MIN_HZ))
    if max_lag <= min_lag:
        return 0.0, 0.0
    window = correlation[min_lag:max_lag]
    peak_index = int(np.argmax(window)) + min_lag
    harmonicity = float(correlation[peak_index] / (correlation[0] or 1.0))
    if harmonicity <= 0:
        return 0.0, 0.0
    return sample_rate_hz / peak_index, min(1.0, harmonicity)


def _count_bursts(envelope_db: "np.ndarray", hop_seconds: float) -> int:
    """Count energy bursts separated by at least 40 ms.

    A single bark unit is usually one burst; a repeated sequence of barks shows
    up as several, which is what ``repetition_count`` is meant to capture.
    """

    if envelope_db.size == 0:
        return 0
    peak = float(np.max(envelope_db))
    floor = float(np.percentile(envelope_db, 20))
    if peak - floor < 6.0:
        return 0
    threshold = floor + 0.5 * (peak - floor)
    min_gap = max(1, int(round(0.04 / max(hop_seconds, 1e-6))))
    above = envelope_db > threshold
    bursts = 0
    last_peak_index = -min_gap
    index = 0
    while index < len(above):
        if above[index]:
            end = index
            while end + 1 < len(above) and above[end + 1]:
                end += 1
            segment = envelope_db[index : end + 1]
            local_peak = index + int(np.argmax(segment))
            if local_peak - last_peak_index >= min_gap:
                bursts += 1
                last_peak_index = local_peak
            index = end + 1
        else:
            index += 1
    return bursts


def measure_features(samples: "np.ndarray", sample_rate_hz: int) -> dict[str, float]:
    """Measure the canonical and extended acoustic features from a waveform."""

    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        raise ValueError("cannot measure features from an empty signal")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    samples = samples - float(np.mean(samples))
    power, freqs, frame_energy = power_spectrogram(samples, sample_rate_hz)
    frame_length = min(_N_FFT, max(64, 1 << int(math.log2(max(64, min(len(samples), _N_FFT))))))
    hop = max(1, frame_length // 4)
    hop_seconds = hop / sample_rate_hz

    total_power = float(frame_energy.sum())
    mean_power = frame_energy.mean() if frame_energy.size else 0.0
    energy_db = 10.0 * math.log10(max(mean_power, 1e-12))

    # Spectral shape from the power-weighted average spectrum.
    mean_spectrum = power.mean(axis=0) if power.size else np.zeros_like(freqs)
    spectrum_sum = float(mean_spectrum.sum()) or 1e-12
    centroid = float(np.dot(freqs, mean_spectrum) / spectrum_sum)
    bandwidth = float(np.sqrt(np.dot((freqs - centroid) ** 2, mean_spectrum) / spectrum_sum))
    cumulative = np.cumsum(mean_spectrum) / spectrum_sum
    rolloff_index = int(np.searchsorted(cumulative, 0.85))
    rolloff = float(freqs[min(rolloff_index, len(freqs) - 1)])
    peak_frequency = float(freqs[int(np.argmax(mean_spectrum))]) if mean_spectrum.size else 0.0

    normalised = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    flatness = float(np.mean(np.exp(np.mean(np.log(np.maximum(normalised, 1e-12)), axis=1))))
    flux = float(np.mean(np.sqrt(np.sum(np.diff(normalised, axis=0) ** 2, axis=1)))) if len(normalised) > 1 else 0.0

    frame_energy_db = 10.0 * np.log10(np.maximum(frame_energy, 1e-12))
    repetition_count = float(_count_bursts(frame_energy_db, hop_seconds))

    # Pitch and harmonicity on the frames that carry most of the energy.
    voiced_threshold = float(np.percentile(frame_energy_db, 70)) if frame_energy_db.size else 0.0
    candidate_indices = np.where(frame_energy_db >= voiced_threshold)[0]
    if candidate_indices.size > 64:
        step = int(math.ceil(candidate_indices.size / 64))
        candidate_indices = candidate_indices[::step]
    pitches: list[float] = []
    harmonicities: list[float] = []
    frames = _frames(samples, frame_length, hop).astype(np.float64)
    for index in candidate_indices:
        f0, harmonicity = _autocorrelation_pitch(frames[index], sample_rate_hz)
        harmonicities.append(harmonicity)
        if f0 > 0:
            pitches.append(f0)
    voiced_fraction = float(sum(1 for value in harmonicities if value >= 0.3) / len(harmonicities)) if harmonicities else 0.0
    f0_median = float(np.median(pitches)) if pitches else 0.0
    f0_iqr = float(np.subtract(*np.percentile(pitches, [75, 25]))) if len(pitches) > 3 else 0.0
    mean_harmonicity = float(np.mean(harmonicities)) if harmonicities else 0.0
    hnr_db = 10.0 * math.log10(max(mean_harmonicity, 1e-3) / max(1e-3, 1.0 - mean_harmonicity))

    rms = float(np.sqrt(np.mean(samples ** 2))) or 1e-12
    peak = float(np.max(np.abs(samples))) or 1e-12
    crest_db = 20.0 * math.log10(peak / rms)
    zero_crossing = float(np.mean(np.abs(np.diff(np.signbit(samples).astype(np.int8))))) if samples.size > 1 else 0.0

    filters = mel_filterbank(sample_rate_hz, frame_length, _N_MELS)
    mel_energy = np.log(np.maximum(power @ filters.T, 1e-10)).mean(axis=0)
    bands = np.array_split(mel_energy, 8)
    band_energies = [float(chunk.mean()) for chunk in bands]

    features = {
        "duration_ms": float(round(len(samples) / sample_rate_hz * 1000.0, 3)),
        "peak_frequency_hz": round(peak_frequency, 3),
        "spectral_centroid_hz": round(centroid, 3),
        "energy_db": round(energy_db, 3),
        "repetition_count": repetition_count,
        "voiced_fraction": round(voiced_fraction, 6),
        "spectral_bandwidth_hz": round(bandwidth, 3),
        "spectral_rolloff_hz": round(rolloff, 3),
        "spectral_flatness": round(flatness, 6),
        "spectral_flux": round(flux, 6),
        "zero_crossing_rate": round(zero_crossing, 6),
        "crest_factor_db": round(crest_db, 3),
        "f0_median_hz": round(f0_median, 3),
        "f0_iqr_hz": round(f0_iqr, 3),
        "hnr_db": round(hnr_db, 3),
    }
    for index, value in enumerate(band_energies, start=1):
        features[f"band_energy_{index}"] = round(value, 6)
    if total_power <= 0:  # pragma: no cover - defensive
        raise ValueError("signal has no measurable energy")
    return {name: float(features[name]) for name in EXTENDED_FEATURE_NAMES}
