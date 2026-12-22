"""Real WAV decoding for the audio front-end.

The contract layer (`acis.audio.validate`) only needs the standard library to
check a file's header. Measuring features from audio needs the samples, so this
module decodes PCM WAV into mono float32 at a target sample rate.

numpy is an optional dependency (`pip install -e ".[audio]"`); the rest of the
package keeps working without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:  # optional dependency
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without numpy
    raise ModuleNotFoundError(
        "acis.audio.wav requires numpy; install the audio extra: pip install -e '.[audio]'"
    ) from exc


TARGET_SAMPLE_RATE_HZ = 16000


@dataclass(frozen=True)
class AudioClip:
    """Mono float32 samples in [-1, 1] plus the rate they were resampled to."""

    samples: "np.ndarray"
    sample_rate_hz: int

    @property
    def duration_ms(self) -> int:
        return round(len(self.samples) / self.sample_rate_hz * 1000)


def _decode_frames(raw: bytes, sample_width: int) -> "np.ndarray":
    if sample_width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = data[:, 0] | (data[:, 1] << 8) | (data[:, 2] << 16)
        values = np.where(values >= 1 << 23, values - (1 << 24), values)
        return values.astype(np.float32) / float(1 << 23)
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    raise ValueError(f"unsupported sample width: {sample_width} bytes")


def read_wav(path: str | Path, *, target_rate_hz: int = TARGET_SAMPLE_RATE_HZ) -> AudioClip:
    """Decode a PCM WAV file to mono float32 at ``target_rate_hz``."""

    import wave

    path = Path(path)
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            source_rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
    except (FileNotFoundError, wave.Error) as exc:
        raise ValueError(f"invalid WAV file {path}: {exc}") from exc
    if channels <= 0 or source_rate <= 0:
        raise ValueError(f"invalid WAV metadata in {path}")
    samples = _decode_frames(raw, sample_width)
    if channels > 1:
        samples = samples[: len(samples) - len(samples) % channels].reshape(-1, channels).mean(axis=1)
    if samples.size == 0:
        raise ValueError(f"WAV file {path} has no audio frames")
    if source_rate != target_rate_hz:
        samples = resample_linear(samples, source_rate, target_rate_hz)
    return AudioClip(samples=np.ascontiguousarray(samples, dtype=np.float32), sample_rate_hz=target_rate_hz)


def resample_linear(samples: "np.ndarray", source_rate_hz: int, target_rate_hz: int) -> "np.ndarray":
    """Band-limited-enough linear resampling.

    Bark units are short and mostly low-frequency, so a linear interpolation
    after a light anti-alias average is sufficient and stays dependency-free.
    Downsampling averages a small box first so ultrasonic hiss is not folded
    into the band we measure.
    """

    if source_rate_hz == target_rate_hz:
        return samples
    ratio = source_rate_hz / float(target_rate_hz)
    if ratio > 1:
        width = max(1, int(round(ratio)))
        if width > 1:
            kernel = np.ones(width, dtype=np.float32) / width
            samples = np.convolve(samples, kernel, mode="same").astype(np.float32)
    target_length = max(1, int(round(len(samples) * target_rate_hz / source_rate_hz)))
    source_positions = np.arange(len(samples), dtype=np.float64)
    target_positions = np.linspace(0.0, len(samples) - 1, target_length)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def peak_normalize(samples: "np.ndarray", *, target_peak: float = 0.99) -> "np.ndarray":
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 1e-9:
        return samples
    return (samples * (target_peak / peak)).astype(np.float32)
