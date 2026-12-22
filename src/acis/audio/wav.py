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


def _read_riff(path: Path) -> tuple["np.ndarray", int, int]:
    """Decode PCM and IEEE-float WAV files straight from the RIFF chunks.

    Python's ``wave`` module refuses IEEE float WAVs (format tag 3), which is
    what research recorders and the bat corpus ship. Reading the chunks here
    keeps one code path for PCM 8/16/24/32-bit and float 32/64-bit.
    """

    raw = path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"not a RIFF/WAVE file: {path}")
    offset = 12
    fmt: tuple[int, int, int, int] | None = None  # format tag, channels, rate, bits
    data: bytes | None = None
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = int.from_bytes(raw[offset + 4 : offset + 8], "little")
        body = raw[offset + 8 : offset + 8 + chunk_size]
        if chunk_id == b"fmt ":
            tag = int.from_bytes(body[0:2], "little")
            channels = int.from_bytes(body[2:4], "little")
            rate = int.from_bytes(body[4:8], "little")
            bits = int.from_bytes(body[14:16], "little")
            if tag == 0xFFFE and len(body) >= 40:  # WAVE_FORMAT_EXTENSIBLE
                tag = int.from_bytes(body[24:26], "little")
            fmt = (tag, channels, rate, bits)
        elif chunk_id == b"data":
            data = body
        offset += 8 + chunk_size + (chunk_size & 1)
    if fmt is None or data is None:
        raise ValueError(f"WAV file {path} has no fmt/data chunk")
    tag, channels, rate, bits = fmt
    if tag == 3 and bits == 32:
        samples = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        samples = np.frombuffer(data, dtype="<f8").astype(np.float32)
    elif tag == 1:
        samples = _decode_frames(data, bits // 8)
    else:
        raise ValueError(f"unsupported WAV encoding in {path}: tag={tag} bits={bits}")
    if channels > 1:
        samples = samples[: len(samples) - len(samples) % channels].reshape(-1, channels).mean(axis=1)
    return samples, rate, channels


def read_wav(path: str | Path, *, target_rate_hz: int | None = TARGET_SAMPLE_RATE_HZ) -> AudioClip:
    """Decode a PCM WAV file to mono float32 at ``target_rate_hz``.

    ``target_rate_hz=None`` keeps the file's native rate. That matters for
    ultrasonic recorders (the bat corpus is 250 kHz): resampling to 16 kHz would
    fold everything above 8 kHz into the audible band and destroy the signal.
    """

    path = Path(path)
    try:
        samples, source_rate, channels = _read_riff(path)
    except FileNotFoundError as exc:
        raise ValueError(f"invalid WAV file {path}: {exc}") from exc
    if channels <= 0 or source_rate <= 0:
        raise ValueError(f"invalid WAV metadata in {path}")
    if samples.size == 0:
        raise ValueError(f"WAV file {path} has no audio frames")
    if target_rate_hz is not None and source_rate != target_rate_hz:
        samples = resample_linear(samples, source_rate, target_rate_hz)
    return AudioClip(
        samples=np.ascontiguousarray(samples, dtype=np.float32),
        sample_rate_hz=target_rate_hz or source_rate,
    )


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
