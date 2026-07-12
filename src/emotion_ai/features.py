"""Audio loading, fixed-length preparation, and acoustic feature extraction."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np

from .config import FeatureConfig


AudioSource = str | Path | bytes | bytearray | BinaryIO


def load_audio(
    source: AudioSource, config: FeatureConfig | None = None
) -> tuple[np.ndarray, int]:
    """Load file path, uploaded bytes, or a file-like object as mono audio."""

    config = config or FeatureConfig()
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    elif hasattr(source, "seek"):
        source.seek(0)

    y, sample_rate = librosa.load(source, sr=config.sample_rate, mono=True)
    if y.size == 0:
        raise ValueError("The supplied audio contains no samples")
    if not np.isfinite(y).all():
        raise ValueError("The supplied audio contains invalid samples")

    y, _ = librosa.effects.trim(y.astype(np.float32), top_db=config.trim_db)
    if y.size < int(0.25 * sample_rate):
        raise ValueError("Please provide at least 0.25 seconds of audible speech")
    return y, sample_rate


def prepare_audio(y: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    """Crop or zero-pad audio to a deterministic duration."""

    config = config or FeatureConfig()
    target_length = int(config.sample_rate * config.duration_seconds)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size > target_length:
        start = (y.size - target_length) // 2
        return y[start : start + target_length]
    if y.size < target_length:
        total_padding = target_length - y.size
        left = total_padding // 2
        return np.pad(y, (left, total_padding - left))
    return y


def _summary(matrix: np.ndarray) -> np.ndarray:
    """Return per-row mean and standard deviation."""

    matrix = np.atleast_2d(matrix)
    return np.concatenate((np.mean(matrix, axis=1), np.std(matrix, axis=1)))


def feature_names(config: FeatureConfig | None = None) -> list[str]:
    config = config or FeatureConfig()
    names: list[str] = []
    for group, count in (
        ("mfcc", config.n_mfcc),
        ("mfcc_delta", config.n_mfcc),
        ("chroma", 12),
        ("mel_db", config.n_mels),
    ):
        names.extend(f"{group}_{stat}_{i:02d}" for stat in ("mean", "std") for i in range(count))
    for feature in ("centroid", "bandwidth", "rolloff", "zcr", "rms", "flatness"):
        names.extend((f"{feature}_mean", f"{feature}_std"))
    return names


def extract_features(
    y: np.ndarray, sample_rate: int, config: FeatureConfig | None = None
) -> np.ndarray:
    """Create a rich, fixed-size vector from one speech recording."""

    config = config or FeatureConfig()
    if sample_rate != config.sample_rate:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=config.sample_rate)
        sample_rate = config.sample_rate
    y = prepare_audio(y, config)

    stft = np.abs(
        librosa.stft(y, n_fft=config.n_fft, hop_length=config.hop_length)
    )
    power = stft**2
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sample_rate,
        n_mfcc=config.n_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    delta = librosa.feature.delta(mfcc)
    chroma = librosa.feature.chroma_stft(
        S=stft, sr=sample_rate, hop_length=config.hop_length
    )
    mel = librosa.feature.melspectrogram(
        S=power,
        sr=sample_rate,
        n_mels=config.n_mels,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    spectral = (
        librosa.feature.spectral_centroid(S=stft, sr=sample_rate),
        librosa.feature.spectral_bandwidth(S=stft, sr=sample_rate),
        librosa.feature.spectral_rolloff(S=stft, sr=sample_rate),
        librosa.feature.zero_crossing_rate(y),
        librosa.feature.rms(S=stft),
        librosa.feature.spectral_flatness(S=power),
    )

    vector = np.concatenate(
        [_summary(mfcc), _summary(delta), _summary(chroma), _summary(mel_db)]
        + [_summary(item) for item in spectral]
    ).astype(np.float32)
    expected_size = len(feature_names(config))
    if vector.size != expected_size or not np.isfinite(vector).all():
        raise ValueError(
            f"Feature extraction produced an invalid vector ({vector.size}, expected {expected_size})"
        )
    return vector


def extract_from_source(
    source: AudioSource, config: FeatureConfig | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    config = config or FeatureConfig()
    y, sample_rate = load_audio(source, config)
    return extract_features(y, sample_rate, config), y, sample_rate


def acoustic_summary(y: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Produce interpretable descriptive audio statistics, not model labels."""

    duration = len(y) / sample_rate
    rms = librosa.feature.rms(y=y)[0]
    rms_db = float(librosa.amplitude_to_db(np.maximum(rms, 1e-10)).mean())
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    try:
        f0 = librosa.yin(y, fmin=65, fmax=400, sr=sample_rate)
        valid_f0 = f0[np.isfinite(f0)]
        pitch = float(np.median(valid_f0)) if valid_f0.size else 0.0
    except (ValueError, FloatingPointError):
        pitch = 0.0

    return {
        "duration_seconds": round(float(duration), 2),
        "average_pitch_hz": round(pitch, 1),
        "energy_db": round(rms_db, 1),
        "spectral_brightness_hz": round(float(np.mean(centroid)), 1),
        "zero_crossing_rate": round(float(np.mean(zcr)), 4),
        "spectral_flatness": round(float(np.mean(flatness)), 4),
    }


def segment_audio(
    y: np.ndarray, sample_rate: int, window_seconds: float = 2.5
) -> list[tuple[float, float, np.ndarray]]:
    """Create overlapping windows for an emotion-over-time view."""

    window = max(1, int(window_seconds * sample_rate))
    hop = max(1, window // 2)
    if len(y) <= window:
        return [(0.0, len(y) / sample_rate, y)]

    segments = []
    for start in range(0, len(y) - window + 1, hop):
        end = start + window
        segments.append((start / sample_rate, end / sample_rate, y[start:end]))
    if segments[-1][1] < len(y) / sample_rate - 0.25:
        start = len(y) - window
        segments.append((start / sample_rate, len(y) / sample_rate, y[start:]))
    return segments
