import numpy as np

from emotion_ai.config import FeatureConfig
from emotion_ai.features import (
    acoustic_summary,
    extract_features,
    feature_names,
    prepare_audio,
    segment_audio,
)


def test_feature_vector_is_fixed_and_finite():
    config = FeatureConfig(duration_seconds=1.0)
    time = np.linspace(0, 1.0, config.sample_rate, endpoint=False)
    audio = (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    vector = extract_features(audio, config.sample_rate, config)
    assert vector.shape == (len(feature_names(config)),)
    assert vector.shape == (324,)
    assert np.isfinite(vector).all()


def test_prepare_audio_pads_and_crops():
    config = FeatureConfig(sample_rate=100, duration_seconds=2.0)
    assert len(prepare_audio(np.ones(50), config)) == 200
    assert len(prepare_audio(np.ones(400), config)) == 200


def test_segments_cover_long_recording():
    sample_rate = 100
    segments = segment_audio(np.ones(1_000), sample_rate, window_seconds=2.5)
    assert len(segments) > 1
    assert segments[0][0] == 0
    assert segments[-1][1] == 10.0


def test_acoustic_summary_has_expected_fields():
    sample_rate = 8_000
    time = np.linspace(0, 1.0, sample_rate, endpoint=False)
    values = acoustic_summary(np.sin(2 * np.pi * 200 * time), sample_rate)
    assert values["duration_seconds"] == 1.0
    assert 150 <= values["average_pitch_hz"] <= 250
    assert "energy_db" in values
