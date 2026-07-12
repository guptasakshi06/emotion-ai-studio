"""Shared configuration for feature extraction and emotion labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass


EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTION_COLORS = {
    "neutral": "#64748B",
    "calm": "#14B8A6",
    "happy": "#F59E0B",
    "sad": "#3B82F6",
    "angry": "#EF4444",
    "fearful": "#8B5CF6",
    "disgust": "#84CC16",
    "surprised": "#EC4899",
}

EMOTION_ICONS = {
    "neutral": "😐",
    "calm": "😌",
    "happy": "😊",
    "sad": "😔",
    "angry": "😠",
    "fearful": "😨",
    "disgust": "🤢",
    "surprised": "😮",
}

EMOTION_GUIDANCE = {
    "neutral": "The voice has a relatively balanced acoustic profile.",
    "calm": "The voice shows comparatively steady energy and pitch patterns.",
    "happy": "The model detected speech patterns commonly associated with positive affect.",
    "sad": "The model detected speech patterns commonly associated with lower-energy affect.",
    "angry": "The model detected stronger energy or sharper vocal patterns associated with anger.",
    "fearful": "The model detected vocal patterns associated with tension or fear.",
    "disgust": "The model detected vocal patterns associated with aversion or disgust.",
    "surprised": "The model detected rapid pitch or energy changes associated with surprise.",
}


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters that must remain identical during training and inference."""

    sample_rate: int = 22_050
    duration_seconds: float = 4.0
    n_mfcc: int = 40
    n_mels: int = 64
    n_fft: int = 2_048
    hop_length: int = 512
    trim_db: int = 30

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict | None) -> "FeatureConfig":
        return cls(**(values or {}))
