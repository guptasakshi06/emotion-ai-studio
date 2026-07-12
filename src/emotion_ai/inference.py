"""Safe model loading and prediction helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config import FeatureConfig
from .features import acoustic_summary, extract_features, load_audio, segment_audio


class EmotionPredictor:
    """Inference wrapper that keeps preprocessing synchronized with training."""

    def __init__(self, artifact_path: str | Path):
        artifact_path = Path(artifact_path)
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model not found at {artifact_path}. Run `python train.py` first."
            )
        payload: dict[str, Any] = joblib.load(artifact_path)
        required = {"model", "classes", "feature_config"}
        if not required.issubset(payload):
            raise ValueError(f"Invalid model artifact; missing {required - payload.keys()}")

        self.model = payload["model"]
        self.classes = list(payload["classes"])
        self.config = FeatureConfig.from_dict(payload["feature_config"])
        self.metadata = payload.get("metadata", {})

    def _probabilities(self, vector: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(vector.reshape(1, -1))[0]
        else:
            scores = self.model.decision_function(vector.reshape(1, -1))[0]
            scores = np.atleast_1d(scores).astype(float)
            scores -= np.max(scores)
            probabilities = np.exp(scores) / np.exp(scores).sum()
        return np.asarray(probabilities, dtype=float)

    def predict_source(self, source, include_timeline: bool = True) -> dict[str, Any]:
        y, sample_rate = load_audio(source, self.config)
        vector = extract_features(y, sample_rate, self.config)
        probabilities = self._probabilities(vector)
        order = np.argsort(probabilities)[::-1]
        top = int(order[0])

        result: dict[str, Any] = {
            "emotion": self.classes[top],
            "confidence": float(probabilities[top]),
            "probabilities": {
                label: float(probabilities[i]) for i, label in enumerate(self.classes)
            },
            "top_predictions": [
                {"emotion": self.classes[i], "confidence": float(probabilities[i])}
                for i in order[:3]
            ],
            "acoustics": acoustic_summary(y, sample_rate),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "audio": {"samples": y, "sample_rate": sample_rate},
        }

        if include_timeline:
            timeline = []
            for start, end, segment in segment_audio(y, sample_rate):
                segment_vector = extract_features(segment, sample_rate, self.config)
                segment_probs = self._probabilities(segment_vector)
                index = int(np.argmax(segment_probs))
                timeline.append(
                    {
                        "start": round(start, 2),
                        "end": round(end, 2),
                        "emotion": self.classes[index],
                        "confidence": float(segment_probs[index]),
                    }
                )
            result["timeline"] = timeline
        return result
