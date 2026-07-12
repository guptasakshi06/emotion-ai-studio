"""Predict emotion for a single local audio file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from emotion_ai.inference import EmotionPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict emotion from speech")
    parser.add_argument("audio", help="WAV, FLAC, or OGG audio file")
    parser.add_argument("--model", default="artifacts/emotion_model.joblib")
    args = parser.parse_args()

    result = EmotionPredictor(args.model).predict_source(args.audio)
    result.pop("audio", None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
