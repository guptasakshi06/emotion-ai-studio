"""Analyze every supported audio file in a directory and export a tidy CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from emotion_ai.inference import EmotionPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir")
    parser.add_argument("--model", default="artifacts/emotion_model.joblib")
    parser.add_argument("--output", default="batch_predictions.csv")
    args = parser.parse_args()

    predictor = EmotionPredictor(args.model)
    root = Path(args.input_dir)
    files = sorted(path for path in root.rglob("*") if path.suffix.lower() in {".wav", ".flac", ".ogg"})
    if not files:
        raise SystemExit(f"No supported audio files found under {root}")

    rows = []
    for index, path in enumerate(files, start=1):
        try:
            result = predictor.predict_source(path, include_timeline=False)
            rows.append(
                {
                    "file": str(path),
                    "emotion": result["emotion"],
                    "confidence": result["confidence"],
                    **{f"probability_{key}": value for key, value in result["probabilities"].items()},
                    **result["acoustics"],
                    "error": "",
                }
            )
        except Exception as error:
            rows.append({"file": str(path), "error": str(error)})
        print(f"Processed {index}/{len(files)}: {path.name}")

    output = Path(args.output)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {len(rows)} rows to {output.resolve()}")


if __name__ == "__main__":
    main()
