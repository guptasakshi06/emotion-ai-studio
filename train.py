"""Command-line entry point for model training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from emotion_ai.training import train_project  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the speech emotion model")
    parser.add_argument("--data-dir", default="data/raw", help="Extracted RAVDESS directory")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument(
        "--model", choices=("auto", "svm_rbf", "random_forest", "mlp"), default="auto"
    )
    parser.add_argument(
        "--no-compare", action="store_true", help="Train --model directly without CV comparison"
    )
    parser.add_argument("--augment", action="store_true", help="Add one augmented training sample per file")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel feature workers; -1 uses all cores")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true", help="Ignore the feature cache")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_project(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        reports_dir=args.reports_dir,
        model_name=args.model,
        compare=not args.no_compare,
        augment=args.augment,
        n_jobs=args.n_jobs,
        random_state=args.seed,
        force_features=args.force_features,
    )
