"""Reproducible, speaker-independent model training and evaluation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import FeatureConfig
from .dataset import discover_ravdess, grouped_holdout_indices
from .features import extract_features, feature_names, load_audio


def build_candidates(random_state: int = 42) -> dict[str, object]:
    """Return a compact model benchmark suitable for the RAVDESS dataset."""

    return {
        "svm_rbf": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=10.0,
                        gamma="scale",
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "mlp": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(256, 128),
                        activation="relu",
                        alpha=0.001,
                        learning_rate="adaptive",
                        # Early stopping in some scikit-learn/NumPy combinations
                        # calls np.isnan on decoded string labels and raises a
                        # TypeError. Cross-validation still provides model
                        # selection, so disabling it is both portable and safe.
                        early_stopping=False,
                        max_iter=350,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _fingerprint(manifest: pd.DataFrame, config: FeatureConfig) -> str:
    entries = []
    for path_str in manifest["path"]:
        path = Path(path_str)
        stat = path.stat()
        entries.append((str(path), stat.st_size, stat.st_mtime_ns))
    payload = {"files": entries, "config": config.to_dict(), "version": 1}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _extract_one(path: str, config: FeatureConfig) -> np.ndarray:
    y, sample_rate = load_audio(path, config)
    return extract_features(y, sample_rate, config)


def extract_dataset_features(
    manifest: pd.DataFrame,
    config: FeatureConfig,
    cache_path: str | Path,
    n_jobs: int = 1,
    force: bool = False,
) -> np.ndarray:
    """Extract features once and reuse them while the dataset is unchanged."""

    cache_path = Path(cache_path)
    fingerprint = _fingerprint(manifest, config)
    if cache_path.exists() and not force:
        cached = joblib.load(cache_path)
        if cached.get("fingerprint") == fingerprint:
            print(f"Using cached features: {cache_path}")
            return np.asarray(cached["features"], dtype=np.float32)

    print(f"Extracting {len(manifest)} recordings...")
    if n_jobs == 1:
        rows = []
        for index, path in enumerate(manifest["path"], start=1):
            rows.append(_extract_one(path, config))
            if index % 100 == 0 or index == len(manifest):
                print(f"  processed {index}/{len(manifest)}")
    else:
        rows = Parallel(n_jobs=n_jobs, prefer="threads", verbose=5)(
            delayed(_extract_one)(path, config) for path in manifest["path"]
        )

    matrix = np.vstack(rows).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "fingerprint": fingerprint,
            "features": matrix,
            "feature_names": feature_names(config),
        },
        cache_path,
        compress=3,
    )
    return matrix


def _augment_waveform(
    y: np.ndarray, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """Apply light gain, noise, and time-shift augmentation to training audio."""

    augmented = y.astype(np.float32).copy()
    augmented *= float(rng.uniform(0.8, 1.2))
    rms = float(np.sqrt(np.mean(augmented**2)) + 1e-8)
    augmented += rng.normal(0, rms * rng.uniform(0.002, 0.012), len(augmented))
    max_shift = int(0.12 * sample_rate)
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift > 0:
        augmented = np.pad(augmented, (shift, 0))[: len(y)]
    elif shift < 0:
        augmented = np.pad(augmented[-shift:], (0, -shift))[: len(y)]
    return np.clip(augmented, -1.0, 1.0)


def augment_features(
    manifest: pd.DataFrame,
    indices: list[int] | np.ndarray,
    config: FeatureConfig,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one deterministic extra sample for each selected recording."""

    vectors, labels = [], []
    selected = manifest.iloc[list(indices)]
    print(f"Augmenting {len(selected)} training recordings...")
    for offset, row in enumerate(selected.itertuples(index=False)):
        y, sample_rate = load_audio(row.path, config)
        rng = np.random.default_rng(random_state + offset)
        augmented = _augment_waveform(y, sample_rate, rng)
        vectors.append(extract_features(augmented, sample_rate, config))
        labels.append(row.emotion)
    return np.vstack(vectors).astype(np.float32), np.asarray(labels)


def compare_models(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare candidates with actor-disjoint stratified cross-validation."""

    folds = min(5, len(np.unique(groups)))
    if folds < 2:
        raise ValueError("At least two actors are required for cross-validation")
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=random_state)
    rows = []
    for name, estimator in build_candidates(random_state).items():
        print(f"Cross-validating {name}...")
        result = cross_validate(
            estimator,
            x,
            y,
            groups=groups,
            cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
            n_jobs=1,
            error_score="raise",
        )
        rows.append(
            {
                "model": name,
                "accuracy_mean": float(np.mean(result["test_accuracy"])),
                "accuracy_std": float(np.std(result["test_accuracy"])),
                "macro_f1_mean": float(np.mean(result["test_macro_f1"])),
                "macro_f1_std": float(np.std(result["test_macro_f1"])),
                "fit_seconds_mean": float(np.mean(result["fit_time"])),
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)


def train_project(
    data_dir: str | Path,
    output_dir: str | Path = "artifacts",
    reports_dir: str | Path = "reports",
    model_name: str = "auto",
    compare: bool = True,
    augment: bool = False,
    n_jobs: int = 1,
    random_state: int = 42,
    force_features: bool = False,
) -> dict:
    """Run discovery, evaluation, final training, and artifact generation."""

    output_dir, reports_dir = Path(output_dir), Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    config = FeatureConfig()

    manifest = discover_ravdess(data_dir)
    manifest.to_csv(reports_dir / "dataset_manifest.csv", index=False)
    x = extract_dataset_features(
        manifest,
        config,
        output_dir / "feature_cache.joblib",
        n_jobs=n_jobs,
        force=force_features,
    )
    y = manifest["emotion"].to_numpy()
    groups = manifest["actor"].to_numpy()

    cv_table = None
    if compare or model_name == "auto":
        cv_table = compare_models(x, y, groups, random_state)
        cv_table.to_csv(reports_dir / "model_comparison.csv", index=False)
        selected_name = str(cv_table.iloc[0]["model"])
    else:
        selected_name = model_name

    candidates = build_candidates(random_state)
    if selected_name not in candidates:
        raise ValueError(
            f"Unknown model '{selected_name}'. Choose from: {', '.join(candidates)}"
        )
    print(f"Selected model: {selected_name}")

    train_idx, test_idx = grouped_holdout_indices(
        manifest, test_size=0.25, random_state=random_state
    )
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]
    if augment:
        x_aug, y_aug = augment_features(manifest, train_idx, config, random_state)
        x_train = np.vstack((x_train, x_aug))
        y_train = np.concatenate((y_train, y_aug))

    evaluation_model = clone(candidates[selected_name]).fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)
    probabilities = evaluation_model.predict_proba(x_test)
    labels = list(evaluation_model.classes_)
    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "log_loss": float(log_loss(y_test, probabilities, labels=labels)),
    }

    pd.DataFrame(report).transpose().to_csv(
        reports_dir / "classification_report.csv"
    )
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=labels),
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    ).to_csv(reports_dir / "confusion_matrix.csv")
    prediction_frame = manifest.iloc[test_idx][
        ["filename", "emotion", "actor", "actor_gender", "intensity"]
    ].copy()
    prediction_frame["prediction"] = predictions
    prediction_frame["confidence"] = probabilities.max(axis=1)
    prediction_frame.to_csv(reports_dir / "holdout_predictions.csv", index=False)

    # Refit the deployable artifact on every labelled recording after honest holdout scoring.
    x_final, y_final = x, y
    if augment:
        all_idx = np.arange(len(manifest))
        x_aug, y_aug = augment_features(manifest, all_idx, config, random_state + 10_000)
        x_final = np.vstack((x, x_aug))
        y_final = np.concatenate((y, y_aug))
    production_model = clone(candidates[selected_name]).fit(x_final, y_final)

    created_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "project": "AI Speech Emotion Analytics",
        "selected_model": selected_name,
        "created_at": created_at,
        "dataset": "RAVDESS audio-only speech",
        "training_recordings": int(len(manifest)),
        "training_actors": int(manifest["actor"].nunique()),
        "holdout_actors": sorted(manifest.iloc[test_idx]["actor"].unique().tolist()),
        "metrics": metrics,
        "evaluation_protocol": "actor-grouped 25% holdout",
        "augmentation": bool(augment),
    }
    artifact = {
        "model": production_model,
        "classes": list(production_model.classes_),
        "feature_config": config.to_dict(),
        "feature_names": feature_names(config),
        "metadata": metadata,
    }
    model_path = output_dir / "emotion_model.joblib"
    joblib.dump(artifact, model_path, compress=3)

    summary = {
        "model_path": str(model_path.resolve()),
        "selected_model": selected_name,
        "metrics": metrics,
        "classes": list(production_model.classes_),
        "records": int(len(manifest)),
        "actors": int(manifest["actor"].nunique()),
        "created_at": created_at,
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps({**summary, "classification_report": report}, indent=2)
    )
    print(json.dumps(summary, indent=2))
    return summary
