"""RAVDESS discovery, filename parsing, and grouped train/test splitting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import EMOTION_MAP


@dataclass(frozen=True)
class RavdessRecord:
    path: str
    filename: str
    modality: str
    vocal_channel: str
    emotion: str
    intensity: str
    statement: str
    repetition: str
    actor: int
    actor_gender: str


def parse_ravdess_filename(path: str | Path) -> RavdessRecord:
    """Parse the official seven-field RAVDESS filename convention."""

    file_path = Path(path)
    parts = file_path.stem.split("-")
    if len(parts) != 7 or any(not part.isdigit() for part in parts):
        raise ValueError(
            f"Invalid RAVDESS filename '{file_path.name}'. Expected seven numeric fields."
        )

    modality, channel, emotion_code, intensity, statement, repetition, actor = parts
    if emotion_code not in EMOTION_MAP:
        raise ValueError(f"Unknown emotion code '{emotion_code}' in {file_path.name}")

    actor_id = int(actor)
    return RavdessRecord(
        path=str(file_path.resolve()),
        filename=file_path.name,
        modality={"01": "audio-video", "02": "video-only", "03": "audio-only"}.get(
            modality, modality
        ),
        vocal_channel={"01": "speech", "02": "song"}.get(channel, channel),
        emotion=EMOTION_MAP[emotion_code],
        intensity={"01": "normal", "02": "strong"}.get(intensity, intensity),
        statement=statement,
        repetition=repetition,
        actor=actor_id,
        actor_gender="female" if actor_id % 2 == 0 else "male",
    )


def discover_ravdess(data_dir: str | Path) -> pd.DataFrame:
    """Recursively find valid speech WAV files and return a tidy manifest."""

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    records: list[dict] = []
    skipped: list[str] = []
    for path in sorted(data_dir.rglob("*.wav")):
        try:
            record = parse_ravdess_filename(path)
        except ValueError:
            skipped.append(str(path))
            continue
        if record.vocal_channel == "speech":
            records.append(asdict(record))

    if not records:
        message = f"No valid RAVDESS speech WAV files found under {data_dir}."
        if skipped:
            message += f" Found {len(skipped)} WAV files with incompatible names."
        raise FileNotFoundError(message)

    frame = pd.DataFrame(records)
    frame.attrs["skipped_files"] = skipped
    return frame


def grouped_holdout_indices(
    manifest: pd.DataFrame, test_size: float = 0.25, random_state: int = 42
) -> tuple[list[int], list[int]]:
    """Split by actor so a person's voice never occurs in both partitions."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if manifest["actor"].nunique() < 2:
        raise ValueError("At least two distinct actors are required for a grouped split")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(manifest, manifest["emotion"], groups=manifest["actor"])
    )
    return train_idx.tolist(), test_idx.tolist()
