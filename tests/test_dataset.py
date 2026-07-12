from pathlib import Path

import pandas as pd

from emotion_ai.dataset import discover_ravdess, grouped_holdout_indices, parse_ravdess_filename


def test_parse_ravdess_filename():
    record = parse_ravdess_filename("03-01-06-02-02-01-12.wav")
    assert record.modality == "audio-only"
    assert record.vocal_channel == "speech"
    assert record.emotion == "fearful"
    assert record.intensity == "strong"
    assert record.actor == 12
    assert record.actor_gender == "female"


def test_parser_rejects_unstructured_name():
    try:
        parse_ravdess_filename("recording.wav")
    except ValueError as error:
        assert "seven numeric fields" in str(error)
    else:
        raise AssertionError("Invalid filename was accepted")


def test_discover_only_includes_speech(tmp_path: Path):
    actor = tmp_path / "Actor_01"
    actor.mkdir()
    (actor / "03-01-03-01-01-01-01.wav").touch()
    (actor / "03-02-03-01-01-01-01.wav").touch()
    (actor / "notes.wav").touch()

    manifest = discover_ravdess(tmp_path)
    assert len(manifest) == 1
    assert manifest.iloc[0]["emotion"] == "happy"
    assert len(manifest.attrs["skipped_files"]) == 1


def test_grouped_holdout_has_no_actor_leakage():
    rows = []
    for actor in range(1, 9):
        for emotion in ("calm", "happy", "sad", "angry"):
            rows.append({"actor": actor, "emotion": emotion})
    manifest = pd.DataFrame(rows)
    train_idx, test_idx = grouped_holdout_indices(manifest, test_size=0.25, random_state=7)

    train_actors = set(manifest.iloc[train_idx]["actor"])
    test_actors = set(manifest.iloc[test_idx]["actor"])
    assert train_actors.isdisjoint(test_actors)
    assert train_idx and test_idx
