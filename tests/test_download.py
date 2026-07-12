import zipfile
from pathlib import Path

import pytest

from download_data import safe_extract


def test_safe_extract_rejects_path_traversal(tmp_path: Path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("../outside.txt", "not allowed")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        safe_extract(archive, tmp_path / "data")


def test_safe_extract_accepts_regular_members(tmp_path: Path):
    archive = tmp_path / "safe.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("Actor_01/sample.wav", b"audio")
    destination = tmp_path / "data"
    safe_extract(archive, destination)
    assert (destination / "Actor_01" / "sample.wav").read_bytes() == b"audio"
