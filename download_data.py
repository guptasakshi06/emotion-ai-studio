"""Download and safely extract the official RAVDESS audio-only speech archive."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path


URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
EXPECTED_MD5 = "bc696df654c87fed845eb13823edef8a"


def md5(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to verify the publisher's checksum
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    def progress(blocks: int, block_size: int, total: int) -> None:
        received = min(blocks * block_size, total) if total > 0 else blocks * block_size
        suffix = f" / {total / 1e6:.1f} MB" if total > 0 else ""
        print(f"\rDownloaded {received / 1e6:.1f} MB{suffix}", end="", flush=True)

    urllib.request.urlretrieve(url, destination, reporthook=progress)
    print()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if destination_root not in target.parents and target != destination_root:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        zipped.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default="data/raw")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    destination = Path(args.destination)
    existing = list(destination.rglob("*.wav")) if destination.exists() else []
    if len(existing) >= 1_440:
        print(f"RAVDESS already appears ready: {len(existing)} WAV files in {destination}")
        return

    archive = destination.parent / "Audio_Speech_Actors_01-24.zip"
    if not archive.exists() or md5(archive) != EXPECTED_MD5:
        if archive.exists():
            archive.unlink()
        print("Downloading the official RAVDESS speech archive (~209 MB)...")
        try:
            download(URL, archive)
        except Exception as error:
            archive.unlink(missing_ok=True)
            print(f"Download failed: {error}", file=sys.stderr)
            raise SystemExit(1) from error

    checksum = md5(archive)
    if checksum != EXPECTED_MD5:
        raise SystemExit(f"Checksum mismatch: expected {EXPECTED_MD5}, received {checksum}")

    print("Extracting dataset...")
    safe_extract(archive, destination)
    files = list(destination.rglob("*.wav"))
    print(f"Ready: extracted {len(files)} WAV files into {destination.resolve()}")
    if not args.keep_zip:
        archive.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
