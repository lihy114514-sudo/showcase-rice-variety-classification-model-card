from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import ARCHIVE_NAME, ARFF_NAME, LICENCE, RAW_DIR, SOURCE_PAGE, UCI_URL


class DownloadError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_data(raw_dir: Path = RAW_DIR, timeout: int = 60) -> dict[str, str]:
    """Fetch the official UCI archive and store data provenance locally."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / ARCHIVE_NAME
    arff_path = raw_dir / ARFF_NAME
    if not archive.exists():
        try:
            response = requests.get(UCI_URL, timeout=timeout)
            response.raise_for_status()
            archive.write_bytes(response.content)
        except requests.RequestException as exc:
            raise DownloadError(
                f"Unable to download the UCI Rice archive. Download it from {SOURCE_PAGE} and place it at {archive}."
            ) from exc

    if not arff_path.exists():
        with zipfile.ZipFile(archive) as bundle:
            members = [member for member in bundle.namelist() if member.lower().endswith(".arff")]
            if len(members) != 1:
                raise DownloadError("The UCI archive did not contain exactly one ARFF dataset.")
            with bundle.open(members[0]) as source, arff_path.open("wb") as destination:
                destination.write(source.read())

    manifest = {
        "dataset": "UCI Rice (Cammeo and Osmancik)",
        "source_page": SOURCE_PAGE,
        "download_url": UCI_URL,
        "archive": archive.name,
        "arff_file": arff_path.name,
        "archive_sha256": sha256(archive),
        "arff_sha256": sha256(arff_path),
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "licence": LICENCE,
    }
    (raw_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(download_data(), indent=2))
