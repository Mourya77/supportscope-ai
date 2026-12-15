#!/usr/bin/env python3
"""Download the Banking77 CSVs and verify their SHA-256 checksums.

The files are already cached in data/; this script exists so the dataset
can be reproduced from source. No API key or account is needed.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.dataset import (  # noqa: E402
    DEFAULT_DATA_DIR,
    EXPECTED_ROWS,
    EXPECTED_SHA256,
    TEST_URL,
    TRAIN_URL,
    load_csv,
    sha256_of,
)


def fetch(url: str, destination: Path) -> None:
    print(f"Downloading {url} -> {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        destination.write_bytes(response.read())
    digest = sha256_of(destination)
    expected = EXPECTED_SHA256[destination.name]
    texts, labels = load_csv(destination)
    print(
        f"  rows={len(texts)} labels={len(set(labels))} "
        f"sha256={digest} match={digest == expected}"
    )
    if digest != expected:
        raise SystemExit(
            f"Checksum mismatch for {destination.name}: upstream file may "
            "have changed. Update EXPECTED_SHA256 in app/dataset.py only "
            "after inspecting the new file."
        )
    if len(texts) != EXPECTED_ROWS[destination.name]:
        raise SystemExit(f"Unexpected row count in {destination.name}")


def main() -> None:
    fetch(TRAIN_URL, DEFAULT_DATA_DIR / "train.csv")
    fetch(TEST_URL, DEFAULT_DATA_DIR / "test.csv")
    print("Dataset verified: Banking77, CC BY 4.0, 77 intents.")


if __name__ == "__main__":
    main()
