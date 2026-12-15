"""Banking77 dataset loading and provenance.

Source: PolyAI-LDN/task-specific-datasets (Banking77), CC BY 4.0.
https://github.com/PolyAI-LDN/task-specific-datasets
Paper: Casanueva et al. (2020), "Efficient Intent Detection with Dual
Sentence Encoders", https://arxiv.org/abs/2003.04807

The CSVs are cached in data/ (about 1 MB total). scripts/fetch_data.py
re-downloads them and verifies the SHA-256 checksums below.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets"
    "/master/banking_data/train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets"
    "/master/banking_data/test.csv"
)
# Checksums of the files as downloaded on 2026-12-15.
EXPECTED_SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
EXPECTED_ROWS = {"train.csv": 10003, "test.csv": 3080}
EXPECTED_LABELS = 77


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csv(path: Path) -> tuple[list[str], list[str]]:
    """Load one Banking77 CSV as (texts, labels)."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    texts = [row["text"] for row in rows]
    labels = [row["category"] for row in rows]
    return texts, labels


def load_dataset(
    data_dir: Path | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (train_texts, train_labels, test_texts, test_labels)."""
    directory = data_dir or DEFAULT_DATA_DIR
    train_texts, train_labels = load_csv(directory / "train.csv")
    test_texts, test_labels = load_csv(directory / "test.csv")
    return train_texts, train_labels, test_texts, test_labels


def dataset_summary(data_dir: Path | None = None) -> dict:
    directory = data_dir or DEFAULT_DATA_DIR
    summary: dict = {
        "name": "Banking77 (PolyAI task-specific-datasets)",
        "license": "CC BY 4.0",
        "train_url": TRAIN_URL,
        "test_url": TEST_URL,
        "files": {},
    }
    all_labels: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        path = directory / filename
        texts, labels = load_csv(path)
        all_labels.update(labels)
        summary["files"][filename] = {
            "rows": len(texts),
            "labels": len(set(labels)),
            "sha256": sha256_of(path),
            "sha256_matches_expected": sha256_of(path) == EXPECTED_SHA256[filename],
        }
    summary["total_labels"] = len(all_labels)
    return summary
