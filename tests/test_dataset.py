from app.dataset import (
    DEFAULT_DATA_DIR,
    EXPECTED_LABELS,
    EXPECTED_ROWS,
    EXPECTED_SHA256,
    dataset_summary,
    load_dataset,
    sha256_of,
)


def test_banking77_files_match_provenance():
    for filename, rows in EXPECTED_ROWS.items():
        path = DEFAULT_DATA_DIR / filename
        assert path.exists(), f"missing {path}; run scripts/fetch_data.py"
        assert sha256_of(path) == EXPECTED_SHA256[filename]


def test_banking77_shape_and_labels():
    train_texts, train_labels, test_texts, test_labels = load_dataset()
    assert len(train_texts) == 10003
    assert len(test_texts) == 3080
    assert len(set(train_labels)) == EXPECTED_LABELS
    assert set(test_labels) == set(train_labels)
    assert all(text.strip() for text in train_texts[:100])


def test_dataset_summary_reports_checksums():
    summary = dataset_summary()
    assert summary["license"] == "CC BY 4.0"
    assert summary["total_labels"] == 77
    assert all(
        f["sha256_matches_expected"] for f in summary["files"].values()
    )
