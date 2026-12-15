#!/usr/bin/env python3
"""Train the full SupportScope model and save it to models/.

Threshold selection uses a stratified validation split of the training
set; the saved model is then retrained on all training rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.classifier import (  # noqa: E402
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    save_model,
    train_full_model,
)
from app.dataset import load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--metadata-path", type=Path, default=DEFAULT_METADATA_PATH
    )
    args = parser.parse_args()

    train_texts, train_labels, _, _ = load_dataset()
    print(f"Training on {len(train_texts)} rows, {len(set(train_labels))} intents...")
    model, metadata = train_full_model(train_texts, train_labels)
    save_model(model, metadata, args.model_path, args.metadata_path)
    print(json.dumps(
        {k: metadata[k] for k in ("model", "threshold", "train_rows",
                                  "label_count", "train_seconds")},
        indent=2,
    ))
    print(f"Saved {args.model_path} and {args.metadata_path}")


if __name__ == "__main__":
    main()
