"""Baseline and full-system intent classifiers.

Baseline: word TF-IDF (1-2 grams) + Logistic Regression.
Full:     word TF-IDF (1-2 grams) + character TF-IDF (3-5 grams,
          word-boundary aware) -> LinearSVC wrapped in sigmoid
          (Platt) calibration with 3-fold CV, so the confidence used
          by the escalation gate is a calibrated probability.

Hyperparameters were compared on a stratified validation split of the
training set (see scripts/evaluate.py), not on the test set.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .escalation import decide

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"

# Operating requirement for threshold selection: on validation data, at
# least this fraction of auto-resolved messages must be routed to the
# correct intent. The smallest threshold meeting it (max coverage) wins.
AUTO_RESOLVE_ACCURACY_TARGET = 0.97
THRESHOLD_CANDIDATES = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # .30-.95


def build_baseline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), sublinear_tf=True, min_df=2
                ),
            ),
            # alpha=0.1 is the scikit-learn >=1.10 spelling of C=10.
            ("clf", LogisticRegression(alpha=0.1, max_iter=1000)),
        ]
    )


def build_full() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), sublinear_tf=True, min_df=2
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=3,
                    max_features=30000,
                ),
            ),
        ]
    )
    calibrated = CalibratedClassifierCV(
        LinearSVC(C=1.0), method="sigmoid", cv=3
    )
    return Pipeline([("features", features), ("clf", calibrated)])


def predict_with_confidence(model, texts: list[str]) -> list[tuple[str, float]]:
    """Return [(intent, calibrated confidence)] for each text."""
    proba = model.predict_proba(texts)
    classes = list(model.classes_)
    results = []
    for row in proba:
        best = int(row.argmax())
        results.append((str(classes[best]), float(row[best])))
    return results


def select_threshold(
    texts: list[str],
    y_true: list[str],
    predictions: list[tuple[str, float]],
    target: float = AUTO_RESOLVE_ACCURACY_TARGET,
    candidates: list[float] | None = None,
) -> dict:
    """Pick the smallest threshold whose validation auto-resolve routing
    accuracy meets `target` (maximum coverage under the constraint).

    If no candidate meets the target, the highest candidate is returned
    and `target_met` is False — reported honestly, never hidden.
    """
    candidates = candidates or THRESHOLD_CANDIDATES
    rows = []
    for threshold in candidates:
        auto_total = 0
        auto_correct = 0
        for text, truth, (intent, confidence) in zip(texts, y_true, predictions):
            decision = decide(intent, confidence, text, threshold)
            if decision.action == "auto_resolve":
                auto_total += 1
                if intent == truth:
                    auto_correct += 1
        rows.append(
            {
                "threshold": threshold,
                "coverage": auto_total / len(texts) if texts else 0.0,
                "auto_resolve_accuracy": (
                    auto_correct / auto_total if auto_total else None
                ),
                "auto_resolved": auto_total,
            }
        )
    for row in rows:
        accuracy = row["auto_resolve_accuracy"]
        if accuracy is not None and accuracy >= target:
            return {
                "threshold": row["threshold"],
                "target": target,
                "target_met": True,
                "validation_coverage": row["coverage"],
                "validation_auto_resolve_accuracy": accuracy,
                "sweep": rows,
            }
    last = rows[-1]
    return {
        "threshold": last["threshold"],
        "target": target,
        "target_met": False,
        "validation_coverage": last["coverage"],
        "validation_auto_resolve_accuracy": last["auto_resolve_accuracy"],
        "sweep": rows,
    }


def select_threshold_via_validation(
    texts: list[str],
    labels: list[str],
    target: float = AUTO_RESOLVE_ACCURACY_TARGET,
    random_state: int = 42,
) -> dict:
    """Train a full model on 85% of the training data and choose the
    confidence threshold on the held-out 15% (stratified). The test set
    is never used for threshold selection.
    """
    x_sub, x_val, y_sub, y_val = train_test_split(
        texts,
        labels,
        test_size=0.15,
        random_state=random_state,
        stratify=labels,
    )
    model = build_full()
    model.fit(x_sub, y_sub)
    predictions = predict_with_confidence(model, x_val)
    selection = select_threshold(x_val, y_val, predictions, target=target)
    selection["validation_size"] = len(x_val)
    selection["validation_accuracy"] = sum(
        1 for truth, (intent, _) in zip(y_val, predictions) if intent == truth
    ) / len(y_val)
    return selection


def train_full_model(
    texts: list[str],
    labels: list[str],
    threshold: float | None = None,
) -> tuple[Pipeline, dict]:
    """Select a threshold (validation) then train on all training data."""
    started = time.time()
    if threshold is None:
        selection = select_threshold_via_validation(texts, labels)
        threshold = selection["threshold"]
    else:
        selection = {"threshold": threshold, "target_met": None}
    model = build_full()
    model.fit(texts, labels)
    metadata = {
        "model": "word+char TF-IDF -> LinearSVC(C=1.0), sigmoid-calibrated (cv=3)",
        "threshold": threshold,
        "threshold_selection": selection,
        "train_rows": len(texts),
        "labels": sorted(set(labels)),
        "label_count": len(set(labels)),
        "train_seconds": round(time.time() - started, 2),
    }
    return model, metadata


def save_model(
    model,
    metadata: dict,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as handle:
        pickle.dump(model, handle)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
):
    with model_path.open("rb") as handle:
        model = pickle.load(handle)  # noqa: S301 - own artifact only
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata
