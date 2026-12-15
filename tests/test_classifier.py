from app.classifier import (
    build_baseline,
    build_full,
    predict_with_confidence,
    select_threshold,
)

# Tiny separable fixture for unit-testing the pipelines only.
# The real training/eval data is Banking77 (see app/dataset.py).
TEXTS = [
    "when will my card arrive",
    "card delivery is late",
    "where is my new card",
    "what is the exchange rate",
    "convert pounds to euros rate",
    "currency exchange rate today",
    "my card was stolen",
    "lost card please freeze it",
    "someone stole my card",
] * 4
LABELS = (
    ["card_arrival"] * 3 + ["exchange_rate"] * 3 + ["lost_or_stolen_card"] * 3
) * 4


def test_baseline_trains_and_predicts():
    model = build_baseline().fit(TEXTS, LABELS)
    predictions = predict_with_confidence(model, ["when will my card arrive"])
    assert predictions[0][0] == "card_arrival"
    assert 0.0 < predictions[0][1] <= 1.0


def test_full_model_probabilities_sum_to_one():
    model = build_full().fit(TEXTS, LABELS)
    proba = model.predict_proba(["exchange rate please", "stolen card"])
    for row in proba:
        assert abs(row.sum() - 1.0) < 1e-6


def test_full_model_predicts_critical_intent():
    model = build_full().fit(TEXTS, LABELS)
    predictions = predict_with_confidence(model, ["my card was stolen"])
    assert predictions[0][0] == "lost_or_stolen_card"


def test_select_threshold_picks_smallest_meeting_target():
    texts = ["a", "b", "c", "d"]
    y_true = ["card_arrival"] * 4
    # Confidences: two correct at high conf, one wrong at 0.6, one correct 0.4.
    predictions = [
        ("card_arrival", 0.95),
        ("card_arrival", 0.90),
        ("exchange_rate", 0.60),
        ("card_arrival", 0.40),
    ]
    selection = select_threshold(
        texts, y_true, predictions, target=0.99,
        candidates=[0.30, 0.50, 0.70, 0.90],
    )
    # 0.30 and 0.50 include the wrong 0.60 prediction; 0.70 excludes it.
    assert selection["threshold"] == 0.70
    assert selection["target_met"] is True


def test_select_threshold_reports_unmet_target():
    texts = ["a", "b"]
    y_true = ["card_arrival", "card_arrival"]
    predictions = [("exchange_rate", 0.99), ("exchange_rate", 0.98)]
    selection = select_threshold(
        texts, y_true, predictions, target=0.97, candidates=[0.30, 0.90]
    )
    assert selection["target_met"] is False
    assert selection["threshold"] == 0.90
