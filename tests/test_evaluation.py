import pytest

from app.evaluation import mcnemar_exact, policy_metrics, threshold_sweep

TEXTS = [
    "when will my card arrive",       # routine, correct, confident
    "my card was stolen",             # critical, predicted critical
    "fraud charge on my account",     # critical truth, predicted routine
    "something unclear",              # routine, low confidence
]
Y_TRUE = [
    "card_arrival",
    "lost_or_stolen_card",
    "card_payment_not_recognised",
    "exchange_rate",
]
PREDICTIONS = [
    ("card_arrival", 0.95),
    ("lost_or_stolen_card", 0.90),
    ("card_arrival", 0.92),   # wrong + confident: keyword rule must catch
    ("exchange_rate", 0.40),
]


def test_full_policy_metrics_hand_computed():
    m = policy_metrics(TEXTS, Y_TRUE, PREDICTIONS, 0.7, "full")
    assert m["critical_total"] == 2
    assert m["missed_critical"] == 0        # keyword rule caught the fraud
    assert m["escalation_recall"] == 1.0
    assert m["auto_resolved"] == 1          # only the first message
    assert m["auto_resolve_coverage"] == 0.25
    assert m["auto_resolve_accuracy"] == 1.0


def test_baseline_policy_misses_keyword_case():
    m = policy_metrics(TEXTS, Y_TRUE, PREDICTIONS, 0.7, "baseline")
    assert m["missed_critical"] == 1        # fraud predicted as routine
    assert m["escalation_recall"] == 0.5
    assert m["auto_resolved"] == 3          # no confidence gate either


def test_policy_metrics_rejects_unknown_policy():
    with pytest.raises(ValueError):
        policy_metrics(TEXTS, Y_TRUE, PREDICTIONS, 0.7, "magic")


def test_threshold_sweep_coverage_is_non_increasing():
    sweep = threshold_sweep(TEXTS, Y_TRUE, PREDICTIONS,
                            thresholds=[0.3, 0.5, 0.7, 0.9])
    coverages = [row["auto_resolve_coverage"] for row in sweep]
    assert coverages == sorted(coverages, reverse=True)


def test_mcnemar_no_discordant_pairs():
    result = mcnemar_exact(["a", "b"], ["a", "b"], ["a", "b"])
    assert result["discordant_pairs"] == 0
    assert result["p_value_exact_two_sided"] == 1.0
    assert result["significant_at_0_05"] is False


def test_mcnemar_strong_difference_is_significant():
    y_true = ["a"] * 20
    baseline = ["b"] * 18 + ["a"] * 2   # baseline mostly wrong
    full = ["a"] * 20                    # full always right
    result = mcnemar_exact(y_true, baseline, full)
    assert result["baseline_wrong_full_correct"] == 18
    assert result["baseline_correct_full_wrong"] == 0
    assert result["p_value_exact_two_sided"] < 0.001
    assert result["significant_at_0_05"] is True


def test_mcnemar_symmetric_errors_not_significant():
    y_true = ["a"] * 10
    baseline = ["a"] * 5 + ["b"] * 5
    full = ["b"] * 5 + ["a"] * 5
    result = mcnemar_exact(y_true, baseline, full)
    assert result["p_value_exact_two_sided"] == 1.0
