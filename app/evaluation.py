"""Policy-level evaluation metrics and the McNemar paired test."""
from __future__ import annotations

import math

from .escalation import CRITICAL_INTENTS, baseline_decide, decide


def policy_metrics(
    texts: list[str],
    y_true: list[str],
    predictions: list[tuple[str, float]],
    threshold: float,
    policy: str = "full",
) -> dict:
    """Escalation/coverage metrics for one policy on labelled data.

    policy="baseline": escalate only if predicted intent is critical.
    policy="full":     keyword rules + critical intents + confidence gate.
    """
    if policy not in ("baseline", "full"):
        raise ValueError(f"unknown policy: {policy}")
    total = len(y_true)
    critical_total = sum(1 for label in y_true if label in CRITICAL_INTENTS)
    escalated = 0
    escalated_critical = 0
    missed_critical = 0
    auto_total = 0
    auto_correct = 0
    reasons: dict[str, int] = {}

    for text, truth, (intent, confidence) in zip(texts, y_true, predictions):
        if policy == "baseline":
            decision = baseline_decide(intent)
        else:
            decision = decide(intent, confidence, text, threshold)
        reasons[decision.reason.split(":")[0]] = (
            reasons.get(decision.reason.split(":")[0], 0) + 1
        )
        is_critical = truth in CRITICAL_INTENTS
        if decision.action == "escalate":
            escalated += 1
            if is_critical:
                escalated_critical += 1
        else:
            auto_total += 1
            if intent == truth:
                auto_correct += 1
            if is_critical:
                missed_critical += 1

    return {
        "policy": policy,
        "threshold": threshold if policy == "full" else None,
        "total": total,
        "critical_total": critical_total,
        "escalated": escalated,
        "escalation_rate": escalated / total if total else 0.0,
        "escalation_recall": (
            escalated_critical / critical_total if critical_total else None
        ),
        "missed_critical": missed_critical,
        "auto_resolved": auto_total,
        "auto_resolve_coverage": auto_total / total if total else 0.0,
        "auto_resolve_accuracy": (
            auto_correct / auto_total if auto_total else None
        ),
        "decision_reasons": reasons,
    }


def threshold_sweep(
    texts: list[str],
    y_true: list[str],
    predictions: list[tuple[str, float]],
    thresholds: list[float] | None = None,
) -> list[dict]:
    """Descriptive sweep of the full policy over confidence thresholds.

    The operating threshold is chosen on validation data beforehand;
    this sweep on the test set is reporting only, not selection.
    """
    thresholds = thresholds or [round(0.30 + 0.05 * i, 2) for i in range(14)]
    sweep = []
    for threshold in thresholds:
        metrics = policy_metrics(texts, y_true, predictions, threshold, "full")
        sweep.append(
            {
                "threshold": threshold,
                "auto_resolve_coverage": metrics["auto_resolve_coverage"],
                "auto_resolve_accuracy": metrics["auto_resolve_accuracy"],
                "escalation_recall": metrics["escalation_recall"],
                "missed_critical": metrics["missed_critical"],
                "escalated": metrics["escalated"],
            }
        )
    return sweep


def mcnemar_exact(
    y_true: list[str],
    baseline_pred: list[str],
    full_pred: list[str],
) -> dict:
    """Exact (binomial) McNemar test on paired correctness.

    b = baseline correct, full wrong; c = baseline wrong, full correct.
    Under the null of equal error rates, min(b, c) ~ Binomial(b+c, 0.5).
    This tests whether the two classifiers' error rates differ on the
    same test set; it says nothing about effect size or the escalation
    policy.
    """
    b = sum(
        1
        for truth, base, full in zip(y_true, baseline_pred, full_pred)
        if base == truth and full != truth
    )
    c = sum(
        1
        for truth, base, full in zip(y_true, baseline_pred, full_pred)
        if base != truth and full == truth
    )
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(n, i) * (0.5**n) for i in range(0, min(b, c) + 1)
        )
        p_value = min(1.0, 2.0 * tail)
    return {
        "baseline_correct_full_wrong": b,
        "baseline_wrong_full_correct": c,
        "discordant_pairs": n,
        "p_value_exact_two_sided": p_value,
        "significant_at_0_05": p_value < 0.05,
    }
