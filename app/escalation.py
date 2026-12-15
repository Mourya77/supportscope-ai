"""Escalation policy: critical intents, critical keywords, confidence gate.

Policy priority (full system):
1. A critical keyword pattern in the message  -> escalate
2. Predicted intent is a critical intent      -> escalate
3. Confidence below the chosen threshold      -> escalate
4. Otherwise                                  -> auto_resolve
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Intents where a wrong automated answer can cost the customer money or
# leave a compromised account unsecured. These always go to a human,
# regardless of classifier confidence. Labels match the Banking77 dataset
# exactly (see app/dataset.py).
CRITICAL_INTENTS: frozenset[str] = frozenset(
    {
        "lost_or_stolen_card",
        "lost_or_stolen_phone",
        "compromised_card",
        "card_payment_not_recognised",
        "cash_withdrawal_not_recognised",
        "direct_debit_payment_not_recognised",
        "transaction_charged_twice",
        "extra_charge_on_statement",
        "wrong_amount_of_cash_received",
    }
)

# Keyword rules catch critical cases the classifier routed elsewhere
# (e.g. a fraud report phrased like a generic charge question).
# Each entry: (rule_name, compiled pattern). Patterns are deliberately
# narrow to limit false escalations; the eval script measures the cost.
_KEYWORD_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("stolen", re.compile(r"\bstolen\b|\bsteal\b|\btheft\b", re.I)),
    (
        "lost_card_or_phone",
        re.compile(
            r"\blost\b[^.?!]{0,30}\b(card|phone|wallet)\b"
            r"|\b(card|phone|wallet)\b[^.?!]{0,20}\b(lost|missing|gone)\b",
            re.I,
        ),
    ),
    ("fraud", re.compile(r"\bfraud\w*\b|\bscam\w*\b", re.I)),
    ("compromised", re.compile(r"\bcompromised\b|\bhacked\b|\bbreached\b", re.I)),
    (
        "unauthorised",
        re.compile(r"\bunauthori[sz]ed\b|\bwithout my (permission|consent)\b", re.I),
    ),
    (
        "not_recognised",
        re.compile(
            r"\b(do ?n[o']t|does ?n[o']t|did ?n[o']t|cannot|can'?t) recogni[sz]e\b"
            r"|\bnot recogni[sz]ed\b|\bunrecogni[sz]ed\b",
            re.I,
        ),
    ),
    (
        "did_not_make",
        re.compile(
            r"\b(did ?n[o']t|did not|never) (make|authori[sz]e|approve|do)\b"
            r"[^.?!]{0,30}\b(transaction|payment|charge|withdrawal|transfer|purchase)\b",
            re.I,
        ),
    ),
    (
        "unknown_transaction",
        re.compile(
            r"\b(unknown|unfamiliar|strange|mystery)\b"
            r"[^.?!]{0,20}\b(transaction|charge|payment|withdrawal|debit)\b",
            re.I,
        ),
    ),
    (
        "charged_twice",
        re.compile(
            r"\bcharged twice\b|\bdouble[- ]charged\b|\bduplicate charge\b"
            r"|\bcharged (me )?twice\b",
            re.I,
        ),
    ),
    (
        "someone_else_used",
        re.compile(
            r"\bsomeone (else )?(used|is using|has used)\b"
            r"|\banother person\b[^.?!]{0,20}\bused\b",
            re.I,
        ),
    ),
]

KEYWORD_RULE_NAMES: tuple[str, ...] = tuple(name for name, _ in _KEYWORD_RULES)


def find_critical_keyword(text: str) -> str | None:
    """Return the name of the first critical keyword rule that fires."""
    for name, pattern in _KEYWORD_RULES:
        if pattern.search(text):
            return name
    return None


def is_critical_intent(intent: str) -> bool:
    return intent in CRITICAL_INTENTS


@dataclass(frozen=True)
class Decision:
    action: str  # "auto_resolve" | "escalate"
    reason: str


def decide(
    intent: str,
    confidence: float,
    text: str,
    threshold: float,
) -> Decision:
    """Full-system escalation decision for one message."""
    keyword = find_critical_keyword(text)
    if keyword is not None:
        return Decision("escalate", f"critical_keyword:{keyword}")
    if is_critical_intent(intent):
        return Decision("escalate", f"critical_intent:{intent}")
    if confidence < threshold:
        return Decision(
            "escalate",
            f"low_confidence:{confidence:.3f}<{threshold:.3f}",
        )
    return Decision("auto_resolve", "confident_non_critical")


def baseline_decide(intent: str) -> Decision:
    """Baseline policy: escalate only when the predicted intent is critical.

    No keyword rules and no confidence gate. This is the comparison point
    in the evaluation, so the value of the extra layers is measured, not
    assumed.
    """
    if is_critical_intent(intent):
        return Decision("escalate", f"critical_intent:{intent}")
    return Decision("auto_resolve", "baseline_non_critical")
