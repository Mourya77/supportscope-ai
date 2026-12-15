from app.escalation import (
    CRITICAL_INTENTS,
    baseline_decide,
    decide,
    find_critical_keyword,
    is_critical_intent,
)

THRESHOLD = 0.7


def test_critical_intents_are_the_documented_nine():
    assert len(CRITICAL_INTENTS) == 9
    assert is_critical_intent("lost_or_stolen_card")
    assert is_critical_intent("card_payment_not_recognised")
    assert not is_critical_intent("card_arrival")


def test_confident_non_critical_auto_resolves():
    d = decide("card_arrival", 0.95, "When will my card arrive?", THRESHOLD)
    assert d.action == "auto_resolve"


def test_confidence_exactly_at_threshold_auto_resolves():
    d = decide("card_arrival", THRESHOLD, "When will my card arrive?", THRESHOLD)
    assert d.action == "auto_resolve"


def test_low_confidence_escalates():
    d = decide("card_arrival", 0.69, "hmm card thing", THRESHOLD)
    assert d.action == "escalate"
    assert d.reason.startswith("low_confidence")


def test_critical_intent_escalates_even_when_confident():
    d = decide("compromised_card", 0.99, "my card details leaked", THRESHOLD)
    assert d.action == "escalate"
    assert d.reason == "critical_intent:compromised_card"


def test_keyword_overrides_confident_non_critical_prediction():
    # Classifier routed a fraud report to a routine intent; rules catch it.
    d = decide(
        "extra_charge_on_statement",
        0.98,
        "This is fraud, I did not make this transaction",
        THRESHOLD,
    )
    assert d.action == "escalate"
    assert d.reason.startswith("critical_keyword:")


def test_keyword_rules_detect_common_phrasings():
    cases = {
        "My card was stolen yesterday": "stolen",
        "I lost my card on the bus": "lost_card_or_phone",
        "There is an unauthorised payment": "unauthorised",
        "I don't recognise this charge": "not_recognised",
        "An unknown transaction appeared": "unknown_transaction",
        "You charged me twice for this": "charged_twice",
        "Someone else used my card": "someone_else_used",
        "I think my account was hacked": "compromised",
    }
    for text, rule in cases.items():
        assert find_critical_keyword(text) == rule, text


def test_routine_messages_do_not_trigger_keywords():
    for text in [
        "When will my card arrive?",
        "What is the exchange rate today?",
        "How do I change my PIN?",
        "I lost track of my spending this month",  # 'lost' but no card/phone
    ]:
        assert find_critical_keyword(text) is None, text


def test_baseline_policy_only_escalates_predicted_critical():
    assert baseline_decide("lost_or_stolen_card").action == "escalate"
    assert baseline_decide("card_arrival").action == "auto_resolve"
