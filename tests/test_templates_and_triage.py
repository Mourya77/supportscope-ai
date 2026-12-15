import pytest

from app.escalation import CRITICAL_INTENTS
from app.templates import has_specific_template, suggested_response
from app.triage import TriageService


def test_every_critical_intent_has_specific_template():
    for intent in CRITICAL_INTENTS:
        assert has_specific_template(intent), intent


def test_escalated_response_announces_handover():
    text = suggested_response("lost_or_stolen_card", "escalate")
    assert "specialist" in text


def test_unknown_intent_gets_honest_generic_response():
    text = suggested_response("some_new_intent", "auto_resolve")
    assert "some new intent" in text
    assert text  # non-empty


def test_triage_auto_resolve_shape(stub_model):
    result = TriageService(stub_model, 0.7).triage("When will my card arrive?")
    assert result["intent"] == "card_arrival"
    assert result["action"] == "auto_resolve"
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["suggested_response"]


def test_triage_escalates_stolen_card(stub_model):
    result = TriageService(stub_model, 0.7).triage("My card was stolen")
    assert result["action"] == "escalate"
    assert result["intent"] == "lost_or_stolen_card"


def test_triage_escalates_low_confidence(stub_model):
    result = TriageService(stub_model, 0.7).triage("vague question")
    assert result["action"] == "escalate"
    assert result["reason"].startswith("low_confidence")


def test_triage_rejects_blank_message(stub_model):
    with pytest.raises(ValueError):
        TriageService(stub_model, 0.7).triage("   ")
