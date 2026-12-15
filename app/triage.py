"""Triage service: classifier + escalation policy + template response."""
from __future__ import annotations

from .classifier import predict_with_confidence
from .escalation import decide
from .templates import suggested_response


class TriageService:
    def __init__(self, model, threshold: float):
        self.model = model
        self.threshold = threshold

    @property
    def label_count(self) -> int:
        classes = getattr(self.model, "classes_", None)
        return len(classes) if classes is not None else 0

    def triage(self, message: str) -> dict:
        text = message.strip()
        if not text:
            raise ValueError("message must not be empty")
        intent, confidence = predict_with_confidence(self.model, [text])[0]
        decision = decide(intent, confidence, text, self.threshold)
        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "action": decision.action,
            "reason": decision.reason,
            "suggested_response": suggested_response(intent, decision.action),
        }
