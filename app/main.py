"""FastAPI app for SupportScope AI.

Run:  uvicorn app.main:app --host 127.0.0.1 --port 8000

Startup behaviour:
- If models/model.pkl exists, it is loaded (fast).
- Otherwise, unless SUPPORTSCOPE_TRAIN_ON_STARTUP=0, the model is
  trained from data/train.csv on startup and saved for next time
  (takes well under a minute; see README for measured timing).
- SUPPORTSCOPE_MODEL_PATH / SUPPORTSCOPE_METADATA_PATH override paths.
- SUPPORTSCOPE_RATE_LIMIT sets requests per minute per client IP
  (default 60). The limiter is in-memory and per-process by design.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .classifier import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    load_model,
    save_model,
    train_full_model,
)
from .dataset import load_dataset
from .triage import TriageService


class RateLimiter:
    """Sliding-window, in-memory, per-key rate limiter."""

    def __init__(self, limit: int = 60, window_seconds: float = 60.0):
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else now
        hits = self._hits[key]
        cutoff = moment - self.window_seconds
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(moment)
        return True


class TriageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value.strip()


class TriageResponse(BaseModel):
    intent: str
    confidence: float
    action: str
    reason: str
    suggested_response: str


def _load_or_train_service() -> TriageService:
    model_path = Path(os.environ.get("SUPPORTSCOPE_MODEL_PATH", DEFAULT_MODEL_PATH))
    metadata_path = Path(
        os.environ.get("SUPPORTSCOPE_METADATA_PATH", DEFAULT_METADATA_PATH)
    )
    if model_path.exists():
        model, metadata = load_model(model_path, metadata_path)
        return TriageService(model, float(metadata.get("threshold", 0.7)))
    if os.environ.get("SUPPORTSCOPE_TRAIN_ON_STARTUP", "1") == "0":
        raise RuntimeError(
            f"No model at {model_path} and training on startup is disabled. "
            "Run: python scripts/train.py"
        )
    train_texts, train_labels, _, _ = load_dataset()
    model, metadata = train_full_model(train_texts, train_labels)
    save_model(model, metadata, model_path, metadata_path)
    return TriageService(model, float(metadata["threshold"]))


def create_app(
    service: TriageService | None = None,
    rate_limit: int | None = None,
) -> FastAPI:
    app = FastAPI(title="SupportScope AI", version=__version__)
    limiter = RateLimiter(
        limit=rate_limit
        if rate_limit is not None
        else int(os.environ.get("SUPPORTSCOPE_RATE_LIMIT", "60"))
    )
    state: dict[str, TriageService | None] = {"service": service}

    def get_service() -> TriageService:
        if state["service"] is None:
            state["service"] = _load_or_train_service()
        return state["service"]

    @app.get("/health")
    def health() -> dict:
        try:
            svc = get_service()
        except Exception as exc:  # model missing / training disabled
            return {"status": "degraded", "model_loaded": False, "detail": str(exc)}
        return {
            "status": "ok",
            "model_loaded": True,
            "intents": svc.label_count,
            "threshold": svc.threshold,
            "version": __version__,
        }

    @app.post("/triage", response_model=TriageResponse)
    def triage(payload: TriageRequest, request: Request) -> dict:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        return get_service().triage(payload.message)

    return app


app = create_app()
