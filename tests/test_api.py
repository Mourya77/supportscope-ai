from fastapi.testclient import TestClient

from app.main import RateLimiter, create_app
from app.triage import TriageService


def make_client(stub_model, rate_limit=60):
    app = create_app(
        service=TriageService(stub_model, 0.7), rate_limit=rate_limit
    )
    return TestClient(app)


def test_health(stub_model):
    response = make_client(stub_model).get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["intents"] == 3
    assert body["threshold"] == 0.7


def test_triage_auto_resolve(stub_model):
    response = make_client(stub_model).post(
        "/triage", json={"message": "What is the exchange rate?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "exchange_rate"
    assert body["action"] == "auto_resolve"
    assert set(body) == {
        "intent", "confidence", "action", "reason", "suggested_response"
    }


def test_triage_escalates_stolen_card(stub_model):
    response = make_client(stub_model).post(
        "/triage", json={"message": "My card was stolen"}
    )
    assert response.status_code == 200
    assert response.json()["action"] == "escalate"


def test_triage_rejects_empty_message(stub_model):
    client = make_client(stub_model)
    assert client.post("/triage", json={"message": ""}).status_code == 422
    assert client.post("/triage", json={"message": "   "}).status_code == 422
    assert client.post("/triage", json={}).status_code == 422


def test_rate_limiter_blocks_after_limit():
    limiter = RateLimiter(limit=3, window_seconds=60)
    assert [limiter.allow("ip", now=100.0 + i) for i in range(4)] == [
        True, True, True, False,
    ]
    # A different client is unaffected; the window eventually frees up.
    assert limiter.allow("other", now=103.0) is True
    assert limiter.allow("ip", now=100.0 + 61) is True


def test_api_returns_429_when_rate_limited(stub_model):
    client = make_client(stub_model, rate_limit=2)
    payload = {"message": "What is the exchange rate?"}
    assert client.post("/triage", json=payload).status_code == 200
    assert client.post("/triage", json=payload).status_code == 200
    assert client.post("/triage", json=payload).status_code == 429
