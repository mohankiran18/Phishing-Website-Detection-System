import pytest
from types import SimpleNamespace
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.gemini_explainer import GeminiURLExplainer


@pytest.fixture
def client():
    app = create_app(model_service=SimpleNamespace(version="test"), database_url="sqlite://", initialize_model=False)
    with TestClient(app) as test_client:
        yield test_client


def test_health_contract_and_root_alias(client):
    api = client.get("/api/health").json()
    assert api["status"] == "ok"
    assert api["model_loaded"] is True
    assert "gemini_configured" in api
    root = client.get("/health").json()
    assert root["status"] == "ok" and root["model_loaded"] is True


def test_explain_heuristic_fallback(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client.app.state.gemini_url_explainer = GeminiURLExplainer(api_key="")
    response = client.post("/api/explain", json={
        "url": "http://login.verify-account.example.click/a/b/c/d?x=1",
        "prediction": "phishing", "risk_score": 80, "risk_level": "high", "decision_score": 2.1,
    })
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "heuristic_fallback"
    assert len(data["bullets"]) >= 2
    assert any("HTTP" in bullet or "subdomain" in bullet or ".click" in bullet for bullet in data["bullets"])


def test_explain_gemini_mock(client, monkeypatch):
    class MockExplainer:
        def explain(self, payload):
            assert payload["prediction"] == "phishing"
            return {"explanation": "The host and path look unusual.",
                    "bullets": ["Several hostname levels are present.", "The path is deeply nested.", "Use an official address instead."],
                    "source": "gemini"}
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client.app.state.gemini_url_explainer = MockExplainer()
    response = client.post("/api/explain", json={
        "url": "https://login.example.test/a/b/c", "prediction": "phishing",
        "risk_score": 55, "risk_level": "high", "decision_score": 1.4,
    })
    assert response.status_code == 200 and response.json()["source"] == "gemini"


def test_http_gemini_service_parses_mocked_rest_response():
    import json

    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({
                "explanation": "The URL has unusual structure.",
                "bullets": ["Several subdomain levels appear.", "The path is deeply nested.", "Use the known official address."],
            })}]}}]}
    class Client:
        def __init__(self, timeout): assert timeout == 6.0
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, **kwargs):
            assert "gemini-2.5-flash:generateContent" in url
            assert kwargs["params"]["key"] == "test-key"
            return Response()
    service = GeminiURLExplainer(api_key="test-key", client_factory=Client)
    result = service.explain({"url": "https://login.example.test/a/b/c", "prediction": "phishing",
                              "risk_score": 50, "risk_level": "high", "decision_score": 1.0})
    assert result["source"] == "gemini"
    assert result["bullets"][-1] == "Use the known official address."


def test_http_gemini_failure_returns_heuristic_fallback():
    class Client:
        def __init__(self, timeout): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, *args, **kwargs): raise TimeoutError("simulated network timeout")
    result = GeminiURLExplainer(api_key="invalid-or-unreachable", client_factory=Client).explain({
        "url": "http://verify.example.click/login", "prediction": "phishing",
        "risk_score": 70, "risk_level": "high", "decision_score": None,
    })
    assert result["source"] == "heuristic_fallback"


def test_unpacked_extension_cors_preflight(client):
    response = client.options("/api/explain", headers={
        "Origin": "chrome-extension://abcdefghijklmnopqrstuvwxyz",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "chrome-extension://abcdefghijklmnopqrstuvwxyz"

