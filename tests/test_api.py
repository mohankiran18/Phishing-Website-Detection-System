import pytest
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.services.inference import risk_assessment
from src.url_features import extract_url_features

class FakeModel:
    version = "phase5-test-fixture"
    manifest = {"model_version": version, "checkpoint_revision": "fixture", "assets_sha256": {"hybrid_artifact.joblib": "fixture"}}
    def __init__(self, fail=False): self.fail = fail
    def analyze_many(self, urls):
        if self.fail: raise RuntimeError("fixture model failure")
        output=[]
        for url in urls:
            score=1.25 if "login" in url else -0.5
            prediction="phishing" if score >= 0 else "legitimate"
            risk,level,factors,chars=risk_assessment(url,extract_url_features(url))
            output.append({"input_url":url,"prediction":prediction,"decision_score":score,
              "confidence":{"value":abs(score),"kind":"uncalibrated_absolute_decision_margin","probability_calibrated":False},
              "risk_score":risk,"risk_level":level,"risk_factors":factors,"characteristics":chars,
              "explanation":"Fixture output; URL features are descriptive.","model_version":self.version,
              "processing_ms":1.0,"recommendation":"Review the URL."})
        return output

@pytest.fixture
def client():
    app=create_app(model_service=FakeModel(),database_url="sqlite://",initialize_model=False)
    with TestClient(app) as test_client: yield test_client

def test_health_openapi_and_actual_model_info(client):
    health=client.get("/api/health").json()
    assert health["status"]=="ok" and health["database_ready"] and health["model_ready"] and health["model_loaded"]
    assert client.get("/api/openapi.json").status_code==200
    info=client.get("/api/model-info").json()
    assert info["test_metrics"]["accuracy"]==pytest.approx(0.9836931829405606)
    assert info["probability_calibrated"] is False

def test_single_prediction_is_uncalibrated_and_sanitized_in_history(client):
    url="https://login.example.test/account?id=private-value"
    response=client.post("/api/predict",json={"url":url})
    assert response.status_code==200
    result=response.json()
    assert result["prediction"]=="phishing" and result["decision_score"]==1.25
    assert result["confidence"]["kind"]=="uncalibrated_absolute_decision_margin"
    assert "probability" not in result
    history=client.get("/api/history").json()
    assert history["total"]==1
    assert "private-value" not in history["items"][0]["url_display"]
    assert "/account" not in history["items"][0]["url_display"]

def test_invalid_inputs_and_batch_partial_rejection(client):
    assert client.post("/api/predict",json={"url":"  "}).status_code==422
    assert client.post("/api/predict",json={"url":"x"*4097}).status_code==422
    response=client.post("/api/predict/batch",json={"urls":["https://good.example/","","http://login.example/path"]})
    assert response.status_code==200
    data=response.json()
    assert data["processed"]==2 and data["rejected"]==1
    assert data["results"][1]["ok"] is False
    assert len(client.get("/api/history").json()["items"])==2

def test_history_search_filter_pagination_export_analytics_and_clear(client):
    client.post("/api/predict/batch",json={"urls":["https://safe.example/a?secret=one","http://login.bad.test/auth?secret=two"]})
    page=client.get("/api/history",params={"label":"phishing","page":1,"page_size":1})
    assert page.status_code==200 and page.json()["total"]==1
    assert client.get("/api/history",params={"q":"login"}).json()["total"]==1
    csv_response=client.get("/api/history/export.csv")
    assert csv_response.status_code==200 and "text/csv" in csv_response.headers["content-type"]
    assert "secret=one" not in csv_response.text and "secret=two" not in csv_response.text
    analytics=client.get("/api/analytics").json()
    assert analytics["total_scans"]==2 and analytics["phishing_count"]==1 and analytics["legitimate_count"]==1
    assert len(analytics["daily_activity"])==1
    assert client.delete("/api/history").json()=={"deleted":2}
    assert client.get("/api/analytics").json()["total_scans"]==0

def test_model_failure_is_safe(client):
    app=create_app(model_service=FakeModel(fail=True),database_url="sqlite://",initialize_model=False)
    with TestClient(app) as test_client:
        response=test_client.post("/api/predict",json={"url":"https://example.test"})
    assert response.status_code==503
    assert "no URL was fetched" in response.json()["detail"]
from datetime import datetime, timedelta, timezone
from backend.app.models.scan import ScanRecord

def test_analytics_counts_follow_requested_rolling_window(client):
    client.post("/api/predict", json={"url": "https://old.example/path"})
    db = client.app.state.session_factory()
    try:
        row = db.query(ScanRecord).one()
        row.created_at = datetime.now(timezone.utc) - timedelta(days=45)
        db.commit()
    finally:
        db.close()
    assert client.get("/api/analytics", params={"days": 30}).json()["total_scans"] == 0
    assert client.get("/api/analytics", params={"days": 60}).json()["total_scans"] == 1
