from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.api import routes
from backend.app.main import create_app
from backend.app.services.report_ai import AIExplanation, ExplanationResult, GeminiExplanationService, redact_url_for_external_analysis
from backend.app.services.inference import risk_assessment
from src.url_features import extract_url_features

class FakeModel:
    version = "phase5-report-test-fixture"
    manifest = {"model_version": version, "checkpoint_revision": "fixture", "assets_sha256": {"hybrid_artifact.joblib": "fixture"}}
    def analyze_many(self, urls):
        output=[]
        for url in urls:
            score=1.25 if "login" in url else -0.5
            prediction="phishing" if score >= 0 else "legitimate"
            risk,level,factors,chars=risk_assessment(url,extract_url_features(url))
            output.append({"input_url":url,"prediction":prediction,"decision_score":score,
                "risk_score":risk,"risk_level":level,"risk_factors":factors,"characteristics":chars,
                "confidence":{"value":abs(score),"kind":"uncalibrated_absolute_decision_margin","probability_calibrated":False},
                "explanation":"Fixture model output; URL features are descriptive.","model_version":self.version,
                "processing_ms":1.0,"recommendation":"Review the URL."})
        return output


class SuccessfulExplanation:
    model = "gemini-3.5-flash-lite"
    def generate(self, scan):
        return ExplanationResult(status="generated", content=AIExplanation(
            executive_summary="The model flagged this URL for review.",
            prediction_explanation="The primary classifier assigned the phishing class.",
            suspicious_indicators=["URL contains a configured suspicious term."],
            notable_url_characteristics=["URL contains a configured suspicious term."],
            confidence_explanation="The model margin is not a probability.",
            risk_assessment="The separate heuristic is elevated and is not a probability.",
            security_recommendations=["Do not enter credentials."],
            technical_analysis="Only URL-string features were analyzed; no network lookups were made.",
            limitations=["A URL-only result cannot prove safety."], concise_conclusion="The primary model classified this URL as phishing."
        ))


@pytest.fixture
def report_client(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "REPORTS_DIR", tmp_path / "private-reports")
    app = create_app(model_service=FakeModel(), database_url="sqlite://", initialize_model=False,
                     report_ai_service=SuccessfulExplanation())
    with TestClient(app) as client:
        yield client


def test_report_generation_preview_download_and_history(report_client, tmp_path):
    url = "https://login.example.test/private?token=do-not-store#fragment"
    response = report_client.post("/api/reports/generate", json={"url": url})
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == "phishing"  # model fixture decides; no client label is accepted
    assert result["ai_status"] == "generated"
    assert "do-not-store" not in result["url_display"]
    assert "private" not in result["url_display"]
    assert report_client.get(f"/api/reports/{result['report_id']}").json() == result
    assert "/api/reports/generate" in report_client.get("/api/openapi.json").json()["paths"]

    preview = report_client.get(f"/api/reports/{result['report_id']}/preview")
    download = report_client.get(f"/api/reports/{result['report_id']}/download")
    assert preview.status_code == download.status_code == 200
    assert preview.headers["content-type"] == "application/pdf"
    assert "inline" in preview.headers["content-disposition"]
    assert "attachment" in download.headers["content-disposition"]
    assert preview.content.startswith(b"%PDF-") and preview.content.endswith(b"%%EOF\n")
    assert preview.content == download.content
    assert report_client.get("/api/reports").json()["total"] == 1
    history = report_client.get("/api/history").json()
    assert history["total"] == 1 and "do-not-store" not in str(history)
    assert result["scan_id"] == history["items"][0]["id"]
    assert len(list((tmp_path / "private-reports").glob("*.pdf"))) == 1


def test_invalid_url_and_arbitrary_report_ids_are_rejected(report_client):
    assert report_client.post("/api/reports/generate", json={"url": " "}).status_code == 422
    assert report_client.post("/api/reports/generate", json={"url": "javascript://example.test/run"}).status_code == 422
    assert report_client.post("/api/reports/generate", json={"url": "https://"}).status_code == 422
    assert report_client.post("/api/reports/generate", json={"url": "https://example.test", "prediction": "phishing"}).status_code == 422
    for suffix in ("../report.pdf", "0" * 32, "not-a-report"):
        response = report_client.get(f"/api/reports/{suffix}/download")
        assert response.status_code == 404


def test_analyze_returns_ai_summary_and_report_uses_the_saved_analysis(report_client):
    url = "https://login.example.test/private?token=private-value#fragment"
    response = report_client.post("/api/analyze", json={"url": url})
    assert response.status_code == 200
    analysis = response.json()
    assert analysis["prediction"] == "phishing"
    assert analysis["ai_status"] == "generated"
    assert analysis["ai_model"] == "gemini-3.5-flash-lite"
    assert analysis["ai_explanation"]["concise_conclusion"]
    assert analysis["confidence"]["probability_calibrated"] is False
    assert "not a probability" in analysis["confidence_interpretation"].lower()

    report = report_client.post("/api/reports/generate", json={"scan_id": analysis["scan_id"], "url": url})
    assert report.status_code == 200
    assert report.json()["scan_id"] == analysis["scan_id"]
    assert report.json()["prediction"] == analysis["prediction"]
    assert report.json()["ai_status"] == analysis["ai_status"]
    mismatch = report_client.post("/api/reports/generate", json={"scan_id": analysis["scan_id"], "url": "https://login.example.test/changed"})
    assert mismatch.status_code == 409
    assert report_client.post("/api/analyze", json={"url": url, "prediction": "legitimate"}).status_code == 422


def test_transient_gemini_statuses_retry_a_bounded_number_of_times(monkeypatch):
    monkeypatch.setattr("backend.app.services.report_ai.time.sleep", lambda _delay: None)
    scan = {"input_url":"https://example.test/","prediction":"legitimate","decision_score":-0.1,
        "risk_score":0,"risk_level":"low","risk_factors":[],"characteristics":{},"explanation":"model"}
    valid = AIExplanation(executive_summary="Summary.",prediction_explanation="Prediction interpretation.",
        suspicious_indicators=[],notable_url_characteristics=[],confidence_explanation="Margin, not probability.",
        risk_assessment="Risk points are low.",security_recommendations=["Verify the address."],
        technical_analysis="URL-only signals.",limitations=["No live verification."],concise_conclusion="ML result is legitimate.")
    class ApiError(Exception):
        code = 503
    class RetryClient:
        attempts = 0
        class Models:
            def generate_content(inner, **kwargs):
                RetryClient.attempts += 1
                if RetryClient.attempts == 1:
                    raise ApiError("temporary service issue")
                return type("Response", (), {"text": valid.model_dump_json()})()
        models = Models()
    result = GeminiExplanationService(api_key="test",client_factory=lambda _:RetryClient()).generate(scan)
    assert result.status == "generated" and RetryClient.attempts == 2

    class AlwaysLimited:
        attempts = 0
        class Models:
            def generate_content(inner, **kwargs):
                AlwaysLimited.attempts += 1
                raise type("RateLimit",(Exception,),{"code":429})("rate limited")
        models = Models()
    result = GeminiExplanationService(api_key="test",client_factory=lambda _:AlwaysLimited()).generate(scan)
    assert result.status == "unavailable" and AlwaysLimited.attempts == 3


def test_report_endpoint_creates_pdf_without_gemini_key(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "REPORTS_DIR", tmp_path / "fallback-reports")
    app = create_app(model_service=FakeModel(), database_url="sqlite://", initialize_model=False,
                     report_ai_service=GeminiExplanationService(api_key=""))
    with TestClient(app) as client:
        response = client.post("/api/reports/generate", json={"url": "https://example.test/login"})
        assert response.status_code == 200
        report = response.json()
        assert report["ai_status"] == "unavailable"
        pdf = client.get(report["download_url"])
        assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
        assert pdf.content.startswith(b"%PDF-")


def test_clearing_scan_history_removes_private_report_file(report_client, tmp_path):
    generated = report_client.post("/api/reports/generate", json={"url": "https://example.test/login"}).json()
    report_path = tmp_path / "private-reports" / f"{generated['report_id']}.pdf"
    assert report_path.is_file()
    assert report_client.delete("/api/history").json() == {"deleted": 1}
    assert not report_path.exists()
    assert report_client.get(f"/api/reports/{generated['report_id']}").status_code == 404


def test_missing_key_api_error_and_invalid_gemini_json_use_fallback(monkeypatch):
    scan = {"input_url": "https://example.test/a?token=private", "prediction": "legitimate",
            "decision_score": -0.5, "risk_score": 0, "risk_level": "low", "risk_factors": [],
            "characteristics": {"is_https": True}, "explanation": "primary model output"}
    no_key = GeminiExplanationService(api_key="").generate(scan)
    assert no_key.status == "unavailable"
    assert "explanation unavailable" in no_key.content.executive_summary.lower()
    placeholder = GeminiExplanationService(api_key="your_gemini_api_key_here", client_factory=lambda _: pytest.fail("placeholder key must not call Gemini")).generate(scan)
    assert placeholder.status == "unavailable"

    class FailingClient:
        class Models:
            def generate_content(self, **kwargs):
                raise TimeoutError("mock timeout")
        models = Models()
    assert GeminiExplanationService(api_key="test-key", client_factory=lambda _: FailingClient()).generate(scan).status == "unavailable"

    class InvalidClient:
        class Models:
            def generate_content(self, **kwargs):
                return type("Response", (), {"text": "not json"})()
        models = Models()
    assert GeminiExplanationService(api_key="test-key", client_factory=lambda _: InvalidClient()).generate(scan).status == "unavailable"


def test_gemini_uses_structured_json_and_redacts_query_values(monkeypatch):
    captured = {}
    content = AIExplanation(executive_summary="Cautious summary.", prediction_explanation="Classifier says legitimate.",
        suspicious_indicators=["No configured indicator."], notable_url_characteristics=["HTTPS scheme observed."],
        confidence_explanation="The margin is not a probability.", risk_assessment="Low heuristic points.",
        security_recommendations=["Verify the destination independently."],
        technical_analysis="No external checks were made.", limitations=["URL-only analysis is limited."],
        concise_conclusion="The model result is legitimate; verify independently.")
    class FakeClient:
        class Models:
            def generate_content(self, **kwargs):
                captured.update(kwargs)
                return type("Response", (), {"text": content.model_dump_json()})()
        models = Models()
    scan = {"input_url":"https://example.test/path?access_token=SECRET#fragment", "prediction":"legitimate",
        "decision_score":-0.2,"risk_score":0,"risk_level":"low","risk_factors":[],"characteristics":{},"explanation":"model"}
    result = GeminiExplanationService(api_key="mock-key", client_factory=lambda _: FakeClient()).generate(scan)
    assert result.status == "generated"
    assert "SECRET" not in captured["contents"] and "fragment" not in captured["contents"]
    assert "%5Bredacted%5D" in captured["contents"]
    assert captured["config"].response_mime_type == "application/json"
    assert captured["config"].response_schema is AIExplanation
    assert "must not be changed" in captured["config"].system_instruction.lower()
    assert "mock-key" not in captured["contents"]


def test_url_redaction_removes_userinfo_query_values_and_fragment():
    redacted = redact_url_for_external_analysis("https://user:pass@example.test/path?token=secret&x=2#frag")
    assert redacted == "https://example.test/path?token=%5Bredacted%5D&x=%5Bredacted%5D"
