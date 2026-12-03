from __future__ import annotations
from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

URLText = Annotated[str, Field(max_length=4096)]

class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

class PredictRequest(StrictSchema):
    url: URLText

class BatchPredictRequest(StrictSchema):
    urls: list[URLText] = Field(min_length=1, max_length=100)

class ConfidenceInfo(BaseModel):
    value: float = Field(description="Absolute distance from the SVM decision boundary; not a probability")
    kind: Literal["uncalibrated_absolute_decision_margin"]
    probability_calibrated: Literal[False] = False

class PredictionResponse(BaseModel):
    scan_id: int
    input_url: str
    prediction: Literal["phishing", "legitimate"]
    decision_score: float = Field(description="Raw LinearSVC decision_function score; positive values indicate phishing")
    confidence: ConfidenceInfo
    risk_score: int = Field(ge=0, le=100, description="Independent transparent heuristic score, not a model probability")
    risk_level: Literal["low", "guarded", "elevated", "high"]
    risk_factors: list[dict]
    characteristics: dict
    explanation: str
    model_version: str
    processing_ms: float
    recommendation: str

class AnalyzeResponse(PredictionResponse):
    ai_status: Literal["generated", "unavailable"]
    ai_model: str
    ai_explanation: dict
    analysis_timestamp: datetime
    confidence_interpretation: str

class BatchItem(BaseModel):
    ok: bool
    input_url: str
    result: PredictionResponse | None = None
    error: str | None = None

class BatchPredictResponse(BaseModel):
    results: list[BatchItem]
    processed: int
    rejected: int

class HealthResponse(BaseModel):
    status: Literal["ok", "ready", "degraded"]
    model_ready: bool
    model_loaded: bool = False
    database_ready: bool
    model_version: str | None = None
    gemini_configured: bool = False

class ExplainRequest(StrictSchema):
    url: URLText
    prediction: Literal["phishing", "legitimate"]
    risk_score: float = Field(ge=0, le=100)
    risk_level: str = Field(min_length=1, max_length=32)
    decision_score: float | None = None

class ExplainResponse(BaseModel):
    explanation: str
    bullets: list[str]
    source: Literal["gemini", "heuristic_fallback"]

class ModelInfoResponse(BaseModel):
    name: str
    version: str
    positive_class: str
    negative_class: str
    checkpoint_revision: str
    model_artifact_sha256: str
    test_metrics: dict
    probability_calibrated: Literal[False] = False
    split_protocol: str
    limitations: list[str]

class ReportGenerateRequest(StrictSchema):
    scan_id: int | None = Field(default=None, ge=1)
    url: URLText | None = None

    @model_validator(mode="after")
    def require_analysis_or_url(self):
        if self.scan_id is None and self.url is None:
            raise ValueError("Provide a saved scan_id or a URL to analyze")
        if self.scan_id is not None and self.url is None:
            return self
        if self.scan_id is None and self.url is not None:
            return self
        return self

class ReportMetadata(BaseModel):
    report_id: str
    scan_id: int
    url_display: str
    prediction: Literal["phishing", "legitimate"]
    ai_status: Literal["generated", "unavailable", "fallback"]
    created_at: datetime
    preview_url: str
    download_url: str

class ReportPage(BaseModel):
    items: list[ReportMetadata]
    page: int
    page_size: int
    total: int

class HistoryItem(BaseModel):
    id: int
    url_display: str
    prediction: Literal["phishing", "legitimate"]
    decision_score: float
    risk_score: int
    risk_level: str
    created_at: datetime
    model_version: str
    processing_ms: float
    characteristics: dict

class HistoryPage(BaseModel):
    items: list[HistoryItem]
    page: int
    page_size: int
    total: int

class AnalyticsResponse(BaseModel):
    total_scans: int
    phishing_count: int
    legitimate_count: int
    risk_distribution: dict[str, int]
    daily_activity: list[dict]
    window_days: int
