from __future__ import annotations
import csv
import hashlib
import io
import json
import logging
import re
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select, func
from sqlalchemy.orm import Session
from backend.app.core.config import PHASE5_METADATA_PATH, PROJECT_ROOT, REPORTS_DIR
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.database.session import create_database
from backend.app.models.scan import ScanRecord
from backend.app.models.report import ReportRecord
from backend.app.models.analysis import AnalysisExplanationRecord
from backend.app.schemas import (AnalyticsResponse, AnalyzeResponse, BatchItem, BatchPredictRequest, BatchPredictResponse,
                                 HealthResponse, HistoryPage, ModelInfoResponse, PredictRequest, PredictionResponse,
                                 ReportGenerateRequest, ReportMetadata, ReportPage, ExplainRequest, ExplainResponse)
from backend.app.services.history import add_record, analytics, export_csv, serialize_record, sanitized_url_display
from backend.app.services.inference import validate_public_url
from backend.app.services.pdf_report import build_pdf_report
from backend.app.services.report_ai import AIExplanation, ExplanationResult, unavailable_explanation
from backend.app.services.gemini_explainer import gemini_configured

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

def get_db(request: Request):
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()

def get_model(request: Request):
    model = request.app.state.model_service
    if model is None:
        raise HTTPException(status_code=503, detail="The Phase 5 model is unavailable; check model assets and server logs")
    return model

def persist_result(db: Session, item: dict) -> dict:
    row = add_record(db, item)
    return {**item, "scan_id": row.id}

def report_metadata(row: ReportRecord) -> dict:
    return {"report_id": row.report_id, "scan_id": row.scan_id, "url_display": row.url_display,
            "prediction": row.prediction, "ai_status": row.ai_status, "created_at": row.created_at,
            "preview_url": f"/api/reports/{row.report_id}/preview",
            "download_url": f"/api/reports/{row.report_id}/download"}

def report_file(report_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", report_id):
        raise HTTPException(status_code=404, detail="Report not found")
    path = (REPORTS_DIR / f"{report_id}.pdf").resolve()
    if path.parent != REPORTS_DIR.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    return path

def validate_report_url(value: str) -> str:
    url = validate_public_url(value)
    candidate = url if "://" in url else "https://" + url
    try:
        parts = urlsplit(candidate)
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            raise ValueError("Report URL must have an HTTP(S) scheme and hostname")
        _ = parts.port
    except ValueError as exc:
        raise ValueError("Report URL must be a valid HTTP(S) URL") from exc
    return url

def save_analysis_explanation(db: Session, scan_id: int, scan: dict, explanation: ExplanationResult, url: str) -> None:
    stored_scan = dict(scan)
    stored_scan["input_url"] = sanitized_url_display(url)
    db.add(AnalysisExplanationRecord(scan_id=scan_id,
        url_sha256=hashlib.sha256(url.encode("utf-8")).hexdigest(),
        ai_status=explanation.status, analysis_json=json.dumps(stored_scan, ensure_ascii=True),
        explanation_json=explanation.content.model_dump_json(), created_at=datetime.now(timezone.utc)))
    db.commit()

@router.get("/health", response_model=HealthResponse)
def health(request: Request, db: Session = Depends(get_db)):
    database_ready = True
    try:
        db.execute(select(func.count(ScanRecord.id))).scalar_one()
    except Exception:
        database_ready = False
    model = request.app.state.model_service
    ready = model is not None and database_ready
    return {"status": "ok" if ready else "degraded", "model_ready": model is not None,
            "model_loaded": model is not None, "database_ready": database_ready,
            "model_version": model.version if model else None,
            "gemini_configured": gemini_configured()}

@router.post("/explain", response_model=ExplainResponse, dependencies=[Depends(enforce_rate_limit)])
def explain(payload: ExplainRequest, request: Request):
    return request.app.state.gemini_url_explainer.explain(payload.model_dump())

@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request):
    model = request.app.state.model_service
    manifest = model.manifest if model else request.app.state.model_manifest
    try:
        metadata = json.loads(PHASE5_METADATA_PATH.read_text(encoding="utf-8"))
        metrics = metadata["metrics_from_test_predictions"]
    except Exception:
        metrics = {}
    return {"name": "Phase 5 hybrid URL classifier", "version": manifest["model_version"],
            "positive_class": "bad = phishing", "negative_class": "good = legitimate",
            "checkpoint_revision": manifest["checkpoint_revision"],
            "model_artifact_sha256": manifest["assets_sha256"]["hybrid_artifact.joblib"],
            "test_metrics": metrics, "probability_calibrated": False,
            "split_protocol": "Verified Phase 2 random URL split; domain-held-out evaluation not performed",
            "limitations": ["LinearSVC scores are not calibrated probabilities", "URLBERT teacher-training overlap cannot be ruled out", "The random URL split does not establish domain-independent or zero-day performance"]}

@router.post("/predict", response_model=PredictionResponse, dependencies=[Depends(enforce_rate_limit)])
def predict(payload: PredictRequest, request: Request, db: Session = Depends(get_db), model=Depends(get_model)):
    try:
        url = validate_public_url(payload.url)
        result = model.analyze_many([url])[0]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=503, detail="Model inference failed; no URL was fetched") from exc
    return persist_result(db, result)

@router.post("/analyze", response_model=AnalyzeResponse, dependencies=[Depends(enforce_rate_limit)])
def analyze(payload: PredictRequest, request: Request, db: Session = Depends(get_db), model=Depends(get_model)):
    try:
        url = validate_public_url(payload.url)
        scan = model.analyze_many([url])[0]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=503, detail="Model inference failed; no URL was fetched") from exc
    scan_row = add_record(db, scan)
    explanation = request.app.state.report_ai_service.generate(scan)
    scan["ai_model"] = getattr(request.app.state.report_ai_service, "model", "not-configured")
    timestamp = datetime.now(timezone.utc)
    try:
        save_analysis_explanation(db, scan_row.id, scan, explanation, url)
    except Exception:
        db.rollback()
        logger.exception("Analysis explanation could not be persisted")
        explanation = ExplanationResult(status="unavailable", content=unavailable_explanation(scan))
    result = {**scan, "scan_id": scan_row.id, "ai_status": explanation.status,
        "ai_model": getattr(request.app.state.report_ai_service, "model", "not-configured"),
        "ai_explanation": explanation.content.model_dump(), "analysis_timestamp": timestamp,
        "confidence_interpretation": "Absolute distance from the LinearSVC decision boundary; not a probability."}
    return result

@router.post("/predict/batch", response_model=BatchPredictResponse, dependencies=[Depends(enforce_rate_limit)])
def predict_batch(payload: BatchPredictRequest, request: Request, db: Session = Depends(get_db), model=Depends(get_model)):
    valid: list[str] = []; positions: list[int] = []; results: list[dict | None] = [None] * len(payload.urls); rejected = 0
    for index, raw in enumerate(payload.urls):
        try:
            valid.append(validate_public_url(raw)); positions.append(index)
        except ValueError as exc:
            rejected += 1; results[index] = {"ok": False, "input_url": raw, "result": None, "error": str(exc)}
    if valid:
        try:
            predictions = model.analyze_many(valid)
            for position, result in zip(positions, predictions, strict=True):
                results[position] = {"ok": True, "input_url": result["input_url"], "result": persist_result(db, result), "error": None}
        except Exception as exc:
            logger.exception("Batch inference failed")
            raise HTTPException(status_code=503, detail="Batch inference failed; no URLs were fetched") from exc
    return {"results": results, "processed": len(valid), "rejected": rejected}

@router.get("/history", response_model=HistoryPage)
def history(request: Request, db: Session = Depends(get_db), page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
            label: str | None = Query(None, pattern="^(phishing|legitimate)$"), q: str | None = Query(None, max_length=128)):
    stmt = select(ScanRecord)
    count_stmt = select(func.count(ScanRecord.id))
    if label:
        stmt = stmt.where(ScanRecord.prediction == label); count_stmt = count_stmt.where(ScanRecord.prediction == label)
    if q:
        pattern = "%" + q.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        stmt = stmt.where(ScanRecord.url_display.ilike(pattern, escape="!"))
        count_stmt = count_stmt.where(ScanRecord.url_display.ilike(pattern, escape="!"))
    total = db.scalar(count_stmt) or 0
    rows = db.scalars(stmt.order_by(ScanRecord.created_at.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    return {"items": [serialize_record(row) for row in rows], "page": page, "page_size": page_size, "total": total}

@router.get("/history/export.csv")
def export_history(db: Session = Depends(get_db)):
    rows = db.scalars(select(ScanRecord).order_by(ScanRecord.created_at.desc()).limit(10000)).all()
    return StreamingResponse(io.StringIO(export_csv(rows)), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=phishing-scan-history.csv"})

@router.delete("/history")
def clear_history(db: Session = Depends(get_db)):
    reports = db.scalars(select(ReportRecord)).all()
    for report in reports:
        try:
            report_file(report.report_id).unlink(missing_ok=True)
        except HTTPException:
            pass
    db.query(ReportRecord).delete(synchronize_session=False)
    db.query(AnalysisExplanationRecord).delete(synchronize_session=False)
    count = db.query(ScanRecord).delete(synchronize_session=False); db.commit()
    return {"deleted": int(count)}

@router.get("/analytics", response_model=AnalyticsResponse)
def get_analytics(db: Session = Depends(get_db), days: int = Query(30, ge=1, le=365)):
    return analytics(db, days)

@router.post("/reports/generate", response_model=ReportMetadata, dependencies=[Depends(enforce_rate_limit)])
def generate_report(payload: ReportGenerateRequest, request: Request, db: Session = Depends(get_db), model=Depends(get_model)):
    if payload.scan_id is not None:
        scan_row = db.get(ScanRecord, payload.scan_id)
        saved = db.get(AnalysisExplanationRecord, payload.scan_id)
        if scan_row is None or saved is None:
            raise HTTPException(status_code=404, detail="Saved analysis was not found")
        scan = json.loads(saved.analysis_json)
        explanation = ExplanationResult(status=saved.ai_status, content=AIExplanation.model_validate_json(saved.explanation_json))
        if payload.url is not None:
            try:
                url = validate_report_url(payload.url)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if hashlib.sha256(url.encode("utf-8")).hexdigest() != saved.url_sha256:
                raise HTTPException(status_code=409, detail="URL does not match the saved analysis")
        else:
            url = scan["input_url"]
        # Prediction and all model outputs come from the saved server-side analysis.
        scan["input_url"] = url
    else:
        try:
            url = validate_report_url(payload.url or "")
            scan = model.analyze_many([url])[0]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Model inference for report failed")
            raise HTTPException(status_code=503, detail="Model inference failed; no URL was fetched") from exc
        scan_row = add_record(db, scan)
        explanation = request.app.state.report_ai_service.generate(scan)
        scan["ai_model"] = getattr(request.app.state.report_ai_service, "model", "not-configured")
        try:
            save_analysis_explanation(db, scan_row.id, scan, explanation, url)
        except Exception:
            db.rollback()
            logger.exception("Report analysis context could not be persisted")
            explanation = ExplanationResult(status="unavailable", content=unavailable_explanation(scan))
    report_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    temporary = REPORTS_DIR / f".{report_id}.tmp"
    destination = REPORTS_DIR / f"{report_id}.pdf"
    try:
        pdf_bytes = build_pdf_report(report_id, scan, explanation.content, explanation.status, created_at)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        temporary.write_bytes(pdf_bytes)
        temporary.replace(destination)
        row = ReportRecord(report_id=report_id, scan_id=scan_row.id,
            url_display=sanitized_url_display(url), prediction=scan["prediction"],
            ai_status=explanation.status, created_at=created_at, file_name=f"{report_id}.pdf")
        db.add(row); db.commit(); db.refresh(row)
    except Exception as exc:
        db.rollback()
        temporary.unlink(missing_ok=True); destination.unlink(missing_ok=True)
        logger.exception("Security report could not be persisted")
        raise HTTPException(status_code=500, detail="Report generation failed; retry the report request") from exc
    return report_metadata(row)

@router.get("/reports", response_model=ReportPage)
def list_reports(db: Session = Depends(get_db), page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100)):
    total = db.scalar(select(func.count(ReportRecord.report_id))) or 0
    rows = db.scalars(select(ReportRecord).order_by(ReportRecord.created_at.desc())
        .offset((page - 1) * page_size).limit(page_size)).all()
    return {"items": [report_metadata(row) for row in rows], "page": page, "page_size": page_size, "total": total}

@router.get("/reports/{report_id}", response_model=ReportMetadata)
def get_report(report_id: str, db: Session = Depends(get_db)):
    if not re.fullmatch(r"[a-f0-9]{32}", report_id):
        raise HTTPException(status_code=404, detail="Report not found")
    row = db.get(ReportRecord, report_id)
    if not row:
        raise HTTPException(status_code=404, detail="Report not found")
    return report_metadata(row)

@router.get("/reports/{report_id}/preview")
def preview_report(report_id: str, db: Session = Depends(get_db)):
    row = db.get(ReportRecord, report_id) if re.fullmatch(r"[a-f0-9]{32}", report_id) else None
    if not row:
        raise HTTPException(status_code=404, detail="Report not found")
    path = report_file(report_id)
    return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline",
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

@router.get("/reports/{report_id}/download")
def download_report(report_id: str, db: Session = Depends(get_db)):
    row = db.get(ReportRecord, report_id) if re.fullmatch(r"[a-f0-9]{32}", report_id) else None
    if not row:
        raise HTTPException(status_code=404, detail="Report not found")
    path = report_file(report_id)
    return FileResponse(path, media_type="application/pdf", filename=f"phishing-security-report-{report_id}.pdf",
        content_disposition_type="attachment", headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
