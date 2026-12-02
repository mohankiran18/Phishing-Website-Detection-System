from __future__ import annotations
import csv
import io
import json
from datetime import datetime, timezone, timedelta
from urllib.parse import urlsplit
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from backend.app.models.scan import ScanRecord

def sanitized_url_display(url: str) -> str:
    try:
        parts = urlsplit(url if "://" in url else "//" + url)
        host = parts.hostname
        if not host:
            return "[URL omitted]"
        if ":" in host:
            host = f"[{host}]"
        try:
            if parts.port:
                host += f":{parts.port}"
        except ValueError:
            pass
        scheme = parts.scheme.lower() if parts.scheme.lower() in ("http", "https") else "URL"
        return f"{scheme}://{host}/[path and query omitted]"
    except Exception:
        return "[URL omitted]"

def add_record(db: Session, result: dict) -> ScanRecord:
    row = ScanRecord(url_display=sanitized_url_display(result["input_url"]),
        prediction=result["prediction"], decision_score=result["decision_score"],
        risk_score=result["risk_score"], risk_level=result["risk_level"],
        created_at=datetime.now(timezone.utc), model_version=result["model_version"],
        processing_ms=result["processing_ms"],
        characteristics_json=json.dumps(result["characteristics"], separators=(",", ":")))
    db.add(row); db.commit(); db.refresh(row)
    return row

def serialize_record(row: ScanRecord) -> dict:
    return {"id": row.id, "url_display": row.url_display, "prediction": row.prediction,
        "decision_score": row.decision_score, "risk_score": row.risk_score,
        "risk_level": row.risk_level, "created_at": row.created_at,
        "model_version": row.model_version, "processing_ms": row.processing_ms,
        "characteristics": json.loads(row.characteristics_json)}

def export_csv(rows: list[ScanRecord]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["scan_id", "url_display", "prediction", "decision_score", "risk_score", "risk_level", "created_at", "model_version", "processing_ms"])
    for row in rows:
        writer.writerow([row.id, row.url_display, row.prediction, row.decision_score, row.risk_score, row.risk_level, row.created_at.isoformat(), row.model_version, row.processing_ms])
    return buffer.getvalue()

def analytics(db: Session, days: int = 30) -> dict:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).replace(tzinfo=None)
    recent = ScanRecord.created_at >= cutoff
    total = db.scalar(select(func.count(ScanRecord.id)).where(recent)) or 0
    labels = dict(db.execute(select(ScanRecord.prediction, func.count(ScanRecord.id)).where(recent).group_by(ScanRecord.prediction)).all())
    risks = dict(db.execute(select(ScanRecord.risk_level, func.count(ScanRecord.id)).where(recent).group_by(ScanRecord.risk_level)).all())
    daily = db.execute(select(func.date(ScanRecord.created_at), ScanRecord.prediction, func.count(ScanRecord.id))
        .where(recent).group_by(func.date(ScanRecord.created_at), ScanRecord.prediction)
        .order_by(func.date(ScanRecord.created_at))).all()
    grouped: dict[str, dict] = {}
    for day, label, count in daily:
        bucket = grouped.setdefault(str(day), {"date": str(day), "phishing": 0, "legitimate": 0})
        bucket[str(label)] = int(count)
    return {"total_scans": int(total), "phishing_count": int(labels.get("phishing", 0)),
        "legitimate_count": int(labels.get("legitimate", 0)),
        "risk_distribution": {key: int(risks.get(key, 0)) for key in ("low", "guarded", "elevated", "high")},
        "daily_activity": list(grouped.values()), "window_days": days}
