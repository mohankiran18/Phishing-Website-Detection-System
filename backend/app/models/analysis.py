from __future__ import annotations

from datetime import datetime
from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.scan import Base


class AnalysisExplanationRecord(Base):
    __tablename__ = "scan_explanations"

    scan_id: Mapped[int] = mapped_column(ForeignKey("scan_history.id", ondelete="CASCADE"), primary_key=True)
    url_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    ai_status: Mapped[str] = mapped_column(String(16), nullable=False)
    analysis_json: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
