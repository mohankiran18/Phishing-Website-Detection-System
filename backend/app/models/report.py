from __future__ import annotations

from datetime import datetime
from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.scan import Base


class ReportRecord(Base):
    __tablename__ = "security_reports"

    report_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scan_history.id", ondelete="CASCADE"), nullable=False, index=True)
    url_display: Mapped[str] = mapped_column(String(512), nullable=False)
    prediction: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    ai_status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    file_name: Mapped[str] = mapped_column(String(48), nullable=False, unique=True)
