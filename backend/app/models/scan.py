from __future__ import annotations
from datetime import datetime
from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class ScanRecord(Base):
    __tablename__ = "scan_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    url_display: Mapped[str] = mapped_column(String(512), nullable=False)
    prediction: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    decision_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(96), nullable=False)
    processing_ms: Mapped[float] = mapped_column(Float, nullable=False)
    characteristics_json: Mapped[str] = mapped_column(Text, nullable=False)
