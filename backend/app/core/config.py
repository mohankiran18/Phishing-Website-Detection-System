from __future__ import annotations
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

def resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./backend/data/scans.db")
MODEL_PATH = resolve_project_path(os.getenv("HYBRID_MODEL_PATH", "results/hybrid_artifact.joblib"))
MODEL_MANIFEST_PATH = resolve_project_path(os.getenv("MODEL_MANIFEST_PATH", "backend/app/model_manifest.json"))
CHECKPOINT_PATH = resolve_project_path(os.getenv("URLBERT_CHECKPOINT_PATH", "models/transformer/urlbert_tiny_v6"))
PHASE5_METADATA_PATH = resolve_project_path(os.getenv("PHASE5_METADATA_PATH", "results/hybrid_metadata.json"))
REPORTS_DIR = resolve_project_path(os.getenv("REPORTS_DIR", "backend/data/reports"))
MAX_URL_CHARS = 4096
MAX_BATCH_URLS = 100
MAX_REQUEST_BYTES = 1_000_000
RATE_LIMIT_REQUESTS = 60
RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")

def cors_origins() -> list[str]:
    configured = os.getenv("CORS_ORIGINS")
    return [item.strip() for item in configured.split(",") if item.strip()] if configured else list(DEFAULT_CORS_ORIGINS)
