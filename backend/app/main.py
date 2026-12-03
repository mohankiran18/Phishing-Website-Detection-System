from __future__ import annotations
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import backend.app.env  # Load local settings before importing modules that read configuration.
from backend.app.api.routes import router
from backend.app.core.config import (DATABASE_URL, MAX_REQUEST_BYTES, MODEL_MANIFEST_PATH,
                                     RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS, cors_origins)
from backend.app.core.rate_limit import RequestRateLimiter
from backend.app.database.session import create_database
from backend.app.services.inference import ModelService
from backend.app.services.report_ai import GeminiExplanationService
from backend.app.services.gemini_explainer import GeminiURLExplainer, gemini_configured

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

def create_app(model_service=None, database_url: str | None = None, initialize_model: bool = True, model_loader=None,
               report_ai_service=None):
    db_url = database_url or DATABASE_URL
    engine, factory = create_database(db_url)
    loader = model_loader or ModelService.load_default

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_service = model_service
        app.state.model_manifest = {}
        app.state.session_factory = factory
        app.state.engine = engine
        app.state.rate_limiter = RequestRateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS)
        app.state.report_ai_service = report_ai_service or GeminiExplanationService()
        app.state.gemini_url_explainer = GeminiURLExplainer()
        try:
            import json
            app.state.model_manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Model manifest unavailable")
        if app.state.model_service is None and initialize_model:
            try:
                app.state.model_service = loader()
                logger.info("Phase 5 hybrid model loaded once at startup")
            except Exception:
                logger.exception("Phase 5 model could not be loaded; prediction endpoints will return 503")
        yield
        engine.dispose()

    app = FastAPI(title="Signal Shield Phishing Detection API", version="1.0.0",
                  description="Offline URL classification using the verified Phase 5 hybrid model. Submitted URLs are never fetched.",
                  docs_url="/docs", redoc_url="/api/redoc", openapi_url="/api/openapi.json", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=cors_origins(),
                       allow_origin_regex=r"^(chrome-extension://.*|http://localhost:\d+|http://127\.0\.0\.1:\d+)$",
                       allow_credentials=False, allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                       allow_headers=["Content-Type"])

    @app.middleware("http")
    async def request_size_limit(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_REQUEST_BYTES:
                    return JSONResponse(status_code=413, content={"detail": "Request body exceeds the 1 MB limit"})
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
        return await call_next(request)

    app.include_router(router)
    @app.get("/")
    def root():
        return {"status": "ok", "service": "Signal Shield Phishing Detection API",
                "health": "/api/health", "docs": "/docs"}

    @app.get("/health")
    def root_health(request: Request):
        model = request.app.state.model_service
        return {"status": "ok" if model is not None else "degraded", "model_loaded": model is not None,
                "gemini_configured": gemini_configured()}
    return app

app = create_app()

