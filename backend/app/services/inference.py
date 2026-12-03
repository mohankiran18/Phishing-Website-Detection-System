from __future__ import annotations
import hashlib
import json
import logging
import math
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import torch
from src.hybrid_model import HybridURLDetector
from src.transformer_model import URLBERTEncoder, validate_url
from src.url_features import extract_url_features
from backend.app.core.config import CHECKPOINT_PATH, MODEL_MANIFEST_PATH, MODEL_PATH, PHASE5_METADATA_PATH, MAX_URL_CHARS, PROJECT_ROOT

logger = logging.getLogger(__name__)

class ModelIntegrityError(RuntimeError):
    pass

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate_public_url(url: str) -> str:
    try:
        validate_url(url, max_chars=MAX_URL_CHARS)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    if any(ch.isspace() for ch in url) or any(ord(ch) < 32 for ch in url):
        raise ValueError("URL cannot contain spaces or control characters")
    try:
        parts = urlsplit(url if "://" in url else "//" + url)
        _ = parts.port
    except ValueError as exc:
        raise ValueError("URL structure is invalid") from exc
    return url

def normalize_model_url(url: str) -> str:
    """Match training text inputs: remove scheme and trailing slash only."""
    value = url.strip()
    if "://" in value:
        value = value.split("://", 1)[1]
    return value.rstrip("/")

def risk_assessment(url: str, features: dict[str, float]) -> tuple[int, str, list[dict], dict]:
    parts = urlsplit(url if "://" in url else "//" + url)
    depth = sum(bool(segment) for segment in parts.path.split("/"))
    flags = {
        "url_length": int(features["url_length"]),
        "hostname_length": int(features["hostname_length"]),
        "host_is_ip_literal": bool(features["host_is_ip_literal"]),
        "approx_subdomain_count": int(features["subdomain_count_approx"]),
        "uses_https_scheme": bool(features["is_https"]),
        "path_depth": depth,
        "contains_percent_encoding": "%" in url,
        "query_parameter_count": int(features["query_parameter_count"]),
        "has_at_symbol": bool(features["has_at_symbol"]),
        "suspicious_pattern_count": int(features["suspicious_pattern_count"]),
        "known_shortener_domain": bool(features["is_known_shortener"]),
    }
    factors: list[dict] = []
    def add(name: str, condition: bool, points: int, observation: str) -> None:
        if condition:
            factors.append({"key": name, "points": points, "observation": observation})
    add("ip_literal", flags["host_is_ip_literal"], 20, "Hostname is an IP literal")
    add("many_subdomains", flags["approx_subdomain_count"] >= 3, 15, "At least three approximate subdomain labels")
    add("long_url", flags["url_length"] >= 100, 10, "URL is at least 100 characters")
    add("at_symbol", flags["has_at_symbol"], 10, "URL contains an @ character")
    add("percent_encoding", flags["contains_percent_encoding"], 8, "URL contains percent-encoded text")
    add("deep_path", depth >= 5, 10, "Path has at least five nonempty segments")
    add("suspicious_terms", flags["suspicious_pattern_count"] > 0, 20, "URL contains one or more configured suspicious terms")
    add("many_query_parameters", flags["query_parameter_count"] >= 6, 5, "URL has at least six query parameters")
    add("known_shortener", flags["known_shortener_domain"], 10, "Hostname matches the configured shortener list")
    score = min(100, sum(item["points"] for item in factors))
    level = "low" if score < 15 else "guarded" if score < 35 else "elevated" if score < 60 else "high"
    return score, level, factors, flags

class ModelService:
    def __init__(self, detector: HybridURLDetector, encoder: URLBERTEncoder, version: str, manifest: dict):
        self.detector = detector
        self.encoder = encoder
        self.version = version
        self.manifest = manifest
        self._lock = threading.Lock()

    @classmethod
    def load_default(cls) -> "ModelService":
        manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
        assets = {
            "hybrid_artifact.joblib": MODEL_PATH,
            "model.safetensors": CHECKPOINT_PATH / "model.safetensors",
            "tokenizer.json": CHECKPOINT_PATH / "tokenizer.json",
            "config.json": CHECKPOINT_PATH / "config.json",
        }
        for name, path in assets.items():
            expected = manifest["assets_sha256"].get(name)
            if not path.is_file() or not expected or sha256_file(path) != expected:
                raise ModelIntegrityError(f"Model asset failed integrity check: {name}")
        if not PHASE5_METADATA_PATH.is_file():
            raise ModelIntegrityError("Phase 5 metadata is missing")
        phase5 = json.loads(PHASE5_METADATA_PATH.read_text(encoding="utf-8"))
        if phase5.get("checkpoint_revision") != manifest["checkpoint_revision"]:
            raise ModelIntegrityError("Model checkpoint revision does not match the Phase 5 metadata")
        detector = HybridURLDetector.load(MODEL_PATH, checkpoint=str(CHECKPOINT_PATH))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = URLBERTEncoder(CHECKPOINT_PATH, device=device, max_length=256)
        detector.encoder = encoder
        return cls(detector, encoder, manifest["model_version"], manifest)

    def analyze_many(self, urls: list[str]) -> list[dict]:
        if not urls:
            return []
        started = time.perf_counter()
        model_urls = [normalize_model_url(url) for url in urls]
        with self._lock:
            embeddings = self.encoder.encode(model_urls, batch_size=16)
            scores = self.detector.decision_features(model_urls, embeddings, structural_urls=urls)
        elapsed_ms = (time.perf_counter() - started) * 1000
        output = []
        for url, score in zip(urls, scores, strict=True):
            score = float(score)
            prediction = "phishing" if score >= 0 else "legitimate"
            features = extract_url_features(url)
            risk_score, risk_level, factors, characteristics = risk_assessment(url, features)
            why = "The hybrid model's raw SVM decision score is positive for phishing." if prediction == "phishing" else "The hybrid model's raw SVM decision score is negative for phishing."
            recommendation = ("Do not proceed to this site. Verify the destination using a trusted channel." if prediction == "phishing" else "No phishing signal was detected by this model. Continue only if you expected this destination.")
            output.append({
                "input_url": url,
                "prediction": prediction,
                "decision_score": score,
                "confidence": {"value": abs(score), "kind": "uncalibrated_absolute_decision_margin", "probability_calibrated": False},
                "risk_score": risk_score,
                "risk_level": risk_level,
                "risk_factors": factors,
                "characteristics": characteristics,
                "explanation": why + " The listed URL characteristics are descriptive flags, not proof that any one feature caused the classification.",
                "model_version": self.version,
                "processing_ms": elapsed_ms / len(urls),
                "recommendation": recommendation,
            })
        return output
