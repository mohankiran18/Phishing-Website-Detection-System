import csv
from pathlib import Path
import numpy as np
from src.baseline_models import verify_prepared_split
from backend.app.services.inference import ModelService, normalize_model_url

def test_model_url_normalization_matches_training_format():
    assert normalize_model_url("https://web.whatsapp.com/") == "web.whatsapp.com"
    assert normalize_model_url("http://example.test/path/") == "example.test/path"
    assert normalize_model_url("https://example.test/path?q=1") == "example.test/path?q=1"

def test_loaded_phase5_model_matches_saved_test_prediction():
    model=ModelService.load_default()
    split=verify_prepared_split("Dataset/phishing_site_urls.csv","data/splits")
    with Path("results/hybrid_predictions.csv").open(encoding="utf-8",newline="") as f: expected=next(csv.DictReader(f))
    index=int(expected["test_index"]); url=split["test_urls"][index]
    actual=model.analyze_many([url])[0]
    assert (actual["prediction"]=="phishing")== (int(expected["predicted"])==1)
    assert np.isclose(actual["decision_score"],float(expected["decision_score"]),atol=1e-4)
    assert actual["model_version"]=="phase5-hybrid-urlbert-v6-32f37fb08fe8"
    assert actual["confidence"]["probability_calibrated"] is False
