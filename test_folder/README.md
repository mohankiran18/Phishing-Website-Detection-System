# Model-only evaluation of 3,000 URLs

This folder evaluates the existing Phase 5 hybrid URL model. It does not train or replace a model, modify the application, call Gemini, contact any URL, or use the production database.

- Model: manifest-verified phase5-hybrid-urlbert-v6-32f37fb08fe8.
- Sampling: seed 20261117 from the saved test partition only; files are disjoint from training and each other.
- Sets: 1,000 good, 1,000 bad, and 1,000 mixed (500 each).
- Inference: local POST /api/predict/batch, chunks of 100, in-memory SQLite.
- Gemini: key pinned empty before app import and a forbidden-service guard is injected.
- URL access: none; the application performs lexical inference.
- No calibrated confidence is available; raw LinearSVC margins are saved separately.

This is an internal held-out sample from the same corpus used for model development, not independent external validation. The split is not domain- or time-separated.

~~~powershell
python -m pip install -r requirements-app.txt
python -m pip install -r requirements-experiments.txt
python test_folder/scripts/generate_test_datasets.py
python test_folder/scripts/run_model_tests.py
python test_folder/scripts/generate_test_report.py
~~~

The model loader verifies hashes against its manifest. Outputs include dataset CSVs, per-set and combined predictions, metrics, confusion matrix, classification report, failures, edge cases, logs, and test_report.md. Original data, splits, model artifacts, notebooks, and application files are read-only inputs.
