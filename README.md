---
title: Phishing Detection API
sdk: gradio
app_file: app.py
pinned: false
---

# Phishing Website Detection System

This repository contains the original Flask and notebook implementation, preserved as the reference baseline, plus reproducible research experiments from Phases 2 through 5. The Phase 5 model scripts are offline: they classify URL strings and do not visit submitted URLs.

## Data protocol

The source is `Dataset/phishing_site_urls.csv`. Do not edit it to reproduce experiments. Phase 2 split files and manifests are in `data/splits/` and should be checked with the integrity verifier before training. `bad` maps to phishing/positive (1), `good` to legitimate/negative (0). The fixed seed and random URL split are recorded in the split metadata. This split does not establish domain-independent generalization.

## Phase 5 models

The transformer experiment uses a frozen, URL-specific URLBERT tiny encoder plus a train-only linear logistic head. The hybrid concatenates sparse character TF-IDF, standardized structural features, and a small projected frozen transformer representation. Existing Phase 3/4 outputs remain separate. See `docs/TRANSFORMER_EXPERIMENT_RESULTS.md`, `docs/HYBRID_EXPERIMENT_RESULTS.md`, and `docs/FINAL_MODEL_COMPARISON.md`.

## Reproduction

Install Phase 3/4 dependencies from `requirements-experiments.txt`, then install the pinned transformer stack in `requirements-transformer.txt` (the listed PyTorch wheel index is for CUDA 12.6):

```powershell
python -m pip install -r requirements-experiments.txt
python -m pip install -r requirements-transformer.txt
``` The local checkpoint is expected at `models/transformer/urlbert_tiny_v6/`; download it with `python -c "from huggingface_hub import snapshot_download; snapshot_download('CrabInHoney/urlbert-tiny-v6', revision='020744435b3be870dabb2bba0b41237bea69b84b', local_dir='models/transformer/urlbert_tiny_v6', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','README.md'])"`. The model script requires the exact existing split and can take hours on a low-end GPU.

```powershell
python -m pytest -q
python scripts/run_transformer_experiments.py
python scripts/finalize_transformer_results.py
python scripts/run_hybrid_experiments.py
python scripts/run_final_model_comparison.py
```

The transformer script caches embeddings under `results/transformer_cache/`; these generated files are large and should not be committed. The checkpoint is downloaded from Hugging Face and pinned by commit; inspect its license and provenance before redistribution.

## Reference implementation

`app.py`, the original notebooks, and original pickle artifacts remain the legacy GitHub implementation. Do not load untrusted pickle files. The hybrid `.joblib` artifact is pickle based and should only be loaded if you trust the local experiment output. The research experiment scripts do not alter the original files.


# Phase 6 application

## Run locally

Use Python 3.10+ and Node.js 20+.

```powershell
python -m pip install -r requirements-app.txt
Copy-Item .env.example .env
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, run `npm --prefix frontend ci` and `npm --prefix frontend run dev`. Open http://localhost:5173. API docs are at http://127.0.0.1:8000/api/docs. Keep the backend bound to localhost. It verifies Phase 5 model asset hashes before loading; a missing or changed asset leaves the service degraded and predictions return 503.

Add the extension's exact `chrome-extension://<id>` origin to `CORS_ORIGINS` in `.env` and restart the API. See [browser-extension/README.md](browser-extension/README.md).

The SPA includes overview, scanner, CSV batch, history, analytics, model information, and research pages. Application statistics use actual local scans only; Phase 5 held-out metrics are labeled separately. The API never fetches submitted URLs. History omits user information, path, query, and fragment. History is unauthenticated; do not expose the service to untrusted networks.

SVM decision values are raw margins, not probabilities. Heuristic risk points are not calibrated likelihoods. URL signals are descriptive, not causal. HTTPS is not proof of safety.

The extension only handles top-level HTTP(S) navigation and does not inspect content, cookies, credentials, or forms. **It is a prevention prototype, not a guaranteed blocker:** MV3 `onBeforeNavigate` cannot pause navigation while inference runs, so the target may begin loading before a warning redirect. API failure is fail-open.

Validate with `python -m pytest -q`, `node --test tests/test_extension_logic.mjs`, and `npm --prefix frontend run build`. The integration test needs local Phase 5 model files. Earlier notebooks, Flask app, data, manifests, and research results are retained.

### PDF phishing analysis reports

On the Scanner page, run a URL scan and choose **Generate PDF report**. The backend reruns the configured hybrid ML model, creates a multi-page PDF, and records report metadata alongside the scan. The generated report is previewed inline and can be downloaded or regenerated. Scan History includes the saved reports and their AI explanation status. Clearing scan history also removes report metadata and files.

The scanner runs the saved Phase 5 model first and requests a separate structured explanation from Gemini 3.5 Flash-Lite. Gemini never changes the ML prediction. If the key is missing or Gemini fails, the UI marks the explanation unavailable; the model result remains available and the PDF uses only actual model outputs and available observations. When Gemini is enabled, a privacy-redacted URL plus model findings are sent to Google's Gemini API; userinfo, query values, and fragments are removed. Do not submit URLs containing sensitive path information unless you are comfortable sending that redacted URL context to Gemini. The API key remains backend-only.

Configure the key in the ignored local `.env` file (never in React or the extension):

```powershell
Copy-Item .env.example .env
notepad .env
# Set GEMINI_API_KEY=your_actual_key and GEMINI_MODEL=gemini-3.5-flash-lite
python -m pip install -r requirements-app.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The API exposes `POST /api/analyze`, `POST /api/reports/generate` (using the saved `scan_id`), `GET /api/reports`, `GET /api/reports/{report_id}`, inline `GET /api/reports/{report_id}/preview`, and `GET /api/reports/{report_id}/download`. Generated PDFs are private local files under ignored `backend/data/reports/`. Reports contain a disclaimer and cannot establish that a destination is safe or malicious. The local app does not authenticate report access; keep the backend on localhost. Gemini uses bounded retries for transient 429/503 responses and otherwise marks AI text unavailable without interrupting model analysis.

## Final research deliverables

- [Original research paper](docs/final_research.md)
- [Organized and artifact-backed research notebooks](research_notebooks/README.md)
- [Final held-out model comparison](docs/FINAL_MODEL_COMPARISON.md)
- [Notebook generation script](scripts/build_research_notebooks.py)
- [Notebook validation and optional execution](scripts/validate_research_notebooks.py)

The research notebooks include cleared-output archival copies of the two original notebooks and six new analysis notebooks. The local split, model artifacts, transformer checkpoint, and caches remain external to notebook files; see the paper and notebook guide for setup and reproducibility details.

