# API reference

Base URL: `http://127.0.0.1:8000`; OpenAPI UI: `/api/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model and database readiness |
| GET | `/api/model-info` | Artifact identity, Phase 5 held-out metrics and limitations |
| POST | `/api/predict` | Classify one URL string |
| POST | `/api/analyze` | Run the existing model, generate a Gemini explanation if available, and save an analysis ID |
| POST | `/api/predict/batch` | Classify 1-100 URLs, invalid rows reported individually |
| GET | `/api/history` | Paginated history with optional label, q, page, page_size |
| GET | `/api/history/export.csv` | Export up to 10,000 newest sanitized records |
| DELETE | `/api/history` | Clear local history |
| GET | `/api/analytics?days=30` | Counts from saved scans in requested window |
| POST | `/api/reports/generate` | Generate a private PDF from a saved analysis (`{"scan_id":123,"url":"https://example.org"}`); URL-only requests remain supported |
| GET | `/api/reports` | Paginated private report history |
| GET | `/api/reports/{report_id}` | Report metadata |
| GET | `/api/reports/{report_id}/preview` | Inline PDF preview (`application/pdf`) |
| GET | `/api/reports/{report_id}/download` | PDF attachment download (`application/pdf`) |

Single body: `{"url":"https://example.org/path"}`. Batch body: `{"urls":["https://example.org/","bad value"]}`. URL maximum 4,096 characters; batch maximum 100; body maximum 1 MB. In-memory per-client rate limit is 60 requests per minute, suitable only for this local prototype.

`decision_score` is raw signed LinearSVC margin; positive means phishing. `confidence.value` is its absolute boundary distance tagged `uncalibrated_absolute_decision_margin`; it is not a probability. The separate heuristic risk score is not calibrated either. The immediate response echoes the supplied URL to its caller; history stores only its sanitized origin. The API never fetches the URL.

`POST /api/analyze` returns the saved prediction, raw uncalibrated SVM margin, structural findings, analysis timestamp, configured Gemini model, and a structured AI explanation or `ai_status: unavailable`. If Gemini is unavailable, the response says so; no generated explanation is fabricated. The URL's SHA-256 and sanitized analysis context are stored so later report requests can reference `scan_id` without storing the raw URL. `POST /api/reports/generate` accepts a saved `scan_id` and optionally its URL. If a URL is provided, its SHA-256 must match the saved analysis. The legacy URL-only request remains supported and runs a server-side analysis; client-provided labels and scores are rejected. Report IDs are random 128-bit identifiers and report paths are derived server-side. The UI uses preview and download routes for the PDF blob. When `GEMINI_API_KEY` is configured, the backend sends a privacy-redacted URL representation, model output, and structural indicators to Gemini; credentials, query values, and fragments are stripped first. Gemini output is schema validated and never changes the ML classification. Missing key, API failures, invalid output, and timeouts mark AI explanation unavailable while preserving model results and allowing PDF generation. Local reports are private data; the API currently has no user authentication, so keep it bound to localhost and do not expose report routes to untrusted networks.

The backend uses Google's [Gen AI Python SDK](https://googleapis.github.io/python-genai/) and its [structured-output support](https://ai.google.dev/gemini-api/docs/structured-output). The default model is `gemini-3.5-flash-lite`. Configure the server-only key as documented in [Gemini API key guidance](https://ai.google.dev/gemini-api/docs/api-key). Transient HTTP 429 and 503 failures receive at most two retries; other failures return `ai_status: unavailable`.
