# Troubleshooting

- **Health degraded or prediction 503:** Check backend logs. Verify `results/hybrid_artifact.joblib`, local URLBERT checkpoint assets, Phase 5 metadata, and hashes in the manifest. Changed or incomplete assets are refused; restore the original Phase 5 files.
- **Frontend says API unavailable:** Start API at `127.0.0.1:8000`; check `VITE_API_BASE_URL` and allowed SPA origins in `CORS_ORIGINS`.
- **Extension cannot reach API:** Add exact `chrome-extension://<id>` to `CORS_ORIGINS`, restart API, and confirm extension local host access. It fails open on errors.
- **Original destination flashes:** Expected timing limitation; MV3 `onBeforeNavigate` cannot pause navigation during inference, so a request can begin before redirect.
- **CPU inference is slow:** URLBERT loads once and inference is serialized. No automatic model substitution occurs.
- **History missing after restart:** Default SQLite file is `backend/data/scans.db`. `DATABASE_URL` selects the database; clearing history is permanent.
- **Port is occupied:** Update Uvicorn port, frontend API base and extension host permissions consistently.
