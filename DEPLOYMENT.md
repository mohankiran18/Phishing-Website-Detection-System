# Backend deployment

## Hugging Face Spaces (Docker)

1. Sign in to Hugging Face and create a new Space. Choose **Docker** as the SDK and select CPU Basic if it is available to your account. CPU Basic currently lists 2 vCPU, 16 GB RAM, and no hourly compute charge; Hugging Face currently requires a paid plan or a community grant to run Docker/Gradio compute Spaces. Check the current [Spaces hardware and billing documentation](https://huggingface.co/docs/hub/spaces-overview) before creating the Space.
2. Ensure the repository you push includes this `Dockerfile`, `requirements.txt`, `backend/`, `src/`, and the runtime model artifacts `models/transformer/urlbert_tiny_v6/` and `results/hybrid_artifact.joblib` plus `results/hybrid_metadata.json`. The transformer checkpoint and classifier are required at startup; training data, notebooks, and cached embeddings are not used by the deployed app.
3. Push the repository to the Space's Git remote. Hugging Face builds the Docker image from the repository root. The image installs CPU-only PyTorch before the Python requirements, and binds to the Space-provided `PORT` (7860 by default).
4. In the Space, open **Settings → Variables and secrets → New secret**, set the name to `GEMINI_API_KEY`, and set its value to your Gemini API key. The explanation endpoint falls back to URL heuristics if the secret is absent or Gemini is unavailable. Do not commit API keys.
5. Wait for the Space to finish building, then open `https://<user>-<space>.hf.space/api/health`. It should return JSON with model and Gemini configuration status. The root `/health` endpoint is also available.
6. On each laptop, install the extension by opening `chrome://extensions`, enabling **Developer mode**, clicking **Load unpacked**, and selecting this repository's `browser-extension-v2/` folder. Open the extension popup, paste `https://<user>-<space>.hf.space` into **Backend API URL**, and click **Save & Test**. The setting is stored in that browser's local extension storage.

## Local backend

Copy `.env.example` to `.env`, optionally set `GEMINI_API_KEY`, then run `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`. Keep the extension backend URL as `http://127.0.0.1:8000` when testing on that same computer. For a LAN address, use the server's reachable IP and allow inbound connections on the chosen port.

## Runtime notes

- CORS allows configured `CORS_ORIGINS`, unpacked `chrome-extension://` origins, and localhost/127.0.0.1 development origins. The extension uses ordinary HTTP(S) requests to the backend.
- The backend analyzes submitted URL text; it does not visit the destination.
- Runtime assets are explicit Docker copies. If your Git host omits the ignored model files, add the checkpoint files and classifier artifact to the deployment repository before pushing.
- `GEMINI_API_KEY` is a server-side secret. `/api/health` reports only whether it is configured.
