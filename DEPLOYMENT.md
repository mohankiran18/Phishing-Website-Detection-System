# Hugging Face Spaces deployment

## Create the Space

1. Open [Create a new Space](https://huggingface.co/new-space), choose owner `mohan052004`, name it `phishing-detection-api`, select **Gradio** and the **Blank** template, then choose **CPU Basic**.
2. Hugging Face lists CPU Basic as having no hourly compute charge, but its current documentation says Gradio/Docker compute Spaces require a PRO subscription (or organization plan) or a community grant. Confirm the account requirement before creating the Space; this tier is not currently available to every free account. See [Spaces hardware and billing](https://huggingface.co/docs/hub/spaces-overview) and [managing Spaces](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces).
3. Confirm the Space uses the repository's `README.md` metadata (`sdk: gradio`, `app_file: app.py`). `app.py` launches the FastAPI app with Uvicorn on the `PORT` supplied by Spaces (7860 by default).

## Push this repository to the Space

Install Git LFS if needed (`git lfs install`) and authenticate with a Hugging Face **Write** token when Git prompts. In PowerShell, from the repository root:

```powershell
git remote add hf https://huggingface.co/spaces/mohan052004/phishing-detection-api
git push hf main
```

If the `hf` remote already exists, update it instead:

```powershell
git remote set-url hf https://huggingface.co/spaces/mohan052004/phishing-detection-api
git push hf main
```

The repository's `.gitattributes` assigns Git LFS to the two tracked files over Hugging Face's 10 MB regular-file push limit. Their working copies are left untouched by this deployment configuration. Before an initial push of the full GitHub history, make sure those existing large-file revisions are represented as LFS objects in the history being pushed; adding attributes alone does not rewrite earlier commits.

## Configure Gemini and verify

1. In the Space, open **Settings → Variables and secrets**, add a secret named `GEMINI_API_KEY`, and paste the key as its value. Keep the key out of Git.
2. Wait for the build to finish, then open <https://mohan052004-phishing-detection-api.hf.space/api/health>. A healthy response reports `status: "ok"`, `model_loaded: true`, and whether Gemini is configured.
3. The root endpoint at <https://mohan052004-phishing-detection-api.hf.space/> returns the service status. API documentation is at <https://mohan052004-phishing-detection-api.hf.space/docs>.
4. In Chrome, open `chrome://extensions`, enable **Developer mode**, select **Load unpacked**, and choose `browser-extension-v2/`. In its popup, set the Backend API URL to `https://mohan052004-phishing-detection-api.hf.space` and click **Save & Test**.

## Local run

Install dependencies with `python -m pip install -r requirements.txt`, then run `python app.py`. The launcher uses port 7860 by default; set `PORT` to override it. For the extension's local default backend, run `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` instead.
