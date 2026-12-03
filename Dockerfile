FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860
WORKDIR /app

# Install the CPU wheel before application requirements to avoid CUDA downloads.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY src/ ./src/
COPY models/transformer/urlbert_tiny_v6/ ./models/transformer/urlbert_tiny_v6/
COPY results/hybrid_artifact.joblib ./results/hybrid_artifact.joblib
COPY results/hybrid_metadata.json ./results/hybrid_metadata.json

EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
