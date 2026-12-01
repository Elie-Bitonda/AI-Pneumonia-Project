FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MODEL_PATH=/app/model/fold4_best.pt

# Install all dependencies from verified local wheels.
COPY requirements.txt .

RUN --network=none --mount=type=bind,source=wheels,target=/wheels,readonly \
    python -m pip install \
    --no-index \
    --find-links=/wheels \
    --only-binary=:all: \
    torch==2.11.0+cpu \
    torchvision==0.26.0+cpu \
    -r requirements.txt \
    && python -m pip check

# Copy API and input detector implementation.
COPY app.py .
COPY domain_detector.py .
COPY model_contract.json .

# Copy original pneumonia classifier.
COPY model/fold4_best.pt /app/model/fold4_best.pt

# Copy input detector artifacts.
COPY input_detector/ /app/input_detector/

# Run the application as a non-root user.
RUN groupadd --system appuser \
    && useradd --system --gid appuser appuser

USER appuser

EXPOSE 8000

# Verify that both models are ready.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import json, urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)); assert d.get('service_ready') is True and d.get('model_ready') is True and d.get('detector_ready') is True"

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
