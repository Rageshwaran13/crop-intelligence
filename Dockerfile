# Multi-stage build for Crop Intelligence API
# Called by: docker build -t crop-intelligence . && docker run -p 8000:8000 crop-intelligence
# Reads: api/requirements.txt, api/main.py, ml/assets/**/*
# Writes: Container image with FastAPI server + ML models
# No existing Dockerfile in project

FROM python:3.11-slim as builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

COPY api/ ./api/
COPY ml/__init__.py ml/infer.py ./ml/
COPY ml/assets/ ./ml/assets/

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]