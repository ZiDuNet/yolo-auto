# Backend image.
#
# Build args:
#   INSTALL_SAM3=true   also create /app/sam3-venv (large; needs HF_TOKEN at runtime)
#   TORCH_INDEX_URL=... install torch/torchvision from a custom wheel index
#                       (e.g. https://download.pytorch.org/whl/rocm7.2)
#
# The default PyPI torch wheel is CUDA-enabled and works with the NVIDIA
# container runtime. CPU-only hosts simply see no CUDA device and fall back.

FROM python:3.12-slim AS builder

WORKDIR /app

ARG INSTALL_SAM3=false
ARG TORCH_INDEX_URL=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-sam3.txt ./

RUN if [ -n "$TORCH_INDEX_URL" ]; then \
      pip install --no-cache-dir --prefix=/install torch torchvision \
        --index-url "$TORCH_INDEX_URL"; \
    fi \
    && pip install --no-cache-dir --prefix=/install -r requirements.txt \
    && mkdir -p /sam3-venv \
    && if [ "$INSTALL_SAM3" = "true" ]; then \
         python -m venv /sam3-venv \
         && /sam3-venv/bin/pip install --no-cache-dir -r requirements-sam3.txt; \
       fi

FROM python:3.12-slim

WORKDIR /app

ARG INSTALL_SAM3=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
COPY --from=builder /sam3-venv /app/sam3-venv

# decord is imported by the local VLM path but is not available in every
# environment; a stub module keeps imports working when the real wheel is
# missing. Resolve site-packages dynamically so the image is not tied to one
# Python layout.
COPY decord_stub.py /tmp/decord_stub.py
RUN python -c "import shutil, site; shutil.copy('/tmp/decord_stub.py', site.getsitepackages()[0] + '/decord.py')"

RUN useradd -m -u 1000 appuser \
    && mkdir -p \
        /app/uploads \
        /app/training_runs \
        /app/trained_models \
        /app/model \
        /app/modelscope_models \
        /app/storage \
        /app/import_chunks \
        /app/import_progress \
        /app/external_models \
        /app/pretrained \
        /home/appuser/.cache/huggingface \
        /home/appuser/.cache/torch \
    && chown -R appuser:appuser /app /home/appuser/.cache

COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser sam3_server.py .
COPY --chown=appuser:appuser alembic.ini .
COPY --chown=appuser:appuser alembic ./alembic

USER appuser

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    TORCH_HOME=/home/appuser/.cache/torch

EXPOSE 8000 8002

HEALTHCHECK --interval=15s --timeout=10s --start-period=90s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=5)"

# A single worker is intentional: jobs, model state and the training queue are
# in-process. Scaling out requires the leased-queue work described in
# docs/automation-workflow-design.md first.
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*", \
     "--timeout-keep-alive", "75"]
