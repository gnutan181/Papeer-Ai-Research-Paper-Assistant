# syntax=docker/dockerfile:1.7
# Python images for the cloud platform. One build, two targets:
#
#   docker build --target api    -t papeer-api .
#   docker build --target worker -t papeer-worker .
#
# The migration task runs the api image with: python -m backend.cloud.migrate
# BAKE_MODELS=true downloads the Hugging Face and Docling models into the
# image, so new tasks start without fetching them (recommended for AWS).

ARG PYTHON_VERSION=3.12

# ── Dependencies ──────────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS deps
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The lock pins CPU-only torch wheels for Linux (pyproject.toml), which keeps
# several GB of CUDA libraries out of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# ── Shared runtime ────────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
# libgl1 and libglib2.0-0 are needed by OpenCV, which Docling's OCR uses.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --user-group --create-home --shell /usr/sbin/nologin papeer \
    && mkdir -p /opt/models /etc/ssl/rds \
    && chown papeer:papeer /opt/models
# CA bundle for verify-full TLS to RDS. Point DB_SSL_ROOT_CERT at it in AWS.
ADD --chmod=644 https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem /etc/ssl/rds/global-bundle.pem
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    LOCAL_ASSET_DIR=/tmp/papeer-assets
WORKDIR /app
COPY --from=deps /opt/venv /opt/venv
COPY alembic.ini ./
COPY migrations ./migrations
COPY guardrails ./guardrails
COPY backend ./backend
COPY docker/bake_models.py ./docker/bake_models.py
USER papeer
ARG BAKE_MODELS=false
RUN if [ "$BAKE_MODELS" = "true" ]; then python docker/bake_models.py; fi

# ── API ───────────────────────────────────────────────────────────────────────
FROM runtime AS api
EXPOSE 8000
# /healthz never touches the database (see backend/cloud/app.py).
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status != 200)"]
# Only the load balancer can reach the task, so its forwarded headers are trusted.
CMD ["uvicorn", "--factory", "backend.cloud.app:create_app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--timeout-keep-alive", "75", "--timeout-graceful-shutdown", "25", \
     "--no-server-header"]

# ── Worker ────────────────────────────────────────────────────────────────────
FROM runtime AS worker
ENV PAPEER_ROLE=worker \
    WORKER_HEALTH_FILE=/tmp/worker-alive
# The worker touches the file at least every heartbeat (45 s by default) and
# between long polls (20 s). Five minutes without it means it is stuck.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import os,sys,time; p=os.environ['WORKER_HEALTH_FILE']; sys.exit(not os.path.exists(p) or time.time()-os.path.getmtime(p) > 300)"]
STOPSIGNAL SIGTERM
CMD ["python", "-m", "backend.cloud.worker"]
