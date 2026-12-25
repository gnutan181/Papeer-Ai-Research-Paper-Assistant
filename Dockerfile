# syntax=docker/dockerfile:1.7
# One image for the API, the worker and the dispatcher; the command decides.
#
#   docker build -t papeer .
#   docker run --env-file .env -p 8000:8000 papeer
#   docker run --env-file .env papeer celery -A backend.worker worker -Q cpu,io -n main@%h --concurrency=1
#   docker run --env-file .env papeer celery -A backend.worker worker -Q vision -n vision@%h --concurrency=2
#   docker run --env-file .env papeer celery -A backend.worker worker -Q ocr -n ocr@%h --concurrency=1
#   docker run --env-file .env papeer python -m backend.dispatcher
#
# docs/RUNBOOK.md has the deployment steps.

FROM python:3.11-slim-bookworm AS deps
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

FROM python:3.11-slim-bookworm
# OpenCV, used by Docling's OCR, needs libgl1 and libglib2.0-0.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin papeer \
    && install -d -o papeer -g papeer /models
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/models
WORKDIR /app
COPY --from=deps /opt/venv /opt/venv
COPY alembic.ini ./
COPY migrations ./migrations
COPY guardrails ./guardrails
COPY backend ./backend
USER papeer
# Downloaded models survive a restart when this is a volume.
VOLUME /models
EXPOSE 8000
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "25"]
