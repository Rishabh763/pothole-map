# CPU image for the worker (and base for the API). Build context: repo root.
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 POTHOLE_ROOT=/app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY worker/pyproject.toml worker/pyproject.toml
COPY worker/src worker/src
RUN pip install -e worker
COPY worker/alembic.ini worker/alembic.ini
COPY worker/migrations worker/migrations
COPY configs configs
RUN useradd -m -u 1000 pothole && mkdir -p /app/data /app/models && chown -R pothole /app/data /app/models
USER pothole
CMD ["pothole", "worker"]
