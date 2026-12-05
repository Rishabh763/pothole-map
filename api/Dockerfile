FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 POTHOLE_ROOT=/app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY worker/pyproject.toml worker/pyproject.toml
COPY worker/src worker/src
RUN pip install -e worker
COPY api/pyproject.toml api/pyproject.toml
COPY api/src api/src
RUN pip install -e api
COPY worker/alembic.ini worker/alembic.ini
COPY worker/migrations worker/migrations
COPY configs configs
RUN useradd -m -u 1000 pothole
USER pothole
EXPOSE 8000
CMD ["sh", "-c", "pothole migrate && pothole ensure-bucket && uvicorn --factory pothole_api.main:app_factory --host 0.0.0.0 --port 8000"]
