# Stock Screener: FastAPI API + web UI
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8001

WORKDIR /app

# Dependencies first: this layer is reused as long as requirements.txt does not change
COPY requirements.txt .
RUN pip install -r requirements.txt

# Unprivileged user (with its own HOME: yfinance keeps its cache in ~/.cache)
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app api.py charts.py screener.py ./
COPY --chown=app:app static/ ./static/
USER app

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# 0.0.0.0 so it is reachable from outside the container
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT}"]
