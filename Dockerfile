FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCORING_DATA_DIR=/app/data \
    SCORING_ENABLE_DEBUG_UI=false \
    SCORING_PROMPT_PATH=/app/prompts/vlm_events_zh.txt \
    SCORING_STATIC_DIR=/app/static

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY prompts ./prompts
COPY static ./static

RUN pip install --no-cache-dir . \
    && useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app/data

USER appuser

EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/v1/health', timeout=3)" || exit 1

CMD ["uvicorn", "suture_scoring.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "9000"]
