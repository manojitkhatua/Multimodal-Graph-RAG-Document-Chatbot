# syntax=docker/dockerfile:1

FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    APP_HOME=/app

# Install uv for deterministic dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Create non-root user and app directories
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --home-dir /home/appuser --create-home appuser \
    && mkdir -p ${APP_HOME}/data/raw ${APP_HOME}/data/processed \
    && chown -R appuser:appgroup ${APP_HOME}

WORKDIR ${APP_HOME}

# Copy project metadata and source code
COPY --chown=appuser:appgroup pyproject.toml README.md ./
COPY --chown=appuser:appgroup src ./src

# Install runtime dependencies without dev tools
RUN uv pip install --system --no-cache .

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "chatbot.main:app", "--host", "0.0.0.0", "--port", "8000"]
