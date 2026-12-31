FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/app/models \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies change less often than the code, so they get their own layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra models --extra ui --no-install-project

COPY src ./src
COPY data/sources.yaml ./data/sources.yaml
RUN uv sync --locked --no-dev --extra models --extra ui

RUN useradd --create-home --uid 1000 app \
    && mkdir -p data/raw data/index models \
    && chown -R app:app data models
USER app

EXPOSE 8000
CMD ["fraud-rag", "serve"]
