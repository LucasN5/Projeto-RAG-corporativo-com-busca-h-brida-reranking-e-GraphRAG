# API image: runs from environment variables only (QDRANT_URL, NEO4J_URL, PORT and the
# keys RAG_ANTHROPIC_API_KEY / EMBEDDINGS_API_KEY). Also used by the compose `ingest` job.
#   docker compose --profile app up -d --build
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
# Same uid as the codespace user, so the bind-mounted cost ledger stays writable.
RUN useradd --uid 1000 --create-home app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
FROM base AS deps
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# Reranker model baked into the image: the first /ask does not download ~1 GB.
FROM deps AS models
COPY src/__init__.py src/config.py src/
RUN python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; \
from src.config import get_settings; s = get_settings(); \
TextCrossEncoder(s.rerank_model, cache_dir=str(s.models_cache_dir))"

FROM base AS runtime
COPY --from=deps /app/.venv /app/.venv
COPY --from=models /app/.cache/models /app/.cache/models
COPY src src
COPY scripts/__init__.py scripts/wait_for_services.py scripts/
# Documents and committed caches: ingestion and graph build make no paid call.
COPY --chown=app:app data/raw data/raw
COPY --chown=app:app data/embeddings data/embeddings
COPY --chown=app:app data/graph data/graph
RUN chown app:app data
USER app
ENV PORT=8001
EXPOSE 8001
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT}"]
