"""FastAPI app. Run: uv run uvicorn src.api.main:app --reload --port 8001"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import QdrantClient

from src.api.routes.ask import router as ask_router
from src.api.routes.health import router as health_router
from src.config import Settings, get_settings
from src.costs import BudgetedMessages, CostTracker, make_anthropic_client
from src.embeddings import make_embedder, make_rate_limiter
from src.generation.answer import Answer, generate_answer
from src.retrieval.factory import build_retriever


class RagService:
    """Configured retriever + Claude answer. Each request is one budgeted run ("api" script)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._qdrant = QdrantClient(url=settings.qdrant_url)
        self._anthropic = make_anthropic_client(settings)
        self._limiter = make_rate_limiter(settings)  # shared: the limit is per API key

    def ask(self, question: str, k: int) -> Answer:
        tracker = CostTracker("api", self._settings)
        embedder = make_embedder(tracker, self._limiter, self._settings, persist=False)
        retriever = build_retriever(
            self._settings.retriever, self._qdrant, embedder, self._settings
        )
        chunks = retriever.retrieve(question, k)
        messages = BudgetedMessages(self._anthropic, tracker)
        return generate_answer(question, chunks, messages, self._settings)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "ask_service"):  # tests inject a fake service
        app.state.ask_service = RagService(get_settings())
    yield


app = FastAPI(title="rag-hibrido", lifespan=lifespan)
app.include_router(ask_router)
app.include_router(health_router)
