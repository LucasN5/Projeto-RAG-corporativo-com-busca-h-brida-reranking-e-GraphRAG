"""FastAPI app. Run: uv run uvicorn src.api.main:app --reload --port 8001"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from opentelemetry import trace
from qdrant_client import QdrantClient

from src.api.routes.ask import router as ask_router
from src.api.routes.health import router as health_router
from src.config import Settings, get_settings
from src.costs import BudgetedMessages, CostTracker, make_anthropic_client
from src.embeddings import make_embedder, make_rate_limiter
from src.generation.answer import Answer, generate_answer
from src.retrieval.base import ScoredChunk
from src.retrieval.factory import build_retriever
from src.tracing import setup_tracing

_tracer = trace.get_tracer(__name__)


class RagService:
    """Configured retriever + Claude answer. Each request is one budgeted run ("api" script)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._qdrant = QdrantClient(url=settings.qdrant_url)
        self._anthropic = make_anthropic_client(settings)
        self._limiter = make_rate_limiter(settings)  # shared: the limit is per API key

    def ask(self, question: str, k: int) -> Answer:
        tracker = CostTracker("api", self._settings)
        with _tracer.start_as_current_span("rag.ask") as span:
            span.set_attributes({"rag.retriever": self._settings.retriever, "rag.k": k})
            chunks = self._retrieve(question, k, tracker)
            answer = self._generate(question, chunks, tracker)
            span.set_attributes(
                {
                    "rag.citations": len(answer.citations),
                    "rag.confidence": answer.confidence,
                    "rag.cost_usd": round(tracker.run_cost, 8),  # embeddings + LLM
                }
            )
            return answer

    def _retrieve(self, question: str, k: int, tracker: CostTracker) -> list[ScoredChunk]:
        with _tracer.start_as_current_span("rag.retrieve") as span:
            embedder = make_embedder(tracker, self._limiter, self._settings, persist=False)
            retriever = build_retriever(
                self._settings.retriever, self._qdrant, embedder, self._settings
            )
            chunks = retriever.retrieve(question, k)
            span.set_attribute("rag.doc_ids", [c.doc_id for c in chunks])
            return chunks

    def _generate(self, question: str, chunks: list[ScoredChunk], tracker: CostTracker) -> Answer:
        with _tracer.start_as_current_span("rag.generate"):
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
setup_tracing(app, get_settings())
