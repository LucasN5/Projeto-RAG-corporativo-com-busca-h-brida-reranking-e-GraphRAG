from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.config import Settings

VOCABULARY = ["caminhão", "férias", "reembolso", "vigilância"]


class FakeEmbedder:
    """Bag-of-words over a tiny vocabulary: deterministic, no API call."""

    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    @staticmethod
    def vector(text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(w)) + 0.01 for w in VOCABULARY]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self.vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self.vector(text)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        cost_ledger_path=tmp_path / "ledger.jsonl",
        embeddings_dim=len(VOCABULARY),
        qdrant_collection="test_chunks",
    )


@pytest.fixture(scope="session")
def _span_exporter() -> InMemorySpanExporter:
    """One in-memory exporter on the global SDK provider (set once per process)."""
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def spans(_span_exporter: InMemorySpanExporter) -> Iterator[InMemorySpanExporter]:
    """Finished spans of the current test: `spans.get_finished_spans()`."""
    _span_exporter.clear()
    yield _span_exporter
    _span_exporter.clear()
