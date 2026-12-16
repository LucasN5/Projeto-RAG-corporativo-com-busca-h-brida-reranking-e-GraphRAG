"""The API continues the caller's trace (W3C traceparent) down to the RAG service."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.api.main import app
from src.generation.answer import Answer, Citation

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT_SPAN_ID = "00f067aa0ba902b7"
TRACEPARENT = f"00-{TRACE_ID}-{PARENT_SPAN_ID}-01"


class TraceRecordingService:
    """Records the trace the handler runs in (the real service opens child spans there)."""

    def __init__(self) -> None:
        self.trace_ids: list[int] = []

    def ask(self, question: str, k: int) -> Answer:
        self.trace_ids.append(trace.get_current_span().get_span_context().trace_id)
        return Answer(
            answer="R$ 4.800.000,00 [contrato-c01].",
            citations=[Citation(doc_id="contrato-c01", snippet="Valor de R$ 4.800.000,00.")],
            confidence=0.8,
        )


@pytest.fixture
def service() -> Iterator[TraceRecordingService]:
    fake = TraceRecordingService()
    app.state.ask_service = fake
    yield fake
    del app.state.ask_service


def test_ask_continues_the_callers_trace(
    service: TraceRecordingService, spans: InMemorySpanExporter
) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/ask", json={"question": "Qual o valor do C01?"}, headers={"traceparent": TRACEPARENT}
        )
    assert response.status_code == 200
    assert service.trace_ids == [int(TRACE_ID, 16)]
    (server_span,) = spans.get_finished_spans()
    assert server_span.context.trace_id == int(TRACE_ID, 16)
    assert server_span.parent is not None
    assert server_span.parent.span_id == int(PARENT_SPAN_ID, 16)


def test_ask_without_traceparent_starts_a_new_trace(
    service: TraceRecordingService, spans: InMemorySpanExporter
) -> None:
    with TestClient(app) as client:
        client.post("/ask", json={"question": "x"})
    (server_span,) = spans.get_finished_spans()
    assert server_span.parent is None
    assert service.trace_ids == [server_span.context.trace_id]


def test_health_is_not_traced(service: TraceRecordingService, spans: InMemorySpanExporter) -> None:
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert spans.get_finished_spans() == ()
