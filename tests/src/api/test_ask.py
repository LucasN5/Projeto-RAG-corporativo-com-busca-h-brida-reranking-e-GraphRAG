from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.costs import BudgetExceededError
from src.embeddings import EmbeddingsRateLimitError
from src.generation.answer import Answer, Citation


class FakeService:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, int]] = []
        self.error = error

    def ask(self, question: str, k: int) -> Answer:
        self.calls.append((question, k))
        if self.error:
            raise self.error
        return Answer(
            answer="R$ 4.800.000,00 [contrato-c01].",
            citations=[Citation(doc_id="contrato-c01", snippet="Valor de R$ 4.800.000,00.")],
            confidence=0.8,
        )


@pytest.fixture
def service() -> Iterator[FakeService]:
    fake = FakeService()
    app.state.ask_service = fake
    yield fake
    del app.state.ask_service


def test_ask_returns_answer_with_citations(service: FakeService) -> None:
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "Qual o valor do C01?"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == [{"doc_id": "contrato-c01", "snippet": "Valor de R$ 4.800.000,00."}]
    assert body["confidence"] == 0.8
    assert service.calls == [("Qual o valor do C01?", 5)]


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x", "k": 0}, {"k": 3}])
def test_invalid_request_is_rejected(service: FakeService, payload: dict[str, object]) -> None:
    with TestClient(app) as client:
        assert client.post("/ask", json=payload).status_code == 422
    assert service.calls == []


def test_budget_exceeded_returns_429(service: FakeService) -> None:
    service.error = BudgetExceededError("Project budget would be exceeded")
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "x"})
    assert response.status_code == 429
    assert "budget" in response.json()["detail"]


def test_embeddings_rate_limit_returns_503_with_retry_after(service: FakeService) -> None:
    service.error = EmbeddingsRateLimitError("rate limit")
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "x"})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"
