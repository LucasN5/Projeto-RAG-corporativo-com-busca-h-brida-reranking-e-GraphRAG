from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.state.ask_service = object()  # /health must not touch the RAG service
    with TestClient(app) as client:
        yield client
    del app.state.ask_service


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
