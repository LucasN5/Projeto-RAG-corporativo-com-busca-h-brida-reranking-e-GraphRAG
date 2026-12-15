from pathlib import Path

import pytest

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
