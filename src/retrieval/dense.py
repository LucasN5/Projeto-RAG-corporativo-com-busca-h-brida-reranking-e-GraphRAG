"""Dense retrieval: embed the query and search Qdrant by cosine similarity."""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.embeddings import Embedder
from src.retrieval.base import ScoredChunk


def to_scored_chunk(payload: dict[str, Any], score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=payload["chunk_id"],
        doc_id=payload["doc_id"],
        title=payload["title"],
        section=payload["section"],
        text=payload["text"],
        score=score,
    )


class DenseRetriever:
    def __init__(
        self, client: QdrantClient, embedder: Embedder, settings: Settings | None = None
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._settings = settings or get_settings()

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        s = self._settings
        response = self._client.query_points(
            s.qdrant_collection,
            query=self._embedder.embed_query(query),
            using=s.dense_vector_name,
            limit=k,
            with_payload=True,
        )
        return [to_scored_chunk(p.payload or {}, p.score) for p in response.points]
