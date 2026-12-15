"""Sparse retrieval: BM25 over the 'bm25' sparse vector in Qdrant (no API call)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.retrieval.base import ScoredChunk
from src.retrieval.bm25 import encode_query
from src.retrieval.dense import to_scored_chunk


class SparseRetriever:
    def __init__(self, client: QdrantClient, settings: Settings | None = None) -> None:
        self._client = client
        self._settings = settings or get_settings()

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        s = self._settings
        vector = encode_query(query)
        if not vector.indices:
            return []
        response = self._client.query_points(
            s.qdrant_collection,
            query=vector,
            using=s.sparse_vector_name,
            limit=k,
            with_payload=True,
        )
        return [to_scored_chunk(p.payload or {}, p.score) for p in response.points]
