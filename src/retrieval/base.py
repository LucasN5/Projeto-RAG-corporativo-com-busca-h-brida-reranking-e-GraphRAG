"""Common interface for every retrieval variant (dense, sparse, fusion, rerank, graph)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel


class ScoredChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...
