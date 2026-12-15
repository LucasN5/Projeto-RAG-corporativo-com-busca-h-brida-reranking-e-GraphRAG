"""Reciprocal Rank Fusion of several retrievers.

score(chunk) = sum over rankings of 1 / (rrf_k + rank), rank starting at 1. RRF uses only
positions, so dense cosine and BM25 scores (different scales) need no normalization.

The fused score is divided by its maximum (first place in every ranking), so it lies in
[0, 1]: 1.0 means every retriever ranked the chunk first. Ordering is unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.config import Settings, get_settings
from src.retrieval.base import Retriever, ScoredChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]], rrf_k: int
) -> list[ScoredChunk]:
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks.setdefault(chunk.chunk_id, chunk)
    best = len(rankings) / (rrf_k + 1) if rankings else 1.0
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [chunks[cid].model_copy(update={"score": scores[cid] / best}) for cid in ordered]


class HybridRetriever:
    """Each retriever returns `fusion_candidates` chunks; RRF picks the top k."""

    def __init__(self, retrievers: Sequence[Retriever], settings: Settings | None = None) -> None:
        self._retrievers = list(retrievers)
        self._settings = settings or get_settings()

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        s = self._settings
        depth = max(k, s.fusion_candidates)
        rankings = [r.retrieve(query, depth) for r in self._retrievers]
        return reciprocal_rank_fusion(rankings, s.rrf_k)[:k]
