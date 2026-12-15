"""Reranking: a cross-encoder rescores the candidates of a first-stage retriever.

The first stage (dense, sparse or hybrid) favors recall and returns `rerank_candidates`
chunks; the cross-encoder reads query and chunk together, which is slower but more precise,
and the top k by its score are returned. Scores are the sigmoid of the model logit, in
[0, 1], so they also serve as the answer confidence.

Runs locally (ONNX via fastembed): no API call and no cost. The model is downloaded once to
`models_cache_dir` and loaded once per process.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from src.config import Settings, get_settings
from src.retrieval.base import Retriever, ScoredChunk


class CrossEncoder(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def rerank_text(chunk: ScoredChunk) -> str:
    """Same context the embedder saw: document title and section, then the text."""
    header = f"{chunk.title} — {chunk.section}" if chunk.section else chunk.title
    return f"{header}\n\n{chunk.text}"


class FastembedCrossEncoder:
    def __init__(
        self, model: str, cache_dir: Path, batch_size: int, threads: int | None = None
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy import

        self._model = TextCrossEncoder(model, cache_dir=str(cache_dir), threads=threads)
        self._batch_size = batch_size

    def score(self, query: str, documents: list[str]) -> list[float]:
        logits = self._model.rerank(query, documents, batch_size=self._batch_size)
        return [sigmoid(float(x)) for x in logits]


@lru_cache(maxsize=2)
def _load(model: str, cache_dir: Path, batch_size: int, threads: int | None) -> CrossEncoder:
    return FastembedCrossEncoder(model, cache_dir, batch_size, threads)


def get_cross_encoder(settings: Settings) -> CrossEncoder:
    """One loaded model per process (loading takes seconds and ~1 GB of memory)."""
    return _load(
        settings.rerank_model,
        settings.models_cache_dir,
        settings.rerank_batch_size,
        settings.rerank_threads,
    )


class RerankRetriever:
    def __init__(
        self,
        first_stage: Retriever,
        cross_encoder: CrossEncoder,
        settings: Settings | None = None,
    ) -> None:
        self._first_stage = first_stage
        self._cross_encoder = cross_encoder
        self._settings = settings or get_settings()

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        depth = max(k, self._settings.rerank_candidates)
        candidates = self._first_stage.retrieve(query, depth)
        if not candidates:
            return []
        scores = self._cross_encoder.score(query, [rerank_text(c) for c in candidates])
        ranked = sorted(
            zip(candidates, scores, strict=True), key=lambda pair: (-pair[1], pair[0].chunk_id)
        )
        return [c.model_copy(update={"score": s}) for c, s in ranked[:k]]
