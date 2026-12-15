"""Build a retriever variant by name (shared by the API and evals.run)."""

from __future__ import annotations

from collections.abc import Callable

from qdrant_client import QdrantClient

from src.config import Settings
from src.embeddings import Embedder
from src.retrieval.base import Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import HybridRetriever
from src.retrieval.rerank import RerankRetriever, get_cross_encoder
from src.retrieval.sparse import SparseRetriever

RetrieverFactory = Callable[[QdrantClient, Embedder, Settings], Retriever]


def _hybrid(client: QdrantClient, embedder: Embedder, settings: Settings) -> Retriever:
    return HybridRetriever(
        [DenseRetriever(client, embedder, settings), SparseRetriever(client, settings)], settings
    )


def _reranked(first_stage: RetrieverFactory) -> RetrieverFactory:
    def build(client: QdrantClient, embedder: Embedder, settings: Settings) -> Retriever:
        return RerankRetriever(
            first_stage(client, embedder, settings), get_cross_encoder(settings), settings
        )

    return build


def _sparse(client: QdrantClient, _embedder: Embedder, settings: Settings) -> Retriever:
    return SparseRetriever(client, settings)


RETRIEVERS: dict[str, RetrieverFactory] = {
    "dense": DenseRetriever,
    "sparse": _sparse,
    "hybrid": _hybrid,
    "dense_rerank": _reranked(DenseRetriever),
    "hybrid_rerank": _reranked(_hybrid),
}


def build_retriever(
    name: str, client: QdrantClient, embedder: Embedder, settings: Settings
) -> Retriever:
    try:
        factory = RETRIEVERS[name]
    except KeyError:
        raise ValueError(f"unknown retriever {name!r}; options: {sorted(RETRIEVERS)}") from None
    return factory(client, embedder, settings)
