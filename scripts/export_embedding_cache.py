"""Fill the committed embedding cache from vectors already paid for.

    uv run python -m scripts.export_embedding_cache

- Chunk vectors come from the local Qdrant collection (no API call). A vector is exported
  only if the point's content_hash matches the chunk's current text, model and dimension.
- Golden questions missing from the cache are embedded once (a few hundred tokens).
"""

from __future__ import annotations

import sys

from qdrant_client import QdrantClient

from evals.run import load_golden
from src.config import Settings, get_settings
from src.costs import CostTracker
from src.embedding_cache import EmbeddingCache, cache_key
from src.embeddings import make_embedder, make_rate_limiter
from src.ingest.chunking import Chunk, chunk_document
from src.ingest.documents import load_documents
from src.ingest.indexing import all_points, content_hash


def current_chunks(settings: Settings) -> dict[str, Chunk]:
    docs = load_documents(settings.raw_docs_dir)
    return {
        c.chunk_id: c
        for doc in docs
        for c in chunk_document(doc, settings.chunk_max_chars, settings.chunk_overlap_chars)
    }


def export_chunks(client: QdrantClient, cache: EmbeddingCache, settings: Settings) -> int:
    chunks = current_chunks(settings)
    exported = 0
    for point in all_points(client, settings):
        payload = point.payload or {}
        chunk = chunks.get(payload.get("chunk_id", ""))
        vectors = point.vector if isinstance(point.vector, dict) else {}
        dense = vectors.get(settings.dense_vector_name)
        if chunk is None or not isinstance(dense, list) or not dense:
            continue
        if not isinstance(dense[0], float):
            continue  # multi-vector: not used by this collection
        if payload.get("content_hash") != content_hash(chunk, settings):
            continue  # stale vector: the text changed since it was embedded
        cache.put(
            cache_key(chunk.embedding_text(), "document", settings), [float(x) for x in dense]
        )
        exported += 1
    missing = len(chunks) - exported
    print(f"chunks: {exported} exported from Qdrant, {missing} not available")
    return missing


def main() -> int:
    settings = get_settings()
    tracker = CostTracker("export_embedding_cache", settings)
    try:
        embedder = make_embedder(tracker, make_rate_limiter(settings), settings)
        missing = export_chunks(QdrantClient(url=settings.qdrant_url), embedder.cache, settings)
        embedder.cache.save()
        questions = [q.question for q in load_golden(settings.golden_path)]
        embedder.embed_queries(questions)
        print(f"golden questions: {embedder.misses} embedded now, {embedder.hits} cached")
        print(f"cache: {len(embedder.cache)} vectors in {settings.embeddings_cache_path}")
    finally:
        print(tracker.report())
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
