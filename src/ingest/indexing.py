"""Write chunks and their dense vectors to Qdrant (named vector, ready for sparse in phase 3).

Indexing is incremental and resumable: each batch is upserted as soon as it is embedded,
chunks already stored with the same content hash are skipped, and points whose chunk no
longer exists are deleted. An interrupted run loses at most one batch.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.config import Settings, get_settings
from src.embeddings import Embedder, token_batches
from src.ingest.chunking import Chunk

POINT_NAMESPACE = uuid.UUID("6f1c2a8e-3b4d-4e5f-9a0b-1c2d3e4f5a6b")


class IndexStats(BaseModel):
    embedded: int
    skipped: int
    deleted: int


def point_id(chunk_id: str) -> str:
    """Stable id: re-ingesting the same chunk overwrites it instead of duplicating it."""
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def content_hash(chunk: Chunk, settings: Settings) -> str:
    """Changes when the embedded text, the model or the dimension change."""
    key = f"{settings.embeddings_model}|{settings.embeddings_dim}|{chunk.embedding_text()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ensure_collection(client: QdrantClient, settings: Settings, recreate: bool) -> None:
    name = settings.qdrant_collection
    if client.collection_exists(name) and not recreate:
        vectors = client.get_collection(name).config.params.vectors
        current = vectors.get(settings.dense_vector_name) if isinstance(vectors, dict) else None
        if current is not None and current.size == settings.embeddings_dim:
            return
        recreate = True
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            settings.dense_vector_name: models.VectorParams(
                size=settings.embeddings_dim, distance=models.Distance.COSINE
            )
        },
    )


def stored_hashes(client: QdrantClient, settings: Settings) -> dict[str, str]:
    """chunk_id -> content_hash of every point in the collection."""
    hashes: dict[str, str] = {}
    offset: models.ExtendedPointId | None = None
    while True:
        points, offset = client.scroll(
            settings.qdrant_collection,
            limit=256,
            offset=offset,
            with_payload=["chunk_id", "content_hash"],
        )
        for p in points:
            payload = p.payload or {}
            hashes[payload["chunk_id"]] = payload.get("content_hash", "")
        if offset is None:
            return hashes


def index_chunks(
    client: QdrantClient,
    embedder: Embedder,
    chunks: list[Chunk],
    settings: Settings | None = None,
    recreate: bool = False,
    progress: Callable[[str], None] | None = None,
) -> IndexStats:
    s = settings or get_settings()
    ensure_collection(client, s, recreate)
    stored = stored_hashes(client, s)
    hashes = {c.chunk_id: content_hash(c, s) for c in chunks}
    todo = [c for c in chunks if stored.get(c.chunk_id) != hashes[c.chunk_id]]

    done = 0
    texts = [c.embedding_text() for c in todo]
    for batch in token_batches(
        texts,
        s.embeddings_batch_size,
        s.embeddings_max_tokens_per_request,
        s.chars_per_token_estimate,
    ):
        group = todo[done : done + len(batch)]
        vectors = embedder.embed_documents(batch)
        client.upsert(
            s.qdrant_collection,
            [
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector={s.dense_vector_name: v},
                    payload={**c.model_dump(), "content_hash": hashes[c.chunk_id]},
                )
                for c, v in zip(group, vectors, strict=True)
            ],
        )
        done += len(batch)
        if progress:
            progress(f"indexed {done}/{len(todo)} chunks")

    orphans = [point_id(i) for i in stored if i not in hashes]
    if orphans:
        client.delete(s.qdrant_collection, models.PointIdsList(points=orphans))
    return IndexStats(embedded=len(todo), skipped=len(chunks) - len(todo), deleted=len(orphans))
