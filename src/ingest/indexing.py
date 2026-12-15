"""Write chunks to Qdrant with a dense vector (Voyage) and a sparse BM25 vector.

Dense indexing is incremental and resumable: each batch is upserted as soon as it is
embedded, chunks already stored with the same content hash are skipped, and points whose
chunk no longer exists are deleted. An interrupted run loses at most one batch.

BM25 vectors are local and cheap, but depend on the average chunk length of the whole
corpus, so they are recomputed for every chunk on each run. A collection created before
the sparse vector existed is migrated by copying its dense vectors (no re-embedding).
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
from src.retrieval.bm25 import Bm25Encoder

POINT_NAMESPACE = uuid.UUID("6f1c2a8e-3b4d-4e5f-9a0b-1c2d3e4f5a6b")


class IndexStats(BaseModel):
    embedded: int
    skipped: int
    deleted: int
    sparse_updated: int = 0


def point_id(chunk_id: str) -> str:
    """Stable id: re-ingesting the same chunk overwrites it instead of duplicating it."""
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def content_hash(chunk: Chunk, settings: Settings) -> str:
    """Changes when the embedded text, the model or the dimension change."""
    key = f"{settings.embeddings_model}|{settings.embeddings_dim}|{chunk.embedding_text()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def create_collection(client: QdrantClient, settings: Settings) -> None:
    client.create_collection(
        settings.qdrant_collection,
        vectors_config={
            settings.dense_vector_name: models.VectorParams(
                size=settings.embeddings_dim, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            settings.sparse_vector_name: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )


def all_points(client: QdrantClient, settings: Settings) -> list[models.Record]:
    points: list[models.Record] = []
    offset: models.ExtendedPointId | None = None
    while True:
        batch, offset = client.scroll(
            settings.qdrant_collection,
            limit=settings.qdrant_batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=[settings.dense_vector_name],
        )
        points += batch
        if offset is None:
            return points


def migrate_collection(client: QdrantClient, settings: Settings) -> int:
    """Recreate the collection with the current vector config, keeping dense vectors."""
    points = all_points(client, settings)
    client.delete_collection(settings.qdrant_collection)
    create_collection(client, settings)
    structs = [
        models.PointStruct(id=p.id, vector=p.vector or {}, payload=p.payload) for p in points
    ]
    for start in range(0, len(structs), settings.qdrant_batch_size):
        client.upsert(
            settings.qdrant_collection, structs[start : start + settings.qdrant_batch_size]
        )
    return len(structs)


def ensure_collection(client: QdrantClient, settings: Settings, recreate: bool) -> None:
    name = settings.qdrant_collection
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        create_collection(client, settings)
        return
    params = client.get_collection(name).config.params
    dense = (
        params.vectors.get(settings.dense_vector_name) if isinstance(params.vectors, dict) else None
    )
    if dense is None or dense.size != settings.embeddings_dim:
        client.delete_collection(name)  # dense vectors unusable: rebuild from scratch
        create_collection(client, settings)
    elif settings.sparse_vector_name not in (params.sparse_vectors or {}):
        migrate_collection(client, settings)


def update_sparse_vectors(client: QdrantClient, chunks: list[Chunk], settings: Settings) -> int:
    texts = [c.embedding_text() for c in chunks]
    encoder = Bm25Encoder.fit(texts, settings)
    updates = [
        models.PointVectors(
            id=point_id(c.chunk_id),
            vector={settings.sparse_vector_name: encoder.encode_document(text)},
        )
        for c, text in zip(chunks, texts, strict=True)
    ]
    for start in range(0, len(updates), settings.qdrant_batch_size):
        client.update_vectors(
            settings.qdrant_collection, updates[start : start + settings.qdrant_batch_size]
        )
    return len(updates)


def stored_hashes(client: QdrantClient, settings: Settings) -> dict[str, str]:
    """chunk_id -> content_hash of every point in the collection."""
    hashes: dict[str, str] = {}
    offset: models.ExtendedPointId | None = None
    while True:
        points, offset = client.scroll(
            settings.qdrant_collection,
            limit=settings.qdrant_batch_size,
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
    sparse = update_sparse_vectors(client, chunks, s) if chunks else 0
    if progress:
        progress(f"BM25 vectors updated for {sparse} chunks")
    return IndexStats(
        embedded=len(todo),
        skipped=len(chunks) - len(todo),
        deleted=len(orphans),
        sparse_updated=sparse,
    )
