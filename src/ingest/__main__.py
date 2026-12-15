"""Ingest documents into Qdrant.

Usage: uv run python -m src.ingest data/raw [--recreate]

Incremental by default: only new or changed chunks are embedded, so an interrupted run can
simply be started again. --recreate drops the collection and embeds everything.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client import QdrantClient

from src.config import get_settings
from src.costs import CostTracker
from src.embeddings import make_embedder, make_rate_limiter
from src.ingest.chunking import chunk_document
from src.ingest.documents import load_documents
from src.ingest.indexing import index_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with .md and .pdf documents")
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = parser.parse_args()

    settings = get_settings()
    tracker = CostTracker("ingest", settings)
    docs = load_documents(args.directory)
    chunks = [
        chunk
        for doc in docs
        for chunk in chunk_document(doc, settings.chunk_max_chars, settings.chunk_overlap_chars)
    ]
    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    try:
        client = QdrantClient(url=settings.qdrant_url)
        embedder = make_embedder(tracker, make_rate_limiter(settings), settings)
        stats = index_chunks(client, embedder, chunks, settings, args.recreate, progress=print)
        print(
            f"Collection '{settings.qdrant_collection}': {stats.embedded} embedded, "
            f"{stats.skipped} unchanged, {stats.deleted} deleted"
        )
    finally:
        print(tracker.report())


if __name__ == "__main__":
    main()
