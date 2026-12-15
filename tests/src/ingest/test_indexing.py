import pytest
from qdrant_client import QdrantClient

from src.config import Settings
from src.ingest.chunking import Chunk
from src.ingest.indexing import index_chunks, point_id
from tests.src.conftest import FakeEmbedder


def chunk(chunk_id: str, text: str) -> Chunk:
    doc_id = chunk_id.split("#")[0]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_type="politica",
        title=doc_id,
        date="2024-01-01",
        entity_ids=[],
        section="",
        position=int(chunk_id.split("#")[1]),
        text=text,
    )


def test_point_id_is_stable_per_chunk() -> None:
    assert point_id("a#0") == point_id("a#0")
    assert point_id("a#0") != point_id("a#1")


def stored_ids(client: QdrantClient, settings: Settings) -> list[str]:
    points, _ = client.scroll(settings.qdrant_collection, with_payload=True)
    return sorted(p.payload["chunk_id"] for p in points if p.payload)


def test_reindex_embeds_only_new_or_changed_chunks_and_deletes_orphans(
    settings: Settings,
) -> None:
    client = QdrantClient(":memory:")
    first = [chunk("pol-a#0", "férias"), chunk("pol-b#0", "reembolso")]
    stats = index_chunks(client, FakeEmbedder(), first, settings)
    assert (stats.embedded, stats.skipped, stats.deleted) == (2, 0, 0)

    second = [chunk("pol-a#0", "férias"), chunk("pol-c#0", "vigilância")]
    stats = index_chunks(client, FakeEmbedder(), second, settings)
    assert (stats.embedded, stats.skipped, stats.deleted) == (1, 1, 1)
    assert stored_ids(client, settings) == ["pol-a#0", "pol-c#0"]

    changed = [chunk("pol-a#0", "férias alteradas"), chunk("pol-c#0", "vigilância")]
    assert index_chunks(client, FakeEmbedder(), changed, settings).embedded == 1


def test_interrupted_run_keeps_finished_batches(settings: Settings) -> None:
    class FailingEmbedder(FakeEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.document_calls == 1:
                raise RuntimeError("codespace restarted")
            return super().embed_documents(texts)

    small = settings.model_copy(update={"embeddings_batch_size": 1})
    client = QdrantClient(":memory:")
    chunks = [chunk("pol-a#0", "férias"), chunk("pol-b#0", "reembolso")]
    with pytest.raises(RuntimeError):
        index_chunks(client, FailingEmbedder(), chunks, small)
    assert stored_ids(client, small) == ["pol-a#0"]

    resumed = FakeEmbedder()
    assert index_chunks(client, resumed, chunks, small).embedded == 1


def test_recreate_embeds_everything_again(settings: Settings) -> None:
    client = QdrantClient(":memory:")
    chunks = [chunk("pol-a#0", "férias")]
    index_chunks(client, FakeEmbedder(), chunks, settings)
    assert index_chunks(client, FakeEmbedder(), chunks, settings, recreate=True).embedded == 1
