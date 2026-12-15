from qdrant_client import QdrantClient

from src.config import Settings
from src.ingest.indexing import index_chunks
from src.retrieval.dense import DenseRetriever
from tests.src.conftest import FakeEmbedder
from tests.src.ingest.test_indexing import chunk


def test_dense_retriever_ranks_by_similarity_and_respects_k(settings: Settings) -> None:
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    index_chunks(
        client,
        embedder,
        [
            chunk("contrato-c01#0", "locação de caminhão pesado"),
            chunk("pol-rh-01#0", "férias e mais férias"),
            chunk("pol-rh-03#0", "reembolso médico"),
        ],
        settings,
    )

    results = DenseRetriever(client, embedder, settings).retrieve("prazo das férias", k=2)

    assert len(results) == 2
    assert results[0].doc_id == "pol-rh-01"
    assert results[0].text == "férias e mais férias"
    assert results[0].score >= results[1].score
    assert embedder.query_calls == 1
