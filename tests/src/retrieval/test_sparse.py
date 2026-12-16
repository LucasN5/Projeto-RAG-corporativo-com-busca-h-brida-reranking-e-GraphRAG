import pytest
from qdrant_client import QdrantClient

from src.config import Settings
from src.graph_db import EntityInfo, Neighborhood
from src.ingest.indexing import index_chunks
from src.retrieval import factory
from src.retrieval.factory import RETRIEVERS, build_retriever
from src.retrieval.sparse import SparseRetriever
from tests.src.conftest import FakeEmbedder
from tests.src.ingest.test_indexing import chunk
from tests.src.retrieval.test_graph import FakeGraphStore
from tests.src.retrieval.test_rerank import KeywordCrossEncoder

CHUNKS = [
    chunk("contrato-c04#0", "Vigilância patrimonial dos centros de distribuição"),
    chunk("contrato-c05#0", "Renovação do C04 de vigilância com monitoramento por câmeras"),
    chunk("pol-rh-01#0", "Férias devem ser solicitadas com 45 dias de antecedência"),
]


@pytest.fixture
def client(settings: Settings) -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    index_chunks(qdrant, FakeEmbedder(), CHUNKS, settings)
    return qdrant


def test_sparse_retriever_matches_identifiers(client: QdrantClient, settings: Settings) -> None:
    results = SparseRetriever(client, settings).retrieve("o que diz o C04?", k=3)
    assert {r.doc_id for r in results} == {"contrato-c04", "contrato-c05"}


def test_sparse_retriever_ranks_by_bm25(client: QdrantClient, settings: Settings) -> None:
    results = SparseRetriever(client, settings).retrieve("antecedência das férias", k=3)
    assert results[0].doc_id == "pol-rh-01"
    assert results[0].score > 0


def test_query_without_terms_returns_nothing(client: QdrantClient, settings: Settings) -> None:
    assert SparseRetriever(client, settings).retrieve("de que", k=3) == []


@pytest.mark.parametrize("name", sorted(RETRIEVERS))
def test_factory_builds_every_variant(
    client: QdrantClient, settings: Settings, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(factory, "get_cross_encoder", lambda _settings: KeywordCrossEncoder())
    policy = EntityInfo("policy:POL-RH-01", "policy", "Política de Férias", ("férias",))
    store = FakeGraphStore([policy], Neighborhood(about={policy.key: ["pol-rh-01"]}))
    monkeypatch.setattr(factory, "get_graph_store", lambda _settings: store)
    results = build_retriever(name, client, FakeEmbedder(), settings).retrieve("férias", k=2)
    assert results
    assert len(results) <= 2


def test_factory_rejects_unknown_name(client: QdrantClient, settings: Settings) -> None:
    with pytest.raises(ValueError, match="unknown retriever"):
        build_retriever("nope", client, FakeEmbedder(), settings)
