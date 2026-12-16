import pytest
from neo4j.exceptions import ServiceUnavailable
from qdrant_client import QdrantClient

from src.config import Settings
from src.graph_db import Edge, EntityInfo, Neighborhood
from src.ingest.indexing import index_chunks
from src.retrieval.graph import (
    EntityLinker,
    GraphRetriever,
    cued_relations,
    pick_chunks,
    score_documents,
)
from tests.src.conftest import FakeEmbedder
from tests.src.ingest.test_indexing import chunk
from tests.src.retrieval.test_rerank import chunk as scored_chunk

CARLOS = EntityInfo("person:carlos eduardo lima", "person", "Carlos Eduardo Lima", ("Carlos",))
C01 = EntityInfo("contract:C01", "contract", "Contrato C01", ("C01", "locação de caminhões"))
NUVEM = EntityInfo(
    "supplier:nuvemcerta tecnologia", "supplier", "NuvemCerta Tecnologia Ltda.", ("NuvemCerta",)
)
TI = EntityInfo("area:tecnologia da informacao", "area", "Tecnologia da Informação", ("TI",))


class FakeGraphStore:
    def __init__(self, entities: list[EntityInfo], nb: Neighborhood) -> None:
        self._entities = entities
        self._nb = nb
        self.seeds: list[list[str]] = []

    def entities(self) -> list[EntityInfo]:
        return self._entities

    def neighborhood(self, seeds: list[str]) -> Neighborhood:
        self.seeds.append(seeds)
        return self._nb


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Quais contratos aprovados por Carlos Eduardo Lima vencem?", [CARLOS.key]),
        ("Quanto vale o c01?", [C01.key]),
        ("Contratos com a nuvemcerta", [NUVEM.key]),
        ("contratos da área de TI", [TI.key]),
        ("O que o Carlos aprovou?", []),  # first name alone is ambiguous
        ("Política de titularidade", []),  # "ti" only as a whole word
    ],
)
def test_entity_linking(query: str, expected: list[str]) -> None:
    assert EntityLinker([CARLOS, C01, NUVEM, TI]).link(query) == expected


def test_relation_documents_rank_above_neighbor_subjects() -> None:
    nb = Neighborhood(
        hop1=[Edge(C01.key, "APPROVED_BY", CARLOS.key, ("contrato-c01",))],
        hop2=[Edge(C01.key, "SUPPLIED_BY", "supplier:translog", ("manual-contrato-c01",))],
        about={C01.key: ["contrato-c01", "comunicado-contrato-c01"]},
    )
    scores = score_documents(nb, [CARLOS.key], set(), Settings())
    assert scores["contrato-c01"] > scores["comunicado-contrato-c01"]
    assert scores["comunicado-contrato-c01"] > scores["manual-contrato-c01"]


def test_cued_relation_outranks_other_relations_of_the_seed() -> None:
    settings = Settings()
    nb = Neighborhood(
        hop1=[
            Edge(CARLOS.key, "ATTENDED", "meeting:M01", ("ata-m01",)),
            Edge(CARLOS.key, "ATTENDED", "meeting:M02", ("ata-m02",)),
            Edge(C01.key, "APPROVED_BY", CARLOS.key, ("contrato-c01",)),
        ]
    )
    query = "Quais contratos aprovados por Carlos Eduardo Lima?"
    assert cued_relations(query, settings) == {"APPROVED_BY"}
    scores = score_documents(nb, [CARLOS.key], cued_relations(query, settings), settings)
    assert max(scores, key=lambda d: scores[d]) == "contrato-c01"


def test_hub_seed_spreads_thin() -> None:
    policy = "policy:POL-RH-02"
    hub = [
        Edge(f"contract:C{i:02d}", "MANAGED_BY", TI.key, (f"contrato-c{i:02d}",)) for i in range(10)
    ]
    nb = Neighborhood(hop1=[*hub, Edge(policy, "REFERENCES", "policy:POL-TI-02", ("pol-rh-02",))])
    scores = score_documents(nb, [TI.key, policy], set(), Settings())
    assert max(scores, key=lambda d: scores[d]) == "pol-rh-02"


def test_pick_chunks_prefers_chunks_naming_entities() -> None:
    chunks = [
        scored_chunk("contrato-c01#0", "Partes do contrato."),
        scored_chunk("contrato-c01#1", "Aprovador: Carlos Eduardo Lima."),
        scored_chunk("contrato-c01#2", "Foro de Campinas."),
    ]
    picked = pick_chunks(chunks, {"carlos eduardo lima"}, {"campinas", "partes"}, limit=2)
    assert [c.chunk_id for c in picked] == ["contrato-c01#1", "contrato-c01#0"]
    assert [c.chunk_id for c in pick_chunks(chunks, {"ninguem"}, set(), 1)] == ["contrato-c01#0"]


@pytest.fixture
def client(settings: Settings) -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    chunks = [
        chunk("contrato-c01#0", "Contrato C01. Locação de caminhões."),
        chunk("contrato-c01#1", "Aprovador: Carlos Eduardo Lima, Diretor Financeiro."),
        chunk("ata-m02#0", "Participantes: Carlos Eduardo Lima."),
        chunk("pol-rh-01#0", "Férias com 45 dias de antecedência."),
    ]
    index_chunks(qdrant, FakeEmbedder(), chunks, settings)
    return qdrant


def test_graph_retriever_follows_relations_to_chunks(
    client: QdrantClient, settings: Settings
) -> None:
    nb = Neighborhood(
        hop1=[
            Edge(C01.key, "APPROVED_BY", CARLOS.key, ("contrato-c01",)),
            Edge(CARLOS.key, "ATTENDED", "meeting:M02", ("ata-m02",)),
        ],
        about={C01.key: ["contrato-c01"]},
    )
    store = FakeGraphStore([CARLOS, C01], nb)
    results = GraphRetriever(store, client, settings).retrieve(
        "O que Carlos Eduardo Lima aprovou?", k=5
    )

    assert store.seeds == [[CARLOS.key]]
    assert [r.chunk_id for r in results] == ["contrato-c01#1", "contrato-c01#0", "ata-m02#0"]
    assert results[0].score == 1.0


def test_no_linked_entity_skips_the_graph(client: QdrantClient, settings: Settings) -> None:
    store = FakeGraphStore([CARLOS], Neighborhood())
    assert GraphRetriever(store, client, settings).retrieve("Quem é o CEO?", k=5) == []
    assert store.seeds == []


def test_forms_shared_by_several_entities_are_not_linked() -> None:
    alfa = EntityInfo("supplier:seguranca alfa", "supplier", "Segurança Alfa", ("CONTRATADA",))
    linker = EntityLinker(
        [alfa, NUVEM, EntityInfo("supplier:saudevida", "supplier", "SaúdeVida", ("CONTRATADA",))]
    )
    assert linker.link("Quem é a contratada?") == []
    assert linker.link("Contrato com a Segurança Alfa") == [alfa.key]
    assert "contratada" not in linker.entity_forms[alfa.key]


class DownGraphStore(FakeGraphStore):
    def entities(self) -> list[EntityInfo]:
        raise ServiceUnavailable("Neo4j is down")


def test_unavailable_neo4j_returns_nothing(client: QdrantClient, settings: Settings) -> None:
    store = DownGraphStore([], Neighborhood())
    assert GraphRetriever(store, client, settings).retrieve("Carlos Eduardo Lima", k=5) == []
