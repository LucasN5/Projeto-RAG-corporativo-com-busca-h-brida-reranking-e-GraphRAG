"""Integration tests against the docker compose Neo4j, in a throwaway namespace.

Skipped when Neo4j is not running (e.g. `docker compose up -d` not done).
"""

import uuid
from collections.abc import Iterator

import pytest
from neo4j import Driver
from neo4j.exceptions import ServiceUnavailable

from src.config import Settings
from src.graph_db import (
    TYPE_LABELS,
    _run,
    delete_namespace,
    load_entities,
    make_driver,
    neighborhood,
    write_graph,
)
from src.ingest.extraction import ENTITY_TYPES
from src.ingest.graph import build_graph
from tests.src.ingest.test_extraction import document
from tests.src.ingest.test_graph import entity, extraction


@pytest.fixture
def driver() -> Iterator[Driver]:
    d = make_driver(Settings())
    try:
        d.verify_connectivity()
    except (ServiceUnavailable, OSError):
        d.close()
        pytest.skip("Neo4j is not running")
    yield d
    d.close()


@pytest.fixture
def ns(driver: Driver) -> Iterator[str]:
    name = f"test-{uuid.uuid4().hex[:8]}"
    yield name
    delete_namespace(driver, name)


GRAPH = build_graph(
    [document("ata-m01"), document("contrato-c01"), document("contrato-c06")],
    {
        "ata-m01": extraction(
            [
                entity("m", "meeting", "Reunião M01", "M01"),
                entity("h", "person", "Helena Vasconcelos"),
                entity("c", "person", "Carlos Eduardo Lima"),
                entity("a", "area", "Compras"),
            ],
            [("h", "ATTENDED", "m"), ("c", "ATTENDED", "m"), ("c", "WORKS_IN", "a")],
            ["m"],
        ),
        "contrato-c01": extraction(
            [
                entity("k", "contract", "Contrato C01", "C01"),
                entity("c", "person", "Carlos Eduardo Lima"),
                entity("a", "area", "Compras"),
            ],
            [("k", "APPROVED_BY", "c"), ("k", "MANAGED_BY", "a")],
            ["k"],
        ),
        "contrato-c06": extraction(
            [entity("k", "contract", "Contrato C06", "C06"), entity("a", "area", "Compras")],
            [("k", "MANAGED_BY", "a")],
            ["k"],
        ),
    },
)


def test_write_and_read_entities(driver: Driver, ns: str) -> None:
    write_graph(driver, GRAPH, ns)
    keys = [e.key for e in load_entities(driver, ns)]
    assert keys == sorted(e.key for e in GRAPH.entities)

    labels = _run(
        driver,
        "MATCH (e:Entity {ns: $ns, key: 'contract:C01'}) RETURN labels(e) AS labels",
        ns=ns,
    )
    assert sorted(labels[0]["labels"]) == ["Contract", "Entity"]
    types = _run(driver, "MATCH (:Entity {ns: $ns})-[r]->() RETURN DISTINCT type(r) AS t", ns=ns)
    assert {row["t"] for row in types} == {"APPROVED_BY", "ATTENDED", "MANAGED_BY", "WORKS_IN"}

    write_graph(driver, GRAPH, ns)  # rewrite replaces, never duplicates
    assert len(load_entities(driver, ns)) == len(GRAPH.entities)


def test_neighborhood_follows_relations_but_not_through_hubs(driver: Driver, ns: str) -> None:
    write_graph(driver, GRAPH, ns)
    helena = "person:helena vasconcelos"

    nb = neighborhood(driver, ns, [helena], hub_types=("area",))

    assert [(e.source, e.type, e.target, e.doc_ids) for e in nb.hop1] == [
        (helena, "ATTENDED", "meeting:M01", ("ata-m01",))
    ]
    # M01 -> Carlos (hop 2); Carlos -> C01 would be hop 3; C06 only via the Compras hub
    hop2 = {(e.source, e.type, e.target) for e in nb.hop2}
    assert hop2 == {("person:carlos eduardo lima", "ATTENDED", "meeting:M01")}
    assert nb.about == {"meeting:M01": ["ata-m01"]}


def test_hub_is_expanded_when_it_is_a_seed(driver: Driver, ns: str) -> None:
    write_graph(driver, GRAPH, ns)
    nb = neighborhood(driver, ns, ["area:compras"], hub_types=("area",))
    assert {e.source for e in nb.hop1 if e.type == "MANAGED_BY"} == {
        "contract:C01",
        "contract:C06",
    }


def test_every_entity_type_has_a_label() -> None:
    assert set(TYPE_LABELS) == set(ENTITY_TYPES)
