"""Neo4j access: write the knowledge graph and read the neighborhood of entities.

Model (every node has `ns`, the graph namespace):
  (:Document {doc_id, doc_type, title})
  (:Entity:Contract|Supplier|Person|Area|Policy|Meeting {key, type, name, aliases})
  (:Document)-[:MENTIONS {about}]->(:Entity)     about: the entity is the document's subject
  (:Entity)-[:APPROVED_BY|SUPPLIED_BY|... {doc_ids}]->(:Entity)
                                                 doc_ids: documents that state the relation

Labels and relationship types cannot be query parameters, so writes run one statement per
type from fixed lists (never from input); reads use type(r). The graph is small (hundreds
of nodes) and rebuilt whole on every write.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from neo4j import Driver, GraphDatabase

from src.config import Settings
from src.ingest.extraction import RELATION_TYPES
from src.ingest.graph import GraphData

# A second label per entity type (fixed set, never user input): Neo4j Browser colors nodes
# by label and queries can match (:Contract) directly.
TYPE_LABELS = {
    "contract": "Contract",
    "supplier": "Supplier",
    "person": "Person",
    "area": "Area",
    "policy": "Policy",
    "meeting": "Meeting",
}

INDEXES = (
    "CREATE INDEX entity_key IF NOT EXISTS FOR (e:Entity) ON (e.ns, e.key)",
    "CREATE INDEX document_id IF NOT EXISTS FOR (d:Document) ON (d.ns, d.doc_id)",
)


ConnectionParams = tuple[str, str | None, str | None, float, float]


def _connect(
    url: str, user: str | None, password: str | None, timeout_s: float, retry_s: float
) -> Driver:
    auth = (user, password) if user is not None and password is not None else None
    return GraphDatabase.driver(
        url, auth=auth, connection_timeout=timeout_s, max_transaction_retry_time=retry_s
    )


def _params(settings: Settings) -> ConnectionParams:
    password = settings.neo4j_password.get_secret_value() if settings.neo4j_password else None
    return (
        settings.neo4j_url,
        settings.neo4j_user,
        password,
        settings.neo4j_connection_timeout_s,
        settings.neo4j_max_retry_time_s,
    )


def make_driver(settings: Settings) -> Driver:
    return _connect(*_params(settings))


_cached_connect = lru_cache(maxsize=2)(_connect)


def get_driver(settings: Settings) -> Driver:
    """One driver (connection pool) per process, for the API and evals."""
    return _cached_connect(*_params(settings))


def _run(driver: Driver, query: str, **params: Any) -> list[dict[str, Any]]:
    records, _summary, _keys = driver.execute_query(query, parameters_=params)
    return [record.data() for record in records]


def delete_namespace(driver: Driver, ns: str) -> None:
    _run(driver, "MATCH (n {ns: $ns}) DETACH DELETE n", ns=ns)


def write_graph(driver: Driver, graph: GraphData, ns: str) -> None:
    """Replace the namespace's graph with `graph`."""
    for index in INDEXES:
        _run(driver, index)
    delete_namespace(driver, ns)
    _run(
        driver,
        "UNWIND $docs AS d CREATE (:Document {ns: $ns, doc_id: d.doc_id, "
        "doc_type: d.doc_type, title: d.title})",
        ns=ns,
        docs=[d.model_dump() for d in graph.documents],
    )
    for entity_type, label in TYPE_LABELS.items():  # labels cannot be query parameters
        _run(
            driver,
            f"UNWIND $entities AS e CREATE (:Entity:{label} {{ns: $ns, key: e.key, "
            "type: e.type, name: e.name, aliases: e.aliases})",
            ns=ns,
            entities=[
                e.model_dump(include={"key", "type", "name", "aliases"})
                for e in graph.entities
                if e.type == entity_type
            ],
        )
    mentions = [
        {"doc_id": doc_id, "key": e.key, "about": doc_id in e.about_in}
        for e in graph.entities
        for doc_id in e.mentioned_in
    ]
    _run(
        driver,
        "UNWIND $mentions AS m "
        "MATCH (d:Document {ns: $ns, doc_id: m.doc_id}), (e:Entity {ns: $ns, key: m.key}) "
        "CREATE (d)-[:MENTIONS {about: m.about}]->(e)",
        ns=ns,
        mentions=mentions,
    )
    for rel_type in RELATION_TYPES:
        _run(
            driver,
            "UNWIND $rels AS r "
            "MATCH (a:Entity {ns: $ns, key: r.source}), (b:Entity {ns: $ns, key: r.target}) "
            f"CREATE (a)-[:{rel_type} {{doc_ids: r.doc_ids}}]->(b)",
            ns=ns,
            rels=[r.model_dump() for r in graph.relations if r.type == rel_type],
        )


@dataclass(frozen=True)
class EntityInfo:
    key: str
    type: str
    name: str
    aliases: tuple[str, ...]


def load_entities(driver: Driver, ns: str) -> list[EntityInfo]:
    rows = _run(
        driver,
        "MATCH (e:Entity {ns: $ns}) RETURN e.key AS key, e.type AS type, e.name AS name, "
        "e.aliases AS aliases ORDER BY key",
        ns=ns,
    )
    return [
        EntityInfo(key=r["key"], type=r["type"], name=r["name"], aliases=tuple(r["aliases"]))
        for r in rows
    ]


@dataclass(frozen=True)
class Edge:
    source: str
    type: str
    target: str
    doc_ids: tuple[str, ...]


@dataclass
class Neighborhood:
    hop1: list[Edge] = field(default_factory=list)  # relations touching a seed
    hop2: list[Edge] = field(default_factory=list)  # relations of non-hub neighbors
    about: dict[str, list[str]] = field(default_factory=dict)  # entity key -> doc_ids

    def neighbors(self, seeds: set[str]) -> set[str]:
        return {k for e in self.hop1 for k in (e.source, e.target)} - seeds


EDGE_RETURN = (
    "a.key AS source, type(r) AS type, b.key AS target, r.doc_ids AS doc_ids "
    "ORDER BY source, type, target"
)


def _edges(rows: list[dict[str, Any]]) -> list[Edge]:
    return [
        Edge(source=r["source"], type=r["type"], target=r["target"], doc_ids=tuple(r["doc_ids"]))
        for r in rows
    ]


def neighborhood(
    driver: Driver, ns: str, seeds: list[str], hub_types: tuple[str, ...]
) -> Neighborhood:
    """Relations of the seeds, relations one hop further (not through hubs), subject docs."""
    hop1 = _edges(
        _run(
            driver,
            "MATCH (s:Entity {ns: $ns})-[r]-(:Entity {ns: $ns}) WHERE s.key IN $seeds "
            f"WITH DISTINCT r, startNode(r) AS a, endNode(r) AS b RETURN {EDGE_RETURN}",
            ns=ns,
            seeds=seeds,
        )
    )
    result = Neighborhood(hop1=hop1)
    neighbors = sorted(result.neighbors(set(seeds)))
    result.hop2 = _edges(
        _run(
            driver,
            "MATCH (n:Entity {ns: $ns})-[r]-(:Entity {ns: $ns}) "
            "WHERE n.key IN $neighbors AND NOT n.type IN $hubs "
            "WITH DISTINCT r, startNode(r) AS a, endNode(r) AS b "
            f"WHERE NOT a.key IN $seeds AND NOT b.key IN $seeds RETURN {EDGE_RETURN}",
            ns=ns,
            neighbors=neighbors,
            hubs=list(hub_types),
            seeds=seeds,
        )
    )
    rows = _run(
        driver,
        "MATCH (d:Document {ns: $ns})-[:MENTIONS {about: true}]->(e:Entity {ns: $ns}) "
        "WHERE e.key IN $keys RETURN e.key AS key, collect(d.doc_id) AS doc_ids",
        ns=ns,
        keys=sorted(set(seeds) | set(neighbors)),
    )
    result.about = {r["key"]: sorted(r["doc_ids"]) for r in rows}
    return result
