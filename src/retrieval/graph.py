"""Graph retrieval: entities named in the query, their neighborhood in Neo4j, then chunks.

1. Entity linking without an LLM: the query is matched against every entity's name, code
   and aliases (accent-free, whole words). No entity found means no results.
2. Documents are scored by how they connect to those seeds:
   - documents that state a relation of a seed (provenance), graph_hop1_weight each;
   - documents whose subject is a seed or a neighbor, graph_neighbor_weight;
   - documents that state a relation one hop further, graph_hop2_weight (hubs skipped).
   "Contracts approved by Carlos" reaches each contract document through APPROVED_BY,
   though the query shares no words with the contracts.
3. From each document, the chunks that name the most seeds or neighbors.

Meant as one more list in the RRF fusion before the reranker, not as a retriever alone.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Protocol

from neo4j import Driver
from neo4j.exceptions import DriverError, Neo4jError
from qdrant_client import QdrantClient, models

from src.config import Settings, get_settings
from src.graph_db import Edge, EntityInfo, Neighborhood, load_entities, neighborhood
from src.ingest.graph import strip_legal_suffix, surface
from src.retrieval.base import ScoredChunk
from src.retrieval.dense import to_scored_chunk

logger = logging.getLogger(__name__)


class GraphStore(Protocol):
    def entities(self) -> list[EntityInfo]: ...

    def neighborhood(self, seeds: list[str]) -> Neighborhood: ...


class Neo4jGraphStore:
    def __init__(self, driver: Driver, settings: Settings) -> None:
        self._driver = driver
        self._settings = settings

    def entities(self) -> list[EntityInfo]:
        return load_entities(self._driver, self._settings.graph_namespace)

    def neighborhood(self, seeds: list[str]) -> Neighborhood:
        s = self._settings
        return neighborhood(self._driver, s.graph_namespace, seeds, s.graph_hub_types)


def link_forms(entity: EntityInfo) -> set[str]:
    """Normalized forms that identify the entity in a query."""
    forms = {surface(t) for t in (entity.name, *entity.aliases)}
    if entity.type == "supplier":
        forms |= {strip_legal_suffix(f) for f in forms}
    if entity.type == "person":
        return {f for f in forms if len(f.split()) >= 2}
    return {f for f in forms if len(f) >= 2}


class EntityLinker:
    """Forms shared by several entities ("Comitê de Compras", "CONTRATADA") are dropped."""

    def __init__(self, entities: Iterable[EntityInfo]) -> None:
        owners: dict[str, set[str]] = defaultdict(set)
        all_forms = {entity.key: link_forms(entity) for entity in entities}
        for key, forms in all_forms.items():
            for form in forms:
                owners[form].add(key)
        self.forms = {form: keys for form, keys in owners.items() if len(keys) == 1}
        self.entity_forms = {
            key: {f for f in forms if f in self.forms} for key, forms in all_forms.items()
        }

    def link(self, text: str) -> list[str]:
        padded = f" {surface(text)} "
        found = {key for form, keys in self.forms.items() if f" {form} " in padded for key in keys}
        return sorted(found)


def cued_relations(query: str, settings: Settings) -> set[str]:
    words = surface(query).split()
    return {
        rel
        for rel, cues in settings.graph_relation_cues.items()
        if any(w.startswith(cue) for w in words for cue in cues)
    }


def _degrees(edges: list[Edge]) -> Counter[str]:
    return Counter(key for e in edges for key in (e.source, e.target))


def score_documents(
    nb: Neighborhood, seeds: list[str], cued: set[str], settings: Settings
) -> dict[str, float]:
    """Spreading activation from the seeds, normalized by degree.

    Each seed spreads weight 1 over its relations (a hub with 40 relations gives each little;
    a policy with 3 gives each a lot); cued relation types count graph_cue_boost times.
    A document scores its best relation evidence (max, not sum: minutes that list a dozen
    relations are not a dozen times more useful), plus a bonus when its subject is a seed or
    a neighbor, weighted by the activation that reached that entity.
    """
    s = settings
    seed_set = set(seeds)

    def boost(edge: Edge) -> float:
        return s.graph_cue_boost if edge.type in cued else 1.0

    evidence: dict[str, float] = defaultdict(float)
    subject: dict[str, float] = defaultdict(float)
    activation: dict[str, float] = defaultdict(float, dict.fromkeys(seeds, 1.0))
    degree1 = _degrees(nb.hop1)
    for edge in nb.hop1:
        seed = edge.source if edge.source in seed_set else edge.target
        neighbor = edge.target if seed == edge.source else edge.source
        weight = boost(edge) / degree1[seed]
        for doc_id in edge.doc_ids:
            evidence[doc_id] = max(evidence[doc_id], s.graph_hop1_weight * weight)
        if neighbor not in seed_set:
            activation[neighbor] = max(activation[neighbor], weight)
    for key, doc_ids in nb.about.items():
        for doc_id in doc_ids:
            subject[doc_id] = max(subject[doc_id], s.graph_neighbor_weight * activation[key])
    degree2 = _degrees(nb.hop2)
    for edge in nb.hop2:
        source = max((edge.source, edge.target), key=lambda k: activation.get(k, 0.0))
        weight = activation.get(source, 0.0) * boost(edge) / degree2[source]
        for doc_id in edge.doc_ids:
            evidence[doc_id] = max(evidence[doc_id], s.graph_hop2_weight * weight)
    scores = {d: evidence.get(d, 0.0) + subject.get(d, 0.0) for d in {*evidence, *subject}}
    return {doc_id: score for doc_id, score in scores.items() if score > 0}


def chunk_index(chunk: ScoredChunk) -> int:
    _, _, index = chunk.chunk_id.rpartition("#")
    return int(index) if index.isdigit() else 0


def pick_chunks(
    chunks: list[ScoredChunk], seed_forms: set[str], neighbor_forms: set[str], limit: int
) -> list[ScoredChunk]:
    """Chunks naming the query's entities first, then their neighbors; else the first chunk."""

    def hits(chunk: ScoredChunk) -> tuple[int, int]:
        padded = f" {surface(f'{chunk.title} {chunk.section} {chunk.text}')} "
        return (
            sum(f" {f} " in padded for f in seed_forms),
            sum(f" {f} " in padded for f in neighbor_forms),
        )

    scored = [(hits(c), c) for c in chunks]
    ranked = sorted(scored, key=lambda pair: (-pair[0][0], -pair[0][1], chunk_index(pair[1])))
    named = [c for h, c in ranked if sum(h) > 0]
    return (named or [c for _, c in ranked])[:limit]


class GraphRetriever:
    def __init__(
        self, store: GraphStore, client: QdrantClient, settings: Settings | None = None
    ) -> None:
        self._store = store
        self._client = client
        self._settings = settings or get_settings()
        self._linker: EntityLinker | None = None

    @property
    def linker(self) -> EntityLinker:
        if self._linker is None:  # loaded once: the graph changes only on re-ingestion
            self._linker = EntityLinker(self._store.entities())
        return self._linker

    def _forms(self, keys: Iterable[str]) -> set[str]:
        return set().union(*(self.linker.entity_forms.get(k, set()) for k in keys))

    def _chunks_of(self, doc_ids: list[str]) -> dict[str, list[ScoredChunk]]:
        points, _ = self._client.scroll(
            self._settings.qdrant_collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))]
            ),
            limit=10_000,
            with_payload=True,
            with_vectors=False,
        )
        by_doc: dict[str, list[ScoredChunk]] = defaultdict(list)
        for p in points:
            chunk = to_scored_chunk(p.payload or {}, 0.0)
            by_doc[chunk.doc_id].append(chunk)
        return by_doc

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """Empty when Neo4j is unavailable: in a fusion, the other retrievers still answer."""
        try:
            return self._retrieve(query, k)
        except (Neo4jError, DriverError, OSError) as exc:
            self._linker = None  # reload entities once Neo4j is back
            logger.warning("graph retrieval skipped, Neo4j unavailable: %s", exc)
            return []

    def _retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        s = self._settings
        seeds = self.linker.link(query)
        if not seeds:
            return []
        nb = self._store.neighborhood(seeds)
        scores = score_documents(nb, seeds, cued_relations(query, s), s)
        if not scores:
            return []
        docs = sorted(scores, key=lambda d: (-scores[d], d))[: s.graph_candidates]
        seed_forms = self._forms(seeds)
        neighbor_forms = self._forms(nb.neighbors(set(seeds))) - seed_forms
        chunks_by_doc = self._chunks_of(docs)
        best = scores[docs[0]]
        results: list[ScoredChunk] = []
        for doc_id in docs:
            doc_chunks = chunks_by_doc.get(doc_id, [])
            for chunk in pick_chunks(
                doc_chunks, seed_forms, neighbor_forms, s.graph_chunks_per_doc
            ):
                results.append(chunk.model_copy(update={"score": scores[doc_id] / best}))
        return results[:k]
