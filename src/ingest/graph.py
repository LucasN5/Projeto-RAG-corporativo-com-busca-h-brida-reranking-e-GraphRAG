"""Merge per-document extractions into one knowledge graph.

Canonical keys:
- contract, policy, meeting: their code ("contract:C05", "policy:POL-TI-02", "meeting:M01");
  an entity without a recognizable code is dropped, with its relations;
- supplier, person, area: mentions that share a name or alias are merged (union-find);
  the key is the normalized most common name.

Relations keep the documents that state them (provenance); relations whose endpoints have
the wrong types are dropped.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from pydantic import BaseModel

from src.ingest.documents import Document
from src.ingest.extraction import ExtractedEntity, Extraction
from src.retrieval.bm25 import normalize

CODE_PATTERNS: dict[str, re.Pattern[str]] = {
    "contract": re.compile(r"\bC\s?-?\s?0*(\d{1,2})\b", re.IGNORECASE),
    "meeting": re.compile(r"\bM\s?-?\s?0*(\d{1,2})\b", re.IGNORECASE),
    "policy": re.compile(r"\bPOL-([A-Z]{2,5})-0*(\d{1,2})\b", re.IGNORECASE),
}
CODED_TYPES = frozenset(CODE_PATTERNS)

VALID_RELATIONS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "SUPPLIED_BY": (frozenset({"contract"}), frozenset({"supplier"})),
    "APPROVED_BY": (frozenset({"contract"}), frozenset({"person"})),
    "MANAGED_BY": (frozenset({"contract"}), frozenset({"area"})),
    "REPLACES": (frozenset({"contract"}), frozenset({"contract"})),
    "ATTENDED": (frozenset({"person"}), frozenset({"meeting"})),
    "DISCUSSED": (frozenset({"meeting"}), frozenset({"contract", "policy"})),
    "REFERENCES": (frozenset({"policy"}), frozenset({"policy"})),
    "WORKS_IN": (frozenset({"person"}), frozenset({"area"})),
    "REPORTS_TO": (frozenset({"person"}), frozenset({"person"})),
    "OWNS": (frozenset({"person", "area"}), frozenset({"policy"})),
}

LEGAL_SUFFIXES = frozenset({"ltda", "sa", "eireli", "me", "epp"})
NON_ALNUM = re.compile(r"[^a-z0-9]+")


class GraphEntity(BaseModel):
    key: str
    type: str
    name: str
    aliases: list[str]
    mentioned_in: list[str]
    about_in: list[str]


class GraphRelation(BaseModel):
    source: str
    type: str
    target: str
    doc_ids: list[str]


class GraphDocument(BaseModel):
    doc_id: str
    doc_type: str
    title: str


class GraphData(BaseModel):
    documents: list[GraphDocument]
    entities: list[GraphEntity]
    relations: list[GraphRelation]


def surface(text: str) -> str:
    """Accent-free, lowercase, punctuation collapsed to single spaces."""
    return NON_ALNUM.sub(" ", normalize(text)).strip()


def strip_legal_suffix(form: str) -> str:
    """ "segurança alfa vigilancia ltda" -> "segurança alfa vigilancia" ("S.A." became "s a")."""
    words = form.split()
    while len(words) > 1:
        if words[-2:] == ["s", "a"] and len(words) > 2:
            words = words[:-2]
        elif words[-1] in LEGAL_SUFFIXES:
            words = words[:-1]
        else:
            break
    return " ".join(words)


def code_of(entity: ExtractedEntity) -> str | None:
    pattern = CODE_PATTERNS[entity.type]
    for text in (entity.code, entity.name, *entity.aliases):
        match = pattern.search(text)
        if match:
            if entity.type == "policy":
                return f"POL-{match.group(1).upper()}-{int(match.group(2)):02d}"
            prefix = "C" if entity.type == "contract" else "M"
            return f"{prefix}{int(match.group(1)):02d}"
    return None


def display_name(entity: ExtractedEntity) -> str:
    """The name as written, minus a role appended to a person ("Ana Lima, Gerente")."""
    name = entity.name.split(",")[0] if entity.type == "person" else entity.name
    return name.strip()


def name_form(entity_type: str, text: str) -> str | None:
    """Normalized form used to merge mentions, or None if too weak to identify the entity."""
    form = surface(text)
    if entity_type == "supplier":
        form = strip_legal_suffix(form)
        return form if len(form) >= 3 else None
    if entity_type == "person":
        form = surface(text.split(",")[0])  # "Ricardo Tavares, Gerente de ..." -> the name
        return form if len(form.split()) >= 2 else None  # "Carlos" alone is ambiguous
    return form if len(form) >= 2 else None


def most_common_name(counter: Counter[str]) -> str:
    """Most frequent; ties go to the longest (fuller) name."""
    return max(counter.items(), key=lambda kv: (kv[1], len(kv[0]), kv[0]))[0]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


Mention = tuple[str, ExtractedEntity]  # (doc_id, entity)


def _node(doc_id: str, local_id: str) -> str:
    return f"doc:{doc_id}#{local_id}"


def _uncoded_keys(mentions: list[Mention]) -> dict[tuple[str, str], str]:
    """(doc_id, local id) -> canonical key, for one uncoded entity type.

    Mentions merge when their names match, or when an alias of one is the name of another
    ("NuvemCerta" -> "NuvemCerta Tecnologia Ltda."). Two equal aliases never merge: the model
    may call several suppliers "CONTRATADA".
    """
    names = {f for _, e in mentions if (f := name_form(e.type, e.name)) is not None}
    uf = _UnionFind()
    for doc_id, entity in mentions:
        node = _node(doc_id, entity.id)
        uf.union(node, f"name:{name_form(entity.type, entity.name) or surface(entity.name)}")
        for alias in entity.aliases:
            form = name_form(entity.type, alias)
            if form is not None and form in names:
                uf.union(node, f"name:{form}")
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for doc_id, entity in mentions:
        counts[uf.find(_node(doc_id, entity.id))][display_name(entity)] += 1
    canonical = {root: most_common_name(counter) for root, counter in counts.items()}
    keys: dict[tuple[str, str], str] = {}
    for doc_id, entity in mentions:
        name = canonical[uf.find(_node(doc_id, entity.id))]
        keys[(doc_id, entity.id)] = f"{entity.type}:{surface(name)}"
    return keys


def resolve_keys(extractions: Mapping[str, Extraction]) -> dict[tuple[str, str], str]:
    """Canonical key for every (doc_id, local entity id) that survives validation."""
    keys: dict[tuple[str, str], str] = {}
    uncoded: dict[str, list[Mention]] = defaultdict(list)
    for doc_id, extraction in extractions.items():
        for entity in extraction.entities:
            if entity.type in CODED_TYPES:
                code = code_of(entity)
                if code is not None:
                    keys[(doc_id, entity.id)] = f"{entity.type}:{code}"
            else:
                uncoded[entity.type].append((doc_id, entity))
    for mentions in uncoded.values():
        keys.update(_uncoded_keys(mentions))
    return keys


def build_graph(docs: Iterable[Document], extractions: Mapping[str, Extraction]) -> GraphData:
    keys = resolve_keys(extractions)
    types: dict[str, str] = {}
    names: dict[str, Counter[str]] = defaultdict(Counter)
    aliases: dict[str, set[str]] = defaultdict(set)
    mentioned: dict[str, set[str]] = defaultdict(set)
    about: dict[str, set[str]] = defaultdict(set)
    relations: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for doc_id, extraction in extractions.items():
        local: dict[str, str] = {}
        for entity in extraction.entities:
            key = keys.get((doc_id, entity.id))
            if key is None:
                continue
            local[entity.id] = key
            types[key] = entity.type
            names[key][display_name(entity)] += 1
            aliases[key].update(a.strip() for a in (entity.name, entity.code, *entity.aliases))
            mentioned[key].add(doc_id)
        for local_id in extraction.main_entities:
            if local_id in local:
                about[local[local_id]].add(doc_id)
        for rel in extraction.relations:
            source, target = local.get(rel.source), local.get(rel.target)
            if source is None or target is None or source == target:
                continue
            source_types, target_types = VALID_RELATIONS[rel.type]
            if types[source] in source_types and types[target] in target_types:
                relations[(source, rel.type, target)].add(doc_id)

    entities = [
        GraphEntity(
            key=key,
            type=types[key],
            name=most_common_name(names[key]),
            aliases=sorted(a for a in aliases[key] if a),
            mentioned_in=sorted(mentioned[key]),
            about_in=sorted(about[key]),
        )
        for key in sorted(types)
    ]
    return GraphData(
        documents=[
            GraphDocument(doc_id=d.doc_id, doc_type=d.doc_type, title=d.title)
            for d in sorted(docs, key=lambda d: d.doc_id)
        ],
        entities=entities,
        relations=[
            GraphRelation(source=s, type=t, target=o, doc_ids=sorted(doc_ids))
            for (s, t, o), doc_ids in sorted(relations.items())
        ],
    )
