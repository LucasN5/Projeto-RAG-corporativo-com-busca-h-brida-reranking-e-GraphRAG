"""Quality of the extracted knowledge graph against data/world.json (the ground truth).

    uv run python -m evals.graph_quality

Rebuilds the graph from the extraction cache (no API call, no Neo4j) and reports, per type:
- entities: recall (world entities found) and precision (graph entities that exist in the
  world; the rest are extras, such as entities outside the world or split duplicates);
- relations: recall and precision over the relation types the world records. REPLACES and
  REFERENCES are not in the world and are left out.
Writes evals/results/<stamp>_graph_quality.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from typing import Any

from scripts.world_schema import World, load_world
from src.config import Settings, get_settings
from src.ingest.documents import load_documents
from src.ingest.extraction import load_cache
from src.ingest.graph import GraphData, build_graph, name_form

CHECKED_RELATIONS = (
    "SUPPLIED_BY",
    "APPROVED_BY",
    "MANAGED_BY",
    "ATTENDED",
    "DISCUSSED",
    "WORKS_IN",
    "REPORTS_TO",
    "OWNS",
)

Triple = tuple[str, str, str]


def world_entities(world: World) -> dict[str, dict[str, set[str]]]:
    """type -> world id -> forms that identify it (codes or normalized names)."""
    forms: dict[str, dict[str, set[str]]] = defaultdict(dict)
    for c in world.contracts:
        forms["contract"][c.id] = {c.id}
    for p in world.policies:
        forms["policy"][p.id] = {p.id}
    for m in world.meetings:
        forms["meeting"][m.id] = {m.id}
    for kind, items in (("supplier", world.suppliers), ("person", world.people)):
        for item in items:
            forms[kind][item.id] = {name_form(kind, item.name) or ""}
    for a in world.areas:
        forms["area"][a.id] = {name_form("area", a.name) or "", name_form("area", a.id) or ""}
    return forms


def match_entities(graph: GraphData, world: World) -> dict[str, str]:
    """Graph key -> world id, by code or by name/alias forms."""
    forms = world_entities(world)
    matches: dict[str, str] = {}
    for entity in graph.entities:
        if entity.type in {"contract", "policy", "meeting"}:
            code = entity.key.split(":", 1)[1]
            if code in forms[entity.type]:
                matches[entity.key] = code
            continue
        candidates = {name_form(entity.type, t) for t in (entity.name, *entity.aliases)}
        for world_id, world_forms in forms[entity.type].items():
            if candidates & world_forms:
                matches[entity.key] = world_id
                break
    return matches


def world_relations(world: World) -> set[Triple]:
    triples: set[Triple] = set()
    for c in world.contracts:
        triples |= {
            (c.id, "SUPPLIED_BY", c.supplier_id),
            (c.id, "APPROVED_BY", c.approver_id),
            (c.id, "MANAGED_BY", c.area_id),
        }
    for m in world.meetings:
        triples |= {(p, "ATTENDED", m.id) for p in m.participant_ids}
        triples |= {(m.id, "DISCUSSED", x) for x in [*m.contract_ids, *m.policy_ids]}
    for p in world.people:
        triples.add((p.id, "WORKS_IN", p.area_id))
        if p.manager_id:
            triples.add((p.id, "REPORTS_TO", p.manager_id))
    for pol in world.policies:
        triples |= {(pol.owner_id, "OWNS", pol.id), (pol.area_id, "OWNS", pol.id)}
    return triples


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(graph: GraphData, world: World) -> dict[str, Any]:
    matches = match_entities(graph, world)
    forms = world_entities(world)
    entities: dict[str, Any] = {}
    for kind, ids in sorted(forms.items()):
        found = {matches[e.key] for e in graph.entities if e.type == kind and e.key in matches}
        in_graph = [e for e in graph.entities if e.type == kind]
        extras = sorted(e.name for e in in_graph if e.key not in matches)
        entities[kind] = {
            "world": len(ids),
            "graph": len(in_graph),
            "recall": ratio(len(found & set(ids)), len(ids)),
            "precision": ratio(len(in_graph) - len(extras), len(in_graph)),
            "missing": sorted(set(ids) - found),
            "extras": extras,
        }
    truth = world_relations(world)
    predicted = {
        (matches.get(r.source, r.source), r.type, matches.get(r.target, r.target))
        for r in graph.relations
        if r.type in CHECKED_RELATIONS
    }
    relations: dict[str, Any] = {}
    for kind in CHECKED_RELATIONS:
        t = {x for x in truth if x[1] == kind}
        p = {x for x in predicted if x[1] == kind}
        relations[kind] = {
            "world": len(t),
            "graph": len(p),
            "recall": ratio(len(t & p), len(t)),
            "precision": ratio(len(t & p), len(p)),
            "missing": sorted(" ".join(x) for x in t - p),
            "wrong": sorted(" ".join(x) for x in p - t),
        }
    all_t = {x for x in truth if x[1] in CHECKED_RELATIONS}
    return {
        "entities": entities,
        "relations": relations,
        "summary": {
            "entity_recall": ratio(len(set(matches.values())), sum(len(v) for v in forms.values())),
            "entity_precision": ratio(len(matches), len(graph.entities)),
            "relation_recall": ratio(len(all_t & predicted), len(all_t)),
            "relation_precision": ratio(len(all_t & predicted), len(predicted)),
        },
    }


def format_report(report: dict[str, Any]) -> str:
    lines = ["entities:"]
    for kind, r in report["entities"].items():
        lines.append(
            f"  {kind:9} recall {r['recall']:.2f} precision {r['precision']:.2f} "
            f"(world {r['world']}, graph {r['graph']})"
        )
    lines.append("relations:")
    for kind, r in report["relations"].items():
        lines.append(
            f"  {kind:12} recall {r['recall']:.2f} precision {r['precision'] or 0:.2f} "
            f"(world {r['world']}, graph {r['graph']})"
        )
    lines.append(" | ".join(f"{k}: {v:.3f}" for k, v in report["summary"].items()))
    return "\n".join(lines)


def main(settings: Settings | None = None) -> int:
    s = settings or get_settings()
    world = load_world()
    docs = load_documents(s.raw_docs_dir)
    cache = load_cache(s.extraction_cache_path)
    missing = [d.doc_id for d in docs if d.doc_id not in cache]
    if missing:
        print(f"{len(missing)} documents not extracted yet; run src.ingest.build_graph first")
        return 1
    graph = build_graph(docs, {d.doc_id: cache[d.doc_id].extraction for d in docs})
    report = evaluate(graph, world)
    print(format_report(report))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = s.eval_results_dir / f"{stamp}_graph_quality.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
