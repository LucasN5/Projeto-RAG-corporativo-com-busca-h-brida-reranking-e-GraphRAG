"""Build the knowledge graph: LLM extraction (cached) -> merge -> Neo4j.

    uv run python -m src.ingest.build_graph data/raw

Only documents that are new or changed since the last run call the LLM; the rest come from
the extraction cache. The Neo4j graph is replaced as a whole (it is small).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from src.config import Settings, get_settings
from src.costs import BudgetedMessages, CostTracker, make_anthropic_client
from src.graph_db import make_driver, write_graph
from src.ingest.documents import Document, load_documents
from src.ingest.extraction import extract_all, extract_document
from src.ingest.graph import GraphData, build_graph


def _counts(types: list[str]) -> str:
    return ", ".join(f"{t} {n}" for t, n in sorted(Counter(types).items()))


def graph_stats(graph: GraphData) -> str:
    entities = _counts([e.type for e in graph.entities])
    relations = _counts([r.type for r in graph.relations])
    return (
        f"{len(graph.entities)} entities ({entities})\n"
        f"{len(graph.relations)} relations ({relations})"
    )


def run(docs: list[Document], settings: Settings, tracker: CostTracker) -> GraphData:
    messages = BudgetedMessages(make_anthropic_client(settings), tracker)
    extractions, computed = extract_all(
        docs,
        lambda doc: extract_document(doc, messages, settings),
        settings,
        progress=lambda msg: print(msg, flush=True),
    )
    print(f"{len(docs)} documents: {computed} extracted now, {len(docs) - computed} from cache")
    graph = build_graph(docs, extractions)
    with make_driver(settings) as driver:
        write_graph(driver, graph, settings.graph_namespace)
    return graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=None)
    args = parser.parse_args(argv)
    settings = get_settings()
    docs = load_documents(args.directory or settings.raw_docs_dir)
    tracker = CostTracker("build_graph", settings)
    try:
        graph = run(docs, settings, tracker)
    finally:
        print(tracker.report())
    print(graph_stats(graph))
    return 0


if __name__ == "__main__":
    sys.exit(main())
