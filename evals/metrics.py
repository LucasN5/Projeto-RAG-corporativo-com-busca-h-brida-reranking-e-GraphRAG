"""Retrieval metrics at document level and aggregation helpers (pure functions)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.retrieval.base import ScoredChunk


def ranked_doc_ids(chunks: Sequence[ScoredChunk]) -> list[str]:
    """Unique doc_ids in the order their first chunk appears."""
    return list(dict.fromkeys(c.doc_id for c in chunks))


def recall(ranked_docs: Sequence[str], expected: Iterable[str]) -> float:
    expected_set = set(expected)
    if not expected_set:
        raise ValueError("recall is undefined without expected documents")
    return len(expected_set & set(ranked_docs)) / len(expected_set)


def reciprocal_rank(ranked_docs: Sequence[str], expected: Iterable[str]) -> float:
    expected_set = set(expected)
    for rank, doc_id in enumerate(ranked_docs, start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float | None]) -> float | None:
    """Mean of the defined values; None when there are none."""
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None
