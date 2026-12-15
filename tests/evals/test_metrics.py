import pytest

from evals.metrics import mean, ranked_doc_ids, recall, reciprocal_rank
from src.retrieval.base import ScoredChunk


def chunk(doc_id: str, position: int = 0) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"{doc_id}#{position}", doc_id=doc_id, title="", section="", text="", score=0.5
    )


def test_ranked_doc_ids_dedupes_in_first_seen_order() -> None:
    chunks = [chunk("a"), chunk("b"), chunk("a", 1), chunk("c")]
    assert ranked_doc_ids(chunks) == ["a", "b", "c"]


def test_recall_counts_expected_docs_found() -> None:
    assert recall(["a", "b"], ["a", "c"]) == 0.5
    assert recall(["a", "c"], ["a", "c"]) == 1.0


def test_recall_without_expected_docs_is_undefined() -> None:
    with pytest.raises(ValueError):
        recall(["a"], [])


def test_reciprocal_rank_uses_first_relevant_doc() -> None:
    assert reciprocal_rank(["x", "b", "a"], ["a", "b"]) == 0.5
    assert reciprocal_rank(["x"], ["a"]) == 0.0


def test_mean_ignores_undefined_values() -> None:
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None
