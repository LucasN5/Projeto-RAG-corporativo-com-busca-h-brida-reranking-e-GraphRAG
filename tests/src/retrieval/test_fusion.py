import pytest

from src.config import Settings
from src.retrieval.base import ScoredChunk
from src.retrieval.fusion import HybridRetriever, reciprocal_rank_fusion


def chunk(chunk_id: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], title="", section="", text="", score=score
    )


def test_rrf_rewards_chunks_ranked_high_in_several_lists() -> None:
    dense = [chunk("a#0", 0.9), chunk("b#0", 0.8), chunk("c#0", 0.7)]
    sparse = [chunk("b#0", 12.0), chunk("d#0", 9.0)]
    fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60)
    assert [c.chunk_id for c in fused] == ["b#0", "a#0", "d#0", "c#0"]
    assert fused[0].score == pytest.approx((1 / 62 + 1 / 61) / (2 / 61))


def test_rrf_score_is_one_when_first_everywhere() -> None:
    fused = reciprocal_rank_fusion([[chunk("a#0")], [chunk("a#0")]], rrf_k=60)
    assert fused[0].score == pytest.approx(1.0)


def test_rrf_ignores_score_scales() -> None:
    a = [chunk("x#0", 1000.0), chunk("y#0", 999.0)]
    b = [chunk("y#0", 0.01), chunk("x#0", 0.001)]
    fused = reciprocal_rank_fusion([a, b], rrf_k=60)
    assert fused[0].score == fused[1].score  # symmetric ranks tie regardless of raw scores


class FixedRetriever:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.depths: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.depths.append(k)
        return [chunk(i) for i in self.ids[:k]]


def test_hybrid_fetches_candidates_from_each_retriever_and_cuts_to_k() -> None:
    first, second = FixedRetriever(["a#0", "b#0"]), FixedRetriever(["c#0", "a#0"])
    settings = Settings(fusion_candidates=50)
    results = HybridRetriever([first, second], settings).retrieve("q", k=2)
    assert first.depths == second.depths == [50]
    assert [c.chunk_id for c in results] == ["a#0", "c#0"]
