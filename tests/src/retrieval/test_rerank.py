import pytest

from src.config import Settings
from src.retrieval.base import ScoredChunk
from src.retrieval.rerank import RerankRetriever, rerank_text, sigmoid


def chunk(chunk_id: str, text: str, section: str = "") -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title=chunk_id.split("#")[0],
        section=section,
        text=text,
        score=0.5,
    )


class FixedRetriever:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self.chunks = chunks
        self.depths: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.depths.append(k)
        return self.chunks[:k]


class KeywordCrossEncoder:
    """Scores each document by how many query words it contains."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, documents))
        words = query.lower().split()
        return [sigmoid(sum(w in d.lower() for w in words) - 1.0) for d in documents]


CANDIDATES = [
    chunk("comunicado-x#0", "Novo prazo de férias."),
    chunk("pol-rh-01-v2-1#0", "Férias: prazo de 45 dias de antecedência.", "Regras"),
    chunk("ata-m02#0", "Reunião sobre senhas."),
]


def test_reranker_reorders_candidates_and_cuts_to_k() -> None:
    first = FixedRetriever(CANDIDATES)
    results = RerankRetriever(first, KeywordCrossEncoder(), Settings()).retrieve(
        "prazo antecedência férias", k=2
    )
    assert [r.doc_id for r in results] == ["pol-rh-01-v2-1", "comunicado-x"]
    assert results[0].score > results[1].score
    assert all(0.0 <= r.score <= 1.0 for r in results)


def test_reranker_asks_first_stage_for_candidates() -> None:
    first = FixedRetriever(CANDIDATES)
    RerankRetriever(first, KeywordCrossEncoder(), Settings(rerank_candidates=50)).retrieve("x", 5)
    assert first.depths == [50]


def test_cross_encoder_sees_title_and_section() -> None:
    encoder = KeywordCrossEncoder()
    RerankRetriever(FixedRetriever(CANDIDATES[1:2]), encoder, Settings()).retrieve("q", 1)
    assert encoder.calls[0][1] == [rerank_text(CANDIDATES[1])]
    assert rerank_text(CANDIDATES[1]).startswith("pol-rh-01-v2-1 — Regras\n\n")


def test_no_candidates_skips_the_model() -> None:
    encoder = KeywordCrossEncoder()
    assert RerankRetriever(FixedRetriever([]), encoder, Settings()).retrieve("q", 5) == []
    assert encoder.calls == []


@pytest.mark.parametrize(("x", "expected"), [(0.0, 0.5), (50.0, 1.0), (-50.0, 0.0)])
def test_sigmoid_is_stable(x: float, expected: float) -> None:
    assert sigmoid(x) == pytest.approx(expected, abs=1e-9)
