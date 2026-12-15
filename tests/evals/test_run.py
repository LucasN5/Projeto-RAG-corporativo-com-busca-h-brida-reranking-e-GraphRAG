import json
from pathlib import Path

from evals.run import (
    GoldenQuestion,
    QuestionResult,
    generation_metrics,
    load_golden,
    retrieval_metrics,
    summarize,
)
from src.config import Settings
from src.retrieval.base import ScoredChunk
from tests.evals.test_judge import verdict_json
from tests.src.generation.test_answer import Block, Response, budgeted

KS = (5, 10)


def scored(doc_id: str) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"{doc_id}#0", doc_id=doc_id, title="", section="", text="trecho", score=0.7
    )


class ListRetriever:
    def __init__(self, doc_ids: list[str]) -> None:
        self.doc_ids = doc_ids
        self.ks: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.ks.append(k)
        return [scored(d) for d in self.doc_ids[:k]]


def question(expected: list[str], qtype: str = "simples") -> GoldenQuestion:
    return GoldenQuestion(
        id="q1",
        question="Pergunta?",
        expected_answer="Resposta",
        expected_doc_ids=expected,
        type=qtype,
    )


def test_golden_dataset_loads() -> None:
    golden = load_golden(Path("evals/golden.jsonl"))
    assert len(golden) == 30
    assert {q.type for q in golden} >= {"simples", "multi_hop", "sem_resposta"}


def test_retrieval_metrics_use_top_k_documents() -> None:
    docs = [f"d{i}" for i in range(10)]
    retriever = ListRetriever(docs)
    _, result = retrieval_metrics(question(["d1", "d7"]), retriever, KS)
    assert retriever.ks == [10]
    assert result.recall == {"@5": 0.5, "@10": 1.0}
    assert result.reciprocal_rank == 0.5


def test_unanswerable_question_has_no_retrieval_metrics() -> None:
    _, result = retrieval_metrics(question([], "sem_resposta"), ListRetriever(["d0"]), KS)
    assert result.recall == {"@5": None, "@10": None}
    assert result.reciprocal_rank is None


def test_answered_question_is_judged(tmp_path: Path) -> None:
    q = question(["d0"])
    chunks, result = retrieval_metrics(q, ListRetriever(["d0", "d1"]), KS)
    # one fake client serves both calls: the answer, then the judge verdict
    messages, fake = budgeted(Response([Block("Resposta [d0].")]), tmp_path)
    responses = iter([Response([Block("Resposta [d0].")]), Response([Block(verdict_json())])])
    fake.create = lambda **kw: next(responses)  # type: ignore[method-assign]

    generation_metrics(q, chunks, result, messages, Settings(cost_ledger_path=tmp_path / "l"))

    assert result.answered is True
    assert result.cited_doc_ids == ["d0"]
    assert result.citation_recall == 1.0
    assert result.faithfulness == 0.75
    assert result.correctness == 0.5


def test_declined_answer_scores_by_question_type(tmp_path: Path) -> None:
    for qtype, expected_docs, score in [("sem_resposta", [], 1.0), ("simples", ["d0"], 0.0)]:
        q = question(expected_docs, qtype)
        chunks, result = retrieval_metrics(q, ListRetriever(["d0"]), KS)
        messages, fake = budgeted(Response([Block("Não encontrei.")]), tmp_path)
        generation_metrics(q, chunks, result, messages, Settings())
        assert result.answered is False
        assert result.correctness == score
        assert result.faithfulness is None
        assert len(fake.calls) == 1  # no judge call for a declined answer


def result(qtype: str, expected: list[str], answered: bool, correctness: float) -> QuestionResult:
    return QuestionResult(
        id="q",
        type=qtype,
        question="",
        expected_doc_ids=expected,
        retrieved_doc_ids=[],
        recall={"@5": 1.0 if expected else None, "@10": 1.0 if expected else None},
        reciprocal_rank=1.0 if expected else None,
        answered=answered,
        correctness=correctness,
    )


def test_summary_separates_answerable_and_unanswerable() -> None:
    summary = summarize(
        [
            result("simples", ["a"], answered=True, correctness=1.0),
            result("simples", ["b"], answered=False, correctness=0.0),
            result("sem_resposta", [], answered=False, correctness=1.0),
        ],
        KS,
    )
    assert summary["recall@5"] == 1.0
    assert summary["correctness"] == 0.6667
    assert summary["declined_unanswerable"] == 1.0
    assert summary["declined_answerable"] == 0.5
    json.dumps(summary)  # must be serializable for the results file
