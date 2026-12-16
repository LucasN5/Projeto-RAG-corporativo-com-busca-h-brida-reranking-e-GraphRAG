"""Run the golden dataset through retrieval and generation and record the metrics.

Retrieval (questions with expected documents), at document level:
  recall@5 and recall@10 (expected docs among the docs of the top-k chunks) and MRR.
Generation (all questions), with Claude Haiku 5.5 as judge:
  faithfulness (answered questions only), answer relevancy, correctness, plus abstention:
  unanswerable questions should be declined, answerable ones should not.

Usage: uv run python -m evals.run [--retriever dense] [--limit N] [--no-generation]
Writes evals/results/<timestamp>_<retriever>.json (commit it).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from qdrant_client import QdrantClient

from evals.judge import JudgeError, judge_answer
from evals.metrics import mean, ranked_doc_ids, recall, reciprocal_rank
from src.config import Settings, get_settings
from src.costs import BudgetedMessages, CostTracker, make_anthropic_client
from src.embeddings import make_embedder, make_rate_limiter
from src.generation.answer import generate_answer
from src.retrieval.base import Retriever, ScoredChunk
from src.retrieval.factory import RETRIEVERS, build_retriever

UNANSWERABLE = "sem_resposta"


class GoldenQuestion(BaseModel):
    id: str
    question: str
    expected_answer: str
    expected_doc_ids: list[str]
    type: str


class QuestionResult(BaseModel):
    id: str
    type: str
    question: str
    expected_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    recall: dict[str, float | None]
    reciprocal_rank: float | None
    answer: str | None = None
    cited_doc_ids: list[str] = []
    answered: bool | None = None
    citation_recall: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    correctness: float | None = None
    judge_rationale: str | None = None
    error: str | None = None


class PrecomputedQueries:
    """Embedder that serves query vectors computed beforehand in one batch."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def embed_query(self, text: str) -> list[float]:
        return self._vectors[text]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("evals only embed queries")


def load_golden(path: Path) -> list[GoldenQuestion]:
    with path.open(encoding="utf-8") as f:
        return [GoldenQuestion.model_validate_json(line) for line in f if line.strip()]


def retrieval_metrics(
    q: GoldenQuestion, retriever: Retriever, ks: tuple[int, ...]
) -> tuple[list[ScoredChunk], QuestionResult]:
    chunks = retriever.retrieve(q.question, max(ks))
    ranked = ranked_doc_ids(chunks)
    answerable = bool(q.expected_doc_ids)
    result = QuestionResult(
        id=q.id,
        type=q.type,
        question=q.question,
        expected_doc_ids=q.expected_doc_ids,
        retrieved_doc_ids=ranked,
        recall={
            f"@{k}": recall(ranked_doc_ids(chunks[:k]), q.expected_doc_ids) if answerable else None
            for k in ks
        },
        reciprocal_rank=reciprocal_rank(ranked, q.expected_doc_ids) if answerable else None,
    )
    return chunks, result


def score_declined(result: QuestionResult) -> None:
    """A declined answer is right for unanswerable questions and wrong otherwise."""
    right = 1.0 if result.type == UNANSWERABLE else 0.0
    result.answer_relevancy = right
    result.correctness = right


def generation_metrics(
    q: GoldenQuestion,
    chunks: list[ScoredChunk],
    result: QuestionResult,
    messages: BudgetedMessages,
    settings: Settings,
) -> None:
    context = chunks[: settings.retrieval_k]
    answer = generate_answer(q.question, context, messages, settings)
    result.answer = answer.answer
    result.cited_doc_ids = [c.doc_id for c in answer.citations]
    result.answered = bool(answer.citations)
    if q.expected_doc_ids:
        result.citation_recall = recall(result.cited_doc_ids, q.expected_doc_ids)
    if not result.answered:
        score_declined(result)
        return
    try:
        verdict = judge_answer(
            q.question, q.expected_answer, answer.answer, context, messages, settings
        )
    except JudgeError as e:
        result.error = str(e)
        return
    result.faithfulness = round(verdict.faithfulness, 4)
    result.answer_relevancy = verdict.relevancy_score
    result.correctness = verdict.correctness_score
    result.judge_rationale = verdict.rationale


def summarize(results: list[QuestionResult], ks: tuple[int, ...]) -> dict[str, Any]:
    answerable = [r for r in results if r.expected_doc_ids]
    unanswerable = [r for r in results if not r.expected_doc_ids]
    summary: dict[str, Any] = {
        "n_questions": len(results),
        **{f"recall@{k}": mean(r.recall[f"@{k}"] for r in answerable) for k in ks},
        "mrr": mean(r.reciprocal_rank for r in answerable),
        "faithfulness": mean(r.faithfulness for r in results),
        "answer_relevancy": mean(r.answer_relevancy for r in results),
        "correctness": mean(r.correctness for r in results),
        "citation_recall": mean(r.citation_recall for r in answerable),
    }
    if any(r.answered is not None for r in results):
        summary["declined_unanswerable"] = mean(
            float(not r.answered) for r in unanswerable if r.answered is not None
        )
        summary["declined_answerable"] = mean(
            float(not r.answered) for r in answerable if r.answered is not None
        )
    return summary


def by_type(results: list[QuestionResult], ks: tuple[int, ...]) -> dict[str, Any]:
    types = sorted({r.type for r in results})
    return {t: summarize([r for r in results if r.type == t], ks) for t in types}


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def graph_config(settings: Settings) -> dict[str, Any]:
    return {
        "extraction_model": settings.extraction_model,
        "extraction_effort": settings.extraction_effort,
        "hop1_weight": settings.graph_hop1_weight,
        "neighbor_weight": settings.graph_neighbor_weight,
        "hop2_weight": settings.graph_hop2_weight,
        "hub_types": list(settings.graph_hub_types),
        "cue_boost": settings.graph_cue_boost,
        "candidates": settings.graph_candidates,
        "chunks_per_doc": settings.graph_chunks_per_doc,
    }


def run_config(settings: Settings, retriever: str, generation: bool) -> dict[str, Any]:
    return {
        "retriever": retriever,
        "fusion_candidates": settings.fusion_candidates if "hybrid" in retriever else None,
        "rrf_k": settings.rrf_k if "hybrid" in retriever else None,
        "bm25_k1": settings.bm25_k1 if not retriever.startswith("dense") else None,
        "bm25_b": settings.bm25_b if not retriever.startswith("dense") else None,
        "rerank_model": settings.rerank_model if retriever.endswith("_rerank") else None,
        "rerank_candidates": settings.rerank_candidates if retriever.endswith("_rerank") else None,
        "graph": graph_config(settings) if "graph" in retriever else None,
        "embeddings_model": settings.embeddings_model,
        "embeddings_dim": settings.embeddings_dim,
        "chunk_max_chars": settings.chunk_max_chars,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
        "answer_k": settings.retrieval_k,
        "answer_model": settings.answer_model if generation else None,
        "answer_effort": settings.answer_effort if generation else None,
        "judge_model": settings.judge_model if generation else None,
    }


def format_summary(summary: dict[str, Any]) -> str:
    return " | ".join(
        f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in summary.items()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retriever", choices=sorted(RETRIEVERS), help="default: retriever in src/config.py"
    )
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    parser.add_argument(
        "--no-generation", action="store_true", help="retrieval metrics only (no LLM calls)"
    )
    return parser.parse_args()


def run_eval(
    settings: Settings,
    retriever_name: str,
    generation: bool,
    tracker: CostTracker,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate the golden set; returns the report (not saved)."""
    ks = settings.eval_ks
    questions = load_golden(settings.golden_path)[:limit]
    qdrant = QdrantClient(url=settings.qdrant_url)
    if not qdrant.collection_exists(settings.qdrant_collection):
        raise SystemExit("Qdrant collection not found: run `uv run python -m src.ingest data/raw`")

    embedder = make_embedder(tracker, make_rate_limiter(settings), settings)
    texts = [q.question for q in questions]
    vectors = dict(zip(texts, embedder.embed_queries(texts), strict=True))
    retriever = build_retriever(retriever_name, qdrant, PrecomputedQueries(vectors), settings)
    messages = BudgetedMessages(make_anthropic_client(settings), tracker) if generation else None

    results: list[QuestionResult] = []
    for q in questions:
        chunks, result = retrieval_metrics(q, retriever, ks)
        if messages is not None:
            generation_metrics(q, chunks, result, messages, settings)
        results.append(result)
        print(
            f"{q.id} [{q.type}] recall@5={result.recall[f'@{ks[0]}']} "
            f"answered={result.answered} correctness={result.correctness}"
        )

    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config": run_config(settings, retriever_name, generation),
        "summary": summarize(results, ks),
        "by_type": by_type(results, ks),
        "cost_usd": round(tracker.run_cost, 6),
        "questions": [r.model_dump() for r in results],
    }


def save_report(report: dict[str, Any], settings: Settings) -> Path:
    stamp = datetime.fromisoformat(report["timestamp"])
    retriever_name = report["config"]["retriever"]
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    path = settings.eval_results_dir / f"{stamp:%Y%m%d-%H%M%S}_{retriever_name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    settings = get_settings()
    tracker = CostTracker("evals.run", settings)
    try:
        report = run_eval(
            settings,
            args.retriever or settings.retriever,
            not args.no_generation,
            tracker,
            args.limit,
        )
        path = save_report(report, settings)
        print(f"\n{format_summary(report['summary'])}\nSaved {path}")
    finally:
        print(tracker.report())


if __name__ == "__main__":
    main()
