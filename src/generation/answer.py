"""Generate an answer from retrieved chunks and keep only citations that are valid.

A citation is valid when its doc_id is among the retrieved chunks. Invalid ids are removed
from the answer text; an answer left without any valid citation is not returned (the caller
gets NOT_FOUND_ANSWER, no citations and confidence 0).
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.costs import BudgetedMessages
from src.generation.prompts import NOT_FOUND_ANSWER, SYSTEM_PROMPT, user_message
from src.retrieval.base import ScoredChunk

CITATION = re.compile(r"\[([\w.-]+(?:\s*[,;]\s*[\w.-]+)*)\]")
CITATION_SEPARATOR = re.compile(r"\s*[,;]\s*")


class Citation(BaseModel):
    doc_id: str
    snippet: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)


def not_found() -> Answer:
    return Answer(answer=NOT_FOUND_ANSWER, citations=[], confidence=0.0)


def clean_citations(text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Drop unknown ids from [..] markers; return the cleaned text and cited ids in order."""
    cited: list[str] = []

    def replace(match: re.Match[str]) -> str:
        ids = [i for i in CITATION_SEPARATOR.split(match.group(1)) if i in valid_ids]
        cited.extend(i for i in ids if i not in cited)
        return "".join(f"[{i}]" for i in ids)

    cleaned = CITATION.sub(replace, text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", cleaned).strip(), cited


def snippet(text: str, max_chars: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    return flat[:max_chars].rsplit(" ", 1)[0] + "…"


def best_chunk_per_doc(chunks: list[ScoredChunk]) -> dict[str, ScoredChunk]:
    best: dict[str, ScoredChunk] = {}
    for c in chunks:
        if c.doc_id not in best or c.score > best[c.doc_id].score:
            best[c.doc_id] = c
    return best


def confidence(cited: list[ScoredChunk]) -> float:
    """Provisional: mean retrieval score of the cited chunks, clipped to [0, 1].

    The score depends on the retriever: cosine (dense), normalized RRF (hybrid, 1.0 = first
    in every ranking) or the cross-encoder relevance (sigmoid of its logit) when reranking.
    Only the last one estimates relevance; none is a calibrated probability.
    """
    if not cited:
        return 0.0
    mean = sum(c.score for c in cited) / len(cited)
    return round(min(max(mean, 0.0), 1.0), 3)


def response_text(response: Any) -> str:
    if response.stop_reason in {"refusal", "max_tokens"}:
        return ""
    return "".join(b.text for b in response.content if b.type == "text")


def build_answer(text: str, chunks: list[ScoredChunk], settings: Settings) -> Answer:
    best = best_chunk_per_doc(chunks)
    cleaned, cited_ids = clean_citations(text, set(best))
    if not cited_ids:
        return not_found()
    cited = [best[i] for i in cited_ids]
    return Answer(
        answer=cleaned,
        citations=[
            Citation(doc_id=c.doc_id, snippet=snippet(c.text, settings.snippet_max_chars))
            for c in cited
        ],
        confidence=confidence(cited),
    )


def generate_answer(
    question: str,
    chunks: list[ScoredChunk],
    messages: BudgetedMessages,
    settings: Settings | None = None,
) -> Answer:
    s = settings or get_settings()
    if not chunks:
        return not_found()
    response = messages.create(
        model=s.answer_model,
        max_tokens=s.answer_max_tokens,
        output_config={"effort": s.answer_effort},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message(question, chunks)}],
    )
    return build_answer(response_text(response), chunks, s)
