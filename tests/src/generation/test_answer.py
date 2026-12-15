from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import Settings
from src.costs import BudgetedMessages, CostTracker
from src.generation.answer import build_answer, clean_citations, generate_answer, snippet
from src.generation.prompts import NOT_FOUND_ANSWER, format_context
from src.retrieval.base import ScoredChunk


def scored(doc_id: str, score: float, text: str = "Texto do trecho.") -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"{doc_id}#0", doc_id=doc_id, title=doc_id, section="", text=text, score=score
    )


CHUNKS = [scored("contrato-c01", 0.8, "Valor de R$ 4.800.000,00."), scored("ata-m01", 0.6)]


@dataclass
class Block:
    text: str
    type: str = "text"


@dataclass
class Usage:
    input_tokens: int = 100
    output_tokens: int = 50
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


@dataclass
class Response:
    content: list[Block]
    stop_reason: str = "end_turn"
    usage: Usage = field(default_factory=Usage)


@dataclass
class FakeMessages:
    response: Response
    calls: list[dict[str, Any]] = field(default_factory=list)

    def create(self, **kwargs: Any) -> Response:
        self.calls.append(kwargs)
        return self.response


@dataclass
class FakeClient:
    messages: FakeMessages


def budgeted(response: Response, tmp_path: Path) -> tuple[BudgetedMessages, FakeMessages]:
    fake = FakeMessages(response)
    tracker = CostTracker("test", Settings(cost_ledger_path=tmp_path / "ledger.jsonl"))
    return BudgetedMessages(FakeClient(fake), tracker), fake


def test_unknown_citations_are_removed_and_known_ones_kept() -> None:
    text, cited = clean_citations(
        "Valor de R$ 4,8 mi [contrato-c01, inventado-x]. Outro fato [inventado-y].",
        {"contrato-c01", "ata-m01"},
    )
    assert text == "Valor de R$ 4,8 mi [contrato-c01]. Outro fato."
    assert cited == ["contrato-c01"]


def test_answer_has_one_citation_per_cited_doc_with_snippet() -> None:
    answer = build_answer("R$ 4.800.000,00 [contrato-c01][contrato-c01].", CHUNKS, Settings())
    assert [c.doc_id for c in answer.citations] == ["contrato-c01"]
    assert answer.citations[0].snippet == "Valor de R$ 4.800.000,00."
    assert answer.confidence == 0.8


def test_answer_without_valid_citation_is_not_returned() -> None:
    answer = build_answer("Acho que é R$ 1,00 [doc-falso].", CHUNKS, Settings())
    assert answer.answer == NOT_FOUND_ANSWER
    assert answer.citations == []
    assert answer.confidence == 0.0


def test_snippet_is_cut_on_word_boundary() -> None:
    assert snippet("um dois três quatro", 10) == "um dois…"


def test_context_escapes_attributes() -> None:
    chunk = scored('doc"x', 0.5)
    assert 'doc_id="doc&quot;x"' in format_context([chunk])


def test_generate_answer_calls_model_once_and_records_cost(tmp_path: Path) -> None:
    messages, fake = budgeted(Response([Block("Vale R$ 4.800.000,00 [contrato-c01].")]), tmp_path)
    settings = Settings(cost_ledger_path=tmp_path / "ledger.jsonl")

    answer = generate_answer("Qual o valor do C01?", CHUNKS, messages, settings)

    assert answer.citations[0].doc_id == "contrato-c01"
    assert len(fake.calls) == 1
    assert fake.calls[0]["model"] == settings.answer_model
    assert "Qual o valor do C01?" in fake.calls[0]["messages"][0]["content"]
    assert (tmp_path / "ledger.jsonl").exists()


def test_refusal_or_truncated_response_is_not_returned(tmp_path: Path) -> None:
    messages, _ = budgeted(Response([Block("R$ 1 [contrato-c01]")], "max_tokens"), tmp_path)
    assert generate_answer("?", CHUNKS, messages).answer == NOT_FOUND_ANSWER


def test_no_chunks_means_no_model_call(tmp_path: Path) -> None:
    messages, fake = budgeted(Response([]), tmp_path)
    assert generate_answer("?", [], messages).answer == NOT_FOUND_ANSWER
    assert fake.calls == []
