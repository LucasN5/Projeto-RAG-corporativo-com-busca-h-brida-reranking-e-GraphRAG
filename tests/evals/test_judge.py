import json
from pathlib import Path

import pytest

from evals.judge import JudgeError, JudgeVerdict, judge_answer
from src.config import Settings
from tests.src.generation.test_answer import CHUNKS, Block, Response, budgeted


def verdict_json(**overrides: object) -> str:
    data = {
        "rationale": "ok",
        "claims_total": 4,
        "claims_supported": 3,
        "relevancy": 5,
        "correctness": 3,
        **overrides,
    }
    return json.dumps(data)


def test_scores_are_normalized_to_unit_interval() -> None:
    v = JudgeVerdict.model_validate_json(verdict_json())
    assert v.faithfulness == 0.75
    assert v.relevancy_score == 1.0
    assert v.correctness_score == 0.5


def test_answer_without_claims_is_fully_faithful() -> None:
    v = JudgeVerdict.model_validate_json(verdict_json(claims_total=0, claims_supported=0))
    assert v.faithfulness == 1.0


def test_judge_uses_structured_output_and_judge_model(tmp_path: Path) -> None:
    messages, fake = budgeted(Response([Block(verdict_json())]), tmp_path)
    settings = Settings(cost_ledger_path=tmp_path / "ledger.jsonl")

    verdict = judge_answer("Pergunta?", "Esperada", "Resposta [contrato-c01]", CHUNKS, messages)

    call = fake.calls[0]
    assert call["model"] == settings.judge_model
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "<resposta_esperada>Esperada</resposta_esperada>" in call["messages"][0]["content"]
    assert verdict.correctness == 3


def test_truncated_judge_response_raises(tmp_path: Path) -> None:
    messages, _ = budgeted(Response([Block("{")], "max_tokens"), tmp_path)
    with pytest.raises(JudgeError):
        judge_answer("?", "", "", CHUNKS, messages)
