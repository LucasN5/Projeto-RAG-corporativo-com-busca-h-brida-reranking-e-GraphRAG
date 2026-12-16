import json
from pathlib import Path

import pytest

from src.config import Settings
from src.ingest.documents import Document
from src.ingest.extraction import (
    Extraction,
    ExtractionError,
    extract_all,
    extract_document,
    load_cache,
)
from tests.src.generation.test_answer import Block, Response, budgeted


def document(doc_id: str, text: str = "Contrato C05 com a Segurança Alfa.") -> Document:
    return Document(
        doc_id=doc_id,
        doc_type="contrato",
        title=f"Contrato {doc_id}",
        date="2025-09-01",
        entity_ids=["C05", "F04"],
        text=text,
        source=f"data/raw/{doc_id}.md",
    )


EXTRACTION = {
    "entities": [
        {"id": "e1", "type": "contract", "name": "Contrato C05", "code": "C05", "aliases": []},
        {"id": "e2", "type": "supplier", "name": "Segurança Alfa", "code": "", "aliases": []},
    ],
    "relations": [{"source": "e1", "type": "SUPPLIED_BY", "target": "e2"}],
    "main_entities": ["e1"],
}


def test_extraction_uses_structured_output_and_hides_ground_truth(tmp_path: Path) -> None:
    messages, fake = budgeted(Response([Block(json.dumps(EXTRACTION))]), tmp_path)
    settings = Settings(cost_ledger_path=tmp_path / "ledger.jsonl")

    result = extract_document(document("contrato-c05"), messages, settings)

    call = fake.calls[0]
    assert call["model"] == settings.extraction_model
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "F04" not in call["messages"][0]["content"]  # front matter ids never sent
    assert result.relations[0].type == "SUPPLIED_BY"


def test_truncated_extraction_raises(tmp_path: Path) -> None:
    messages, _ = budgeted(Response([Block("{")], "max_tokens"), tmp_path)
    with pytest.raises(ExtractionError):
        extract_document(document("contrato-c05"), messages)


def test_extract_all_uses_cache_and_drops_removed_docs(tmp_path: Path) -> None:
    settings = Settings(extraction_cache_path=tmp_path / "graph" / "extractions.jsonl")
    calls: list[str] = []

    def extractor(doc: Document) -> Extraction:
        calls.append(doc.doc_id)
        return Extraction.model_validate(EXTRACTION)

    docs = [document("contrato-c05"), document("ata-m09", "Reunião M09.")]
    _, computed = extract_all(docs, extractor, settings)
    assert computed == 2

    changed = [document("contrato-c05", "Texto novo.")]
    extractions, computed = extract_all(changed, extractor, settings)
    assert computed == 1
    assert calls == ["contrato-c05", "ata-m09", "contrato-c05"]
    assert set(extractions) == {"contrato-c05"}
    assert set(load_cache(settings.extraction_cache_path)) == {"contrato-c05"}

    _, computed = extract_all(changed, extractor, settings)
    assert computed == 0
