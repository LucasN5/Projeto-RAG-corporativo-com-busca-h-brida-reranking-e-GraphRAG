import json
from pathlib import Path

import pytest
from fpdf import FPDF

from src.ingest.documents import load_documents, parse_front_matter

MD = """---
doc_id: "pol-x"
tipo: "politica"
titulo: "Política X"
entidades: ["POL-X", "P01"]
data: 2024-01-02
---

# Política X

Texto da política.
"""


def write_pdf(path: Path, text: str) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=11)
    pdf.multi_cell(0, 6, text)
    pdf.output(str(path))


def test_front_matter_is_parsed_and_removed_from_body() -> None:
    meta, body = parse_front_matter(MD)
    assert meta["doc_id"] == "pol-x"
    assert meta["entidades"] == ["POL-X", "P01"]
    assert meta["data"] == "2024-01-02"
    assert body.startswith("# Política X")


def test_document_without_front_matter_is_rejected() -> None:
    with pytest.raises(ValueError, match="front matter"):
        parse_front_matter("# Sem metadados")


def test_markdown_and_pdf_documents_are_loaded(tmp_path: Path) -> None:
    (tmp_path / "pol-x.md").write_text(MD, encoding="utf-8")
    write_pdf(tmp_path / "contrato-c99.pdf", "Contrato C99. Valor total de R$ 10.000,00.")
    meta = {
        "doc_id": "contrato-c99",
        "tipo": "contrato",
        "titulo": "Contrato C99",
        "entidades": ["C99"],
        "data": "2025-01-01",
    }
    (tmp_path / "contrato-c99.meta.json").write_text(json.dumps(meta), encoding="utf-8")

    docs = load_documents(tmp_path)

    assert [d.doc_id for d in docs] == ["contrato-c99", "pol-x"]
    assert "R$ 10.000,00" in docs[0].text
    assert docs[1].doc_type == "politica"
    assert docs[1].text == "# Política X\n\nTexto da política."


def test_duplicated_doc_id_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(MD, encoding="utf-8")
    (tmp_path / "b.md").write_text(MD, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicated"):
        load_documents(tmp_path)
