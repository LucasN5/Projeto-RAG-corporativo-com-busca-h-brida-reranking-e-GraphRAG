import json
from pathlib import Path

from scripts.make_pdfs import convert, render_pdf, split_front_matter, to_latin1

DOC = """---
doc_id: "contrato-c99"
tipo: "contrato"
titulo: "Contrato C99 — Teste"
entidades: ["C99", "F01"]
data: 2024-02-01
---

# Contrato C99 — Teste

**Valor:** R$ 1.000,00 “entre aspas”

| Campo | Informação |
|---|---|
| Número | C99 |

- item de lista
"""


def test_split_front_matter() -> None:
    meta, body = split_front_matter(DOC)
    assert meta["doc_id"] == "contrato-c99"
    assert meta["entidades"] == ["C99", "F01"]
    assert meta["data"] == "2024-02-01"
    assert body.startswith("# Contrato C99")


def test_to_latin1_keeps_portuguese_accents() -> None:
    assert to_latin1("Informação — “ok”") == 'Informação - "ok"'


def test_convert_writes_pdf_and_meta_and_moves_source(tmp_path: Path) -> None:
    raw, sources = tmp_path / "raw", tmp_path / "sources"
    raw.mkdir()
    md = raw / "contrato-c99.md"
    md.write_text(DOC, encoding="utf-8")

    pdf = convert(md, raw, sources)

    assert pdf.read_bytes().startswith(b"%PDF")
    meta = json.loads((raw / "contrato-c99.meta.json").read_text(encoding="utf-8"))
    assert meta["tipo"] == "contrato"
    assert not md.exists() and (sources / "contrato-c99.md").exists()


def test_render_pdf_handles_consecutive_lines_without_blank_line() -> None:
    body = "# Título\n## Seção\n1.1. Primeira cláusula.\n1.2. Segunda cláusula.\n- item\n- item"
    assert render_pdf("Teste", body).output().startswith(b"%PDF")
