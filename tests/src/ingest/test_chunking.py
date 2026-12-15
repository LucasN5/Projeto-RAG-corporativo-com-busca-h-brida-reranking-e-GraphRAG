from src.ingest.chunking import chunk_document, pack_units, split_sections, split_units
from src.ingest.documents import Document


def doc(text: str) -> Document:
    return Document(
        doc_id="contrato-c01",
        doc_type="contrato",
        title="Contrato C01",
        date="2024-02-01",
        entity_ids=["C01"],
        text=text,
        source="x.pdf",
    )


def test_sections_start_at_markdown_headings_and_contract_clauses() -> None:
    text = "Preâmbulo\n\n## Objeto\nLocação.\nCláusula 2ª: Do Valor\n2.1. R$ 10,00."
    assert split_sections(text) == [
        ("", "Preâmbulo"),
        ("Objeto", "Locação."),
        ("Cláusula 2ª: Do Valor", "2.1. R$ 10,00."),
    ]


def test_heading_without_body_is_dropped() -> None:
    assert split_sections("# Título\n\n## Seção\nTexto") == [("Seção", "Texto")]


def test_long_paragraph_is_split_by_lines_then_hard_cut() -> None:
    units = split_units("a" * 25 + "\n" + "b" * 5, max_chars=10)
    assert units == ["a" * 10, "a" * 10, "a" * 5, "b" * 5]


def test_packing_respects_max_chars_and_overlaps_short_tail() -> None:
    chunks = pack_units(["aaaa", "bb", "cccc"], max_chars=10, overlap_chars=2)
    assert chunks == ["aaaa\n\nbb", "bb\n\ncccc"]
    assert all(len(c) <= 10 for c in chunks)


def test_long_tail_is_not_repeated() -> None:
    assert pack_units(["aaaa", "bbbb", "cccc"], max_chars=10, overlap_chars=2) == [
        "aaaa\n\nbbbb",
        "cccc",
    ]


def test_chunks_carry_metadata_and_embedding_header() -> None:
    chunks = chunk_document(doc("Cláusula 2ª: Do Valor\n2.1. R$ 10,00."), 100, 20)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.chunk_id == "contrato-c01#0"
    assert c.section == "Cláusula 2ª: Do Valor"
    assert c.embedding_text() == "Contrato C01 — Cláusula 2ª: Do Valor\n\n2.1. R$ 10,00."
