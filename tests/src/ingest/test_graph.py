from collections.abc import Iterable
from typing import Any

import pytest

from src.ingest.extraction import ExtractedEntity, Extraction
from src.ingest.graph import build_graph, code_of, strip_legal_suffix, surface
from tests.src.ingest.test_extraction import document


def entity(
    id_: str, type_: str, name: str, code: str = "", aliases: list[str] | None = None
) -> dict[str, Any]:
    return {"id": id_, "type": type_, "name": name, "code": code, "aliases": aliases or []}


def extraction(
    entities: list[dict[str, Any]],
    relations: Iterable[tuple[str, str, str]] = (),
    main: Iterable[str] = (),
) -> Extraction:
    return Extraction.model_validate(
        {
            "entities": entities,
            "relations": [{"source": s, "type": t, "target": o} for s, t, o in relations],
            "main_entities": list(main),
        }
    )


@pytest.mark.parametrize(
    ("type_", "code", "name", "expected"),
    [
        ("contract", "C5", "", "C05"),
        ("contract", "", "Contrato nº C07 - SaúdeVida", "C07"),
        ("policy", "pol-ti-2 v1.0", "", "POL-TI-02"),
        ("meeting", "M-09", "", "M09"),
        ("contract", "", "Contrato de vigilância", None),
    ],
)
def test_code_of(type_: str, code: str, name: str, expected: str | None) -> None:
    e = ExtractedEntity.model_validate(entity("e1", type_, name, code))
    assert code_of(e) == expected


def test_strip_legal_suffix() -> None:
    assert strip_legal_suffix(surface("NuvemCerta Tecnologia Ltda.")) == "nuvemcerta tecnologia"
    assert strip_legal_suffix(surface("SaúdeVida Planos S.A.")) == "saudevida planos"
    assert strip_legal_suffix("sa") == "sa"


def test_mentions_merge_across_documents() -> None:
    extractions = {
        "contrato-c03": extraction(
            [
                entity("e1", "contract", "Contrato C03", "C03"),
                entity("e2", "supplier", "NuvemCerta Tecnologia Ltda.", aliases=["NuvemCerta"]),
            ],
            [("e1", "SUPPLIED_BY", "e2")],
            ["e1"],
        ),
        "contrato-c13": extraction(
            [
                entity("a", "contract", "C13", "C13"),
                entity("b", "supplier", "NuvemCerta Tecnologia"),
            ],
            [("a", "SUPPLIED_BY", "b")],
            ["a"],
        ),
    }
    graph = build_graph([document("contrato-c03"), document("contrato-c13")], extractions)

    suppliers = [e for e in graph.entities if e.type == "supplier"]
    assert len(suppliers) == 1
    assert suppliers[0].mentioned_in == ["contrato-c03", "contrato-c13"]
    assert {(r.source, r.target) for r in graph.relations} == {
        ("contract:C03", suppliers[0].key),
        ("contract:C13", suppliers[0].key),
    }
    c03 = next(e for e in graph.entities if e.key == "contract:C03")
    assert c03.about_in == ["contrato-c03"]


def test_role_after_comma_is_not_part_of_the_name() -> None:
    extractions = {
        "ata-m03": extraction([entity("p", "person", "Ricardo Tavares, Gerente de Benefícios")]),
        "faq-rh": extraction([entity("p", "person", "Ricardo Tavares")]),
    }
    graph = build_graph([document("ata-m03"), document("faq-rh")], extractions)
    assert [e.key for e in graph.entities] == ["person:ricardo tavares"]


def test_first_name_alone_does_not_merge_people() -> None:
    extractions = {
        "ata-m01": extraction(
            [
                entity("p1", "person", "Carlos Eduardo Lima", aliases=["Carlos"]),
                entity("p2", "person", "Carlos Mendes", aliases=["Carlos"]),
            ]
        )
    }
    graph = build_graph([document("ata-m01")], extractions)
    assert len([e for e in graph.entities if e.type == "person"]) == 2


def test_invalid_relations_and_uncoded_entities_are_dropped() -> None:
    extractions = {
        "ata-m09": extraction(
            [
                entity("m", "meeting", "Reunião M09", "M09"),
                entity("p", "person", "Helena Vasconcelos"),
                entity("x", "contract", "Contrato de limpeza"),  # no code
            ],
            [
                ("p", "ATTENDED", "m"),
                ("m", "ATTENDED", "p"),  # wrong direction
                ("m", "DISCUSSED", "x"),  # endpoint dropped
            ],
        )
    }
    graph = build_graph([document("ata-m09")], extractions)
    assert [(r.source, r.type, r.target, r.doc_ids) for r in graph.relations] == [
        ("person:helena vasconcelos", "ATTENDED", "meeting:M09", ["ata-m09"])
    ]
    assert {e.type for e in graph.entities} == {"meeting", "person"}


def test_shared_generic_alias_does_not_merge_suppliers() -> None:
    extractions = {
        "contrato-c05": extraction(
            [entity("s", "supplier", "Segurança Alfa Vigilância Ltda.", aliases=["CONTRATADA"])]
        ),
        "contrato-c07": extraction(
            [entity("s", "supplier", "SaúdeVida Planos de Saúde S.A.", aliases=["CONTRATADA"])]
        ),
    }
    graph = build_graph([document("contrato-c05"), document("contrato-c07")], extractions)
    assert len(graph.entities) == 2
