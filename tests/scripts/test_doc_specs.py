from datetime import date

import pytest

from scripts.doc_specs import (
    DOC_TYPES,
    DocSpec,
    _months_between,
    build_doc_specs,
    format_brl,
)
from scripts.generate_docs import front_matter, quality_warnings, select_specs
from scripts.world_schema import load_world
from src.config import Settings


@pytest.fixture(scope="module")
def specs() -> list[DocSpec]:
    return build_doc_specs(load_world())


def test_plan_size_and_types(specs: list[DocSpec]) -> None:
    assert 150 <= len(specs) <= 300
    assert {s.doc_type for s in specs} == set(DOC_TYPES)


def test_every_entity_exists_in_world(specs: list[DocSpec]) -> None:
    w = load_world()
    known = {x.id for group in (w.people, w.suppliers, w.contracts, w.policies, w.meetings)
             for x in group}  # fmt: skip
    for s in specs:
        assert set(s.entity_ids) <= known, s.doc_id


def test_obsolete_and_current_policy_versions_have_separate_docs(specs: list[DocSpec]) -> None:
    ids = {s.doc_id for s in specs}
    assert {"pol-fin-01-v1-0", "pol-fin-01-v2-0", "pol-fin-01-v2-2"} <= ids


def test_meeting_doc_cites_people_contracts_and_policies(specs: list[DocSpec]) -> None:
    ata = next(s for s in specs if s.doc_id == "ata-m10")
    assert {"P05", "P17", "C02", "C07", "POL-JUR-03"} <= set(ata.entity_ids)


def test_contract_months_and_money_format() -> None:
    assert _months_between(date(2024, 2, 1), date(2027, 1, 31)) == 36
    assert _months_between(date(2025, 3, 10), date(2025, 12, 10)) == 9
    assert format_brl(4800000.0) == "R$ 4.800.000,00"


def test_sample_picks_one_per_type(specs: list[DocSpec]) -> None:
    sample = select_specs(specs, None, None, sample=True)
    assert [s.doc_type for s in sample] == list(DOC_TYPES)


def test_front_matter_has_required_fields(specs: list[DocSpec]) -> None:
    fm = front_matter(specs[0])
    for key in ("doc_id:", "tipo:", "entidades:", "data:"):
        assert key in fm


def test_quality_warnings_flag_missing_codes_and_length(specs: list[DocSpec]) -> None:
    contract = next(s for s in specs if s.doc_id == "contrato-c01")
    warnings = quality_warnings(contract, "texto curto", Settings())
    assert any("words" in w for w in warnings)
    assert any("C01" in w for w in warnings)
