from scripts.check_docs import (
    check_document,
    dates_in,
    equivalent_quantities,
    quantities_in,
    required_facts,
    with_band_starts,
)
from scripts.doc_specs import DocSpec, build_doc_specs
from scripts.generate_docs import front_matter
from scripts.world_schema import load_world


def spec(doc_id: str) -> DocSpec:
    return next(s for s in build_doc_specs(load_world()) if s.doc_id == doc_id)


GOOD_C01 = """
Contrato C01 com a TransLog Frotas Ltda., valor de R$ 4.800.000,00, vigência de
01/02/2024 a 31/01/2027, por 36 (trinta e seis) meses, aprovado por Carlos Eduardo Lima.
"""


def test_correct_contract_has_no_issues() -> None:
    s = spec("contrato-c01")
    report = check_document(s, front_matter(s) + GOOD_C01)
    assert report.ok, report


def test_wrong_value_is_reported_as_missing_and_outside_world() -> None:
    s = spec("contrato-c01")
    report = check_document(s, front_matter(s) + GOOD_C01.replace("4.800.000", "4.500.000"))
    assert "R$4.800.000,00" in report.missing
    assert "valor R$4.500.000,00" in report.outside_world


def test_obsolete_rule_in_current_policy_is_flagged() -> None:
    s = spec("pol-rh-01-v2-1")
    text = front_matter(s) + "Férias com 30 dias de antecedência (POL-RH-01, versão 2.1)."
    report = check_document(s, text)
    assert "45 dias" in report.missing
    assert "quantidade '30 dias'" in report.outside_world


def test_front_matter_mismatch_is_reported() -> None:
    s = spec("contrato-c01")
    text = front_matter(s).replace('"contrato"', '"ata"') + GOOD_C01
    assert any(m.startswith("tipo") for m in check_document(s, text).metadata)


def test_quantity_parsing_handles_spelled_numbers() -> None:
    assert quantities_in("prazo de 45 (quarenta e cinco) dias e 15.000 km") == {
        "45 dias",
        "15000 km",
    }


def test_meeting_requires_all_participants() -> None:
    facts = required_facts(spec("ata-m10"))
    assert "Helena Vasconcelos" in facts and "M10" in facts


def test_dates_written_out_in_portuguese_are_parsed() -> None:
    text = "Vigora a partir de 1º de agosto de 2023 e foi revisada em 15 de Março de 2024."
    assert dates_in(text) == {"01/08/2023", "15/03/2024"}


def test_written_out_date_satisfies_required_fact() -> None:
    s = spec("contrato-c01")
    body = GOOD_C01.replace("01/02/2024", "1º de fevereiro de 2024")
    assert check_document(s, front_matter(s) + body).ok


def test_day_before_a_world_date_is_allowed() -> None:
    s = spec("contrato-c01")
    body = GOOD_C01 + "\\nAté 31/01/2024 vale o contrato anterior."
    assert check_document(s, front_matter(s) + body).ok


def test_abbreviated_hours_in_world_match_spelled_out_hours() -> None:
    allowed = equivalent_quantities('"Vigilância patrimonial 24h"')
    assert "24 horas" in allowed
    assert "48 horas" not in allowed


def test_time_of_day_is_not_read_as_hours() -> None:
    assert "14 horas" not in equivalent_quantities("reunião às 14h30")


def test_per_year_matches_twelve_months_and_years_convert_to_months() -> None:
    assert "12 meses" in equivalent_quantities("teto de R$ 2.000,00 por ano")
    assert "24 meses" in equivalent_quantities("prazo de 2 anos")
    assert "2 anos" in equivalent_quantities('"duration_months": 24')
    assert "12 meses" not in equivalent_quantities("prazo de 30 dias")


def test_band_start_one_cent_above_world_amount_is_allowed() -> None:
    allowed = with_band_starts({"R$100.000,00"})
    assert "R$100.000,01" in allowed
    assert "R$100.000,02" not in allowed


def test_contract_with_24_horas_has_no_issues() -> None:
    s = spec("contrato-c05")
    report = check_document(s, front_matter(s) + "Vigilância patrimonial 24 horas.")
    assert not report.outside_world, report
    report = check_document(s, front_matter(s) + "Vigilância patrimonial 48 horas.")
    assert "quantidade '48 horas'" in report.outside_world
