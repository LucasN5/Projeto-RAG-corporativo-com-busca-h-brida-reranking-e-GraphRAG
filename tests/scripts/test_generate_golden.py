from collections import Counter

from scripts.doc_specs import build_doc_specs
from scripts.generate_golden import NO_ANSWER, build_golden
from scripts.world_schema import load_world


def test_golden_size_and_type_distribution() -> None:
    items = build_golden(load_world())
    counts = Counter(i.type for i in items)
    assert 28 <= len(items) <= 40
    assert set(counts) == {"simples", "sigla", "multi_hop", "versao", "sem_resposta"}
    assert min(counts.values()) >= 4


def test_ids_unique_and_doc_ids_exist() -> None:
    world = load_world()
    items = build_golden(world)
    valid = {s.doc_id for s in build_doc_specs(world)}
    assert len({i.id for i in items}) == len(items)
    for item in items:
        assert set(item.expected_doc_ids) <= valid


def test_answerable_questions_have_docs_and_unanswerable_do_not() -> None:
    for item in build_golden(load_world()):
        if item.type == "sem_resposta":
            assert item.expected_doc_ids == [] and item.expected_answer == NO_ANSWER
        else:
            assert item.expected_doc_ids


def test_multi_hop_cfo_2027_is_computed_from_world() -> None:
    q = next(i for i in build_golden(load_world()) if "vencem em 2027" in i.question)
    assert q.expected_doc_ids == ["contrato-c01", "contrato-c03", "contrato-c06"]


def test_version_question_points_to_current_doc() -> None:
    q = next(
        i for i in build_golden(load_world()) if "diária de alimentação em viagens" in i.question
    )
    assert q.expected_doc_ids == ["pol-fin-01-v2-2"]
    assert "R$ 120,00" in q.expected_answer
