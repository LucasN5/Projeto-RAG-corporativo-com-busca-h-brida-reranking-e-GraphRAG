"""Generate evals/golden.jsonl from world.json (not from the generated texts).

Answers are computed from the world, so the dataset stays correct if world.json changes.
expected_doc_ids are the canonical source documents (deterministic ids from doc_specs);
other documents may repeat the same fact, but these are the ones that must be retrieved.

Usage: uv run python -m scripts.generate_golden
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from scripts.doc_specs import build_doc_specs, format_brl, policy_doc_id
from scripts.world_schema import Contract, Policy, World, load_world

GOLDEN_PATH = Path("evals/golden.jsonl")
NO_ANSWER = "Não encontrei essa informação nos documentos disponíveis."

QuestionType = Literal["simples", "sigla", "multi_hop", "versao", "sem_resposta"]


class GoldenItem(BaseModel):
    id: str
    question: str
    expected_answer: str
    expected_doc_ids: list[str]
    type: QuestionType


class Golden:
    """Lookups and helpers shared by the question builders."""

    def __init__(self, world: World) -> None:
        self.w = world
        self.people = {p.id: p for p in world.people}
        self.suppliers = {s.id: s for s in world.suppliers}
        self.contracts = {c.id: c for c in world.contracts}
        self.policies = {p.id: p for p in world.policies}
        self.meetings = {m.id: m for m in world.meetings}

    def contract_doc(self, c: Contract) -> str:
        return f"contrato-{c.id.lower()}"

    def policy_doc(self, p: Policy, version: str | None = None) -> str:
        v = next(v for v in p.versions if v.version == version) if version else p.current
        return policy_doc_id(p, v)

    def rule(self, policy_id: str, contains: str, version: str | None = None) -> str:
        pol = self.policies[policy_id]
        v = next(v for v in pol.versions if v.version == version) if version else pol.current
        matches = [r for r in v.rules if contains in r]
        if len(matches) != 1:
            raise ValueError(f"{policy_id} v{v.version}: expected one rule with {contains!r}")
        return matches[0].rstrip(".")

    def person(self, person_id: str) -> str:
        p = self.people[person_id]
        return f"{p.name} ({p.role})"

    def director_of(self, area_id: str) -> str:
        directors = [p for p in self.w.people if p.area_id == area_id and p.manager_id is None]
        if len(directors) != 1:
            raise ValueError(f"expected one director in {area_id}")
        return directors[0].id


def fmt_date(d: date) -> str:
    return d.strftime("%d/%m/%Y")


# ---------- simples ----------


def simple_questions(g: Golden) -> list[tuple[str, str, list[str]]]:
    c01, c06 = g.contracts["C01"], g.contracts["C06"]
    ti03 = g.policies["POL-TI-03"]
    m10 = g.meetings["M10"]
    return [
        (
            "Qual é o valor total do contrato com a TransLog para locação de caminhões pesados?",
            f"{format_brl(c01.value_brl)} (contrato C01).",
            [g.contract_doc(c01)],
        ),
        (
            "Quem é o responsável pela Política de Backup e Recuperação de Desastres?",
            f"{g.person(ti03.owner_id)}, responsável pela {ti03.id}.",
            [g.policy_doc(ti03)],
        ),
        (
            "Qual é o prazo para enviar um pedido de reembolso de despesas médicas?",
            g.rule("POL-RH-03", "60 dias") + " (POL-RH-03).",
            [g.policy_doc(g.policies["POL-RH-03"])],
        ),
        (
            "Até quando vai o contrato de vale-refeição e vale-alimentação?",
            f"Até {fmt_date(c06.end_date)} (contrato {c06.id}, "
            f"{g.suppliers[c06.supplier_id].name}).",
            [g.contract_doc(c06)],
        ),
        (
            "Quanto a empresa paga de bônus por indicação de um candidato contratado?",
            g.rule("POL-RH-04", "Bônus de indicação") + " (POL-RH-04).",
            [g.policy_doc(g.policies["POL-RH-04"])],
        ),
        (
            "Qual é o limite mensal do cartão corporativo?",
            g.rule("POL-FIN-03", "Limite") + " (POL-FIN-03).",
            [g.policy_doc(g.policies["POL-FIN-03"])],
        ),
        (
            "O que foi decidido sobre o fornecimento de combustível na reunião de revisão "
            "dos contratos com vencimento em 2026?",
            m10.decisions[0] + f" (reunião {m10.id}).",
            ["ata-m10"],
        ),
    ]


# ---------- sigla / código ----------


def code_questions(g: Golden) -> list[tuple[str, str, list[str]]]:
    c07, c13, c04 = g.contracts["C07"], g.contracts["C13"], g.contracts["C04"]
    jur04, ti03 = g.policies["POL-JUR-04"], g.policies["POL-TI-03"]
    m02 = g.meetings["M02"]
    return [
        (
            "Qual é o fornecedor do contrato C07?",
            f"{g.suppliers[c07.supplier_id].name} ({c07.description}).",
            [g.contract_doc(c07)],
        ),
        (
            "Do que trata a POL-JUR-04?",
            f"{jur04.title}.",
            [g.policy_doc(jur04)],
        ),
        (
            "Quem aprovou o C13 e qual é o valor dele?",
            f"{g.person(c13.approver_id)}; valor de {format_brl(c13.value_brl)}.",
            [g.contract_doc(c13)],
        ),
        (
            "Quais são o RPO e o RTO definidos na POL-TI-03?",
            g.rule("POL-TI-03", "RPO") + f" ({ti03.id}).",
            [g.policy_doc(ti03)],
        ),
        (
            "Quem participou da reunião M02?",
            ", ".join(g.person(p) for p in m02.participant_ids) + ".",
            ["ata-m02"],
        ),
        (
            "Qual é a data de término do C04?",
            f"{fmt_date(c04.end_date)}.",
            [g.contract_doc(c04)],
        ),
    ]


# ---------- multi-hop ----------


def multi_hop_questions(g: Golden) -> list[tuple[str, str, list[str]]]:
    cfo = "P05"
    cfo_2027 = [c for c in g.w.contracts if c.approver_id == cfo and c.end_date.year == 2027]
    nuvem = [c for c in g.w.contracts if c.supplier_id == "F03"]
    renewal = g.contracts["C05"]
    helena = "P17"
    helena_meetings = [m for m in g.w.meetings if helena in m.participant_ids]
    helena_contracts = sorted({c for m in helena_meetings for c in m.contract_ids})
    ti_director = g.director_of("TI")
    ti_director_contract = next(c for c in g.w.contracts if c.approver_id == ti_director)
    m04 = g.meetings["M04"]
    m04_policies = [g.policies[p] for p in m04.policy_ids]
    c07 = g.contracts["C07"]

    return [
        (
            f"Quais contratos aprovados por {g.people[cfo].name} vencem em 2027?",
            "; ".join(
                f"{c.id} ({g.suppliers[c.supplier_id].name}, vence em {fmt_date(c.end_date)})"
                for c in cfo_2027
            )
            + ".",
            [g.contract_doc(c) for c in cfo_2027],
        ),
        (
            "Qual é o valor somado dos contratos com a NuvemCerta Tecnologia?",
            f"{format_brl(sum(c.value_brl for c in nuvem))} ("
            + " + ".join(f"{c.id}: {format_brl(c.value_brl)}" for c in nuvem)
            + ").",
            [g.contract_doc(c) for c in nuvem],
        ),
        (
            "Qual contrato substituiu o C04 de vigilância, com qual fornecedor e por qual valor?",
            f"O {renewal.id}, com a {g.suppliers[renewal.supplier_id].name}, por "
            f"{format_brl(renewal.value_brl)}, de {fmt_date(renewal.start_date)} a "
            f"{fmt_date(renewal.end_date)}.",
            [g.contract_doc(renewal), "ata-m09"],
        ),
        (
            f"Quais contratos foram discutidos nas reuniões de que {g.people[helena].name} "
            "participou?",
            f"Reuniões {', '.join(m.id for m in helena_meetings)}; contratos discutidos: "
            f"{', '.join(helena_contracts)}.",
            [f"ata-{m.id.lower()}" for m in helena_meetings],
        ),
        (
            "Pela alçada vigente, quem deve aprovar um contrato de R$ 750.000,00 da área de TI?",
            f"O diretor da área (POL-COMP-02 versão {g.policies['POL-COMP-02'].current.version}"
            f": {g.rule('POL-COMP-02', 'diretor da área')}), ou seja, "
            f"{g.person(ti_director)}.",
            [g.policy_doc(g.policies["POL-COMP-02"]), g.contract_doc(ti_director_contract)],
        ),
        (
            "Qual política de TI a política de trabalho remoto manda seguir, e quanto tempo "
            "dura no máximo uma sessão de VPN?",
            "A POL-TI-02 (acesso remoto e VPN); " + g.rule("POL-TI-02", "expiram") + ".",
            [g.policy_doc(g.policies["POL-RH-02"]), g.policy_doc(g.policies["POL-TI-02"])],
        ),
        (
            "Qual é o teto anual de reembolso médico e qual operadora fornece o plano de "
            "saúde corporativo?",
            g.rule("POL-RH-03", "Teto")
            + f". Operadora: {g.suppliers[c07.supplier_id].name} (contrato {c07.id}).",
            [g.policy_doc(p) for p in m04_policies] + [g.contract_doc(c07)],
        ),
    ]


# ---------- versão vigente vs. obsoleta ----------


def version_questions(g: Golden) -> list[tuple[str, str, list[str]]]:
    def current(policy_id: str, contains: str) -> tuple[str, list[str]]:
        pol = g.policies[policy_id]
        answer = f"{g.rule(policy_id, contains)} ({pol.id}, versão vigente {pol.current.version})."
        return answer, [g.policy_doc(pol)]

    fin01 = g.policies["POL-FIN-01"]
    first = fin01.versions[0]
    return [
        ("Qual é o valor atual da diária de alimentação em viagens a trabalho?",
         *current("POL-FIN-01", "Diária")),
        ("Com quantos dias de antecedência devo solicitar minhas férias?",
         *current("POL-RH-01", "antecedência")),
        ("Até que valor um gerente de área pode aprovar um contrato?",
         *current("POL-COMP-02", "gerente da área")),
        ("Qual é o tamanho mínimo de senha exigido atualmente?",
         *current("POL-TI-01", "caracteres")),
        ("Qual é o valor máximo de um brinde que posso aceitar de um fornecedor?",
         *current("POL-JUR-01", "podem ser aceitos")),
        (
            f"Qual era o valor da diária de alimentação na versão {first.version} da "
            f"{fin01.id}?",
            f"{g.rule(fin01.id, 'Diária', first.version)} (versão {first.version}, "
            f"vigente desde {fmt_date(first.effective_from)}, hoje obsoleta).",
            [g.policy_doc(fin01, first.version)],
        ),
    ]  # fmt: skip


# ---------- sem resposta ----------


def no_answer_questions(g: Golden) -> list[tuple[str, str, list[str]]]:
    # Guard: these facts must really be absent from the world.
    assert not any("limpeza" in s.service.lower() for s in g.w.suppliers)
    assert not any(r in p.role for p in g.w.people for r in ("CEO", "Presidente"))
    assert "C16" not in g.contracts
    assert not any(
        "PLR" in r or "participação nos lucros" in r
        for p in g.w.policies
        for v in p.versions
        for r in v.rules
    )
    return [
        ("Qual é o valor do contrato de serviços de limpeza da Nexora?", NO_ANSWER, []),
        ("Quem é o CEO da Nexora Logística?", NO_ANSWER, []),
        ("Qual é o valor do contrato C16?", NO_ANSWER, []),
        ("Qual percentual de PLR foi pago aos colaboradores em 2025?", NO_ANSWER, []),
    ]


BUILDERS: dict[QuestionType, Callable[[Golden], list[tuple[str, str, list[str]]]]] = {
    "simples": simple_questions,
    "sigla": code_questions,
    "multi_hop": multi_hop_questions,
    "versao": version_questions,
    "sem_resposta": no_answer_questions,
}


def build_golden(world: World) -> list[GoldenItem]:
    g = Golden(world)
    valid_doc_ids = {s.doc_id for s in build_doc_specs(world)}
    items: list[GoldenItem] = []
    for qtype, build in BUILDERS.items():
        for question, answer, doc_ids in build(g):
            unknown = set(doc_ids) - valid_doc_ids
            if unknown:
                raise ValueError(f"unknown doc_ids {unknown} in: {question}")
            items.append(
                GoldenItem(
                    id=f"q{len(items) + 1:03d}",
                    question=question,
                    expected_answer=answer,
                    expected_doc_ids=doc_ids,
                    type=qtype,
                )
            )
    return items


def write_golden(items: list[GoldenItem], path: Path = GOLDEN_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")


def main() -> None:
    items = build_golden(load_world())
    write_golden(items)
    print(f"Wrote {len(items)} questions to {GOLDEN_PATH}: {dict(Counter(i.type for i in items))}")


if __name__ == "__main__":
    main()
