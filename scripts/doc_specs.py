"""Deterministic plan of documents derived from world.json.

Each DocSpec carries the facts the LLM must use and the metadata for the front matter.
doc_ids are deterministic so the golden dataset can reference them without reading texts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from scripts.world_schema import Contract, Meeting, Person, Policy, PolicyVersion, World

DocType = Literal["politica", "contrato", "ata", "manual", "faq", "comunicado"]
DOC_TYPES: tuple[DocType, ...] = ("politica", "contrato", "ata", "manual", "faq", "comunicado")

ID_PATTERN = re.compile(r"\b(POL-(?:RH|FIN|TI|COMP|JUR)-\d{2}|C\d{2}|M\d{2})\b")
POLICY_NOTICE_LEAD_DAYS = 10
MEETING_NOTICE_LAG_DAYS = 3

MONTHS_PT = [
    "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
]  # fmt: skip


@dataclass(frozen=True)
class DocSpec:
    doc_id: str
    doc_type: DocType
    title: str
    doc_date: date
    entity_ids: tuple[str, ...]
    facts: dict[str, Any]
    extra_instructions: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FaqTopic:
    slug: str
    title: str
    policy_ids: tuple[str, ...]
    contract_ids: tuple[str, ...] = ()


FAQ_TOPICS: tuple[FaqTopic, ...] = (
    FaqTopic("ferias", "FAQ de RH — Férias e banco de horas", ("POL-RH-01",)),
    FaqTopic("trabalho-remoto", "FAQ de RH — Trabalho remoto", ("POL-RH-02", "POL-TI-02")),
    FaqTopic(
        "reembolso-medico",
        "FAQ de RH — Plano de saúde e reembolso médico",
        ("POL-RH-03",),
        ("C07",),
    ),
    FaqTopic("indicacao", "FAQ de RH — Recrutamento e indicação premiada", ("POL-RH-04",)),
    FaqTopic("beneficios", "FAQ de RH — Benefícios", ("POL-RH-02", "POL-RH-03"), ("C06", "C07")),
    FaqTopic("viagens", "FAQ de RH — Viagens a trabalho", ("POL-FIN-01", "POL-FIN-03")),
    FaqTopic(
        "novos-colaboradores",
        "FAQ de RH — Guia para novos colaboradores",
        ("POL-RH-01", "POL-RH-02", "POL-TI-01", "POL-TI-04", "POL-JUR-01", "POL-JUR-04"),
    ),
    FaqTopic(
        "despesas",
        "FAQ de RH — Despesas do dia a dia: cartão, compras emergenciais e viagens",
        ("POL-FIN-03", "POL-COMP-03", "POL-FIN-01"),
    ),
    FaqTopic("conduta", "FAQ de RH — Ética e conduta", ("POL-JUR-01", "POL-JUR-04", "POL-TI-04")),
)


# ---------- formatting helpers ----------


def format_brl(value: float) -> str:
    text = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {text}"


def format_date_pt(d: date) -> str:
    return f"{d.day:02d}/{d.month:02d}/{d.year} ({d.day} de {MONTHS_PT[d.month - 1]} de {d.year})"


def slug(text: str) -> str:
    return text.lower().replace(".", "-")


def ids_in_text(texts: list[str]) -> set[str]:
    return {m for t in texts for m in ID_PATTERN.findall(t)}


# ---------- lookups ----------


class WorldIndex:
    def __init__(self, world: World) -> None:
        self.world = world
        self.areas = {a.id: a for a in world.areas}
        self.people = {p.id: p for p in world.people}
        self.suppliers = {s.id: s for s in world.suppliers}
        self.contracts = {c.id: c for c in world.contracts}
        self.policies = {p.id: p for p in world.policies}

    def person_facts(self, person_id: str) -> dict[str, Any]:
        p: Person = self.people[person_id]
        facts: dict[str, Any] = {
            "name": p.name,
            "role": p.role,
            "area": self.areas[p.area_id].name,
        }
        if p.manager_id:
            facts["manager"] = self.people[p.manager_id].name
        return facts

    def version_facts(self, policy: Policy, version: PolicyVersion) -> dict[str, Any]:
        return {
            "version": version.version,
            "effective_from": format_date_pt(version.effective_from),
            "rules": list(version.rules),
        }

    def policy_facts(self, policy: Policy, version: PolicyVersion | None = None) -> dict[str, Any]:
        v = version or policy.current
        return {
            "id": policy.id,
            "title": policy.title,
            "area": self.areas[policy.area_id].name,
            "owner": self.person_facts(policy.owner_id),
            **self.version_facts(policy, v),
        }

    def contract_facts(self, contract: Contract) -> dict[str, Any]:
        supplier = self.suppliers[contract.supplier_id]
        months = _months_between(contract.start_date, contract.end_date)
        return {
            "id": contract.id,
            "description": contract.description,
            "supplier": {"name": supplier.name, "service": supplier.service},
            "value": format_brl(contract.value_brl),
            "start_date": format_date_pt(contract.start_date),
            "end_date": format_date_pt(contract.end_date),
            "duration_months": months,
            "approver": self.person_facts(contract.approver_id),
            "managing_area": self.areas[contract.area_id].name,
        }

    def meeting_facts(self, meeting: Meeting) -> dict[str, Any]:
        return {
            "id": meeting.id,
            "title": meeting.title,
            "date": format_date_pt(meeting.date),
            "participants": [self.person_facts(p) for p in meeting.participant_ids],
            "contracts_discussed": [
                self.contract_facts(self.contracts[c]) for c in meeting.contract_ids
            ],
            "policies_discussed": [
                self.policy_facts(self.policies[p], _version_at(self.policies[p], meeting.date))
                for p in meeting.policy_ids
            ],
            "decisions": list(meeting.decisions),
        }

    def people_named_in(self, texts: list[str]) -> set[str]:
        return {p.id for p in self.world.people if any(p.name in t for t in texts)}


def _months_between(start: date, end: date) -> int:
    """Whole months of a contract whose last day is `end` (inclusive)."""
    after = end + timedelta(days=1)
    months = (after.year - start.year) * 12 + (after.month - start.month)
    return months - 1 if after.day < start.day else months


def _version_at(policy: Policy, when: date) -> PolicyVersion:
    """Version in force on a given date (or the first one, if the meeting precedes all)."""
    in_force = [v for v in policy.versions if v.effective_from <= when]
    return in_force[-1] if in_force else policy.versions[0]


def _entities(*groups: object) -> tuple[str, ...]:
    ids: set[str] = set()
    for g in groups:
        if isinstance(g, str):
            ids.add(g)
        elif isinstance(g, (set, list, tuple)):
            ids.update(str(x) for x in g)
    return tuple(sorted(ids))


# ---------- builders per document type ----------


def policy_doc_id(policy: Policy, version: PolicyVersion) -> str:
    return f"{slug(policy.id)}-v{slug(version.version)}"


def policy_docs(ix: WorldIndex) -> list[DocSpec]:
    specs = []
    for pol in ix.world.policies:
        for i, v in enumerate(pol.versions):
            facts = ix.policy_facts(pol, v)
            previous = pol.versions[:i]
            if previous:
                facts["version_history"] = [
                    {"version": p.version, "effective_from": format_date_pt(p.effective_from)}
                    for p in previous
                ]
            instructions = [
                "Inclua um cabeçalho com código, título, versão, data de vigência e responsável.",
                "Escreva as regras como itens numerados do documento oficial da política.",
            ]
            if previous:
                instructions.append(
                    "Inclua uma tabela 'Histórico de versões' listando apenas versão e data de "
                    "vigência de cada versão anterior e da atual; não descreva o conteúdo das "
                    "versões anteriores."
                )
            specs.append(
                DocSpec(
                    doc_id=policy_doc_id(pol, v),
                    doc_type="politica",
                    title=f"{pol.id} — {pol.title} (versão {v.version})",
                    doc_date=v.effective_from,
                    entity_ids=_entities(pol.id, pol.owner_id, ids_in_text(list(v.rules))),
                    facts={"policy": facts},
                    extra_instructions=tuple(instructions),
                )
            )
    return specs


def contract_docs(ix: WorldIndex) -> list[DocSpec]:
    specs = []
    for c in ix.world.contracts:
        alcada = _version_at(ix.policies["POL-COMP-02"], c.start_date)
        facts = {
            "contract": ix.contract_facts(c),
            "approval_policy": ix.policy_facts(ix.policies["POL-COMP-02"], alcada),
        }
        specs.append(
            DocSpec(
                doc_id=f"contrato-{c.id.lower()}",
                doc_type="contrato",
                title=f"Contrato {c.id} — {ix.suppliers[c.supplier_id].name}",
                doc_date=c.start_date,
                entity_ids=_entities(c.id, c.supplier_id, c.approver_id, "POL-COMP-02"),
                facts=facts,
                extra_instructions=(
                    "Redija como instrumento contratual entre a Nexora Logística S.A. e o "
                    "fornecedor, com cláusulas numeradas (objeto, valor, vigência, obrigações, "
                    "rescisão, confidencialidade, proteção de dados).",
                    "Inclua uma tabela-resumo com número do contrato, fornecedor, valor total, "
                    "início, término e aprovador.",
                    "Mencione que a aprovação seguiu a alçada da POL-COMP-02 na versão informada.",
                ),
            )
        )
    return specs


def meeting_docs(ix: WorldIndex) -> list[DocSpec]:
    specs = []
    for m in ix.world.meetings:
        specs.append(
            DocSpec(
                doc_id=f"ata-{m.id.lower()}",
                doc_type="ata",
                title=f"Ata de reunião {m.id} — {m.title}",
                doc_date=m.date,
                entity_ids=_entities(
                    m.id,
                    m.participant_ids,
                    m.contract_ids,
                    m.policy_ids,
                    [ix.contracts[c].supplier_id for c in m.contract_ids],
                    ix.people_named_in(list(m.decisions)),
                ),  # fmt: skip
                facts={"meeting": ix.meeting_facts(m)},
                extra_instructions=(
                    "Estruture como ata: cabeçalho (número, data, participantes com cargos), "
                    "pauta, discussão por item, decisões e encaminhamentos.",
                    "A discussão deve citar pelo nome os participantes e os códigos dos contratos "
                    "e políticas discutidos.",
                    "As decisões devem aparecer exatamente como fornecidas, "
                    "sem acrescentar outras.",
                ),
            )
        )
    return specs


def manual_docs(ix: WorldIndex) -> list[DocSpec]:
    specs = []
    for pol in ix.world.policies:
        v = pol.current
        specs.append(
            DocSpec(
                doc_id=f"manual-{slug(pol.id)}",
                doc_type="manual",
                title=f"Manual de procedimento — {pol.title}",
                doc_date=v.effective_from,
                entity_ids=_entities(pol.id, pol.owner_id, ids_in_text(list(v.rules))),
                facts={"policy": ix.policy_facts(pol)},
                extra_instructions=(
                    "Escreva um manual passo a passo para colaboradores aplicarem a política "
                    "(quem faz o quê, em que ordem), citando o código e a versão da política.",
                    "Inclua uma seção de dúvidas frequentes curtas e um contato (o responsável).",
                ),
            )
        )
    for c in ix.world.contracts:
        specs.append(
            DocSpec(
                doc_id=f"manual-contrato-{c.id.lower()}",
                doc_type="manual",
                title=f"Manual de gestão do contrato {c.id}",
                doc_date=c.start_date,
                entity_ids=_entities(c.id, c.supplier_id, c.approver_id),
                facts={"contract": ix.contract_facts(c)},
                extra_instructions=(
                    "Escreva um manual operacional de gestão do contrato para a área gestora: "
                    "como acionar o fornecedor, acompanhar entregas, conferir notas fiscais e "
                    "preparar a renovação antes do término.",
                    "Inclua uma tabela com os dados principais do contrato.",
                ),
            )
        )
    return specs


def faq_docs(ix: WorldIndex) -> list[DocSpec]:
    specs = []
    for topic in FAQ_TOPICS:
        policies = [ix.policies[p] for p in topic.policy_ids]
        contracts = [ix.contracts[c] for c in topic.contract_ids]
        dates = [p.current.effective_from for p in policies] + [c.start_date for c in contracts]
        specs.append(
            DocSpec(
                doc_id=f"faq-rh-{topic.slug}",
                doc_type="faq",
                title=topic.title,
                doc_date=max(dates),
                entity_ids=_entities(
                    topic.policy_ids,
                    topic.contract_ids,
                    [c.supplier_id for c in contracts],
                    [p.owner_id for p in policies],
                ),  # fmt: skip
                facts={
                    "policies": [ix.policy_facts(p) for p in policies],
                    "contracts": [ix.contract_facts(c) for c in contracts],
                },
                extra_instructions=(
                    "Escreva no formato pergunta e resposta (de 8 a 15 perguntas), em linguagem "
                    "simples, citando o código e a versão vigente da política em cada resposta.",
                ),
            )
        )
    return specs


def notice_docs(ix: WorldIndex) -> list[DocSpec]:
    specs = []
    for pol in ix.world.policies:
        for i, v in enumerate(pol.versions):
            facts: dict[str, Any] = {"policy": ix.policy_facts(pol, v)}
            if i > 0:
                facts["previous_version"] = ix.version_facts(pol, pol.versions[i - 1])
            instructions = [
                "Escreva um comunicado interno assinado pelo responsável anunciando a "
                "publicação desta versão da política e sua data de vigência.",
            ]
            if i > 0:
                instructions.append(
                    "Explique o que muda em relação à versão anterior, usando os dados de "
                    "previous_version, e deixe claro que a versão anterior deixa de valer."
                )
            specs.append(
                DocSpec(
                    doc_id=f"comunicado-{policy_doc_id(pol, v)}",
                    doc_type="comunicado",
                    title=f"Comunicado — {pol.id} versão {v.version}",
                    doc_date=v.effective_from - timedelta(days=POLICY_NOTICE_LEAD_DAYS),
                    entity_ids=_entities(pol.id, pol.owner_id, ids_in_text(list(v.rules))),
                    facts=facts,
                    extra_instructions=tuple(instructions),
                )
            )
    for c in ix.world.contracts:
        specs.append(
            DocSpec(
                doc_id=f"comunicado-contrato-{c.id.lower()}",
                doc_type="comunicado",
                title=f"Comunicado — novo contrato {c.id}",
                doc_date=c.start_date,
                entity_ids=_entities(c.id, c.supplier_id, c.approver_id),
                facts={"contract": ix.contract_facts(c)},
                extra_instructions=(
                    "Escreva um comunicado interno da área gestora informando os colaboradores "
                    "sobre o início do contrato, o que muda para eles e a quem recorrer.",
                ),
            )
        )
    for m in ix.world.meetings:
        specs.append(
            DocSpec(
                doc_id=f"comunicado-{m.id.lower()}",
                doc_type="comunicado",
                title=f"Comunicado — decisões da reunião {m.id}",
                doc_date=m.date + timedelta(days=MEETING_NOTICE_LAG_DAYS),
                entity_ids=_entities(
                    m.id,
                    m.participant_ids,
                    m.contract_ids,
                    m.policy_ids,
                    ix.people_named_in(list(m.decisions)),
                ),  # fmt: skip
                facts={"meeting": ix.meeting_facts(m)},
                extra_instructions=(
                    "Escreva um comunicado interno resumindo as decisões da reunião para toda a "
                    "empresa, citando os participantes, contratos e políticas envolvidos.",
                ),
            )
        )
    return specs


BUILDERS = (policy_docs, contract_docs, meeting_docs, manual_docs, faq_docs, notice_docs)


def build_doc_specs(world: World) -> list[DocSpec]:
    ix = WorldIndex(world)
    specs = [spec for build in BUILDERS for spec in build(ix)]
    ids = [s.doc_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc_id in document plan")
    return specs
