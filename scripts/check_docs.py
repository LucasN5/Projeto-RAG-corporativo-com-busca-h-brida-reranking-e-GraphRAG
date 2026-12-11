"""Check generated documents against world.json (no LLM, no cost).

For each document, compares the text with the facts its DocSpec gave the LLM:
- front matter: doc_id, tipo, entidades and data must match the plan;
- missing facts: values, dates, names, versions and quantities that must appear;
- values outside the world: money amounts, dates and quantities (N dias, N horas...) in the
  text that do not exist in the facts given for that document (possible contradiction or
  invented detail).

Usage: uv run python -m scripts.check_docs [--sample N] [--seed S] [--verbose]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from scripts.doc_specs import DocSpec, build_doc_specs
from scripts.make_pdfs import split_front_matter
from scripts.world_schema import load_world
from src.config import Settings, get_settings

MONEY = re.compile(r"R\$\s?\d{1,3}(?:\.\d{3})*,\d{2}")
DATE_BR = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
MONTHS_PT = {
    name: i
    for i, name in enumerate(
        [
            "janeiro",
            "fevereiro",
            "março",
            "abril",
            "maio",
            "junho",
            "julho",
            "agosto",
            "setembro",
            "outubro",
            "novembro",
            "dezembro",
        ],
        start=1,
    )
}
# "1º de agosto de 2023", "15 de março de 2024"
DATE_WRITTEN = re.compile(
    r"\b(\d{1,2})[º°o]?\s+de\s+(" + "|".join(MONTHS_PT) + r")\s+de\s+(\d{4})\b",
    re.IGNORECASE,
)
QUANTITY = re.compile(
    r"\b(\d{1,3}(?:\.\d{3})*|\d+)\s*(?:\([^)]{1,40}\)\s*)?"
    r"(dias|horas|meses|caracteres|km|anos|semanas)\b"
)


@dataclass
class DocReport:
    doc_id: str
    missing: list[str] = field(default_factory=list)
    outside_world: list[str] = field(default_factory=list)
    metadata: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.outside_world or self.metadata)


def norm_money(text: str) -> str:
    return text.replace(" ", "").replace(" ", "")


def money_in(text: str) -> set[str]:
    return {norm_money(m) for m in MONEY.findall(text)}


def dates_in(text: str) -> set[str]:
    iso = {f"{d}/{m}/{y}" for y, m, d in DATE_ISO.findall(text)}
    written = {
        f"{int(d):02d}/{MONTHS_PT[m.lower()]:02d}/{y}" for d, m, y in DATE_WRITTEN.findall(text)
    }
    return set(DATE_BR.findall(text)) | iso | written


def quantities_in(text: str) -> set[str]:
    return {f"{n.replace('.', '')} {unit}" for n, unit in QUANTITY.findall(text)}


def br(d: date) -> str:
    return d.strftime("%d/%m/%Y")


# ---------- required facts per document ----------


def _first_date(formatted: str) -> str:
    match = DATE_BR.search(formatted)
    assert match, formatted
    return match.group(0)


def _rule_facts(rules: list[str]) -> list[str]:
    text = " ".join(rules)
    return sorted(money_in(text) | quantities_in(text))


def required_facts(spec: DocSpec) -> list[str]:
    f: dict[str, Any] = spec.facts
    req: list[str] = []
    if "contract" in f:
        c = f["contract"]
        req += [
            norm_money(c["value"]),
            _first_date(c["start_date"]),
            _first_date(c["end_date"]),
            c["supplier"]["name"],
            c["approver"]["name"],
        ]
    if "policy" in f:
        p = f["policy"]
        req += [p["id"], p["version"], _first_date(p["effective_from"]), p["owner"]["name"]]
        req += _rule_facts(p["rules"])
    for p in f.get("policies", []):
        req += [p["id"], *_rule_facts(p["rules"])]
    if "meeting" in f:
        m = f["meeting"]
        req += [m["id"], *(person["name"] for person in m["participants"])]
        req += sorted(money_in(" ".join(m["decisions"])))
    return list(dict.fromkeys(req))


def fact_present(
    fact: str, text: str, text_money: set[str], text_qty: set[str], text_dates: set[str]
) -> bool:
    if fact.startswith("R$"):
        return fact in text_money
    if QUANTITY.fullmatch(fact):
        return fact in text_qty
    if DATE_BR.fullmatch(fact):
        return fact in text_dates
    return fact in text


def with_eves(dates: set[str]) -> set[str]:
    """Add the day before each date: "até 28/02" is the transition before a 01/03 start."""
    eves = {br(datetime.strptime(d, "%d/%m/%Y").date() - timedelta(days=1)) for d in dates}
    return dates | eves


# ---------- checks ----------


def check_metadata(spec: DocSpec, meta: dict[str, Any]) -> list[str]:
    expected = {
        "doc_id": spec.doc_id,
        "tipo": spec.doc_type,
        "entidades": list(spec.entity_ids),
        "data": spec.doc_date.isoformat(),
    }
    return [
        f"{key}: expected {value!r}, found {meta.get(key)!r}"
        for key, value in expected.items()
        if meta.get(key) != value
    ]


def check_document(spec: DocSpec, text: str) -> DocReport:
    meta, body = split_front_matter(text)
    report = DocReport(spec.doc_id, metadata=check_metadata(spec, meta))

    body_money, body_dates, body_qty = money_in(body), dates_in(body), quantities_in(body)
    report.missing = [
        f
        for f in required_facts(spec)
        if not fact_present(f, body, body_money, body_qty, body_dates)
    ]

    facts_text = json.dumps(spec.facts, ensure_ascii=False)
    # Contract durations are given as a number of months; make them comparable as quantities.
    facts_text += " " + " ".join(
        f"{n} meses" for n in re.findall(r'"duration_months": (\d+)', facts_text)
    )
    allowed_dates = with_eves(dates_in(facts_text) | {br(spec.doc_date)})
    report.outside_world = sorted(
        [f"valor {m}" for m in body_money - money_in(facts_text)]
        + [f"data {d}" for d in body_dates - allowed_dates]
        + [f"quantidade '{q}'" for q in body_qty - quantities_in(facts_text)]
    )
    return report


def read_document(spec: DocSpec, settings: Settings) -> str | None:
    for path in (
        settings.raw_docs_dir / f"{spec.doc_id}.md",
        settings.pdf_sources_dir / f"{spec.doc_id}.md",
    ):
        if path.exists():
            return path.read_text(encoding="utf-8")
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, help="check only N random documents")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true", help="also list documents without issues")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    specs = build_doc_specs(load_world())
    if args.sample:
        specs = random.Random(args.seed).sample(specs, min(args.sample, len(specs)))

    reports: list[DocReport] = []
    not_found: list[str] = []
    for spec in specs:
        text = read_document(spec, settings)
        if text is None:
            not_found.append(spec.doc_id)
            continue
        reports.append(check_document(spec, text))

    for r in reports:
        if r.ok and not args.verbose:
            continue
        print(f"{'OK  ' if r.ok else 'WARN'} {r.doc_id}")
        for label, items in (
            ("front matter", r.metadata),
            ("fato ausente", r.missing),
            ("fora do world", r.outside_world),
        ):
            for item in items:
                print(f"       {label}: {item}")

    n_missing = sum(bool(r.missing) for r in reports)
    n_outside = sum(bool(r.outside_world) for r in reports)
    n_meta = sum(bool(r.metadata) for r in reports)
    print(
        f"\nChecked {len(reports)} documents ({len(not_found)} not generated): "
        f"{sum(r.ok for r in reports)} clean | {n_meta} with front matter issues | "
        f"{n_missing} with missing facts | {n_outside} with values outside the world"
    )


if __name__ == "__main__":
    main()
