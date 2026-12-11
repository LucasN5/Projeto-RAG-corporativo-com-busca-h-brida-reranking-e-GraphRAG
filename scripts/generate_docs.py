"""Generate the corporate documents in data/raw/ from world.json, via LLM (Haiku).

Idempotent: documents already in data/raw/ are skipped. Every call goes through src/costs.py.

Usage:
  uv run python -m scripts.generate_docs --dry-run          # plan + worst-case estimate, no calls
  uv run python -m scripts.generate_docs --sample           # one document of each type
  uv run python -m scripts.generate_docs --tipo ata --limit 3
  uv run python -m scripts.generate_docs                    # everything still missing
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.doc_specs import DOC_TYPES, DocSpec, build_doc_specs
from scripts.world_schema import load_world
from src.config import Settings, get_settings
from src.costs import BudgetedMessages, BudgetExceededError, CostTracker, make_anthropic_client

SCRIPT_NAME = "generate_docs"

SYSTEM_PROMPT = """\
Você redige documentos internos da Nexora Logística S.A., empresa de transporte rodoviário \
de cargas e armazenagem com sede em Campinas/SP.

Regras obrigatórias:
- Escreva em português do Brasil, em Markdown, com tom corporativo realista.
- Use EXATAMENTE os fatos fornecidos em FATOS (nomes, cargos, valores, datas, versões, regras, \
códigos). Não altere nem arredonde nenhum deles.
- Não invente valores monetários, percentuais, prazos, datas, nomes de pessoas ou de empresas \
que não estejam nos FATOS. Texto descritivo genérico (contexto, objetivos, responsabilidades) \
é permitido, desde que não contradiga os FATOS.
- Cite códigos de políticas (ex.: POL-RH-01), contratos (ex.: C07) e reuniões (ex.: M03) \
exatamente como aparecem nos FATOS.
- Não mencione fatos posteriores à data do documento.
- Responda apenas com o corpo do documento (sem front matter e sem bloco ```markdown)."""

TYPE_DESCRIPTIONS = {
    "politica": "documento oficial de política interna",
    "contrato": "contrato de prestação de serviços/fornecimento",
    "ata": "ata de reunião",
    "manual": "manual de procedimento interno",
    "faq": "FAQ (perguntas frequentes) do RH para colaboradores",
    "comunicado": "comunicado interno",
}


@dataclass(frozen=True)
class GenerationResult:
    doc_id: str
    words: int
    cost_usd: float
    warnings: tuple[str, ...]


def build_prompt(spec: DocSpec, settings: Settings) -> str:
    instructions = "\n".join(f"- {i}" for i in spec.extra_instructions)
    facts = json.dumps(spec.facts, ensure_ascii=False, indent=2)
    return (
        f"Tipo de documento: {TYPE_DESCRIPTIONS[spec.doc_type]}\n"
        f"Título: {spec.title}\n"
        f"Data do documento: {spec.doc_date.strftime('%d/%m/%Y')}\n"
        f"Tamanho: entre {settings.docs_min_words} e {settings.docs_max_words} palavras.\n\n"
        f"Instruções específicas:\n{instructions}\n\n"
        f"FATOS:\n{facts}"
    )


def front_matter(spec: DocSpec) -> str:
    entities = ", ".join(json.dumps(e) for e in spec.entity_ids)
    return (
        "---\n"
        f"doc_id: {json.dumps(spec.doc_id)}\n"
        f"tipo: {json.dumps(spec.doc_type)}\n"
        f"titulo: {json.dumps(spec.title, ensure_ascii=False)}\n"
        f"entidades: [{entities}]\n"
        f"data: {spec.doc_date.isoformat()}\n"
        "---\n\n"
    )


def extract_text(response: Any) -> str:
    if response.stop_reason == "refusal":
        raise RuntimeError("model refused")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("output truncated (max_tokens); raise docs_max_tokens")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return re.sub(r"^```(?:markdown)?\s*\n|\n```\s*$", "", text).strip()


def quality_warnings(spec: DocSpec, body: str, settings: Settings) -> list[str]:
    warnings = []
    words = len(body.split())
    low, high = settings.docs_min_words, settings.docs_max_words
    if not low <= words <= high:
        warnings.append(f"{words} words (expected {low}-{high})")
    coded = [e for e in spec.entity_ids if e.startswith(("POL-", "C", "M"))]
    missing = [e for e in coded if e not in body]
    if missing:
        warnings.append(f"codes not cited in text: {missing}")
    return warnings


def doc_path(spec: DocSpec, settings: Settings) -> Path:
    return settings.raw_docs_dir / f"{spec.doc_id}.md"


def already_generated(spec: DocSpec, settings: Settings) -> bool:
    """Generated as Markdown, or already converted to PDF by scripts/make_pdfs.py."""
    return (
        doc_path(spec, settings).exists()
        or (settings.raw_docs_dir / f"{spec.doc_id}.pdf").exists()
        or (settings.pdf_sources_dir / f"{spec.doc_id}.md").exists()
    )


def generate_one(spec: DocSpec, messages: BudgetedMessages, settings: Settings) -> GenerationResult:
    cost_before = messages.tracker.run_cost
    response = messages.create(
        model=settings.docs_model,
        max_tokens=settings.docs_max_tokens,
        output_config={"effort": settings.docs_effort},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(spec, settings)}],
    )
    body = extract_text(response)
    path = doc_path(spec, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(front_matter(spec) + body + "\n", encoding="utf-8")
    tmp.replace(path)
    return GenerationResult(
        doc_id=spec.doc_id,
        words=len(body.split()),
        cost_usd=messages.tracker.run_cost - cost_before,
        warnings=tuple(quality_warnings(spec, body, settings)),
    )


def select_specs(
    specs: list[DocSpec], types: list[str] | None, limit: int | None, sample: bool
) -> list[DocSpec]:
    chosen = [s for s in specs if not types or s.doc_type in types]
    if sample:
        chosen = [
            max((s for s in chosen if s.doc_type == t), key=lambda s: len(s.entity_ids))
            for t in DOC_TYPES
            if any(s.doc_type == t for s in chosen)
        ]
    return chosen[:limit] if limit is not None else chosen


def worst_case_estimate(specs: list[DocSpec], tracker: CostTracker) -> float:
    s = tracker.settings
    total = 0.0
    for spec in specs:
        input_tokens = int(len(SYSTEM_PROMPT + build_prompt(spec, s)) / s.chars_per_token_estimate)
        total += tracker.estimate_call_cost(s.docs_model, input_tokens, s.docs_max_tokens)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--tipo", action="append", choices=DOC_TYPES, help="filter by type")
    parser.add_argument("--limit", type=int, help="max documents to generate in this run")
    parser.add_argument("--sample", action="store_true", help="one document per type")
    parser.add_argument("--dry-run", action="store_true", help="show plan, make no calls")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    tracker = CostTracker(SCRIPT_NAME, settings)
    all_specs = build_doc_specs(load_world())
    pending_all = [s for s in all_specs if not already_generated(s, settings)]
    pending = select_specs(pending_all, args.tipo, args.limit, args.sample)

    by_type = Counter(s.doc_type for s in all_specs)
    print(f"Plan: {len(all_specs)} documents {dict(by_type)}")
    print(f"Already generated: {len(all_specs) - len(pending_all)} | selected now: {len(pending)}")
    print(f"Worst-case cost of selection: US$ {worst_case_estimate(pending, tracker):.4f}")
    if args.dry_run:
        for s in pending:
            print(f"  {s.doc_id}  ({s.doc_type}, {s.doc_date})")
        return

    messages = BudgetedMessages(make_anthropic_client(settings), tracker)
    results: list[GenerationResult] = []
    try:
        for spec in pending:
            try:
                result = generate_one(spec, messages, settings)
            except BudgetExceededError:
                raise
            except RuntimeError as exc:
                print(f"  FAIL {spec.doc_id}: {exc}")
                continue
            results.append(result)
            flag = f"  ⚠ {'; '.join(result.warnings)}" if result.warnings else ""
            print(f"  ok {result.doc_id}: {result.words} words, US$ {result.cost_usd:.4f}{flag}")
    except BudgetExceededError as exc:
        print(f"STOPPED: {exc}")
    finally:
        if results:
            avg = sum(r.cost_usd for r in results) / len(results)
            remaining = len(pending_all) - len(results)
            print(
                f"Average US$ {avg:.4f}/doc -> estimate for the {remaining} remaining: "
                f"US$ {avg * remaining:.2f}"
            )
        print(tracker.report())


if __name__ == "__main__":
    main()
