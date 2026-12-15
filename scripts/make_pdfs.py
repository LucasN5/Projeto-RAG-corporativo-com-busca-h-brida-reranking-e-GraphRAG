"""Convert some generated Markdown documents to PDF, to exercise PDF parsing in ingestion.

For each selected document (default: all contracts, "contrato-*"):
- data/raw/<doc_id>.pdf        the PDF (no front matter, like a real scanned-in contract)
- data/raw/<doc_id>.meta.json  the front matter metadata (doc_id, tipo, titulo, entidades, data)
- data/pdf_sources/<doc_id>.md the original Markdown, moved out of data/raw so ingestion
                               only sees the PDF (kept for check_docs and to rebuild the PDF)

Usage: uv run python -m scripts.make_pdfs [--pattern "contrato-*"]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.config import get_settings

RAW_DIR = get_settings().raw_docs_dir
PDF_SOURCES_DIR = get_settings().pdf_sources_dir
DEFAULT_PATTERN = "contrato-*"

# Core PDF fonts are latin-1 only; map the few non latin-1 characters the LLM uses.
LATIN1_REPLACEMENTS = {
    "—": "-", "–": "-", "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...",
    "•": "-", "→": "->", "≤": "<=", "≥": ">=", "\u00a0": " ", "\u202f": " ",
}  # fmt: skip

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER.match(text)
    if not match:
        raise ValueError("document has no front matter")
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        key, _, raw = line.partition(":")
        raw = raw.strip()
        meta[key.strip()] = json.loads(raw) if raw[:1] in '["' else raw
    return meta, text[match.end() :].lstrip("\n")


def to_latin1(text: str) -> str:
    for src, dst in LATIN1_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def strip_inline_markdown(text: str) -> str:
    return re.sub(
        r"\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`", lambda m: next(g for g in m.groups() if g), text
    )


def _table_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        cells = [strip_inline_markdown(c.strip()) for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue  # header separator
        rows.append(cells)
    return rows


def _write_block(pdf: FPDF, height: float, text: str) -> None:
    # multi_cell leaves the cursor at the right margin by default; go back to the next line.
    pdf.multi_cell(0, height, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def render_pdf(title: str, body: str) -> FPDF:
    pdf = FPDF(format="A4")
    pdf.set_title(to_latin1(title))
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    lines = to_latin1(body).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            pdf.set_font("Helvetica", size=9)
            with pdf.table() as table:
                for row in _table_rows(block):
                    table.row(row)
            pdf.ln(3)
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)", line)
        if heading:
            size = {1: 16, 2: 13, 3: 11}.get(len(heading.group(1)), 11)
            pdf.set_font("Helvetica", style="B", size=size)
            _write_block(pdf, size * 0.6, strip_inline_markdown(heading.group(2)))
            pdf.ln(2)
        elif line.strip():
            pdf.set_font("Helvetica", size=10)
            text = re.sub(r"^\s*[-*]\s+", "- ", line)
            _write_block(pdf, 5, strip_inline_markdown(text))
        else:
            pdf.ln(3)
        i += 1
    return pdf


def convert(md_path: Path, raw_dir: Path = RAW_DIR, sources_dir: Path = PDF_SOURCES_DIR) -> Path:
    meta, body = split_front_matter(md_path.read_text(encoding="utf-8"))
    doc_id = meta["doc_id"]
    pdf_path = raw_dir / f"{doc_id}.pdf"
    render_pdf(meta.get("titulo", doc_id), body).output(str(pdf_path))
    (raw_dir / f"{doc_id}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sources_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(md_path, sources_dir / md_path.name)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN, help="glob of doc_ids to convert")
    args = parser.parse_args()
    sources = sorted(RAW_DIR.glob(f"{args.pattern}.md"))
    for md in sources:
        print(f"  pdf {convert(md)}")
    print(f"Converted {len(sources)} documents to PDF.")


if __name__ == "__main__":
    main()
