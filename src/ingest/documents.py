"""Load source documents: markdown with front matter, and PDFs with a .meta.json sidecar."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pypdf import PdfReader

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


class Document(BaseModel):
    doc_id: str
    doc_type: str
    title: str
    date: str
    entity_ids: list[str]
    text: str
    source: str


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split `---` front matter (one `key: value` per line, JSON for lists/strings)."""
    match = FRONT_MATTER.match(text)
    if not match:
        raise ValueError("document has no front matter")
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        key, _, raw = line.partition(":")
        raw = raw.strip()
        meta[key.strip()] = json.loads(raw) if raw[:1] in '["' else raw
    return meta, text[match.end() :].lstrip("\n")


def _document(meta: dict[str, Any], text: str, source: Path) -> Document:
    return Document(
        doc_id=meta["doc_id"],
        doc_type=meta["tipo"],
        title=meta["titulo"],
        date=str(meta["data"]),
        entity_ids=list(meta["entidades"]),
        text=text.strip(),
        source=source.as_posix(),
    )


def load_markdown(path: Path) -> Document:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    return _document(meta, body, path)


def pdf_text(path: Path) -> str:
    pages = (page.extract_text() or "" for page in PdfReader(path).pages)
    return "\n\n".join(p.strip() for p in pages if p.strip())


def load_pdf(path: Path) -> Document:
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return _document(meta, pdf_text(path), path)


def load_documents(directory: Path) -> list[Document]:
    """All .md and .pdf documents in the directory, sorted by doc_id."""
    docs = [load_markdown(p) for p in directory.glob("*.md")]
    docs += [load_pdf(p) for p in directory.glob("*.pdf")]
    ids = [d.doc_id for d in docs]
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        raise ValueError(f"duplicated doc_id in {directory}: {duplicated}")
    return sorted(docs, key=lambda d: d.doc_id)
