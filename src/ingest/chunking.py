"""Split documents into chunks that follow the document structure.

1. Sections start at markdown headings and at contract clauses ("Cláusula 3ª: ...", the
   headings of text extracted from PDF).
2. Each section is packed paragraph by paragraph up to `chunk_max_chars`; an oversized
   paragraph is split by lines, then hard-cut. Consecutive chunks of a section share the
   last paragraph when it fits in `chunk_overlap_chars`.
3. The text sent to the embedder is prefixed with the document title and section heading,
   so a chunk like "2.1. O valor total é R$ ..." still says which contract it belongs to.
"""

from __future__ import annotations

import re
from itertools import pairwise

from pydantic import BaseModel

from src.ingest.documents import Document

SECTION_START = re.compile(r"^(#{1,6}\s+.+|Cláusula\s+\d+.*)$", re.MULTILINE)
BLANK_LINES = re.compile(r"\n\s*\n")


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    date: str
    entity_ids: list[str]
    section: str
    position: int
    text: str

    def embedding_text(self) -> str:
        header = f"{self.title} — {self.section}" if self.section else self.title
        return f"{header}\n\n{self.text}"


def split_sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) pairs; text before the first heading has an empty heading."""
    starts = [m.start() for m in SECTION_START.finditer(text)]
    sections = []
    for begin, end in pairwise([0, *starts, len(text)]):
        block = text[begin:end].strip()
        if not block:
            continue
        first_line, _, rest = block.partition("\n")
        if SECTION_START.fullmatch(first_line):
            sections.append((first_line.lstrip("#").strip(), rest.strip()))
        else:
            sections.append(("", block))
    return [(h, b) for h, b in sections if b]


def split_units(body: str, max_chars: int) -> list[str]:
    """Paragraphs no longer than max_chars (split by lines, then hard-cut, if needed)."""
    units: list[str] = []
    for paragraph in BLANK_LINES.split(body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        for line in paragraph.splitlines():
            line = line.strip()
            units += [line[i : i + max_chars] for i in range(0, len(line), max_chars) if line]
    return units


def pack_units(units: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    chunks: list[list[str]] = []
    current: list[str] = []
    for unit in units:
        if current and len("\n\n".join([*current, unit])) > max_chars:
            chunks.append(current)
            tail = current[-1]
            fits = len(tail) <= overlap_chars and len(tail) + len(unit) + 2 <= max_chars
            current = [tail] if fits else []
        current.append(unit)
    if current:
        chunks.append(current)
    return ["\n\n".join(c) for c in chunks]


def chunk_document(doc: Document, max_chars: int, overlap_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in split_sections(doc.text):
        for text in pack_units(split_units(body, max_chars), max_chars, overlap_chars):
            position = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{position}",
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    date=doc.date,
                    entity_ids=doc.entity_ids,
                    section=heading,
                    position=position,
                    text=text,
                )
            )
    return chunks
