"""BM25 as Qdrant sparse vectors.

Documents carry the BM25 term-frequency part, computed here:
    tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
and Qdrant multiplies by the IDF of each term at query time (sparse vector with the IDF
modifier). Query vectors are just the query terms with weight 1. The sum over matching
terms is the BM25 score.

Tokens are lowercased and accent-free. Identifiers such as "POL-TI-01", "C04" or
"R$ 750.000,00" are kept whole and also split into parts, so "pol-ti-01" matches both the
full code and its pieces.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter

from qdrant_client.http import models

from src.config import Settings

TOKEN = re.compile(r"[a-z0-9]+(?:[-./,][a-z0-9]+)*")
PART = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "ao",
        "aos",
        "as",
        "ate",
        "com",
        "como",
        "da",
        "das",
        "de",
        "dela",
        "dele",
        "deles",
        "do",
        "dos",
        "e",
        "ela",
        "ele",
        "eles",
        "em",
        "entre",
        "era",
        "essa",
        "esse",
        "esta",
        "este",
        "eu",
        "foi",
        "for",
        "ha",
        "isso",
        "isto",
        "ja",
        "la",
        "mais",
        "mas",
        "me",
        "mesmo",
        "meu",
        "minha",
        "muito",
        "na",
        "nao",
        "nas",
        "nem",
        "no",
        "nos",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelas",
        "pelo",
        "pelos",
        "por",
        "qual",
        "quais",
        "quando",
        "que",
        "quem",
        "se",
        "sem",
        "ser",
        "seu",
        "seus",
        "sua",
        "suas",
        "so",
        "sobre",
        "tambem",
        "te",
        "tem",
        "um",
        "uma",
        "umas",
        "uns",
        "voce",
    ]
)


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN.finditer(normalize(text)):
        word = match.group(0)
        parts = PART.findall(word)
        if len(parts) > 1:
            tokens.append(word)
        tokens.extend(p for p in parts if p not in STOPWORDS)
    return tokens


def term_index(term: str) -> int:
    """Stable 32-bit id for a term (sparse vector index)."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "big")


def _sparse(weights: dict[int, float]) -> models.SparseVector:
    indices = sorted(weights)
    return models.SparseVector(indices=indices, values=[weights[i] for i in indices])


class Bm25Encoder:
    def __init__(self, avg_doc_len: float, settings: Settings) -> None:
        self.avg_doc_len = max(avg_doc_len, 1.0)
        self.k1 = settings.bm25_k1
        self.b = settings.bm25_b

    @classmethod
    def fit(cls, texts: list[str], settings: Settings) -> Bm25Encoder:
        lengths = [len(tokenize(t)) for t in texts]
        return cls(sum(lengths) / len(lengths) if lengths else 1.0, settings)

    def encode_document(self, text: str) -> models.SparseVector:
        tokens = tokenize(text)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_doc_len)
        weights: dict[int, float] = {}
        for term, tf in Counter(tokens).items():
            index = term_index(term)
            weights[index] = weights.get(index, 0.0) + tf * (self.k1 + 1) / (tf + norm)
        return _sparse(weights)


def encode_query(text: str) -> models.SparseVector:
    return _sparse({term_index(t): 1.0 for t in set(tokenize(text))})
