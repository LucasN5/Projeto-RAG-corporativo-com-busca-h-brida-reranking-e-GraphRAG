"""Embedding cache committed to the repository, so CI and fresh clones need no API key.

Vectors are keyed by sha256(model | dimension | input_type | text) and stored in float16 in
`embeddings_cache_path` (a compressed .npz, ~2.5 MB for the corpus and the golden questions).
float16 changes cosine similarities by ~1e-3, far below the gaps that decide rankings.

CachedEmbedder answers from the cache and calls the provider only for misses; the provider
client is created on the first miss, so a fully cached run never needs EMBEDDINGS_API_KEY.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import Settings, get_settings


class QueryEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


def cache_key(text: str, input_type: str, settings: Settings) -> str:
    raw = f"{settings.embeddings_model}|{settings.embeddings_dim}|{input_type}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path, vectors: dict[str, np.ndarray] | None = None) -> None:
        self.path = path
        self._vectors = vectors or {}
        self.dirty = False

    @classmethod
    def load(cls, path: Path) -> EmbeddingCache:
        if not path.exists():
            return cls(path)
        with np.load(path) as data:
            keys = [str(k) for k in data["keys"]]
            matrix = data["vectors"]
        return cls(path, dict(zip(keys, matrix, strict=True)))

    def __len__(self) -> int:
        return len(self._vectors)

    def get(self, key: str) -> list[float] | None:
        vector = self._vectors.get(key)
        return None if vector is None else vector.astype(np.float32).tolist()

    def put(self, key: str, vector: list[float]) -> None:
        self._vectors[key] = np.asarray(vector, dtype=np.float16)
        self.dirty = True

    def save(self) -> None:
        """Sorted by key; written only when something changed (the file is committed)."""
        if not self.dirty:
            return
        keys = sorted(self._vectors)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, keys=np.array(keys), vectors=np.stack([self._vectors[k] for k in keys])
        )
        tmp.replace(self.path)
        self.dirty = False


class CachedEmbedder:
    def __init__(
        self,
        cache: EmbeddingCache,
        provider: Callable[[], QueryEmbedder],
        settings: Settings | None = None,
        persist: bool = True,
    ) -> None:
        """persist=False keeps new vectors in memory only (the API must not write the repo)."""
        self.cache = cache
        self._provider_factory = provider
        self._provider: QueryEmbedder | None = None
        self._settings = settings or get_settings()
        self._persist = persist
        self.hits = 0
        self.misses = 0

    def _provider_or_create(self) -> QueryEmbedder:
        if self._provider is None:
            self._provider = self._provider_factory()
        return self._provider

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        keys = [cache_key(t, input_type, self._settings) for t in texts]
        found = {k: v for k in set(keys) if (v := self.cache.get(k)) is not None}
        missing = sorted({t for t, k in zip(texts, keys, strict=True) if k not in found})
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if missing:
            provider = self._provider_or_create()
            if input_type == "document":
                vectors = provider.embed_documents(missing)
            else:
                vectors = provider.embed_queries(missing)
            for text, vector in zip(missing, vectors, strict=True):
                key = cache_key(text, input_type, self._settings)
                self.cache.put(key, vector)
                found[key] = vector
            if self._persist:
                self.cache.save()
        return [found[k] for k in keys]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "query")
