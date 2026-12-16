from pathlib import Path

import pytest

from src.config import Settings
from src.embedding_cache import CachedEmbedder, EmbeddingCache, cache_key
from tests.src.conftest import FakeEmbedder


class CountingProvider(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return super().embed_documents(texts)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return [self.vector(t) for t in texts]


def test_misses_call_the_provider_once_and_persist(tmp_path: Path, settings: Settings) -> None:
    path = tmp_path / "cache.npz"
    provider = CountingProvider()
    embedder = CachedEmbedder(EmbeddingCache.load(path), lambda: provider, settings)

    first = embedder.embed_documents(["férias", "reembolso", "férias"])
    assert provider.texts == ["férias", "reembolso"]

    reloaded = CachedEmbedder(EmbeddingCache.load(path), lambda: provider, settings)
    again = reloaded.embed_documents(["reembolso", "férias"])
    assert again[0] == pytest.approx(first[1], abs=1e-2)  # float16 on disk
    assert again[1] == pytest.approx(first[0], abs=1e-2)
    assert provider.texts == ["férias", "reembolso"]  # served from the file


def test_fully_cached_run_never_creates_the_provider(tmp_path: Path, settings: Settings) -> None:
    cache = EmbeddingCache(tmp_path / "cache.npz")
    cache.put(cache_key("férias", "query", settings), [1.0, 0.0, 0.0, 0.0])

    def no_key() -> CountingProvider:
        raise AssertionError("provider must not be created")

    assert CachedEmbedder(cache, no_key, settings).embed_query("férias") == [1.0, 0.0, 0.0, 0.0]


def test_query_and_document_vectors_are_cached_apart(tmp_path: Path, settings: Settings) -> None:
    assert cache_key("x", "query", settings) != cache_key("x", "document", settings)
    other_model = settings.model_copy(update={"embeddings_model": "voyage-4"})
    assert cache_key("x", "query", settings) != cache_key("x", "query", other_model)


def test_without_persist_nothing_is_written(tmp_path: Path, settings: Settings) -> None:
    path = tmp_path / "cache.npz"
    embedder = CachedEmbedder(EmbeddingCache(path), CountingProvider, settings, persist=False)
    embedder.embed_query("férias")
    assert not path.exists()
