"""Dense embeddings via Voyage AI, with budget control and rate pacing on every call."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from voyageai.error import RateLimitError

from src.config import Settings, get_settings
from src.costs import BudgetedEmbeddings, CostTracker, estimate_tokens, make_voyage_client
from src.embedding_cache import CachedEmbedder, EmbeddingCache

WINDOW_S = 61.0  # one minute plus a margin, so the provider's window has surely rolled


class EmbeddingsRateLimitError(RuntimeError):
    """The provider kept refusing calls for rate limit after all retries."""


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class RateLimiter:
    """Sliding one-minute window over requests and tokens; wait() blocks until both fit."""

    def __init__(
        self,
        requests_per_minute: int,
        tokens_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[tuple[float, int]] = deque()

    def _expire(self, now: float) -> None:
        while self._calls and now - self._calls[0][0] >= WINDOW_S:
            self._calls.popleft()

    def _fits(self, tokens: int) -> bool:
        used = sum(t for _, t in self._calls)
        return len(self._calls) < self.requests_per_minute and (
            not self._calls or used + tokens <= self.tokens_per_minute
        )

    def wait_full_window(self) -> float:
        """The provider refused for rate limit: wait a whole window before trying again."""
        self._sleep(WINDOW_S)
        self._calls.clear()
        return WINDOW_S

    def wait(self, tokens: int) -> float:
        """Block until a call of `tokens` fits, register it, and return the seconds waited."""
        waited = 0.0
        self._expire(self._clock())
        while not self._fits(tokens):
            delay = WINDOW_S - (self._clock() - self._calls[0][0])
            self._sleep(max(delay, 0.0))
            waited += max(delay, 0.0)
            self._expire(self._clock())
        self._calls.append((self._clock(), tokens))
        return waited


def token_batches(
    texts: list[str], max_items: int, max_tokens: int, chars_per_token: float
) -> Iterator[list[str]]:
    """Consecutive batches within both the item limit and the estimated token limit."""
    batch: list[str] = []
    batch_tokens = 0
    for text in texts:
        tokens = estimate_tokens(text, chars_per_token)
        if batch and (len(batch) >= max_items or batch_tokens + tokens > max_tokens):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(text)
        batch_tokens += tokens
    if batch:
        yield batch


def make_rate_limiter(settings: Settings | None = None) -> RateLimiter:
    s = settings or get_settings()
    return RateLimiter(s.embeddings_requests_per_minute, s.embeddings_tokens_per_minute)


class VoyageEmbedder:
    """Documents and queries use different input_type: Voyage adds a retrieval prompt."""

    def __init__(
        self,
        embeddings: BudgetedEmbeddings,
        limiter: RateLimiter,
        settings: Settings | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self._embeddings = embeddings
        self._limiter = limiter
        self._settings = settings or get_settings()
        self._progress = progress

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        s = self._settings
        vectors: list[list[float]] = []
        for batch in token_batches(
            texts,
            s.embeddings_batch_size,
            s.embeddings_max_tokens_per_request,
            s.chars_per_token_estimate,
        ):
            tokens = sum(estimate_tokens(t, s.chars_per_token_estimate) for t in batch)
            waited = self._limiter.wait(tokens)
            vectors += self._embed_batch(batch, input_type)
            if self._progress:
                self._progress(f"embedded {len(vectors)}/{len(texts)} (waited {waited:.0f}s)")
        return vectors

    def _embed_batch(self, batch: list[str], input_type: str) -> list[list[float]]:
        s = self._settings
        for attempt in range(s.embeddings_rate_limit_retries + 1):
            try:
                return self._embeddings.embed(
                    batch,
                    model=s.embeddings_model,
                    input_type=input_type,
                    output_dimension=s.embeddings_dim,
                )
            except RateLimitError as e:
                if attempt == s.embeddings_rate_limit_retries:
                    raise EmbeddingsRateLimitError(
                        "Embeddings provider rate limit (EMBEDDINGS_REQUESTS_PER_MINUTE / "
                        "EMBEDDINGS_TOKENS_PER_MINUTE); try again in a minute."
                    ) from e
                if self._progress:
                    self._progress("rate limited by provider; waiting a full window")
                self._limiter.wait_full_window()
        raise AssertionError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Many queries in as few requests as possible (evals)."""
        return self._embed(texts, "query")


@lru_cache(maxsize=2)
def get_embedding_cache(path: Path) -> EmbeddingCache:
    """Loaded once per process (the API builds an embedder per request)."""
    return EmbeddingCache.load(path)


def make_embedder(
    tracker: CostTracker,
    limiter: RateLimiter,
    settings: Settings | None = None,
    progress: Callable[[str], None] | None = None,
    persist: bool = True,
) -> CachedEmbedder:
    """Voyage behind the committed embedding cache; the Voyage client (and its key) is only
    created when a text is missing from the cache."""
    s = settings or get_settings()

    def provider() -> VoyageEmbedder:
        return VoyageEmbedder(
            BudgetedEmbeddings(make_voyage_client(s), tracker), limiter, s, progress
        )

    return CachedEmbedder(get_embedding_cache(s.embeddings_cache_path), provider, s, persist)
