import pytest
from voyageai.error import RateLimitError

from src.config import Settings
from src.embeddings import EmbeddingsRateLimitError, RateLimiter, VoyageEmbedder, token_batches


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(clock: FakeClock, rpm: int = 3, tpm: int = 10_000) -> RateLimiter:
    return RateLimiter(rpm, tpm, clock=clock.time, sleep=clock.sleep)


def test_requests_beyond_the_per_minute_limit_wait_for_the_window() -> None:
    clock = FakeClock()
    rl = limiter(clock)
    assert [rl.wait(10) for _ in range(3)] == [0.0, 0.0, 0.0]
    assert rl.wait(10) == 61.0
    assert clock.now == 61.0


def test_tokens_beyond_the_per_minute_limit_wait_for_the_window() -> None:
    clock = FakeClock()
    rl = limiter(clock, rpm=100)
    rl.wait(8_000)
    clock.now = 30.0
    assert rl.wait(5_000) == 31.0


def test_single_call_larger_than_limit_is_not_blocked_forever() -> None:
    assert limiter(FakeClock()).wait(50_000) == 0.0


def test_batches_respect_item_and_token_limits() -> None:
    texts = ["a" * 30, "b" * 30, "c" * 30, "d" * 3]
    # 3 chars per token: 10 tokens each for the first three, 1 for the last
    assert list(token_batches(texts, max_items=10, max_tokens=20, chars_per_token=3)) == [
        ["a" * 30, "b" * 30],
        ["c" * 30, "d" * 3],
    ]
    assert len(list(token_batches(texts, max_items=1, max_tokens=999, chars_per_token=3))) == 4


class FlakyEmbeddings:
    """Refuses the first `failures` calls with the provider's rate limit error."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def embed(
        self, texts: list[str], *, model: str, input_type: str, output_dimension: int
    ) -> list[list[float]]:
        self.calls += 1
        if self.calls <= self.failures:
            raise RateLimitError("3 RPM")  # type: ignore[no-untyped-call]
        return [[1.0] for _ in texts]


def flaky_embedder(failures: int, clock: FakeClock) -> tuple[VoyageEmbedder, FlakyEmbeddings]:
    flaky = FlakyEmbeddings(failures)
    settings = Settings(embeddings_rate_limit_retries=2)
    embedder = VoyageEmbedder(flaky, limiter(clock), settings)  # type: ignore[arg-type]
    return embedder, flaky


def test_provider_rate_limit_waits_a_full_window_and_retries() -> None:
    clock = FakeClock()
    embedder, flaky = flaky_embedder(failures=2, clock=clock)
    assert embedder.embed_query("férias") == [1.0]
    assert flaky.calls == 3
    assert clock.sleeps == [61.0, 61.0]


def test_provider_rate_limit_gives_up_after_retries() -> None:
    embedder, flaky = flaky_embedder(failures=5, clock=FakeClock())
    with pytest.raises(EmbeddingsRateLimitError):
        embedder.embed_query("férias")
    assert flaky.calls == 3
