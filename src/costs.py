"""Cost control for every paid API call (LLM and embeddings).

- Cost of each call is computed from the response `usage` and appended to the ledger
  (data/cost_ledger.jsonl).
- Before each call, the worst-case cost (estimated input + max_tokens output) is checked
  against the per-run and project-wide budgets; exceeding either raises BudgetExceededError.
  Never work around it: ask for the limit to be raised (env BUDGET_TOTAL_USD / BUDGET_PER_RUN_USD).
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from anthropic import Anthropic
from voyageai.client import Client as VoyageClient

from src.config import ModelPrice, Settings, get_settings


class BudgetExceededError(RuntimeError):
    pass


class MissingApiKeyError(RuntimeError):
    pass


class UsageLike(Protocol):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None


class MessagesApi(Protocol):
    @property
    def create(self) -> Callable[..., Any]: ...


class ClientLike(Protocol):
    @property
    def messages(self) -> MessagesApi: ...


class EmbeddingsResultLike(Protocol):
    @property
    def embeddings(self) -> Sequence[Sequence[float]] | Sequence[Sequence[int]]: ...

    @property
    def total_tokens(self) -> int: ...


class EmbeddingsClientLike(Protocol):
    def embed(
        self,
        texts: list[str],
        model: str | None = ...,
        input_type: str | None = ...,
        truncation: bool = ...,
        output_dtype: str | None = ...,
        output_dimension: int | None = ...,
    ) -> EmbeddingsResultLike: ...


@dataclass
class EmbeddingUsage:
    """Embedding calls bill input tokens only; shaped like the LLM usage for the ledger."""

    input_tokens: int
    output_tokens: int = 0
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


def compute_cost(price: ModelPrice, usage: UsageLike) -> float:
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    prompt_tokens = usage.input_tokens + cache_write + cache_read
    in_rate, out_rate = _rates(price, prompt_tokens)
    input_equiv = (
        usage.input_tokens
        + cache_write * price.cache_write_multiplier
        + cache_read * price.cache_read_multiplier
    )
    return (input_equiv * in_rate + usage.output_tokens * out_rate) / 1_000_000


def _rates(price: ModelPrice, prompt_tokens: int) -> tuple[float, float]:
    threshold = price.long_context_threshold
    if threshold is not None and prompt_tokens > threshold:
        return (
            price.long_input_per_mtok or price.input_per_mtok,
            price.long_output_per_mtok or price.output_per_mtok,
        )
    return price.input_per_mtok, price.output_per_mtok


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token)


class CostTracker:
    """Tracks the cost of one script execution against the run and total budgets."""

    def __init__(self, script: str, settings: Settings | None = None) -> None:
        self.script = script
        self.settings = settings or get_settings()
        self.run_id = uuid.uuid4().hex[:12]
        self.run_cost = 0.0
        self.calls = 0

    def price_for(self, model: str) -> ModelPrice:
        try:
            return self.settings.model_prices[model]
        except KeyError:
            raise ValueError(
                f"No price configured for model {model!r}; add it to model_prices in src/config.py"
            ) from None

    def ledger_total(self) -> float:
        path = self.settings.cost_ledger_path
        if not path.exists():
            return 0.0
        with path.open(encoding="utf-8") as f:
            return float(sum(json.loads(line)["cost_usd"] for line in f if line.strip()))

    def estimate_call_cost(self, model: str, input_tokens: int, max_output_tokens: int) -> float:
        price = self.price_for(model)
        in_rate, out_rate = _rates(price, input_tokens)
        return (input_tokens * in_rate + max_output_tokens * out_rate) / 1_000_000

    def check(self, estimated_cost: float) -> None:
        s = self.settings
        if self.run_cost + estimated_cost > s.budget_per_run_usd:
            raise BudgetExceededError(
                f"Per-run budget would be exceeded: this run spent US$ {self.run_cost:.4f}, "
                f"next call estimated at US$ {estimated_cost:.4f}, limit US$ "
                f"{s.budget_per_run_usd:.2f}. Ask to raise BUDGET_PER_RUN_USD."
            )
        total = self.ledger_total()
        if total + estimated_cost > s.budget_total_usd:
            raise BudgetExceededError(
                f"Project budget would be exceeded: total spent US$ {total:.4f}, "
                f"next call estimated at US$ {estimated_cost:.4f}, limit US$ "
                f"{s.budget_total_usd:.2f}. Ask to raise BUDGET_TOTAL_USD."
            )

    def record(self, model: str, usage: UsageLike) -> float:
        cost = compute_cost(self.price_for(model), usage)
        entry = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "script": self.script,
            "run_id": self.run_id,
            "model": model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_creation_input_tokens": usage.cache_creation_input_tokens or 0,
            "cache_read_input_tokens": usage.cache_read_input_tokens or 0,
            "cost_usd": round(cost, 8),
        }
        path = self.settings.cost_ledger_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.run_cost += cost
        self.calls += 1
        return cost

    def report(self) -> str:
        s = self.settings
        return (
            f"[{self.script}] {self.calls} calls | this run: US$ {self.run_cost:.4f} "
            f"(limit US$ {s.budget_per_run_usd:.2f}) | project total: US$ "
            f"{self.ledger_total():.4f} of US$ {s.budget_total_usd:.2f}"
        )


class BudgetedMessages:
    """messages.create() that checks the budget before the call and records the cost after."""

    def __init__(self, client: ClientLike, tracker: CostTracker) -> None:
        self._client = client
        self.tracker = tracker

    def create(self, *, model: str, max_tokens: int, **kwargs: Any) -> Any:
        prompt_text = _prompt_text(kwargs)
        input_tokens = estimate_tokens(prompt_text, self.tracker.settings.chars_per_token_estimate)
        self.tracker.check(self.tracker.estimate_call_cost(model, input_tokens, max_tokens))
        response = self._client.messages.create(model=model, max_tokens=max_tokens, **kwargs)
        self.tracker.record(model, response.usage)
        return response


class BudgetedEmbeddings:
    """embed() that checks the budget before the call and records the cost after."""

    def __init__(self, client: EmbeddingsClientLike, tracker: CostTracker) -> None:
        self._client = client
        self.tracker = tracker

    def embed(
        self, texts: list[str], *, model: str, input_type: str, output_dimension: int
    ) -> list[list[float]]:
        chars_per_token = self.tracker.settings.chars_per_token_estimate
        input_tokens = sum(estimate_tokens(t, chars_per_token) for t in texts)
        self.tracker.check(self.tracker.estimate_call_cost(model, input_tokens, 0))
        result = self._client.embed(
            texts, model=model, input_type=input_type, output_dimension=output_dimension
        )
        self.tracker.record(model, EmbeddingUsage(input_tokens=result.total_tokens))
        return [[float(x) for x in vector] for vector in result.embeddings]


def _prompt_text(kwargs: Mapping[str, Any]) -> str:
    parts = [kwargs.get("system"), kwargs.get("messages"), kwargs.get("tools")]
    return json.dumps([p for p in parts if p is not None], ensure_ascii=False, default=str)


def make_anthropic_client(settings: Settings | None = None) -> Anthropic:
    """Anthropic client with the project key passed explicitly (never ANTHROPIC_API_KEY)."""
    s = settings or get_settings()
    if s.rag_anthropic_api_key is None:
        raise MissingApiKeyError("RAG_ANTHROPIC_API_KEY is not set (Codespaces secret).")
    return Anthropic(api_key=s.rag_anthropic_api_key.get_secret_value())


def make_voyage_client(settings: Settings | None = None) -> VoyageClient:
    """Voyage AI client with the key passed explicitly (EMBEDDINGS_API_KEY)."""
    s = settings or get_settings()
    if s.embeddings_api_key is None:
        raise MissingApiKeyError("EMBEDDINGS_API_KEY is not set (Codespaces secret).")
    return VoyageClient(
        api_key=s.embeddings_api_key.get_secret_value(),
        max_retries=s.embeddings_max_retries,
        timeout=s.embeddings_timeout_s,
    )
