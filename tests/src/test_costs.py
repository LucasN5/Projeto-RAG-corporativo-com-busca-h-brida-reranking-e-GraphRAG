import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.config import Settings
from src.costs import (
    BudgetedMessages,
    BudgetExceededError,
    CostTracker,
    MissingApiKeyError,
    compute_cost,
    make_anthropic_client,
)

MODEL = "claude-haiku-5-5"


@dataclass
class FakeUsage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


@dataclass
class FakeResponse:
    usage: FakeUsage


@dataclass
class FakeMessages:
    usage: FakeUsage
    calls: list[dict[str, Any]] = field(default_factory=list)

    def create(self, **kwargs: Any) -> FakeResponse:
        self.calls.append(kwargs)
        return FakeResponse(self.usage)


@dataclass
class FakeClient:
    messages: FakeMessages


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(cost_ledger_path=tmp_path / "ledger.jsonl", **overrides)


def ask(budgeted: BudgetedMessages, max_tokens: int = 1000) -> Any:
    return budgeted.create(
        model=MODEL, max_tokens=max_tokens, messages=[{"role": "user", "content": "Olá"}]
    )


def test_compute_cost_uses_input_and_output_rates(tmp_path: Path) -> None:
    price = make_settings(tmp_path).model_prices[MODEL]
    cost = compute_cost(price, FakeUsage(input_tokens=100_000, output_tokens=100_000))
    assert cost == pytest.approx((0.10 + 0.50) / 10)


def test_compute_cost_applies_cache_multipliers(tmp_path: Path) -> None:
    price = make_settings(tmp_path).model_prices[MODEL]
    usage = FakeUsage(0, 0, cache_creation_input_tokens=50_000, cache_read_input_tokens=50_000)
    assert compute_cost(price, usage) == pytest.approx((0.10 * 1.25 + 0.10 * 0.1) / 20)


def test_compute_cost_uses_long_context_rates_above_threshold(tmp_path: Path) -> None:
    price = make_settings(tmp_path).model_prices[MODEL]
    cost = compute_cost(price, FakeUsage(input_tokens=200_000, output_tokens=0))
    assert cost == pytest.approx(200_000 * 0.50 / 1_000_000)


def test_call_is_recorded_in_ledger(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    tracker = CostTracker("test_script", settings)
    client = FakeClient(FakeMessages(FakeUsage(input_tokens=2000, output_tokens=1000)))

    ask(BudgetedMessages(client, tracker))

    lines = settings.cost_ledger_path.read_text().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["script"] == "test_script"
    assert entry["model"] == MODEL
    assert entry["input_tokens"] == 2000
    assert entry["cost_usd"] == pytest.approx((2000 * 0.10 + 1000 * 0.50) / 1e6)
    assert tracker.run_cost == pytest.approx(entry["cost_usd"])
    assert tracker.ledger_total() == pytest.approx(entry["cost_usd"])


def test_per_run_budget_blocks_call_before_it_happens(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, budget_per_run_usd=0.0001)
    tracker = CostTracker("test_script", settings)
    messages = FakeMessages(FakeUsage(10, 10))

    with pytest.raises(BudgetExceededError, match="Per-run budget"):
        ask(BudgetedMessages(FakeClient(messages), tracker), max_tokens=1000)

    assert messages.calls == []
    assert not settings.cost_ledger_path.exists()


def test_per_run_budget_counts_previous_calls(tmp_path: Path) -> None:
    # Each call: worst case 1000 output tokens = US$ 0.0005; real usage costs US$ 0.0005.
    settings = make_settings(tmp_path, budget_per_run_usd=0.0012)
    tracker = CostTracker("test_script", settings)
    messages = FakeMessages(FakeUsage(input_tokens=0, output_tokens=1000))
    budgeted = BudgetedMessages(FakeClient(messages), tracker)

    ask(budgeted)
    ask(budgeted)
    with pytest.raises(BudgetExceededError):
        ask(budgeted)
    assert len(messages.calls) == 2


def test_total_budget_includes_previous_runs_from_ledger(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, budget_total_usd=1.0)
    settings.cost_ledger_path.write_text(json.dumps({"cost_usd": 0.9999}) + "\n")
    tracker = CostTracker("test_script", settings)
    messages = FakeMessages(FakeUsage(10, 10))

    with pytest.raises(BudgetExceededError, match="Project budget"):
        ask(BudgetedMessages(FakeClient(messages), tracker))
    assert messages.calls == []


def test_unknown_model_is_refused(tmp_path: Path) -> None:
    tracker = CostTracker("test_script", make_settings(tmp_path))
    with pytest.raises(ValueError, match="No price configured"):
        BudgetedMessages(FakeClient(FakeMessages(FakeUsage(1, 1))), tracker).create(
            model="unknown-model", max_tokens=10, messages=[]
        )


def test_report_shows_run_and_total(tmp_path: Path) -> None:
    tracker = CostTracker("test_script", make_settings(tmp_path))
    report = tracker.report()
    assert "this run: US$ 0.0000" in report
    assert "of US$ 20.00" in report


def test_settings_read_budget_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUDGET_TOTAL_USD", "35")
    assert Settings().budget_total_usd == 35.0


def test_client_requires_project_key_and_ignores_anthropic_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        make_anthropic_client(Settings())


def test_client_uses_project_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_ANTHROPIC_API_KEY", "sk-test-fake")
    client = make_anthropic_client(Settings())
    assert client.api_key == "sk-test-fake"
