"""Project settings, read from environment variables (pydantic-settings).

Secrets come only from env vars (Codespaces secrets). Never ANTHROPIC_API_KEY:
the project key lives in RAG_ANTHROPIC_API_KEY.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    """USD per million tokens. Long-context rates apply when the prompt exceeds the threshold."""

    input_per_mtok: float
    output_per_mtok: float
    long_context_threshold: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.1


def _default_model_prices() -> dict[str, ModelPrice]:
    # Anthropic first-party prices (Claude API skill, cached 2026-11-03).
    return {
        "claude-haiku-5-5": ModelPrice(
            input_per_mtok=0.10,
            output_per_mtok=0.50,
            long_context_threshold=100_000,
            long_input_per_mtok=0.50,
            long_output_per_mtok=2.50,
        ),
        "claude-sonnet-5-5": ModelPrice(input_per_mtok=2.00, output_per_mtok=10.00),
        "claude-opus-5-5": ModelPrice(input_per_mtok=4.00, output_per_mtok=20.00),
    }


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    # Secrets
    rag_anthropic_api_key: SecretStr | None = None
    embeddings_api_key: SecretStr | None = None

    # Models
    docs_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-haiku-5-5"
    extraction_model: str = "claude-haiku-5-5"
    model_prices: dict[str, ModelPrice] = Field(default_factory=_default_model_prices)

    # Document generation (scripts/generate_docs.py)
    raw_docs_dir: Path = Path("data/raw")
    pdf_sources_dir: Path = Path("data/pdf_sources")
    docs_effort: str = "low"
    docs_max_tokens: int = 8000
    docs_min_words: int = 400
    docs_max_words: int = 1200

    # Cost control
    budget_total_usd: float = 20.0
    budget_per_run_usd: float = 3.0
    cost_ledger_path: Path = Path("data/cost_ledger.jsonl")
    chars_per_token_estimate: float = 3.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
