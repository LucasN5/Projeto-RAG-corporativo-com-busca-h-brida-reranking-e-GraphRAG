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
        # Voyage AI embeddings (docs.voyageai.com/docs/pricing, 2026-12-15). The first
        # 200M tokens are free, but the ledger records list price to stay conservative.
        "voyage-4-lite": ModelPrice(input_per_mtok=0.02, output_per_mtok=0.0),
        "voyage-4": ModelPrice(input_per_mtok=0.06, output_per_mtok=0.0),
    }


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    # Secrets
    rag_anthropic_api_key: SecretStr | None = None
    embeddings_api_key: SecretStr | None = None

    # Models
    docs_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-haiku-5-5"
    judge_effort: str = "medium"
    judge_max_tokens: int = 4000
    extraction_model: str = "claude-haiku-5-5"
    model_prices: dict[str, ModelPrice] = Field(default_factory=_default_model_prices)

    # Document generation (scripts/generate_docs.py)
    raw_docs_dir: Path = Path("data/raw")
    pdf_sources_dir: Path = Path("data/pdf_sources")
    docs_effort: str = "low"
    docs_max_tokens: int = 8000
    docs_min_words: int = 400
    docs_max_words: int = 1200

    # Embeddings (Voyage AI)
    embeddings_model: str = "voyage-4-lite"
    embeddings_dim: int = 1024
    embeddings_batch_size: int = 128
    # Voyage limits without a payment method: 3 requests and 10K tokens per minute.
    # Raise via EMBEDDINGS_REQUESTS_PER_MINUTE / EMBEDDINGS_TOKENS_PER_MINUTE after adding one.
    embeddings_requests_per_minute: int = 3
    embeddings_tokens_per_minute: int = 10_000
    embeddings_max_tokens_per_request: int = 8_000
    # The limit is per API key: another process (e.g. ingestion) may have used the window.
    embeddings_rate_limit_retries: int = 2
    embeddings_timeout_s: float = 60.0
    embeddings_max_retries: int = 3
    # Committed cache: CI and fresh clones embed nothing (src/embedding_cache.py).
    embeddings_cache_path: Path = Path("data/embeddings/cache.npz")

    # Ingestion and chunking
    chunk_max_chars: int = 1500
    chunk_overlap_chars: int = 200

    # Vector store (Qdrant)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "chunks"
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"
    qdrant_batch_size: int = 256

    # Sparse retrieval (BM25) and hybrid fusion (RRF)
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    rrf_k: int = 60
    fusion_candidates: int = 50

    # Reranking (local cross-encoder via fastembed/ONNX)
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_candidates: int = 20
    rerank_batch_size: int = 16
    rerank_threads: int | None = None  # None: onnxruntime default (all cores)
    models_cache_dir: Path = Path(".cache/models")

    # Knowledge graph (phase 5): LLM extraction -> Neo4j
    neo4j_url: str = "bolt://localhost:7687"
    neo4j_user: str | None = None  # None: no auth (local docker compose)
    neo4j_password: SecretStr | None = None
    # Short: when Neo4j is down, graph retrieval is skipped instead of stalling /ask.
    neo4j_connection_timeout_s: float = 2.0
    neo4j_max_retry_time_s: float = 2.0
    # Every node carries this namespace, so tests can use their own and clean up.
    graph_namespace: str = "main"
    extraction_effort: str = "low"
    extraction_max_tokens: int = 6000
    extraction_cache_path: Path = Path("data/graph/extractions.jsonl")
    # Graph retrieval: docs that state a relation of a query entity (1 hop) rank first,
    # then docs about its neighbors, then relations one hop further.
    graph_hop1_weight: float = 1.0
    graph_neighbor_weight: float = 0.5
    graph_hop2_weight: float = 0.25
    # Relations whose cue (word prefix, accent-free) appears in the query weigh more:
    # "contratos aprovados por X" follows APPROVED_BY before ATTENDED.
    graph_cue_boost: float = 3.0
    graph_relation_cues: dict[str, tuple[str, ...]] = Field(
        default_factory=lambda: {
            "SUPPLIED_BY": ("fornec", "contratad", "operadora", "prestador"),
            "APPROVED_BY": ("aprov",),
            "MANAGED_BY": ("gestor", "gerid", "area"),
            "REPLACES": ("substitu", "renov", "anterior"),
            "ATTENDED": ("particip", "reuni", "presen"),
            "DISCUSSED": ("discut", "pauta", "reuni", "tratad"),
            "REFERENCES": ("segu", "referenc", "cita", "remet"),
            "WORKS_IN": ("trabalh", "area"),
            "REPORTS_TO": ("subordin", "chefe", "superior", "report"),
            "OWNS": ("responsav", "dono"),
        }
    )
    # Hubs (areas) link to almost everything: not expanded at the second hop.
    graph_hub_types: tuple[str, ...] = ("area",)
    graph_candidates: int = 20
    graph_chunks_per_doc: int = 2

    # Retrieval and answer generation
    retriever: str = "hybrid_rerank"  # see RETRIEVERS in src/retrieval/factory.py
    retrieval_k: int = 5
    retrieval_k_max: int = 20
    answer_model: str = "claude-haiku-5-5"
    answer_effort: str = "medium"
    answer_max_tokens: int = 4000
    snippet_max_chars: int = 300

    # Evals (evals/run.py)
    golden_path: Path = Path("evals/golden.jsonl")
    eval_results_dir: Path = Path("evals/results")
    eval_ks: tuple[int, ...] = (5, 10)
    # CI quality gate (evals/gate.py): retrieval only, so no paid call. Minimums sit about
    # one question below the measured hybrid_rerank values (0.641 / 0.878 / 0.555).
    eval_gate_min: dict[str, float] = Field(
        default_factory=lambda: {"recall@5": 0.60, "recall@10": 0.84, "mrr": 0.51}
    )

    # Tracing (OpenTelemetry): the API continues the caller's trace from the W3C
    # `traceparent` header. Spans are exported over OTLP/HTTP only when an endpoint is set
    # (e.g. Langfuse: https://<host>/api/public/otel/v1/traces); unset, nothing leaves.
    otel_service_name: str = "rag-hibrido"
    otel_exporter_otlp_traces_endpoint: str | None = None
    # "key=value,key2=value2" (Langfuse: "Authorization=Basic <base64 public:secret>").
    otel_exporter_otlp_traces_headers: SecretStr | None = None
    # Not traced: the healthcheck runs every few seconds and would bury the real traces.
    otel_excluded_urls: str = "health"

    # Cost control
    # The API credit (US$ 5.00) is shared by three projects; this is this repo's share:
    # ~US$ 0.40 already spent + US$ 0.20 for project 3 calling /ask. Counts only this
    # repo's ledger, so it does not protect the whole account.
    budget_total_usd: float = 0.60
    budget_per_run_usd: float = 0.20
    cost_ledger_path: Path = Path("data/cost_ledger.jsonl")
    chars_per_token_estimate: float = 3.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
