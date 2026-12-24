"""Centralised application settings loaded from environment variables.

Uses ``pydantic-settings`` to parse ``.env`` files with type coercion,
validation, and sensible defaults so every module can simply do::

    from finsight.config import settings
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ──────────────────────────────────────────────────────────────────────
# Resolve project root (two levels up from src/finsight/config.py)
# ──────────────────────────────────────────────────────────────────────
_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = Path(os.getenv("FINSIGHT_PROJECT_ROOT", str(_DEFAULT_ROOT)))


class Settings(BaseSettings):
    """Application-wide settings sourced from environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── API Keys ─────────────────────────────────────────────────────
    groq_api_key: str = Field(
        default="",
        description="Groq Cloud API key (primary LLM provider).",
    )
    google_api_key: str = Field(
        default="",
        description="Google AI Studio API key (fallback LLM).",
    )
    cohere_api_key: str = Field(
        default="",
        description="Cohere API key (tertiary fallback LLM).",
    )

    # ── Pinecone Cloud ───────────────────────────────────────────────
    pinecone_api_key: str = Field(
        default="",
        description="Pinecone API key.",
    )
    pinecone_index_name: str = Field(
        default="finsight",
        description="Name of the Pinecone index.",
    )
    pinecone_environment: str = Field(
        default="us-east-1-aws",
        description="Pinecone environment/region.",
    )
    default_corpus_namespace: str = Field(
        default="sec_filings",
        description="Default Pinecone namespace for shared SEC filing ingestion.",
    )
    fts_enabled: bool = Field(
        default=True,
        description="Enable PostgreSQL tsvector lexical search & chunk mirroring for hybrid RRF.",
    )

    # ── Persistence, Queue & Caching (Phase 2) ───────────────────────
    database_url: str = Field(
        default="postgresql://finsight:finsight@127.0.0.1:5433/finsight",
        description="PostgreSQL DSN for sessions, ingestion jobs, and LangGraph checkpoints.",
    )
    redis_url: str = Field(
        default="redis://127.0.0.1:6379/0",
        description="Redis DSN for query cache, rate limiting, and ARQ job queue.",
    )
    cache_backend: str = Field(
        default="redis",
        description="Query cache backend: 'redis' (default) or 'sqlite'.",
    )
    upload_staging_dir: str = Field(
        default="",
        description="Shared directory for staging uploads before ARQ worker ingestion.",
    )

    # ── Security, Auth & API Hygiene (Phase 2) ───────────────────────
    auth_enabled: bool = Field(
        default=False,
        description="When true, require JWT Bearer or X-API-Key auth on API routes.",
    )
    auth_api_keys: str = Field(
        default="",
        description="Comma-separated API keys (optional 'tenant:key' format).",
    )
    jwt_secret: str = Field(
        default="",
        description="HS256 secret used to verify Bearer JWT tokens when auth is enabled.",
    )
    jwt_algorithm: str = Field(
        default="HS256",
        description="JWT verification algorithm.",
    )
    default_tenant_id: str = Field(
        default="local",
        description="Tenant ID used when auth_enabled is false in local dev.",
    )
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated allowed CORS origins.",
    )
    max_upload_size_mb: int = Field(
        default=25,
        description="Maximum allowed file upload size in MiB.",
    )
    max_web_download_mb: int = Field(
        default=25,
        description="Maximum allowed size in MiB when fetching external web documents.",
    )
    rate_limit_requests: int = Field(
        default=30,
        description="Maximum requests per rate-limit window per tenant/IP.",
    )
    rate_limit_window_seconds: int = Field(
        default=60,
        description="Duration of the API rate-limit window in seconds.",
    )

    # ── Parsing & Web Tools ──────────────────────────────────────────
    llama_parse_api_key: str | None = Field(default=None)
    llama_cloud_api_key: str | None = Field(default=None)
    llama_parse_tier: str = Field(
        default="cost_effective",
        description="LlamaCloud v2 parse tier ('fast'=1 cr/pg, 'cost_effective'=3 cr/pg, 'agentic'=10 cr/pg).",
    )
    tavily_api_key: str | None = Field(default=None)

    # ── LangSmith Observability ──────────────────────────────────────
    langchain_tracing_v2: str = Field(default="false")
    langchain_api_key: str = Field(default="")
    langchain_project: str = Field(default="finsight")
    langchain_endpoint: str = Field(default="https://api.smith.langchain.com")

    # ── Model Configuration ──────────────────────────────────────────
    groq_model: str = Field(
        default="openai/gpt-oss-120b",
        description="Primary Groq flagship chat model.",
    )
    groq_fallback_model: str = Field(
        default="openai/gpt-oss-20b",
        description="Fast/lightweight Groq chat model for internal routing/grading chains.",
    )
    gemini_model: str = Field(
        default="gemini-4-helium",
        description="Google Gemini model used as the secondary fallback LLM.",
    )
    gemini_thinking_level: str | None = Field(
        default=None,
        description="Optional thinking level passed to Gemini only when explicitly set.",
    )
    cohere_model: str = Field(
        default="command-a-plus-05-2026",
        description="Cohere model used as the tertiary fallback LLM.",
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="HuggingFace embedding model identifier (256-token max seq length).",
    )
    embedding_dimension: int = Field(
        default=384,
        description="Dimensionality of the embedding vectors (384 for all-MiniLM-L6-v2).",
    )

    # ── Chunking Defaults ────────────────────────────────────────────
    # all-MiniLM-L6-v2 silently truncates beyond 256 WordPiece tokens.
    # 700 chars keeps prose and dense numeric tables safely within budget.
    chunk_size: int = Field(
        default=700,
        description="Target chunk size (characters) for document splitting.",
    )
    chunk_overlap: int = Field(
        default=120,
        description="Overlap between consecutive chunks (characters).",
    )

    # ── Retrieval & Reranking Defaults ───────────────────────────────
    retrieval_top_k: int = Field(
        default=6,
        description="Default number of top documents to retrieve.",
    )
    rerank_top_n: int = Field(
        default=8,
        description="Maximum number of documents kept after cross-encoder reranking for simple queries.",
    )
    rerank_complex_top_n: int = Field(
        default=12,
        description="Maximum number of documents kept after cross-encoder reranking for complex/multi-hop queries.",
    )
    rerank_score_threshold: float = Field(
        default=0.10,
        description="Minimum FlashRank relevance score [0, 1] to retain a chunk.",
    )
    rerank_relative_cutoff: float = Field(
        default=0.35,
        description="Keep chunks scoring at least this fraction of the top FlashRank score in each group.",
    )
    rerank_upload_fallback_threshold: float = Field(
        default=0.05,
        description="Softer minimum score used when filtering explicit user uploads.",
    )

    # ── LLM Behaviour ────────────────────────────────────────────────
    llm_temperature: float = Field(
        default=0.0,
        description="Temperature for LLM generation (0 = deterministic).",
    )
    llm_max_tokens: int = Field(
        default=4096,
        description="Maximum tokens in primary LLM response.",
    )
    small_llm_max_tokens: int = Field(
        default=1024,
        description="Maximum tokens for internal routing/planning/grading chains.",
    )
    llm_max_retries: int = Field(
        default=3,
        description="Maximum retries on transient LLM failures.",
    )
    llm_timeout_seconds: float = Field(
        default=45.0,
        description="Per-call HTTP timeout for LLM provider requests.",
    )
    circuit_breaker_failure_threshold: int = Field(
        default=3,
        description="Consecutive transient failures before temporarily skipping a provider.",
    )
    circuit_breaker_cooldown_seconds: float = Field(
        default=60.0,
        description="Seconds before a tripped provider circuit breaker is retried.",
    )

    # ── SEC EDGAR ────────────────────────────────────────────────────
    sec_edgar_email: str = Field(
        default="finsight@example.com",
        description="Email for SEC EDGAR fair-access identification.",
    )
    sec_edgar_company: str = Field(
        default="FinSight",
        description="Company name for SEC EDGAR identification.",
    )

    # ── Validators ───────────────────────────────────────────────────
    @field_validator("embedding_dimension")
    @classmethod
    def _positive_dim(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("embedding_dimension must be positive")
        return v

    # ── Computed Paths & Lists ───────────────────────────────────────
    @property
    def project_root(self) -> Path:
        """Absolute path to the project root directory."""
        return _PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        """Root data directory."""
        return _PROJECT_ROOT / "data"

    @property
    def raw_data_dir(self) -> Path:
        """Directory for raw downloaded filings."""
        path = _PROJECT_ROOT / "data" / "raw"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def processed_data_dir(self) -> Path:
        """Directory for processed / chunked documents."""
        path = _PROJECT_ROOT / "data" / "processed"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cache_dir(self) -> Path:
        """Directory for miscellaneous cache files."""
        path = _PROJECT_ROOT / "data" / "cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_upload_staging_dir(self) -> Path:
        """Directory for staging uploaded files between API and ARQ worker."""
        path = (
            Path(self.upload_staging_dir)
            if self.upload_staging_dir
            else (_PROJECT_ROOT / "data" / "cache" / "uploads")
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cors_origin_list(self) -> list[str]:
        """Parsed list of explicit allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def sec_user_agent(self) -> str:
        """SEC EDGAR compliant User-Agent header."""
        return f"{self.sec_edgar_company} ({self.sec_edgar_email})"

    def has_groq_key(self) -> bool:
        """Return *True* if a Groq API key is configured."""
        return bool(self.groq_api_key and self.groq_api_key != "your_groq_api_key_here")

    def has_google_key(self) -> bool:
        """Return *True* if a Google API key is configured."""
        return bool(self.google_api_key and self.google_api_key != "your_google_api_key_here")

    def has_pinecone_config(self) -> bool:
        """Return *True* if Pinecone is configured."""
        return bool(
            self.pinecone_api_key
            and self.pinecone_api_key != "your_pinecone_api_key_here"
        )

    def has_cohere_key(self) -> bool:
        """Return *True* if Cohere is configured."""
        return bool(
            self.cohere_api_key
            and self.cohere_api_key != "your_cohere_api_key_here"
        )


# ── Module-level singleton ───────────────────────────────────────────
settings = Settings()
