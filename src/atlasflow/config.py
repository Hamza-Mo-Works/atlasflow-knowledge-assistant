"""Centralized, validated application configuration.

Design rules:
- Constructing ``Settings`` never needs API keys, so offline development and
  tests work. Credentials are checked lazily by the ``require_*`` methods,
  which are called only when an external client is initialized.
- Importing this module performs no network calls and creates no clients.
- Default paths are anchored to the project root, not the working directory.
- LangSmith tracing is off unless explicitly enabled and a key is present.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Known OpenAI embedding models: (max dimensions, True if dimensions are fixed, tiktoken
# encoding). Unknown models are rejected explicitly rather than guessed.
EMBEDDING_MODEL_LIMITS: dict[str, tuple[int, bool, str]] = {
    "text-embedding-3-small": (1536, False, "cl100k_base"),
    "text-embedding-3-large": (3072, False, "cl100k_base"),
    "text-embedding-ada-002": (1536, True, "cl100k_base"),
}


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid at use time."""


class Settings(BaseSettings):
    """Application settings, loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # empty placeholders in .env mean "use default"
        extra="ignore",
    )

    # --- Secrets (optional at construction time) ---
    openai_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None

    # --- Pinecone ---
    pinecone_index_name: str | None = None
    pinecone_namespace: str | None = None
    pinecone_cloud: str | None = None
    pinecone_region: str | None = None
    pinecone_metric: Literal["cosine", "dotproduct", "euclidean"] = "cosine"

    # --- Models ---
    chat_model: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, gt=0)
    reranker_model: str = "bge-reranker-v2-m3"  # Pinecone managed reranker

    # --- Pipeline ---
    # Baseline stays the default until the comparative evaluation supports changing it.
    rag_mode: Literal["baseline", "adaptive"] = "baseline"
    dense_top_k: int = Field(default=15, gt=0)
    bm25_top_k: int = Field(default=15, gt=0)
    rerank_candidates: int = Field(default=20, gt=0)
    final_context_k: int = Field(default=6, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    max_retrieval_retries: int = Field(default=1, ge=0, le=1)
    chunk_max_tokens: int = Field(default=500, gt=0)
    chunk_overlap_tokens: int = Field(default=50, ge=0)
    # "tiktoken" gives exact counts (cl100k_base matches text-embedding-3-small) and needs
    # its vocabulary cached locally; "approx" is an offline estimate for tests only.
    tokenizer: Literal["tiktoken", "approx"] = "tiktoken"
    tokenizer_encoding: str = "cl100k_base"

    # --- Indexing and generation (Phase 3) ---
    embedding_batch_size: int = Field(default=64, gt=0, le=2048)
    upsert_batch_size: int = Field(default=100, gt=0, le=1000)
    # Upper bound on generated tokens. Reasoning models count hidden reasoning tokens
    # against this limit, so keep it generous; a truncated reply fails safely.
    answer_max_output_tokens: int = Field(default=3000, gt=0)

    # --- Adaptive RAG (Phase 4) ---
    # Extra evidence chunks (governing source, exceptions, parent context) allowed on top of
    # the FINAL_CONTEXT_K reranked seed chunks.
    adaptive_max_expansion_chunks: int = Field(default=4, ge=0, le=10)
    # Hard cap on the evidence chunks given to the model in Adaptive mode (seeds + expansion).
    adaptive_max_context_chunks: int = Field(default=10, gt=0)
    # Cap on the summed ``token_count`` of Adaptive evidence chunks (chunk content only; the
    # per-chunk metadata lines are not counted). Chunks here are at most a few hundred tokens.
    adaptive_evidence_token_budget: int = Field(default=3000, gt=0)
    # Output budget for the evidence-assessment call (reasoning models count hidden reasoning).
    assessment_max_output_tokens: int = Field(default=2000, gt=0)
    # Per-call deadline for Pinecone reranking. Reranking is optional (RRF fallback), so it
    # gets a shorter deadline than REQUEST_TIMEOUT_S.
    rerank_timeout_s: float = Field(default=10.0, gt=0)

    # --- Guardrails, memory, runtime ---
    max_query_chars: int = Field(default=1000, gt=0)
    # Conversation memory (Streamlit session state): at most HISTORY_TURNS completed user/assistant
    # exchanges, and at most CONVERSATION_MAX_CHARS of serialized history, are sent to the single
    # follow-up reformulation call. History is used for query understanding only, never as evidence.
    history_turns: int = Field(default=4, gt=0, le=10)
    conversation_max_chars: int = Field(default=4000, ge=400)
    request_timeout_s: float = Field(default=30.0, gt=0)
    # Bounded retries for transient failures (OpenAI SDK and Pinecone calls).
    api_max_retries: int = Field(default=2, ge=0, le=5)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # --- LangSmith (off by default) ---
    langsmith_tracing: bool = False
    langsmith_project: str = "atlasflow-assistant"
    # Regional API endpoint, e.g. https://eu.api.smith.langchain.com for an EU workspace. The LangSmith SDK
    # only sees a LANGSMITH_ENDPOINT that is in the PROCESS environment, not one that is only in .env, so
    # the client is given this value explicitly. Unset: the SDK default (US) applies.
    langsmith_endpoint: str | None = None

    # --- Paths (relative overrides resolve against the project root) ---
    kb_dir: Path = PROJECT_ROOT / "atlasflow_knowledge_base"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    manifest_path: Path = PROJECT_ROOT / "config" / "document_manifest.json"

    @field_validator("kb_dir", "artifacts_dir", "manifest_path")
    @classmethod
    def _resolve_against_project_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("langsmith_endpoint")
    @classmethod
    def _endpoint_is_an_http_url(cls, value: str | None) -> str | None:
        cleaned = (value or "").strip().rstrip("/")
        if not cleaned:
            return None
        if not cleaned.startswith(("https://", "http://")):
            raise ValueError("LANGSMITH_ENDPOINT must be a URL starting with https://")
        return cleaned

    @model_validator(mode="after")
    def _validate_relationships(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        if self.final_context_k > self.rerank_candidates:
            raise ValueError("FINAL_CONTEXT_K must not exceed RERANK_CANDIDATES")
        if self.adaptive_max_context_chunks < self.final_context_k:
            raise ValueError("ADAPTIVE_MAX_CONTEXT_CHUNKS must not be smaller than FINAL_CONTEXT_K")

        limits = EMBEDDING_MODEL_LIMITS.get(self.embedding_model)
        if limits is None:
            known = ", ".join(sorted(EMBEDDING_MODEL_LIMITS))
            raise ValueError(f"Unsupported EMBEDDING_MODEL; known models: {known}")
        max_dims, fixed, encoding = limits
        if fixed and self.embedding_dimensions != max_dims:
            raise ValueError(f"{self.embedding_model} requires EMBEDDING_DIMENSIONS={max_dims}")
        if self.embedding_dimensions > max_dims:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS exceeds the {max_dims} supported by {self.embedding_model}"
            )
        if self.tokenizer_encoding != encoding:
            raise ValueError(
                f"TOKENIZER_ENCODING must be {encoding!r} for {self.embedding_model} "
                f"(got {self.tokenizer_encoding!r})"
            )
        return self

    # --- Derived flags ---
    @property
    def langsmith_enabled(self) -> bool:
        """True only when tracing is explicitly enabled AND a key is configured."""
        return self.langsmith_tracing and self.langsmith_api_key is not None

    # --- Lazy credential checks (call when initializing the external service) ---
    def require_openai_key(self) -> str:
        if self.openai_api_key is None:
            raise ConfigError("Missing required setting: OPENAI_API_KEY")
        return self.openai_api_key.get_secret_value()

    def require_chat_model(self) -> str:
        if not self.chat_model:
            raise ConfigError("Missing required setting: CHAT_MODEL")
        return self.chat_model

    def require_pinecone_settings(self) -> tuple[str, str]:
        """Return ``(api_key, index_name)`` or raise naming what is missing."""
        missing = []
        if self.pinecone_api_key is None:
            missing.append("PINECONE_API_KEY")
        if not self.pinecone_index_name:
            missing.append("PINECONE_INDEX_NAME")
        if missing:
            raise ConfigError("Missing required settings: " + ", ".join(missing))
        assert self.pinecone_api_key is not None and self.pinecone_index_name is not None
        return self.pinecone_api_key.get_secret_value(), self.pinecone_index_name

    def require_pinecone_namespace(self) -> str:
        """Return the configured namespace. The default (empty) namespace is never used."""
        namespace = (self.pinecone_namespace or "").strip()
        if not namespace:
            raise ConfigError("Missing required setting: PINECONE_NAMESPACE")
        return namespace


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (loaded once)."""
    return Settings()
