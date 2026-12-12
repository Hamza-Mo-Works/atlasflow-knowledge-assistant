"""Offline tests for centralized configuration. No network, no real .env."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from atlasflow.config import PROJECT_ROOT, ConfigError, Settings

FAKE_KEY = "sk-test-FAKE-secret-value-123"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove any real setting from the process environment."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


def make_settings() -> Settings:
    return Settings(_env_file=None)


def test_defaults() -> None:
    s = make_settings()
    assert s.rag_mode == "baseline"  # Baseline stays the default until evaluation supports a change
    assert (s.dense_top_k, s.bm25_top_k, s.rerank_candidates) == (15, 15, 20)
    assert s.max_retrieval_retries == 1
    assert (s.chunk_max_tokens, s.chunk_overlap_tokens) == (500, 50)
    assert (s.tokenizer, s.tokenizer_encoding) == ("tiktoken", "cl100k_base")
    assert s.embedding_model == "text-embedding-3-small"
    assert s.embedding_dimensions == 1536
    assert s.pinecone_metric == "cosine"
    assert s.reranker_model == "bge-reranker-v2-m3"
    assert s.langsmith_tracing is False


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DENSE_TOP_K", "10")
    monkeypatch.setenv("RAG_MODE", "baseline")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "512")
    s = make_settings()
    assert s.dense_top_k == 10
    assert s.rag_mode == "baseline"
    assert s.embedding_dimensions == 512


def test_empty_env_value_uses_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_QUERY_CHARS", "")
    assert make_settings().max_query_chars == 1000


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DENSE_TOP_K", "0"),
        ("BM25_TOP_K", "-1"),
        ("RERANK_CANDIDATES", "0"),
        ("FINAL_CONTEXT_K", "0"),
        ("CHUNK_MAX_TOKENS", "0"),
        ("RAG_MODE", "turbo"),
        ("TOKENIZER", "bogus"),
        ("TOKENIZER", "auto"),  # silent fallback mode no longer exists
        ("MAX_RETRIEVAL_RETRIES", "2"),
        ("MAX_RETRIEVAL_RETRIES", "-1"),
        ("REQUEST_TIMEOUT_S", "0"),
        ("EMBEDDING_DIMENSIONS", "0"),
        ("EMBEDDING_DIMENSIONS", "4096"),
        ("EMBEDDING_MODEL", "not-a-model"),
        ("PINECONE_METRIC", "manhattan"),
        ("TOKENIZER_ENCODING", "o200k_base"),  # must match the embedding model's encoding
        ("CHUNK_OVERLAP_TOKENS", "500"),
        ("FINAL_CONTEXT_K", "25"),
    ],
)
def test_invalid_values_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make_settings()


def test_fixed_dimension_model_rejects_other_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "512")
    with pytest.raises(ValidationError):
        make_settings()


def test_missing_credentials_do_not_block_construction() -> None:
    s = make_settings()
    assert s.openai_api_key is None
    assert s.pinecone_api_key is None


def test_require_helpers_name_missing_variable_only() -> None:
    s = make_settings()
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        s.require_openai_key()
    with pytest.raises(ConfigError, match="CHAT_MODEL"):
        s.require_chat_model()
    with pytest.raises(ConfigError) as exc:
        s.require_pinecone_settings()
    assert "PINECONE_API_KEY" in str(exc.value)
    assert "PINECONE_INDEX_NAME" in str(exc.value)


def test_require_helpers_return_values_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PINECONE_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PINECONE_INDEX_NAME", "test-index")
    monkeypatch.setenv("CHAT_MODEL", "some-model")
    s = make_settings()
    assert s.require_openai_key() == FAKE_KEY
    assert s.require_chat_model() == "some-model"
    assert s.require_pinecone_settings() == (FAKE_KEY, "test-index")


def test_secrets_are_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("PINECONE_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    s = make_settings()
    for rendered in (repr(s), str(s), s.model_dump_json(), str(s.model_dump())):
        assert FAKE_KEY not in rendered


def test_default_paths_anchored_to_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    s = make_settings()
    assert s.kb_dir == PROJECT_ROOT / "atlasflow_knowledge_base"
    assert s.artifacts_dir == PROJECT_ROOT / "artifacts"
    assert s.manifest_path == PROJECT_ROOT / "config" / "document_manifest.json"
    assert all(p.is_absolute() for p in (s.kb_dir, s.artifacts_dir, s.manifest_path))


def test_relative_path_override_resolves_against_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARTIFACTS_DIR", "out/generated")
    assert make_settings().artifacts_dir == (PROJECT_ROOT / "out" / "generated").resolve()


def test_langsmith_disabled_by_default() -> None:
    assert make_settings().langsmith_enabled is False


def test_langsmith_requires_key_even_if_tracing_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert make_settings().langsmith_enabled is False
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    assert make_settings().langsmith_enabled is True


def test_constructing_settings_does_not_modify_environment() -> None:
    before = dict(os.environ)
    make_settings()
    assert dict(os.environ) == before


@pytest.mark.parametrize("model", ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"])
def test_supported_embedding_models_use_cl100k_base(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", model)
    s = make_settings()
    assert s.tokenizer_encoding == "cl100k_base"
    assert s.tokenizer == "tiktoken"  # exact counts are the default; no implicit fallback


def test_tokenizer_encoding_must_match_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOKENIZER_ENCODING", "o200k_base")
    with pytest.raises(ValidationError, match="TOKENIZER_ENCODING must be 'cl100k_base'"):
        make_settings()


def test_phase3_defaults() -> None:
    s = make_settings()
    assert (s.embedding_batch_size, s.upsert_batch_size) == (64, 100)
    assert s.answer_max_output_tokens == 3000
    assert s.api_max_retries == 2
    assert s.dense_top_k == 15
    assert s.final_context_k == 6


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EMBEDDING_BATCH_SIZE", "0"),
        ("EMBEDDING_BATCH_SIZE", "5000"),
        ("UPSERT_BATCH_SIZE", "0"),
        ("UPSERT_BATCH_SIZE", "5000"),
        ("ANSWER_MAX_OUTPUT_TOKENS", "0"),
        ("API_MAX_RETRIES", "-1"),
        ("API_MAX_RETRIES", "50"),
    ],
)
def test_phase3_invalid_values_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make_settings()


@pytest.mark.parametrize("namespace", [None, "", "   "])
def test_namespace_is_required_and_never_the_default(
    monkeypatch: pytest.MonkeyPatch, namespace: str | None
) -> None:
    if namespace is not None:
        monkeypatch.setenv("PINECONE_NAMESPACE", namespace)
    with pytest.raises(ConfigError, match="PINECONE_NAMESPACE"):
        make_settings().require_pinecone_namespace()


def test_namespace_is_returned_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINECONE_NAMESPACE", "  atlasflow-v1 ")
    assert make_settings().require_pinecone_namespace() == "atlasflow-v1"


def test_env_example_documents_every_setting_and_only_real_settings() -> None:
    lines = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    documented = {line.split("=", 1)[0] for line in lines if "=" in line and not line.startswith("#")}
    assert documented == {name.upper() for name in Settings.model_fields}


def test_adaptive_defaults() -> None:
    s = make_settings()
    assert (s.final_context_k, s.rrf_k, s.max_retrieval_retries) == (6, 60, 1)
    assert s.adaptive_max_expansion_chunks == 4
    assert s.adaptive_max_context_chunks == 10
    assert s.adaptive_evidence_token_budget == 3000
    assert s.assessment_max_output_tokens == 2000
    assert s.rerank_timeout_s == 10.0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ADAPTIVE_MAX_EXPANSION_CHUNKS", "-1"),
        ("ADAPTIVE_MAX_EXPANSION_CHUNKS", "11"),
        ("ADAPTIVE_MAX_CONTEXT_CHUNKS", "0"),
        ("ADAPTIVE_EVIDENCE_TOKEN_BUDGET", "0"),
        ("ASSESSMENT_MAX_OUTPUT_TOKENS", "0"),
        ("RERANK_TIMEOUT_S", "0"),
        ("ADAPTIVE_MAX_CONTEXT_CHUNKS", "5"),  # smaller than FINAL_CONTEXT_K (6)
    ],
)
def test_invalid_adaptive_settings_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make_settings()


def test_conversation_and_langsmith_defaults() -> None:
    s = make_settings()
    assert (s.history_turns, s.conversation_max_chars) == (4, 4000)
    assert s.langsmith_project == "atlasflow-assistant"
    assert s.langsmith_tracing is False and s.langsmith_enabled is False


@pytest.mark.parametrize(
    ("name", "value"),
    [("HISTORY_TURNS", "0"), ("HISTORY_TURNS", "11"), ("CONVERSATION_MAX_CHARS", "399")],
)
def test_invalid_conversation_settings_are_rejected(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make_settings()


def test_an_empty_langsmith_project_uses_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_PROJECT", "")
    assert make_settings().langsmith_project == "atlasflow-assistant"


def test_langsmith_endpoint_is_unset_by_default() -> None:
    assert make_settings().langsmith_endpoint is None


def test_langsmith_endpoint_is_read_and_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_ENDPOINT", " https://eu.api.smith.langchain.com/ ")
    assert make_settings().langsmith_endpoint == "https://eu.api.smith.langchain.com"


def test_an_empty_langsmith_endpoint_means_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "")
    assert make_settings().langsmith_endpoint is None


@pytest.mark.parametrize("value", ["eu.api.smith.langchain.com", "ftp://eu.api.smith.langchain.com", "eu"])
def test_a_langsmith_endpoint_that_is_not_an_http_url_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("LANGSMITH_ENDPOINT", value)
    with pytest.raises(ValidationError):
        make_settings()
