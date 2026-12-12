"""Offline tests for dense retrieval, canonical hydration and stale-content detection."""

import logging
from collections.abc import Callable

import pytest
from fakes import FakeEmbeddings, FakeIndex, FakePinecone
from helpers import RAG_SETTINGS, make_chunk, write_artifacts
from pinecone.exceptions import ServiceException

from atlasflow.chunk_store import load_validated_chunks
from atlasflow.config import Settings
from atlasflow.errors import EmbeddingError, ExternalServiceError, IndexMismatchError
from atlasflow.indexing.pipeline import run_indexing
from atlasflow.retrieval.dense import retrieve_dense
from atlasflow.schemas import Chunk
from atlasflow.vectorstore import NamespaceStore

NAMESPACE = "test-ns"
TEXTS = {
    "audit": "Audit logs are retained for 365 days on Enterprise plans.",
    "rate": "The API allows 600 requests per minute for each workspace.",
    "sso": "Single sign-on supports SAML and OpenID Connect identity providers.",
    "refund": "Refunds are available within 14 days of the first purchase.",
    "legacy": "Legacy API quickstart: the v1 endpoint allowed 100 requests per minute.",
}


@pytest.fixture
def chunks() -> list[Chunk]:
    built = [make_chunk(i + 1, 0, text=text, title=f"Doc {key}") for i, (key, text) in enumerate(TEXTS.items())]
    built[-1] = built[-1].model_copy(update={"status": "historical"})
    return built


class Env:
    def __init__(self, settings: Settings, chunks: list[Chunk]) -> None:
        self.settings = settings
        self.chunks = chunks
        self.index = FakeIndex()
        self.embeddings = FakeEmbeddings(64)
        write_artifacts(settings.artifacts_dir, chunks)
        report = run_indexing(
            settings,
            pinecone_client=FakePinecone(self.index),
            index=self.index,
            embeddings=self.embeddings,
            sleep=lambda s: None,
        )
        assert report.status == "completed"
        self.embeddings.queries.clear()
        self.index.calls.clear()
        self.store = NamespaceStore.from_settings(settings, self.index)

    def retrieve(self, query: str, **kwargs):
        return retrieve_dense(query, self.settings, embeddings=self.embeddings, store=self.store, **kwargs)


@pytest.fixture
def env(settings_factory: Callable[..., Settings], chunks: list[Chunk]) -> Env:
    return Env(settings_factory(**RAG_SETTINGS), chunks)


def test_hits_are_structured_ranked_and_canonical(env: Env) -> None:
    result = env.retrieve("How long are audit logs retained?")
    top = result.hits[0]
    assert top.chunk_id == "doc-01:c000" and top.rank == 1
    assert top.chunk.text == TEXTS["audit"]
    assert (top.chunk.doc_title, top.chunk.filename) == ("Doc audit", "doc-01.md")
    assert top.chunk.section_path == ["Doc audit", "Section 0"]
    assert (top.chunk.line_start, top.chunk.line_end) == (1, 4)
    assert top.chunk.status == "current" and top.chunk.authority_level == "standard"
    assert isinstance(top.score, float)
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert result.stale_chunk_ids == []


def test_query_is_embedded_once_and_searches_the_configured_namespace_and_top_k(
    settings_factory: Callable[..., Settings], chunks: list[Chunk]
) -> None:
    env = Env(settings_factory(**RAG_SETTINGS, dense_top_k=3), chunks)
    result = env.retrieve("audit logs")
    assert env.embeddings.queries == ["audit logs"]
    (call,) = [kw for name, kw in env.index.calls if name == "query"]
    assert call["namespace"] == NAMESPACE and call["top_k"] == 3 and call["include_metadata"] is True
    assert len(result.hits) == 3 and result.raw_match_count == 3


def test_default_top_k_is_fifteen(env: Env) -> None:
    assert env.settings.dense_top_k == 15
    env.retrieve("anything")
    (call,) = [kw for name, kw in env.index.calls if name == "query"]
    assert call["top_k"] == 15


def test_text_comes_from_canonical_records_not_from_pinecone_metadata(env: Env) -> None:
    env.index.data[NAMESPACE]["doc-01:c000"]["metadata"]["text"] = "TAMPERED TEXT IN PINECONE"
    result = env.retrieve("audit logs retained")
    assert result.hits[0].chunk.text == TEXTS["audit"]


def test_irrelevant_matches_are_returned_without_any_similarity_threshold(env: Env) -> None:
    result = env.retrieve("zebra quantum bicycle")
    assert len(result.hits) == len(TEXTS)  # every chunk, however weak the match
    assert all(isinstance(h.score, float) for h in result.hits)


def test_historical_documents_are_not_excluded(env: Env) -> None:
    result = env.retrieve("legacy api quickstart v1 endpoint requests per minute")
    by_id = {h.chunk_id: h for h in result.hits}
    assert by_id["doc-05:c000"].chunk.status == "historical"


def test_vector_for_unknown_chunk_id_is_excluded_as_stale(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    ghost = env.index.data[NAMESPACE]["doc-01:c000"]
    env.index.data[NAMESPACE]["removed-doc:c000"] = {"values": ghost["values"], "metadata": dict(ghost["metadata"])}
    with caplog.at_level(logging.WARNING, logger="atlasflow"):
        result = env.retrieve("audit logs retained")
    assert "removed-doc:c000" in result.stale_chunk_ids
    assert "removed-doc:c000" not in [h.chunk_id for h in result.hits]
    assert "removed-doc:c000" in caplog.text


def test_content_changed_after_indexing_is_detected_as_stale(env: Env, chunks: list[Chunk]) -> None:
    edited = make_chunk(1, 0, text="Audit logs are now kept for 30 days.", title="Doc audit")
    write_artifacts(env.settings.artifacts_dir, [edited, *chunks[1:]])  # local corpus moved on
    result = env.retrieve("audit logs retained", chunks=load_validated_chunks(env.settings.artifacts_dir))
    assert "doc-01:c000" in result.stale_chunk_ids
    assert "doc-01:c000" not in [h.chunk_id for h in result.hits]


def test_embedding_model_mismatch_is_detected_as_stale(env: Env) -> None:
    env.index.data[NAMESPACE]["doc-02:c000"]["metadata"]["embedding_model"] = "text-embedding-ada-002"
    result = env.retrieve("api requests per minute")
    assert "doc-02:c000" in result.stale_chunk_ids


def test_vector_without_hash_metadata_is_stale(env: Env) -> None:
    del env.index.data[NAMESPACE]["doc-03:c000"]["metadata"]["content_hash"]
    assert "doc-03:c000" in env.retrieve("single sign-on").stale_chunk_ids


def test_index_entirely_out_of_date_is_an_error_not_an_empty_answer(env: Env, chunks: list[Chunk]) -> None:
    rewritten = [make_chunk(i + 1, 0, text=f"Totally different {i}", title=f"Doc {i}") for i in range(5)]
    write_artifacts(env.settings.artifacts_dir, rewritten)
    with pytest.raises(IndexMismatchError, match="out of date"):
        env.retrieve("audit logs", chunks=load_validated_chunks(env.settings.artifacts_dir))


def test_empty_namespace_returns_no_hits(
    settings_factory: Callable[..., Settings], chunks: list[Chunk], caplog: pytest.LogCaptureFixture
) -> None:
    settings = settings_factory(**RAG_SETTINGS)
    write_artifacts(settings.artifacts_dir, chunks)
    store = NamespaceStore.from_settings(settings, FakeIndex())
    with caplog.at_level(logging.WARNING, logger="atlasflow"):
        result = retrieve_dense("audit logs", settings, embeddings=FakeEmbeddings(64), store=store)
    assert result.hits == [] and result.raw_match_count == 0
    assert "empty or not yet indexed" in caplog.text


def test_canonical_chunks_are_loaded_from_the_artifacts_directory_by_default(env: Env) -> None:
    result = retrieve_dense("audit logs retained", env.settings, embeddings=env.embeddings, store=env.store)
    assert result.hits[0].chunk_id == "doc-01:c000"


def test_pinecone_failures_surface_as_classified_errors(env: Env) -> None:
    env.index.fail_on_call("query", 1, ServiceException(status=503), times=3)
    with pytest.raises(ExternalServiceError) as raised:
        env.retrieve("audit logs")
    assert raised.value.kind == "service" and env.index.count("query") == 3  # first try + 2 retries


def test_embedding_failures_surface_as_classified_errors(env: Env) -> None:
    env.embeddings.error = TimeoutError()
    with pytest.raises(ExternalServiceError) as raised:
        env.retrieve("audit logs")
    assert raised.value.kind == "timeout"
    assert "query" not in [name for name, _ in env.index.calls]


def test_wrong_query_embedding_dimensions_are_rejected(env: Env) -> None:
    env.embeddings.wrong_dimensions = True
    with pytest.raises(EmbeddingError):
        env.retrieve("audit logs")


@pytest.mark.parametrize("query", ["", "   \n"])
def test_empty_query_is_rejected(env: Env, query: str) -> None:
    with pytest.raises(ValueError):
        env.retrieve(query)
