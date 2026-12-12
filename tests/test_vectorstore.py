"""Offline tests for index validation, namespace safety and embedding validation."""

from collections.abc import Callable

import pytest
from fakes import FakeEmbeddings, FakeIndex, FakePinecone
from helpers import RAG_SETTINGS
from pinecone.exceptions import NotFoundException, ServiceException, UnauthorizedException

from atlasflow.config import ConfigError, Settings
from atlasflow.embedding import embed_documents, embed_query
from atlasflow.errors import EmbeddingError, ExternalServiceError, IndexMismatchError
from atlasflow.vectorstore import NamespaceStore, validate_index

SettingsFactory = Callable[..., Settings]


@pytest.fixture
def settings(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS)


def vector(vector_id: str, value: float = 1.0) -> dict:
    return {"id": vector_id, "values": [value, 0.0], "metadata": {"chunk_id": vector_id}}


# --- index validation ---


def test_compatible_index_is_accepted(settings: Settings) -> None:
    info = validate_index(FakePinecone(FakeIndex()), settings)
    assert (info.dimension, info.metric, info.vector_type, info.ready) == (64, "cosine", "dense", True)
    assert info.host


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"ready": False}, "not ready"),
        ({"dimension": 1536}, "dimension"),
        ({"metric": "euclidean"}, "metric"),
        ({"vector_type": "sparse"}, "dense"),
        ({"host": ""}, "host"),
    ],
)
def test_incompatible_index_is_rejected(settings: Settings, override: dict, expected: str) -> None:
    with pytest.raises(IndexMismatchError, match=expected):
        validate_index(FakePinecone(FakeIndex(), **override), settings)


def test_all_index_problems_are_reported_together(settings: Settings) -> None:
    with pytest.raises(IndexMismatchError) as raised:
        validate_index(FakePinecone(FakeIndex(), ready=False, dimension=3, metric="dotproduct"), settings)
    message = str(raised.value)
    assert "not ready" in message and "dimension" in message and "metric" in message


def test_missing_vector_type_is_treated_as_dense(settings: Settings) -> None:
    client = FakePinecone(FakeIndex())
    client.description.vector_type = None
    assert validate_index(client, settings).vector_type == "dense"


def test_describe_failures_are_classified_and_retried(settings: Settings) -> None:
    missing = FakePinecone(FakeIndex(), error=NotFoundException(status=404, reason="Not Found"))
    with pytest.raises(ExternalServiceError) as raised:
        validate_index(missing, settings)
    assert raised.value.kind == "not_found" and missing.describe_calls == 1

    flaky = FakePinecone(FakeIndex(), error=ServiceException(status=503, reason="Unavailable"))
    with pytest.raises(ExternalServiceError):
        validate_index(flaky, settings)
    assert flaky.describe_calls == settings.api_max_retries + 1


# --- namespace safety ---


@pytest.mark.parametrize("namespace", ["", "   ", None])
def test_store_requires_a_non_empty_namespace(namespace: str | None) -> None:
    with pytest.raises(ConfigError):
        NamespaceStore(FakeIndex(), namespace, timeout_s=5, max_retries=0)  # type: ignore[arg-type]


def test_store_uses_the_configured_namespace_only(settings: Settings) -> None:
    index = FakeIndex()
    other = NamespaceStore(index, "someone-elses-ns", timeout_s=5, max_retries=0)
    other.upsert([vector("keep-me")])
    store = NamespaceStore.from_settings(settings, index)
    store.upsert([vector("a"), vector("b")])
    store.delete_ids(["a", "keep-me"])  # even a mistaken ID cannot touch another namespace
    assert index.namespace_ids("test-ns") == {"b"}
    assert index.namespace_ids("someone-elses-ns") == {"keep-me"}
    assert all(kwargs["namespace"] in {"test-ns", "someone-elses-ns"} for _, kwargs in index.calls)
    assert not any(kwargs.get("namespace") in (None, "") for _, kwargs in index.calls)


def test_store_can_only_delete_by_explicit_id(settings: Settings) -> None:
    index = FakeIndex()
    store = NamespaceStore.from_settings(settings, index)
    store.upsert([vector(f"v{i}") for i in range(250)])
    store.delete_ids([f"v{i}" for i in range(250)])
    deletes = [kwargs for name, kwargs in index.calls if name == "delete"]
    assert len(deletes) == 3  # batched at 100
    assert all(d["delete_all"] is None and d["filter"] is None and d["ids"] for d in deletes)
    assert not hasattr(store, "delete_all") and not hasattr(store, "delete_namespace")


def test_every_call_carries_the_request_timeout(settings: Settings) -> None:
    index = FakeIndex()
    store = NamespaceStore.from_settings(settings, index)
    store.upsert([vector("a")])
    store.list_ids()
    store.fetch_metadata(["a"])
    store.vector_count()
    store.query([1.0, 0.0], 3)
    store.delete_ids(["a"])
    assert {kwargs["_request_timeout"] for _, kwargs in index.calls} == {settings.request_timeout_s}


def test_list_ids_follows_pagination_and_handles_missing_namespace(settings: Settings) -> None:
    index = FakeIndex()
    store = NamespaceStore.from_settings(settings, index)
    assert store.list_ids() == []
    store.upsert([vector(f"v{i:03d}") for i in range(230)])
    assert len(store.list_ids()) == 230
    assert index.count("list_paginated") == 1 + 3

    index.fail_on_call("list_paginated", index.count("list_paginated") + 1, NotFoundException(status=404))
    assert store.list_ids() == []  # an unknown namespace is treated as empty


def test_fetch_is_batched_and_omits_missing_ids(settings: Settings) -> None:
    index = FakeIndex()
    store = NamespaceStore.from_settings(settings, index)
    store.upsert([vector(f"v{i}") for i in range(150)])
    found = store.fetch_metadata([f"v{i}" for i in range(150)] + ["nope"])
    assert len(found) == 150 and "nope" not in found
    assert index.count("fetch") == 2


def test_store_retries_transient_errors_and_surfaces_others(settings: Settings) -> None:
    index = FakeIndex()
    store = NamespaceStore.from_settings(settings, index)
    index.fail_on_call("upsert", 1, ServiceException(status=503))
    assert store.upsert([vector("a")]) == 1
    assert index.count("upsert") == 2

    index.fail_on_call("upsert", 3, UnauthorizedException(status=401))
    with pytest.raises(ExternalServiceError) as raised:
        store.upsert([vector("b")])
    assert raised.value.kind == "authentication" and index.count("upsert") == 3


def test_vector_count_is_per_namespace(settings: Settings) -> None:
    index = FakeIndex()
    NamespaceStore(index, "other", timeout_s=5, max_retries=0).upsert([vector("x")])
    store = NamespaceStore.from_settings(settings, index)
    assert store.vector_count() == 0
    store.upsert([vector("a"), vector("b")])
    assert store.vector_count() == 2


# --- embedding validation ---


def test_documents_are_embedded_in_configured_batches() -> None:
    fake = FakeEmbeddings(dimensions=16)
    vectors = embed_documents(fake, [f"text {i}" for i in range(150)], dimensions=16, batch_size=64)
    assert [len(b) for b in fake.document_batches] == [64, 64, 22]
    assert len(vectors) == 150 and all(len(v) == 16 for v in vectors)


def test_embedding_count_mismatch_is_rejected() -> None:
    with pytest.raises(EmbeddingError, match="vectors for"):
        embed_documents(FakeEmbeddings(16, drop_one=True), ["a", "b", "c"], dimensions=16, batch_size=64)


def test_embedding_dimension_mismatch_is_rejected() -> None:
    with pytest.raises(EmbeddingError, match="dimensions"):
        embed_documents(FakeEmbeddings(16, wrong_dimensions=True), ["a"], dimensions=16, batch_size=64)
    with pytest.raises(EmbeddingError, match="dimensions"):
        embed_query(FakeEmbeddings(16, wrong_dimensions=True), "a", dimensions=16)


def test_zero_and_non_finite_vectors_are_rejected() -> None:
    with pytest.raises(EmbeddingError, match="zero"):
        embed_documents(FakeEmbeddings(16, zero_vectors=True), ["a"], dimensions=16, batch_size=8)

    class NanEmbeddings(FakeEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return [float("nan")] * self.dimensions

    with pytest.raises(EmbeddingError, match="non-finite"):
        embed_query(NanEmbeddings(16), "a", dimensions=16)


def test_embedding_service_errors_are_classified() -> None:
    with pytest.raises(ExternalServiceError) as raised:
        embed_documents(FakeEmbeddings(16, error=TimeoutError()), ["a"], dimensions=16, batch_size=8)
    assert raised.value.kind == "timeout" and raised.value.service == "OpenAI"
    with pytest.raises(ExternalServiceError):
        embed_query(FakeEmbeddings(16, error=ConnectionError()), "a", dimensions=16)
