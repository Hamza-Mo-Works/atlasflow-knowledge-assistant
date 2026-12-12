"""Compatibility checks against the INSTALLED Pinecone SDK (offline: the HTTP layer is stubbed).

These guard the exact call shapes and response models this project relies on, so an SDK
upgrade that changes them fails here rather than during a paid indexing run.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pinecone import Pinecone
from pinecone.core.openapi.db_control.model.deletion_protection import DeletionProtection
from pinecone.core.openapi.db_control.model.index_model import IndexModel as OpenAPIIndexModel
from pinecone.core.openapi.db_control.model.index_model_spec import IndexModelSpec
from pinecone.core.openapi.db_control.model.index_model_status import IndexModelStatus
from pinecone.core.openapi.db_control.model.serverless_spec import ServerlessSpec
from pinecone.core.openapi.db_data.model.index_description import IndexDescription
from pinecone.core.openapi.db_data.model.list_item import ListItem
from pinecone.core.openapi.db_data.model.list_response import ListResponse
from pinecone.core.openapi.db_data.model.namespace_summary import NamespaceSummary
from pinecone.core.openapi.db_data.model.pagination import Pagination
from pinecone.db_control.models import IndexModel

from atlasflow.config import Settings
from atlasflow.vectorstore import NamespaceStore, get_field, validate_index

TIMEOUT = 7.5


def real_index_description(*, ready: bool = True, dimension: int = 1536) -> IndexModel:
    return IndexModel(
        OpenAPIIndexModel(
            name="atlasflow-knowledge",
            metric="cosine",
            host="atlasflow-knowledge-abc.svc.aped-1234-abcd.pinecone.io",
            spec=IndexModelSpec(serverless=ServerlessSpec(cloud="aws", region="us-east-1")),
            status=IndexModelStatus(ready=ready, state="Ready" if ready else "Initializing"),
            deletion_protection=DeletionProtection("disabled"),
            dimension=dimension,
            vector_type="dense",
        )
    )


def settings(**overrides: object) -> Settings:
    values = {
        "pinecone_api_key": "pcsk-test-key",
        "pinecone_index_name": "atlasflow-knowledge",
        "pinecone_namespace": "atlasflow-v1",
    }
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]


def test_validate_index_reads_the_real_describe_index_model() -> None:
    client = SimpleNamespace(describe_index=lambda name: real_index_description())
    info = validate_index(client, settings())
    assert (info.dimension, info.metric, info.vector_type, info.ready) == (1536, "cosine", "dense", True)
    assert info.host.endswith("pinecone.io")


def test_validate_index_rejects_a_real_model_that_is_not_ready() -> None:
    from atlasflow.errors import IndexMismatchError

    client = SimpleNamespace(describe_index=lambda name: real_index_description(ready=False))
    with pytest.raises(IndexMismatchError, match="not ready"):
        validate_index(client, settings())


def test_response_models_are_readable_with_get_field() -> None:
    stats = IndexDescription(
        namespaces={"atlasflow-v1": NamespaceSummary(vector_count=233)},
        dimension=1536,
        index_fullness=0.0,
        total_vector_count=233,
    )
    assert get_field(get_field(stats, "namespaces").get("atlasflow-v1"), "vector_count") == 233
    page = ListResponse(vectors=[ListItem(id="a:c000")], pagination=Pagination(next="tok"), namespace="n")
    assert [get_field(item, "id") for item in get_field(page, "vectors")] == ["a:c000"]
    assert get_field(get_field(page, "pagination"), "next") == "tok"
    assert get_field(get_field(ListResponse(vectors=[], namespace="n"), "pagination"), "next") is None


def test_real_index_object_accepts_our_calls_and_forwards_timeout_and_namespace() -> None:
    index = Pinecone(api_key="pcsk-test-key").Index(host="atlasflow-knowledge-abc.svc.aped-1234-abcd.pinecone.io")
    if not hasattr(index, "_vector_api"):
        pytest.skip("Pinecone SDK internals changed; update this compatibility test")
    api = MagicMock()
    api.list_vectors.return_value = SimpleNamespace(vectors=[SimpleNamespace(id="a:c000")], pagination=None)
    api.fetch_vectors.return_value = SimpleNamespace(namespace="n", vectors={}, usage=None)
    api.upsert_vectors.return_value = SimpleNamespace(upserted_count=1)
    api.delete_vectors.return_value = {}
    api.describe_index_stats.return_value = SimpleNamespace(namespaces={"n": SimpleNamespace(vector_count=3)})
    api.query_vectors.return_value = SimpleNamespace(matches=[], _data_store={}, namespace="n", usage=None)
    index._vector_api = api

    store = NamespaceStore(index, "n", timeout_s=TIMEOUT, max_retries=0)
    assert store.list_ids() == ["a:c000"]
    assert api.list_vectors.call_args.kwargs == {"limit": 100, "namespace": "n", "_request_timeout": TIMEOUT}
    assert store.fetch_metadata(["a:c000"]) == {}
    assert api.fetch_vectors.call_args.kwargs == {"ids": ["a:c000"], "namespace": "n", "_request_timeout": TIMEOUT}

    metadata = {"text": "x", "section_path": ["A", "B"], "line_start": 3, "authority_level": "standard"}
    assert store.upsert([{"id": "a:c000", "values": [0.1, 0.2], "metadata": metadata}]) == 1
    request = api.upsert_vectors.call_args.args[0]
    assert request.namespace == "n" and request.vectors[0].id == "a:c000"
    assert request.vectors[0].metadata == metadata
    assert api.upsert_vectors.call_args.kwargs == {"_request_timeout": TIMEOUT}

    store.delete_ids(["a:c000"])
    delete_request = api.delete_vectors.call_args.args[0]
    assert delete_request.ids == ["a:c000"] and delete_request.namespace == "n"
    assert "delete_all" not in delete_request.to_dict() and "filter" not in delete_request.to_dict()
    assert api.delete_vectors.call_args.kwargs == {"_request_timeout": TIMEOUT}

    assert store.vector_count() == 3
    store.query([0.1, 0.2], 5)
    query_request = api.query_vectors.call_args.args[0]
    assert (query_request.top_k, query_request.namespace) == (5, "n")
    assert query_request.include_metadata is True and query_request.include_values is False
    assert api.query_vectors.call_args.kwargs == {"_request_timeout": TIMEOUT}
