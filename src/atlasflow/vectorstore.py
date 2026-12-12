"""Namespace-scoped Pinecone operations with timeouts, bounded retries and safe errors.

``NamespaceStore`` is the only code that touches vector data. Safety properties:

- It is bound to one non-empty namespace; the default (empty) namespace is never used.
- Deletion is by explicit vector ID only. There is no delete-all, no metadata-filter
  delete, no namespace deletion and no index deletion anywhere in this module.
- Every call carries a request timeout and goes through ``call_with_retries``.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from atlasflow.config import ConfigError, Settings
from atlasflow.errors import ExternalServiceError, IndexMismatchError, call_with_retries

T = TypeVar("T")
LIST_PAGE_SIZE = 100
FETCH_BATCH_SIZE = 100
DELETE_BATCH_SIZE = 100


def get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an SDK model or a plain mapping."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def batched(items: Sequence[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


@dataclass(frozen=True)
class IndexInfo:
    name: str
    host: str
    dimension: int | None
    metric: str | None
    vector_type: str
    ready: bool


def validate_index(pinecone_client: Any, settings: Settings) -> IndexInfo:
    """Check the configured index exists, is ready and matches the embedding setup.

    Raises ``IndexMismatchError`` listing every problem found. The index is only
    read (``describe_index``); nothing is created or changed.
    """
    _, index_name = settings.require_pinecone_settings()
    description = call_with_retries(
        "Pinecone",
        "describe index",
        lambda: pinecone_client.describe_index(index_name),
        max_retries=settings.api_max_retries,
    )
    info = IndexInfo(
        name=index_name,
        host=str(get_field(description, "host", "")),
        dimension=get_field(description, "dimension"),
        metric=get_field(description, "metric"),
        # Older/pod indexes may not report a vector type; those are dense.
        vector_type=str(get_field(description, "vector_type") or "dense"),
        ready=bool(get_field(get_field(description, "status"), "ready", False)),
    )
    problems: list[str] = []
    if not info.ready:
        problems.append("index is not ready yet")
    if info.vector_type != "dense":
        problems.append(f"vector type is {info.vector_type!r}, expected 'dense'")
    if info.dimension != settings.embedding_dimensions:
        problems.append(
            f"index dimension is {info.dimension}, but EMBEDDING_DIMENSIONS="
            f"{settings.embedding_dimensions}"
        )
    if info.metric != settings.pinecone_metric:
        problems.append(f"index metric is {info.metric!r}, but PINECONE_METRIC={settings.pinecone_metric!r}")
    if not info.host:
        problems.append("index host is unavailable")
    if problems:
        raise IndexMismatchError(f"Pinecone index {index_name!r} is not usable: " + "; ".join(problems))
    return info


class NamespaceStore:
    """Vector operations restricted to a single namespace of one index."""

    def __init__(self, index: Any, namespace: str, *, timeout_s: float, max_retries: int) -> None:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ConfigError("A non-empty Pinecone namespace is required")
        self._index = index
        self.namespace = namespace.strip()
        self._timeout_s = timeout_s
        self._max_retries = max_retries

    @classmethod
    def from_settings(cls, settings: Settings, index: Any) -> "NamespaceStore":
        return cls(
            index,
            settings.require_pinecone_namespace(),
            timeout_s=settings.request_timeout_s,
            max_retries=settings.api_max_retries,
        )

    def _call(self, operation: str, func: Any) -> Any:
        return call_with_retries("Pinecone", operation, func, max_retries=self._max_retries)

    def list_ids(self) -> list[str]:
        """All vector IDs currently in the namespace (empty if it does not exist yet)."""
        ids: list[str] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {
                "namespace": self.namespace,
                "limit": LIST_PAGE_SIZE,
                "_request_timeout": self._timeout_s,
            }
            if token:
                kwargs["pagination_token"] = token
            try:
                page = self._call("list vector ids", lambda: self._index.list_paginated(**kwargs))
            except ExternalServiceError as exc:
                if exc.kind == "not_found":  # namespace not created yet
                    return ids
                raise
            ids.extend(str(get_field(item, "id")) for item in (get_field(page, "vectors") or []))
            token = get_field(get_field(page, "pagination"), "next")
            if not token:
                return ids

    def fetch_metadata(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Stored metadata for the given IDs (IDs that do not exist are omitted)."""
        found: dict[str, dict[str, Any]] = {}
        for batch in batched(list(ids), FETCH_BATCH_SIZE):
            response = self._call(
                "fetch vectors",
                lambda: self._index.fetch(
                    ids=batch, namespace=self.namespace, _request_timeout=self._timeout_s
                ),
            )
            for vector_id, vector in (get_field(response, "vectors") or {}).items():
                found[str(vector_id)] = dict(get_field(vector, "metadata") or {})
        return found

    def upsert(self, vectors: list[dict[str, Any]]) -> int:
        """Upsert one batch (idempotent for the same IDs); returns Pinecone's upserted count."""
        response = self._call(
            "upsert vectors",
            lambda: self._index.upsert(
                vectors=vectors, namespace=self.namespace, _request_timeout=self._timeout_s
            ),
        )
        return int(get_field(response, "upserted_count", 0) or 0)

    def delete_ids(self, ids: Sequence[str]) -> None:
        """Delete the given vector IDs from this namespace. Nothing else can be deleted."""
        for batch in batched(list(ids), DELETE_BATCH_SIZE):
            self._call(
                "delete vectors",
                lambda: self._index.delete(
                    ids=batch, namespace=self.namespace, _request_timeout=self._timeout_s
                ),
            )

    def vector_count(self) -> int:
        """Vector count for this namespace. Eventually consistent: it can lag recent writes."""
        stats = self._call(
            "describe index stats",
            lambda: self._index.describe_index_stats(_request_timeout=self._timeout_s),
        )
        summary = (get_field(stats, "namespaces") or {}).get(self.namespace)
        return int(get_field(summary, "vector_count", 0) or 0)

    def query(self, vector: list[float], top_k: int) -> list[Any]:
        """Nearest vectors with metadata, best first (scores are raw similarity values)."""
        response = self._call(
            "query vectors",
            lambda: self._index.query(
                vector=vector,
                top_k=top_k,
                namespace=self.namespace,
                include_metadata=True,
                include_values=False,
                _request_timeout=self._timeout_s,
            ),
        )
        return list(get_field(response, "matches") or [])
