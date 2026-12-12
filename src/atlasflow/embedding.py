"""Validated embedding calls shared by indexing and retrieval.

The OpenAI SDK already retries transient failures (``API_MAX_RETRIES``), so calls
here are not retried again; failures are classified into ``ExternalServiceError``.
Responses are verified for count, dimensions and finite, non-zero values before
anything is written to or queried against the vector index.
"""

import logging
import math
from collections.abc import Sequence
from typing import Any

from atlasflow.errors import EmbeddingError, classify_exception
from atlasflow.vectorstore import batched

logger = logging.getLogger(__name__)


def _check_vector(vector: Sequence[float], dimensions: int) -> None:
    if len(vector) != dimensions:
        raise EmbeddingError(f"Embedding has {len(vector)} dimensions; expected {dimensions}")
    if not all(isinstance(v, int | float) and math.isfinite(v) for v in vector):
        raise EmbeddingError("Embedding contains non-numeric or non-finite values")
    if not any(v != 0 for v in vector):
        raise EmbeddingError("Embedding is a zero vector")


def embed_documents(
    embeddings: Any, texts: Sequence[str], *, dimensions: int, batch_size: int
) -> list[list[float]]:
    """Embed ``texts`` in batches; the result has one validated vector per text, in order."""
    vectors: list[list[float]] = []
    for batch in batched(list(texts), batch_size):
        try:
            result = embeddings.embed_documents(batch)
        except Exception as exc:  # noqa: BLE001 - classified into a safe error
            raise classify_exception("OpenAI", "embed documents", exc) from exc
        if len(result) != len(batch):
            raise EmbeddingError(
                f"Embedding service returned {len(result)} vectors for {len(batch)} inputs"
            )
        for vector in result:
            _check_vector(vector, dimensions)
        vectors.extend([float(v) for v in vector] for vector in result)
        logger.info("Embedded %d/%d texts", len(vectors), len(texts))
    return vectors


def embed_query(embeddings: Any, text: str, *, dimensions: int) -> list[float]:
    """Embed one query string and validate the vector."""
    try:
        vector = embeddings.embed_query(text)
    except Exception as exc:  # noqa: BLE001 - classified into a safe error
        raise classify_exception("OpenAI", "embed query", exc) from exc
    _check_vector(vector, dimensions)
    return [float(v) for v in vector]
