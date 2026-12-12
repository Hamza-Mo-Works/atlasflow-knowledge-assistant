"""Dense retrieval: OpenAI query embedding + Pinecone vector search.

Every hit is hydrated from the canonical local chunk record, never from the text
stored in Pinecone. A match is excluded as stale when its ID is not in the canonical
corpus, or when its stored ``content_hash`` / ``embedding_model`` differ from the
canonical record and current settings (the vector then describes different text).

Scores are raw similarity values from Pinecone (cosine for this project). They are
not probabilities and no similarity threshold is applied: ranking only. Historical
documents are not filtered out.
"""

import logging
from dataclasses import dataclass
from typing import Any

from atlasflow.chunk_store import LoadedChunks, get_canonical_chunks
from atlasflow.clients import get_embeddings, get_pinecone_index
from atlasflow.config import Settings
from atlasflow.embedding import embed_query
from atlasflow.errors import IndexMismatchError
from atlasflow.schemas import RetrievedChunk
from atlasflow.vectorstore import NamespaceStore, get_field

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DenseRetrievalResult:
    hits: list[RetrievedChunk]  # valid, canonical hits in similarity order
    stale_chunk_ids: list[str]  # matched vectors that were excluded as stale
    raw_match_count: int


def _is_current(metadata: dict[str, Any], chunk_hash: str, embedding_model: str) -> bool:
    return (
        metadata.get("content_hash") == chunk_hash
        and metadata.get("embedding_model") == embedding_model
    )


def retrieve_dense(
    query: str,
    settings: Settings,
    *,
    embeddings: Any | None = None,
    store: NamespaceStore | None = None,
    chunks: LoadedChunks | None = None,
    top_k: int | None = None,
) -> DenseRetrievalResult:
    """Return the top-``DENSE_TOP_K`` canonical chunks for ``query``, best first.

    Raises ``ExternalServiceError`` for OpenAI/Pinecone failures, ``EmbeddingError`` for a
    malformed embedding, ``KnowledgeBaseDataError`` for bad local chunk data, and
    ``IndexMismatchError`` when matches exist but none correspond to the current corpus.
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    canonical = chunks if chunks is not None else get_canonical_chunks(settings.artifacts_dir)
    embedder = embeddings if embeddings is not None else get_embeddings(settings)
    vector_store = store or NamespaceStore.from_settings(settings, get_pinecone_index(settings))

    query_vector = embed_query(embedder, query, dimensions=settings.embedding_dimensions)
    matches = vector_store.query(query_vector, top_k or settings.dense_top_k)

    hits: list[RetrievedChunk] = []
    stale: list[str] = []
    seen: set[str] = set()
    for match in matches:
        chunk_id = str(get_field(match, "id"))
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = canonical.by_id.get(chunk_id)
        metadata = dict(get_field(match, "metadata") or {})
        if chunk is None or not _is_current(metadata, chunk.content_hash, settings.embedding_model):
            stale.append(chunk_id)
            continue
        hits.append(
            RetrievedChunk(rank=len(hits) + 1, score=float(get_field(match, "score", 0.0)), chunk=chunk)
        )

    if stale:
        logger.warning(
            "Excluded %d stale or unknown vector(s) from retrieval: %s. Re-run indexing "
            "(python -m atlasflow.indexing.pipeline --delete-stale).",
            len(stale),
            ", ".join(stale[:10]),
        )
    if matches and not hits:
        raise IndexMismatchError(
            "None of the retrieved vectors match the current knowledge base chunks; "
            "the search index is out of date."
        )
    if not matches:
        logger.warning(
            "Pinecone returned no matches; the namespace %r may be empty or not yet indexed.",
            vector_store.namespace,
        )
    return DenseRetrievalResult(hits=hits, stale_chunk_ids=stale, raw_match_count=len(matches))
