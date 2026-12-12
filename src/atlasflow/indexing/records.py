"""Pinecone vector records: deterministic IDs, flat metadata and the reindexing plan."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from atlasflow.config import Settings
from atlasflow.errors import KnowledgeBaseDataError
from atlasflow.schemas import Chunk

# Pinecone allows at most 40 KB of metadata per vector.
PINECONE_METADATA_LIMIT_BYTES = 40_960


def vector_id(chunk: Chunk) -> str:
    """The vector ID is the deterministic chunk ID (``<doc_id>:cNNN``)."""
    return chunk.chunk_id


def chunk_to_metadata(chunk: Chunk, settings: Settings) -> dict[str, Any]:
    """Flat Pinecone metadata: strings, numbers and lists of strings only.

    Null values and empty lists are omitted (Pinecone does not accept null, and an
    absent key is unambiguous). The canonical local chunk record, not this copy,
    is what answers are built from; ``content_hash`` lets retrieval detect drift.
    """
    metadata: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "filename": chunk.filename,
        "doc_title": chunk.doc_title,
        "section_path": list(chunk.section_path),
        "chunk_index": chunk.chunk_index,
        "part_index": chunk.part_index,
        "part_count": chunk.part_count,
        "line_start": chunk.line_start,
        "line_end": chunk.line_end,
        "text": chunk.text,
        "embedding_text": chunk.embedding_text,
        "token_count": chunk.token_count,
        "content_hash": chunk.content_hash,
        "category": chunk.category,
        "source_type": chunk.source_type,
        "authority_level": chunk.authority_level,
        "status": chunk.status,
        "topics": list(chunk.topics),
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
    }
    optional: dict[str, Any] = {
        "authoritative_for": list(chunk.authoritative_for),
        "doc_date": chunk.doc_date,
        "doc_date_kind": chunk.doc_date_kind,
        "related_doc_ids": list(chunk.related_doc_ids),
    }
    metadata.update({key: value for key, value in optional.items() if value not in (None, [])})

    size = len(json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
    if size > PINECONE_METADATA_LIMIT_BYTES:
        raise KnowledgeBaseDataError(
            f"{chunk.chunk_id}: Pinecone metadata is {size} bytes (limit {PINECONE_METADATA_LIMIT_BYTES})"
        )
    return metadata


def build_vector(chunk: Chunk, values: Sequence[float], settings: Settings) -> dict[str, Any]:
    return {
        "id": vector_id(chunk),
        "values": [float(v) for v in values],
        "metadata": chunk_to_metadata(chunk, settings),
    }


@dataclass(frozen=True)
class IndexingPlan:
    to_upsert: list[Chunk]  # missing from the namespace, or stored metadata differs
    unchanged_ids: list[str]
    stale_ids: list[str]  # in the namespace but no longer in the corpus


def plan_indexing(
    chunks: Sequence[Chunk],
    settings: Settings,
    existing_ids: Sequence[str],
    existing_metadata: Mapping[str, Mapping[str, Any]],
) -> IndexingPlan:
    """Decide what to upsert and what is stale, from the namespace's current state.

    A chunk is unchanged only when the stored metadata equals what would be written now
    (this covers text, ``content_hash``, embedding model/dimensions and every field),
    so an unchanged corpus re-indexes to a no-op.
    """
    corpus_ids = {vector_id(c) for c in chunks}
    to_upsert: list[Chunk] = []
    unchanged: list[str] = []
    for chunk in chunks:
        stored = existing_metadata.get(vector_id(chunk))
        if stored is not None and dict(stored) == chunk_to_metadata(chunk, settings):
            unchanged.append(vector_id(chunk))
        else:
            to_upsert.append(chunk)
    stale = sorted(set(existing_ids) - corpus_ids)
    return IndexingPlan(to_upsert, unchanged, stale)
