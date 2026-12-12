"""Offline tests for Pinecone vector records and the reindexing plan."""

import json
from collections.abc import Callable

import pytest
from helpers import RAG_SETTINGS, make_chunk, make_chunks

from atlasflow.config import Settings
from atlasflow.errors import KnowledgeBaseDataError
from atlasflow.indexing.records import (
    PINECONE_METADATA_LIMIT_BYTES,
    build_vector,
    chunk_to_metadata,
    plan_indexing,
    vector_id,
)

SettingsFactory = Callable[..., Settings]


@pytest.fixture
def settings(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS)


def test_vector_id_is_the_deterministic_chunk_id() -> None:
    chunk = make_chunk(3, 7)
    assert vector_id(chunk) == "doc-03:c007" == chunk.chunk_id
    assert vector_id(make_chunk(3, 7)) == vector_id(chunk)


def test_metadata_retains_required_fields(settings: Settings) -> None:
    chunk = make_chunk(1, 2, authority_level="authoritative", doc_date="2026-01-15")
    chunk = chunk.model_copy(update={"related_doc_ids": ["doc-02"]})
    md = chunk_to_metadata(chunk, settings)
    assert md["text"] == chunk.text
    assert md["embedding_text"] == chunk.embedding_text
    assert md["doc_id"] == "doc-01" and md["filename"] == "doc-01.md"
    assert md["doc_title"] == chunk.doc_title
    assert md["section_path"] == chunk.section_path
    assert (md["line_start"], md["line_end"]) == (chunk.line_start, chunk.line_end)
    assert md["authority_level"] == "authoritative" and md["authoritative_for"] == ["billing"]
    assert md["status"] == "current"
    assert md["doc_date"] == "2026-01-15" and md["doc_date_kind"] == "last_updated"
    assert md["topics"] == ["testing"] and md["related_doc_ids"] == ["doc-02"]
    assert md["content_hash"] == chunk.content_hash
    assert md["embedding_model"] == settings.embedding_model
    assert md["embedding_dimensions"] == 64


def test_metadata_is_flat_and_contains_no_nulls(settings: Settings) -> None:
    md = chunk_to_metadata(make_chunk(), settings)  # no date, no related docs, no authority scope
    for key, value in md.items():
        assert value is not None, key
        assert isinstance(value, str | int | float | bool | list), key
        if isinstance(value, list):
            assert value and all(isinstance(item, str) for item in value), key
    assert {"doc_date", "doc_date_kind", "related_doc_ids", "authoritative_for"}.isdisjoint(md)
    json.dumps(md)  # serializable


def test_oversized_metadata_is_rejected(settings: Settings) -> None:
    huge = make_chunk(text="x" * (PINECONE_METADATA_LIMIT_BYTES + 1))
    with pytest.raises(KnowledgeBaseDataError, match="limit"):
        chunk_to_metadata(huge, settings)


def test_build_vector_shape(settings: Settings) -> None:
    chunk = make_chunk()
    vector = build_vector(chunk, [1, 2.5], settings)
    assert vector["id"] == chunk.chunk_id
    assert vector["values"] == [1.0, 2.5]
    assert vector["metadata"]["chunk_id"] == chunk.chunk_id


def stored(chunks, settings: Settings) -> dict:
    return {vector_id(c): chunk_to_metadata(c, settings) for c in chunks}


def test_plan_for_empty_namespace_upserts_everything(settings: Settings) -> None:
    chunks = make_chunks(5)
    plan = plan_indexing(chunks, settings, [], {})
    assert [c.chunk_id for c in plan.to_upsert] == [c.chunk_id for c in chunks]
    assert plan.unchanged_ids == [] and plan.stale_ids == []


def test_plan_for_unchanged_corpus_is_a_noop(settings: Settings) -> None:
    chunks = make_chunks(5)
    existing = stored(chunks, settings)
    plan = plan_indexing(chunks, settings, list(existing), existing)
    assert plan.to_upsert == [] and plan.stale_ids == []
    assert len(plan.unchanged_ids) == 5


def test_plan_detects_changed_text_new_and_stale_chunks(settings: Settings) -> None:
    old = make_chunks(4)
    existing = stored(old, settings)
    changed = make_chunk(1, 1, text="Completely new wording about retention.")
    new = make_chunk(9, 0)
    current = [old[0], changed, old[2], new]  # old[3] removed from the corpus
    plan = plan_indexing(current, settings, list(existing), existing)
    assert {c.chunk_id for c in plan.to_upsert} == {changed.chunk_id, new.chunk_id}
    assert set(plan.unchanged_ids) == {old[0].chunk_id, old[2].chunk_id}
    assert plan.stale_ids == [old[3].chunk_id]


def test_plan_reupserts_when_embedding_model_changes(
    settings: Settings, settings_factory: SettingsFactory
) -> None:
    chunks = make_chunks(3)
    existing = stored(chunks, settings)
    other = settings_factory(**{**RAG_SETTINGS, "embedding_dimensions": 32})
    plan = plan_indexing(chunks, other, list(existing), existing)
    assert len(plan.to_upsert) == 3


def test_plan_tolerates_float_numbers_returned_by_pinecone(settings: Settings) -> None:
    chunks = make_chunks(2)
    existing = stored(chunks, settings)
    for md in existing.values():
        for key in ("line_start", "line_end", "chunk_index", "token_count"):
            md[key] = float(md[key])
    assert plan_indexing(chunks, settings, list(existing), existing).to_upsert == []


def test_id_listed_but_metadata_missing_is_reupserted(settings: Settings) -> None:
    chunks = make_chunks(2)
    plan = plan_indexing(chunks, settings, [c.chunk_id for c in chunks], {})
    assert len(plan.to_upsert) == 2 and plan.stale_ids == []
