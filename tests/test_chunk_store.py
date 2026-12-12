"""Offline tests for canonical chunk loading and validation."""

import hashlib
import json
from pathlib import Path

import pytest
from helpers import make_chunk, make_chunks, write_artifacts

from atlasflow.chunk_store import get_canonical_chunks, load_validated_chunks
from atlasflow.errors import KnowledgeBaseDataError


def test_valid_chunks_load_with_hashes(tmp_path: Path) -> None:
    chunks = make_chunks(12)
    write_artifacts(tmp_path, chunks)
    loaded = load_validated_chunks(tmp_path)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in chunks]
    assert loaded.by_id["doc-01:c003"].text == chunks[3].text
    assert loaded.file_sha256 == hashlib.sha256((tmp_path / "chunks.jsonl").read_bytes()).hexdigest()
    assert loaded.source_corpus_sha256 == "f" * 64


def test_missing_file_gives_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeBaseDataError, match="ingestion"):
        load_validated_chunks(tmp_path)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    write_artifacts(tmp_path, [], with_report=False)
    with pytest.raises(KnowledgeBaseDataError, match="no chunks"):
        load_validated_chunks(tmp_path)


def test_invalid_json_record_is_rejected_with_line_number(tmp_path: Path) -> None:
    write_artifacts(tmp_path, make_chunks(2), with_report=False)
    with open(tmp_path / "chunks.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"chunk_id": "x"}\n')
    with pytest.raises(KnowledgeBaseDataError, match="line 3"):
        load_validated_chunks(tmp_path)


def test_duplicate_chunk_ids_are_rejected(tmp_path: Path) -> None:
    chunk = make_chunk()
    write_artifacts(tmp_path, [chunk, chunk], with_report=False)
    with pytest.raises(KnowledgeBaseDataError, match="Duplicate chunk_id"):
        load_validated_chunks(tmp_path)


def test_tampered_text_fails_hash_check(tmp_path: Path) -> None:
    chunk = make_chunk()
    tampered = chunk.model_copy(update={"embedding_text": chunk.embedding_text + " (edited)"})
    write_artifacts(tmp_path, [tampered], with_report=False)
    with pytest.raises(KnowledgeBaseDataError, match="content_hash"):
        load_validated_chunks(tmp_path)


def test_chunk_id_must_match_document(tmp_path: Path) -> None:
    wrong = make_chunk().model_copy(update={"chunk_id": "other-doc:c000"})
    write_artifacts(tmp_path, [wrong], with_report=False)
    with pytest.raises(KnowledgeBaseDataError, match="doc_id"):
        load_validated_chunks(tmp_path)


def test_blank_text_is_rejected(tmp_path: Path) -> None:
    blank = make_chunk(text="   ")
    write_artifacts(tmp_path, [blank], with_report=False)
    with pytest.raises(KnowledgeBaseDataError, match="empty text"):
        load_validated_chunks(tmp_path)


def test_chunk_count_must_agree_with_ingestion_report(tmp_path: Path) -> None:
    write_artifacts(tmp_path, make_chunks(3))
    (tmp_path / "ingestion_report.json").write_text(json.dumps({"chunk_count": 99}), encoding="utf-8")
    with pytest.raises(KnowledgeBaseDataError, match="re-run ingestion"):
        load_validated_chunks(tmp_path)


def test_missing_report_is_tolerated_with_unknown_source_hash(tmp_path: Path) -> None:
    write_artifacts(tmp_path, make_chunks(3), with_report=False)
    assert load_validated_chunks(tmp_path).source_corpus_sha256 is None


def test_real_artifacts_load_when_present() -> None:
    """The repository's real chunks.jsonl (if generated) must satisfy every invariant."""
    from atlasflow.config import PROJECT_ROOT

    if not (PROJECT_ROOT / "artifacts" / "chunks.jsonl").is_file():
        pytest.skip("artifacts/chunks.jsonl has not been generated")
    loaded = load_validated_chunks(PROJECT_ROOT / "artifacts")
    assert len(loaded.chunks) == len(loaded.by_id) > 0


def test_cache_reloads_when_file_changes(tmp_path: Path) -> None:
    write_artifacts(tmp_path, make_chunks(2))
    first = get_canonical_chunks(tmp_path)
    assert get_canonical_chunks(tmp_path) is first
    write_artifacts(tmp_path, make_chunks(3))
    assert len(get_canonical_chunks(tmp_path).chunks) == 3
