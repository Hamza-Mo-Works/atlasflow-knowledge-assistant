"""Offline tests for the ingestion pipeline (writes only to tmp_path)."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import assert_chunk_matches_source

from atlasflow.config import Settings
from atlasflow.ingestion import pipeline, tokens
from atlasflow.ingestion.tokens import TokenizerUnavailableError
from atlasflow.ingestion.pipeline import (
    CHUNKS_FILENAME,
    REPORT_FILENAME,
    load_chunks,
    run_ingestion,
    write_artifacts,
)
from atlasflow.schemas import Manifest

SettingsFactory = Callable[..., Settings]


def kb_snapshot(kb: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(kb.glob("*"))}


@pytest.fixture
def tiny_settings(
    settings_factory: SettingsFactory, tiny_kb: Path, tiny_manifest: Manifest, tmp_path: Path
) -> Settings:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(tiny_manifest.model_dump_json(), encoding="utf-8")
    return settings_factory(kb_dir=tiny_kb, manifest_path=manifest_path)


def test_ingestion_produces_expected_chunks_and_report(tiny_settings: Settings) -> None:
    result = run_ingestion(tiny_settings)
    assert [c.chunk_id for c in result.chunks] == [
        "alpha-guide:c000",
        "alpha-guide:c001",
        "alpha-guide:c002",
        "alpha-guide:c003",
        "beta-policy:c000",
    ]
    report = result.report
    assert report["document_count"] == 2
    assert report["chunk_count"] == 5
    assert report["chunks_over_limit"] == 0
    assert report["tokenizer"].startswith("approx:")
    assert report["tokenizer_exact"] is False
    assert report["documents"]["alpha-guide"]["chunks"] == 4


def test_artifacts_roundtrip_and_are_idempotent(tiny_settings: Settings) -> None:
    result = run_ingestion(tiny_settings)
    chunks_path, report_path = write_artifacts(result, tiny_settings.artifacts_dir)
    assert chunks_path.name == CHUNKS_FILENAME and report_path.name == REPORT_FILENAME
    first = (chunks_path.read_bytes(), report_path.read_bytes())

    assert load_chunks(tiny_settings.artifacts_dir) == result.chunks

    write_artifacts(run_ingestion(tiny_settings), tiny_settings.artifacts_dir)
    assert (chunks_path.read_bytes(), report_path.read_bytes()) == first
    assert not list(tiny_settings.artifacts_dir.glob("*.tmp"))


def test_ingestion_never_modifies_knowledge_base(tiny_settings: Settings) -> None:
    before = kb_snapshot(tiny_settings.kb_dir)
    write_artifacts(run_ingestion(tiny_settings), tiny_settings.artifacts_dir)
    assert kb_snapshot(tiny_settings.kb_dir) == before


def test_changed_document_changes_only_its_chunk_hashes(tiny_settings: Settings) -> None:
    before = {c.chunk_id: c.content_hash for c in run_ingestion(tiny_settings).chunks}
    beta = tiny_settings.kb_dir / "beta-policy.md"
    beta.write_text(beta.read_text(encoding="utf-8") + "\nExtra sentence.\n", encoding="utf-8")
    after = {c.chunk_id: c.content_hash for c in run_ingestion(tiny_settings).chunks}
    assert {k for k in before if before[k] != after[k]} == {"beta-policy:c000"}


def test_chunks_match_source_text_and_line_ranges(tiny_settings: Settings) -> None:
    for chunk in run_ingestion(tiny_settings).chunks:
        source = (tiny_settings.kb_dir / chunk.filename).read_text(encoding="utf-8")
        assert_chunk_matches_source(chunk, source)


def test_default_tiktoken_without_cached_vocabulary_fails_loudly(
    settings_factory: SettingsFactory,
    tiny_kb: Path,
    tiny_manifest: Manifest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(tiny_manifest.model_dump_json(), encoding="utf-8")
    settings = settings_factory(kb_dir=tiny_kb, manifest_path=manifest_path, tokenizer="tiktoken")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "empty-tiktoken-cache"))
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)

    with pytest.raises(TokenizerUnavailableError):
        pipeline.get_tokenizer(settings.tokenizer, settings.tokenizer_encoding)
    with pytest.raises(TokenizerUnavailableError):
        run_ingestion(settings)  # no tokenizer passed: resolved from settings, no fallback

    assert pipeline.main([]) == 1  # non-zero exit with an actionable logged error
    assert not settings.artifacts_dir.exists()  # nothing written on failure


def test_historical_documents_are_kept_and_flagged(settings_factory: SettingsFactory) -> None:
    settings = settings_factory()
    if not settings.kb_dir.is_dir():
        pytest.skip("knowledge base not present locally")
    chunks = run_ingestion(settings).chunks
    historical = {c.doc_id for c in chunks if c.status == "historical"}
    assert historical == {"27-release-notes-2025-10", "28-legacy-api-quickstart"}
    by_doc = {c.doc_id: c for c in chunks}
    assert by_doc["18-api-rate-limits"].authoritative_for == ["current default API rate limits by plan"]
    assert by_doc["27-release-notes-2025-10"].authoritative_for == []
    assert by_doc["28-legacy-api-quickstart"].doc_date_kind == "last_reviewed"
    assert by_doc["26-release-notes-2026-01"].doc_date_kind == "release_window"


def test_real_knowledge_base_with_exact_tiktoken_counts(
    settings_factory: SettingsFactory,
) -> None:
    """Uses only the already-cached vocabulary; skipped (never downloaded) otherwise."""
    settings = settings_factory(tokenizer="tiktoken")
    if not settings.kb_dir.is_dir():
        pytest.skip("knowledge base not present locally")
    if not tokens.vocab_cache_ok(settings.tokenizer_encoding):
        pytest.skip("tiktoken vocabulary is not cached locally")
    result = run_ingestion(settings)
    assert result.report["tokenizer"] == "tiktoken:cl100k_base"
    assert result.report["tokenizer_exact"] is True
    assert result.report["chunks_over_limit"] == 0
    assert result.report["document_count"] == 28
    for chunk in result.chunks:
        source = (settings.kb_dir / chunk.filename).read_text(encoding="utf-8")
        assert_chunk_matches_source(chunk, source)


def test_real_knowledge_base_invariants(settings_factory: SettingsFactory) -> None:
    settings = settings_factory()
    if not settings.kb_dir.is_dir():
        pytest.skip("knowledge base not present locally")
    before = kb_snapshot(settings.kb_dir)

    result = run_ingestion(settings)
    chunks = result.chunks

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert {c.doc_id for c in chunks} == {p.stem for p in settings.kb_dir.glob("*.md")}
    assert all(c.token_count <= settings.chunk_max_tokens for c in chunks)
    assert all(c.embedding_text.startswith(" > ".join(c.section_path)) for c in chunks)
    assert all(c.section_path[0] == c.doc_title for c in chunks)

    # Every non-heading body line of every document is present in its chunks.
    for path in settings.kb_dir.glob("*.md"):
        doc_text = "\n".join(c.text for c in chunks if c.doc_id == path.stem)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                assert line.strip() in doc_text, f"{path.name}: lost line {line!r}"

    assert kb_snapshot(settings.kb_dir) == before
