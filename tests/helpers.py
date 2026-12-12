"""Shared test data builders."""

import hashlib
import json
from pathlib import Path

from atlasflow.schemas import (
    AuthorityInfo,
    Chunk,
    DocumentDate,
    DocumentMeta,
    Manifest,
    RelatedDocument,
    StatusInfo,
)

ALPHA_MD = """# Alpha Guide

_Last updated: 2026-01-01_

Intro text.

## Setup

Setup body.

### Details

Detail body.

## Empty Parent

### Child

Child body.
"""

BETA_MD = """# Beta Policy

This page is the authoritative source for beta rules.
"""


def make_meta(
    doc_id: str = "alpha-guide",
    title: str = "Alpha Guide",
    *,
    date: DocumentDate | None = None,
    related: list[RelatedDocument] | None = None,
    authority: AuthorityInfo | None = None,
    status: str = "current",
) -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        filename=f"{doc_id}.md",
        title=title,
        category="test-category",
        source_type="guide",
        authority=authority or AuthorityInfo(level="standard", basis="inferred"),
        status=StatusInfo(value=status, basis="inferred"),  # type: ignore[arg-type]
        date=date,
        topics=["testing"],
        related_documents=related or [],
    )


def make_manifest(documents: list[DocumentMeta]) -> Manifest:
    return Manifest(
        manifest_version=1,
        description="test manifest",
        provenance_notes={},
        documents=documents,
    )


def assert_chunk_matches_source(chunk, source_text: str) -> None:
    """Check a chunk's text, heading and line range against the original document."""
    lines = source_text.splitlines()
    heading_line = lines[chunk.line_start - 1]
    section_lines = lines[chunk.line_start - 1 : chunk.line_end]
    if heading_line.startswith("#"):
        assert heading_line.lstrip("#").strip() == chunk.section_path[-1]
        section_lines = section_lines[1:]
    section_body = "\n".join(section_lines).strip()
    assert 1 <= chunk.line_start <= chunk.line_end <= len(lines)
    if chunk.part_count == 1:
        assert chunk.text == section_body
    else:
        assert chunk.text in section_body


# --- Phase 3 builders: chunk records, artifacts and settings with fake credentials ---

FAKE_OPENAI_KEY = "sk-test-FAKE-openai-secret-0001"
FAKE_PINECONE_KEY = "pcsk-test-FAKE-pinecone-secret-0002"


def make_chunk(
    doc_number: int = 1,
    ordinal: int = 0,
    *,
    text: str | None = None,
    title: str | None = None,
    status: str = "current",
    authority_level: str = "standard",
    doc_date: str | None = None,
    section_path: list[str] | None = None,
    authoritative_for: list[str] | None = None,
) -> Chunk:
    """A valid canonical chunk whose hash and ID fields are consistent."""
    doc_id = f"doc-{doc_number:02d}"
    doc_title = title or f"Document {doc_number}"
    section = f"Section {ordinal}"
    body = text if text is not None else f"Body text for {doc_id} section {ordinal} about topic{ordinal}."
    path = section_path if section_path is not None else [doc_title, section]
    embedding_text = "\n".join(path) + f"\n\n{body}"
    line_start = 1 + ordinal * 6
    return Chunk(
        chunk_id=f"{doc_id}:c{ordinal:03d}",
        doc_id=doc_id,
        filename=f"{doc_id}.md",
        doc_title=doc_title,
        section_path=list(path),
        chunk_index=ordinal,
        part_index=0,
        part_count=1,
        line_start=line_start,
        line_end=line_start + 3,
        text=body,
        embedding_text=embedding_text,
        token_count=len(embedding_text.split()),
        content_hash=hashlib.sha256(embedding_text.encode("utf-8")).hexdigest(),
        category="test-category",
        source_type="guide",
        authority_level=authority_level,
        authoritative_for=(
            authoritative_for
            if authoritative_for is not None
            else ["billing"] if authority_level == "authoritative" else []
        ),
        status=status,
        doc_date=doc_date,
        doc_date_kind="last_updated" if doc_date else None,
        topics=["testing"],
        related_doc_ids=[],
    )


def make_chunks(count: int, *, per_doc: int = 10) -> list[Chunk]:
    return [make_chunk(i // per_doc + 1, i % per_doc) for i in range(count)]


def write_artifacts(artifacts_dir: Path, chunks: list[Chunk], *, with_report: bool = True) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "chunks.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8", newline="\n"
    )
    if with_report:
        report = {"chunk_count": len(chunks), "corpus_sha256": "f" * 64}
        (artifacts_dir / "ingestion_report.json").write_text(json.dumps(report), encoding="utf-8")


RAG_SETTINGS = {
    "openai_api_key": FAKE_OPENAI_KEY,
    "pinecone_api_key": FAKE_PINECONE_KEY,
    "pinecone_index_name": "test-index",
    "pinecone_namespace": "test-ns",
    "chat_model": "test-chat-model",
    "embedding_dimensions": 64,
}


def make_assessment(**overrides: object):
    """A valid ``EvidenceAssessment`` (sufficient, no retry) with optional overrides."""
    from atlasflow.schemas import EvidenceAssessment

    values: dict[str, object] = {
        "temporal_intent": "unspecified",
        "evidence_status": "sufficient",
        "relevant_chunk_ids": [],
        "missing_information": [],
        "conflicting_chunk_ids": [],
        "conflict_resolved": False,
        "needs_retry": False,
        "rewritten_query": None,
        "clarification_question": None,
        "rationale": "The evidence covers the question.",
    }
    values.update(overrides)
    return EvidenceAssessment(**values)  # type: ignore[arg-type]
