"""Shared test data builders."""

from atlasflow.schemas import (
    AuthorityInfo,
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
) -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        filename=f"{doc_id}.md",
        title=title,
        category="test-category",
        source_type="guide",
        authority=authority or AuthorityInfo(level="standard", basis="inferred"),
        status=StatusInfo(value="current", basis="inferred"),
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
