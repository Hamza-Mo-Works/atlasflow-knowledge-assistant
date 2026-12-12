"""Offline tests for markdown structure-aware chunking."""

import hashlib

import pytest

from atlasflow.ingestion.chunking import (
    ChunkingError,
    chunk_document,
    extract_title,
    parse_sections,
)
from atlasflow.ingestion.tokens import approx_token_count
from atlasflow.schemas import AuthorityInfo, DocumentDate

from helpers import ALPHA_MD, assert_chunk_matches_source, make_meta


def chunk(markdown: str, max_tokens: int = 500, overlap: int = 50, **meta_kwargs: object):
    return chunk_document(
        markdown,
        make_meta(**meta_kwargs),  # type: ignore[arg-type]
        max_tokens=max_tokens,
        overlap_tokens=overlap,
        count=approx_token_count,
    )


def test_extract_title() -> None:
    assert extract_title(ALPHA_MD) == "Alpha Guide"
    assert extract_title("no headings here") is None


def test_sections_preserve_h1_h2_h3_hierarchy() -> None:
    sections = parse_sections(ALPHA_MD, "fallback")
    assert [s.path for s in sections] == [
        ("Alpha Guide",),
        ("Alpha Guide", "Setup"),
        ("Alpha Guide", "Setup", "Details"),
        ("Alpha Guide", "Empty Parent", "Child"),  # body-less 'Empty Parent' has no chunk
    ]
    assert "Last updated: 2026-01-01" in sections[0].body
    assert sections[2].body == "Detail body."


def test_section_line_spans() -> None:
    sections = parse_sections(ALPHA_MD, "fallback")
    assert (sections[0].line_start, sections[0].line_end) == (1, 5)
    assert (sections[2].line_start, sections[2].line_end) == (11, 13)


def test_hashes_in_code_fences_are_not_headings() -> None:
    md = "# Title\n\nIntro\n\n```\n# not a heading\n## nor this\n```\n\n## Real\n\nBody\n"
    sections = parse_sections(md, "x")
    assert [s.path for s in sections] == [("Title",), ("Title", "Real")]
    assert "# not a heading" in sections[0].body


def test_h4_and_deeper_are_body_text() -> None:
    sections = parse_sections("# T\n\n#### Deep\n\ntext\n", "x")
    assert len(sections) == 1
    assert "#### Deep" in sections[0].body


def test_text_before_first_heading_uses_fallback_title() -> None:
    sections = parse_sections("Orphan text\n\n# T\n\nBody\n", "Fallback")
    assert sections[0].path == ("Fallback",)
    assert sections[0].body == "Orphan text"


def test_chunk_ids_are_sequential_and_deterministic() -> None:
    first = chunk(ALPHA_MD)
    second = chunk(ALPHA_MD)
    assert [c.chunk_id for c in first] == [
        "alpha-guide:c000",
        "alpha-guide:c001",
        "alpha-guide:c002",
        "alpha-guide:c003",
    ]
    assert first == second


def test_embedding_text_carries_heading_context() -> None:
    details = chunk(ALPHA_MD)[2]
    assert details.embedding_text == "Alpha Guide > Setup > Details\n\nDetail body."
    assert details.text == "Detail body."
    assert details.section_path == ["Alpha Guide", "Setup", "Details"]
    assert details.content_hash == hashlib.sha256(details.embedding_text.encode()).hexdigest()


def test_chunk_carries_parent_reference_and_metadata() -> None:
    meta_kwargs = {
        "date": DocumentDate(
            value="2026-01-01", kind="last_updated", evidence="Last updated: 2026-01-01"
        ),
        "authority": AuthorityInfo(
            level="authoritative", basis="inferred", authoritative_for=["alpha rules"]
        ),
    }
    first = chunk(ALPHA_MD, **meta_kwargs)[0]
    assert first.doc_id == "alpha-guide"
    assert first.filename == "alpha-guide.md"
    assert first.doc_title == "Alpha Guide"
    assert first.category == "test-category"
    assert first.authority_level == "authoritative"
    assert first.authoritative_for == ["alpha rules"]
    assert first.status == "current"
    assert first.doc_date == "2026-01-01"
    assert first.doc_date_kind == "last_updated"
    assert first.topics == ["testing"]
    assert (first.part_index, first.part_count) == (0, 1)


def _long_section() -> str:
    sentences = " ".join(f"Sentence number {i} is short." for i in range(60))
    return f"# Alpha Guide\n\n## Big\n\n{sentences}\n"


def test_oversized_section_is_split_within_limit_with_overlap() -> None:
    parts = chunk(_long_section(), max_tokens=60, overlap=10)
    assert len(parts) > 1
    assert all(p.token_count <= 60 for p in parts)
    assert all(p.section_path == ["Alpha Guide", "Big"] for p in parts)
    assert all(p.part_count == len(parts) for p in parts)
    assert [p.part_index for p in parts] == list(range(len(parts)))
    assert len({(p.line_start, p.line_end) for p in parts}) == 1
    assert all(p.embedding_text.startswith("Alpha Guide > Big\n\n") for p in parts)
    # Overlap: each part starts with text already present at the end of the previous one.
    for previous, current in zip(parts, parts[1:]):
        first_sentence = current.text.split(".")[0]
        assert first_sentence in previous.text
    # No content lost.
    joined = " ".join(p.text for p in parts)
    assert all(f"Sentence number {i} is short." in joined for i in range(60))


def test_split_is_deterministic() -> None:
    assert chunk(_long_section(), 60, 10) == chunk(_long_section(), 60, 10)


def test_unsplittable_budget_raises() -> None:
    with pytest.raises(ChunkingError):
        chunk(_long_section(), max_tokens=12, overlap=10)


def test_chunk_text_and_line_ranges_match_source() -> None:
    for c in chunk(ALPHA_MD):
        assert_chunk_matches_source(c, ALPHA_MD)


def test_split_parts_are_verbatim_slices_of_the_source() -> None:
    md = _long_section()
    for c in chunk(md, max_tokens=60, overlap=10):
        assert_chunk_matches_source(c, md)


def test_crlf_documents_chunk_identically_to_lf() -> None:
    lf = chunk(ALPHA_MD)
    crlf = chunk(ALPHA_MD.replace("\n", "\r\n"))
    assert [c.model_dump() for c in lf] == [c.model_dump() for c in crlf]


def test_authoritative_authority_requires_topic_scope() -> None:
    with pytest.raises(ValueError):
        AuthorityInfo(level="authoritative", basis="inferred")
    with pytest.raises(ValueError):
        AuthorityInfo(level="standard", basis="inferred", authoritative_for=["x"])
