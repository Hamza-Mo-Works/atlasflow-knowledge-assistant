"""Offline tests for deterministic citation validation."""

import pytest
from helpers import make_chunk

from atlasflow.rag.citations import validate_citations
from atlasflow.schemas import LLMAnswer, LLMClaim, RetrievedChunk


def evidence(count: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(rank=i + 1, score=0.9 - i / 10, chunk=make_chunk(1, i, text=f"Fact number {i}."))
        for i in range(count)
    ]


def answer(claims: list[LLMClaim], *, status: str = "answered", text: str = "The answer.", limitations=None):
    return LLMAnswer(
        status=status,  # type: ignore[arg-type]
        answer=text,
        claims=claims,
        limitations=limitations or [],
        conflict_resolved=False,
    )


def claim(text: str, *ids: str) -> LLMClaim:
    return LLMClaim(text=text, chunk_ids=list(ids))


def test_valid_citations_are_enriched_from_canonical_metadata() -> None:
    result = validate_citations(answer([claim("Fact 0.", "doc-01:c000"), claim("Fact 2.", "doc-01:c002")]), evidence())
    assert result.ok and result.problems == []
    assert [c.chunk_ids for c in result.claims] == [["doc-01:c000"], ["doc-01:c002"]]
    first = result.sources[0]
    assert first.chunk_id == "doc-01:c000"
    assert (first.doc_title, first.filename) == ("Document 1", "doc-01.md")
    assert first.section_path == ["Document 1", "Section 0"]
    assert (first.line_start, first.line_end) == (1, 4)
    assert first.text == "Fact number 0."


def test_sources_are_deduplicated_and_ordered_by_first_citation() -> None:
    claims = [
        claim("A", "doc-01:c002", "doc-01:c000"),
        claim("B", "doc-01:c000", "doc-01:c000", " doc-01:c001 "),  # duplicates and stray whitespace
    ]
    result = validate_citations(answer(claims), evidence())
    assert result.ok
    assert [s.chunk_id for s in result.sources] == ["doc-01:c002", "doc-01:c000", "doc-01:c001"]
    assert result.claims[1].chunk_ids == ["doc-01:c000", "doc-01:c001"]


def test_fabricated_chunk_id_fails_and_nothing_is_presented_as_verified() -> None:
    result = validate_citations(answer([claim("Fact 0.", "doc-01:c000"), claim("Invented.", "doc-99:c123")]), evidence())
    assert not result.ok
    assert any("doc-99:c123" in p and "not in the supplied evidence" in p for p in result.problems)
    assert result.claims == [] and result.sources == []


def test_one_invalid_id_among_valid_ones_still_fails() -> None:
    result = validate_citations(answer([claim("Mixed.", "doc-01:c000", "doc-01:c777")]), evidence())
    assert not result.ok and result.sources == []


def test_chunk_retrieved_but_not_supplied_to_the_model_is_invalid() -> None:
    supplied = evidence(2)  # model saw c000 and c001 only
    result = validate_citations(answer([claim("Uses unseen chunk.", "doc-01:c002")]), supplied)
    assert not result.ok


def test_claim_without_citation_fails() -> None:
    for ids in ([], [""], ["  "]):
        result = validate_citations(answer([claim("Unsupported claim.", *ids)]), evidence())
        assert not result.ok and any("no supporting citation" in p for p in result.problems)


def test_claim_with_blank_text_fails() -> None:
    assert not validate_citations(answer([claim("   ", "doc-01:c000")]), evidence()).ok


@pytest.mark.parametrize("status", ["answered", "partial", "conflicting"])
def test_fact_asserting_statuses_require_at_least_one_claim(status: str) -> None:
    result = validate_citations(answer([], status=status), evidence())
    assert not result.ok and any("requires at least one cited claim" in p for p in result.problems)


@pytest.mark.parametrize("status", ["insufficient", "ambiguous"])
def test_abstaining_statuses_may_have_no_claims(status: str) -> None:
    result = validate_citations(answer([], status=status, text="Which plan do you mean?"), evidence())
    assert result.ok and result.claims == [] and result.sources == []


def test_chunk_id_fabricated_in_prose_is_caught() -> None:
    result = validate_citations(
        answer([claim("Fact 0.", "doc-01:c000")], text="See doc-42:c007 for details."), evidence()
    )
    assert not result.ok and any("doc-42:c007" in p for p in result.problems)
    limited = validate_citations(
        answer([claim("Fact 0.", "doc-01:c000")], limitations=["Also in nonexistent-doc:c001."]), evidence()
    )
    assert not limited.ok


def test_supplied_chunk_id_mentioned_in_prose_is_fine() -> None:
    result = validate_citations(answer([claim("Fact 0.", "doc-01:c000")], text="Per doc-01:c000, yes."), evidence())
    assert result.ok


def test_model_controlled_text_is_truncated_in_problem_messages() -> None:
    result = validate_citations(answer([claim("X", "z" * 500)]), evidence())
    assert not result.ok and all(len(p) < 200 for p in result.problems)


def test_each_failing_claim_is_reported_and_repeated_prose_ids_once() -> None:
    claims = [claim("A", "bad:c001"), claim("B", "bad:c001")]
    assert len(validate_citations(answer(claims), evidence()).problems) == 2  # one per claim

    repeated = answer([claim("Fact 0.", "doc-01:c000")], text="doc-42:c007 and doc-42:c007", limitations=["doc-42:c007"])
    assert len(validate_citations(repeated, evidence()).problems) == 1  # identical messages are merged


def test_empty_evidence_cannot_support_any_claim() -> None:
    assert not validate_citations(answer([claim("Fact", "doc-01:c000")]), []).ok
