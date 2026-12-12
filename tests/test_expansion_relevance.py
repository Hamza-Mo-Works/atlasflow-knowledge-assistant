"""Regression tests: evidence expansion must be specific to the question (synthetic corpus only).

They mirror two over-expansions seen in live testing without using any real document, ID or question:
1. an unrelated "Terminology note" section was added as an "exception" to a rate-limit question;
2. governing documents were pulled into a pricing question only because they mention the same plan name.
"""

from helpers import make_assessment, make_chunk, make_manifest, make_meta

from atlasflow.retrieval.bm25 import Bm25Index
from atlasflow.retrieval.evidence import (
    DISTINCTIVE_DF_FRACTION,
    SourceCatalog,
    assemble_context,
    chunks_by_document,
    plan_expansions,
    seed_items,
    topical_terms,
)
from atlasflow.schemas import AuthorityInfo, RelatedDocument
from adaptive_corpus import loaded

QUOTA_INTRO, QUOTA_PLANS, QUOTA_NOTES = "doc-01:c000", "doc-01:c001", "doc-01:c002"
LEGACY_PRO, TERMINOLOGY = "doc-02:c000", "doc-02:c001"
SUMMARY, UPTIME, HOSTING = "doc-03:c000", "doc-04:c000", "doc-05:c000"
HOSTING_NOTE = "doc-05:c001"
FILLER_A, FILLER_B = "doc-20:c000", "doc-20:c001"

QUOTA_SCOPE = "request quota ceilings"


def build_chunks():
    chunks = [
        make_chunk(1, 0, title="Quotas Reference", section_path=["Quotas Reference"], authority_level="authoritative",
                   authoritative_for=[QUOTA_SCOPE], text="This page is the authoritative source for request quota ceilings."),
        make_chunk(1, 1, title="Quotas Reference", section_path=["Quotas Reference", "Plan ceilings"],
                   authority_level="authoritative", authoritative_for=[QUOTA_SCOPE],
                   text="The Pro quota ceiling is 300 requests per minute. The Starter quota ceiling is 100 requests per minute."),
        make_chunk(1, 2, title="Quotas Reference", section_path=["Quotas Reference", "Notes"],
                   authority_level="authoritative", authoritative_for=[QUOTA_SCOPE],
                   text="A contract can raise a quota ceiling unless the contract states otherwise."),
        make_chunk(2, 0, title="Legacy Quickstart", status="historical", authority_level="historical",
                   section_path=["Legacy Quickstart", "Pro quota ceiling"],
                   text="In this legacy guide the Pro quota ceiling is 120 requests per minute."),
        make_chunk(2, 1, title="Legacy Quickstart", status="historical", authority_level="historical",
                   section_path=["Legacy Quickstart", "Terminology note"],
                   text="Some admin screens use different role names than this guide. Use the closest current administrative role."),
        make_chunk(3, 0, title="Plans Summary", section_path=["Plans Summary", "Enterprise tier"],
                   text="The Enterprise tier is priced per contract. The uptime and hosting terms are in the detailed policies."),
        make_chunk(4, 0, title="Support Uptime", section_path=["Support Uptime", "Uptime credits"],
                   text="Enterprise customers receive an uptime credit when monthly availability drops below the commitment."),
        make_chunk(5, 0, title="Hosting Regions", section_path=["Hosting Regions", "Regional hosting"],
                   text="Enterprise customers choose a hosting region at signup."),
        make_chunk(5, 1, title="Hosting Regions", section_path=["Hosting Regions", "Notes"],
                   text="Contact the account owner for changes."),
    ]
    # "Enterprise" is a plan name: it shows up across many documents (but in few chunks per document).
    chunks += [
        make_chunk(6 + i, 0, title=f"Feature {i}", section_path=[f"Feature {i}", "Overview"],
                   text=f"Enterprise customers can enable feature number {i}.")
        for i in range(6)
    ]
    chunks += [
        make_chunk(20 + i // 10, i % 10, title=f"Filler {i // 10}",
                   section_path=[f"Filler {i // 10}", f"Part {i % 10}"], text=f"Unrelated filler paragraph {i} about reports.")
        for i in range(100)
    ]
    return chunks


def build_catalog() -> SourceCatalog:
    quota = AuthorityInfo(level="authoritative", basis="explicit", evidence="x", authoritative_for=[QUOTA_SCOPE])
    return SourceCatalog(
        make_manifest(
            [
                make_meta("doc-01", "Quotas Reference", authority=quota),
                make_meta("doc-02", "Legacy Quickstart", status="historical",
                          related=[RelatedDocument(doc_id="doc-01", relation="superseded_by", basis="inferred")]),
                make_meta("doc-03", "Plans Summary",
                          related=[RelatedDocument(doc_id="doc-04", relation="defers_to", basis="inferred"),
                                   RelatedDocument(doc_id="doc-05", relation="defers_to", basis="inferred")]),
                make_meta("doc-04", "Support Uptime"),
                make_meta("doc-05", "Hosting Regions"),
            ]
        )
    )


CHUNKS = build_chunks()
BY_ID = {c.chunk_id: c for c in CHUNKS}
DOCS = chunks_by_document(loaded(CHUNKS))
INDEX = Bm25Index(CHUNKS)
CATALOG = build_catalog()


def expand(seed_ids: list[str], query: str, pool: list[str], **kwargs):
    options = {"temporal_intent": "unspecified", "max_expansions": 4}
    options.update(kwargs)
    return plan_expansions(
        [BY_ID[i] for i in seed_ids], catalog=CATALOG, docs=DOCS, index=INDEX, query=query,
        pool_rank={chunk_id: rank for rank, chunk_id in enumerate(pool, start=1)},
        lexical=INDEX.scores(query), **options,
    )


def not_admitted(decisions, kind: str) -> set[str]:
    return {d.doc_id for d in decisions if d.kind == kind and not d.admitted}


# --- a generic plan name is not a topic ---


def test_a_plan_name_found_in_many_documents_is_not_a_topical_term_even_when_it_is_rare_per_chunk() -> None:
    assert INDEX.document_frequency("enterprise") <= DISTINCTIVE_DF_FRACTION * INDEX.size  # chunk rarity alone would allow it
    assert INDEX.document_spread("enterprise") > INDEX.document_count / 3
    terms = topical_terms("What does the Enterprise tier cost?", INDEX)
    assert "enterprise" not in terms and "tier" in terms  # the specific word stays, the plan name does not
    assert "current" not in topical_terms("current quota ceiling", INDEX)  # neutral qualifier
    assert topical_terms("zzz unknown words", INDEX) == frozenset()  # terms absent from the corpus are not topical


def test_governing_documents_are_not_pulled_in_by_a_shared_plan_name() -> None:
    # The summary page defers_to two policies; both are in the candidate pool and both mention "Enterprise".
    items, decisions = expand([SUMMARY], "What does the Enterprise tier cost?", pool=[SUMMARY, UPTIME, HOSTING])
    assert [i for i in items if i.kind == "governing_source"] == []
    assert not_admitted(decisions, "governing_source") == {"doc-04", "doc-05"}  # recorded, with a reason
    assert all("no chunk relevant to this question" in d.detail for d in decisions if d.kind == "governing_source")


def test_a_question_with_only_generic_terms_expands_nothing() -> None:
    items, _ = expand([SUMMARY], "Is Enterprise available for every plan?", pool=[SUMMARY, UPTIME, HOSTING, QUOTA_NOTES])
    assert items == []


def test_a_topic_specific_term_still_pulls_in_exactly_the_relevant_governing_section() -> None:
    items, decisions = expand([SUMMARY], "What is the uptime credit for the Enterprise tier?", pool=[SUMMARY, UPTIME, HOSTING])
    assert [i.chunk.chunk_id for i in items if i.kind == "governing_source"] == [UPTIME]
    assert not_admitted(decisions, "governing_source") == {"doc-05"}  # shares nothing specific: recorded, not chosen
    assert HOSTING not in [i.chunk.chunk_id for i in items]


# --- a "note" heading or exception wording is not relevance ---


def test_an_unrelated_note_section_in_the_candidate_pool_is_not_added_as_an_exception() -> None:
    assert BY_ID[TERMINOLOGY].section_path[-1] == "Terminology note"  # looks like an exception section...
    items, decisions = expand(
        [LEGACY_PRO, QUOTA_PLANS], "What is the current Pro quota ceiling?",
        pool=[LEGACY_PRO, QUOTA_PLANS, TERMINOLOGY, QUOTA_NOTES],  # ...and was retrieved as a candidate
    )
    admitted = {i.chunk.chunk_id: i.kind for i in items}
    assert TERMINOLOGY not in admitted  # it only shares the neutral word "current" with the question
    assert admitted == {QUOTA_NOTES: "exception_or_condition"}  # the genuine exception for the topic is kept
    assert "doc-02" in not_admitted(decisions, "exception_or_condition")


def test_historical_questions_keep_their_topical_exception_without_a_governing_source() -> None:
    items, _ = expand(
        [LEGACY_PRO], "What was the Pro quota ceiling previously?", pool=[LEGACY_PRO, TERMINOLOGY, QUOTA_PLANS],
        temporal_intent="historical",
    )
    assert [i for i in items if i.kind == "governing_source"] == []
    assert TERMINOLOGY not in [i.chunk.chunk_id for i in items]


def test_a_word_that_is_only_in_the_document_title_does_not_make_a_chunk_relevant() -> None:
    assert "hosting" in topical_terms("Where is hosting available?", INDEX)  # a genuine topical term...
    items, decisions = expand([HOSTING], "Where is hosting available?", pool=[HOSTING, HOSTING_NOTE])
    # ...but the note's own heading and text say nothing about it; only its document title does.
    assert HOSTING_NOTE not in [i.chunk.chunk_id for i in items]
    assert "doc-05" in not_admitted(decisions, "exception_or_condition")


# --- expanded evidence is not automatically protected ---


def context(items, **kwargs):
    options = {"catalog": CATALOG, "max_chunks": 3, "token_budget": 10_000, "temporal_intent": "current"}
    options.update(kwargs)
    return assemble_context(items, **options)


def test_an_exception_expansion_is_not_protected_just_because_its_document_is_in_a_precedence_pair() -> None:
    seeds = seed_items([BY_ID[LEGACY_PRO], BY_ID[QUOTA_PLANS], BY_ID[FILLER_A], BY_ID[FILLER_B]])
    exceptions, _ = expand([LEGACY_PRO, QUOTA_PLANS], "current Pro quota ceiling contract", pool=[LEGACY_PRO, QUOTA_PLANS, QUOTA_NOTES])
    assert [i.kind for i in exceptions] == ["exception_or_condition"]
    ctx = context(seeds + exceptions)
    assert ctx.protected_ids == {LEGACY_PRO, QUOTA_PLANS}  # the seeds on both sides of the supersession
    assert QUOTA_NOTES not in ctx.protected_ids and QUOTA_NOTES not in [i.chunk.chunk_id for i in ctx.items]  # competes like other evidence
    assert {chunk_id for chunk_id, _ in ctx.dropped} >= {QUOTA_NOTES}


def test_the_assessment_can_still_keep_a_relevant_exception_under_pressure() -> None:
    seeds = seed_items([BY_ID[LEGACY_PRO], BY_ID[QUOTA_PLANS], BY_ID[FILLER_A]])
    exceptions, _ = expand([LEGACY_PRO, QUOTA_PLANS], "current Pro quota ceiling contract", pool=[LEGACY_PRO, QUOTA_PLANS, QUOTA_NOTES])
    ctx = context(seeds + exceptions, assessment=make_assessment(relevant_chunk_ids=[QUOTA_NOTES]))
    assert QUOTA_NOTES in [i.chunk.chunk_id for i in ctx.items] and FILLER_A not in [i.chunk.chunk_id for i in ctx.items]


def test_a_governing_source_that_is_specific_to_the_question_stays_protected() -> None:
    seeds = seed_items([BY_ID[LEGACY_PRO], BY_ID[FILLER_A], BY_ID[FILLER_B]])
    expanded, _ = expand([LEGACY_PRO], "current Pro quota ceiling", pool=[LEGACY_PRO, QUOTA_PLANS])
    governing = [i for i in expanded if i.kind == "governing_source"]
    assert [i.chunk.chunk_id for i in governing] == [QUOTA_PLANS]
    ctx = context(seeds + governing, max_chunks=2)
    assert {i.chunk.chunk_id for i in ctx.items} == {LEGACY_PRO, QUOTA_PLANS} and ctx.protected_ids == {LEGACY_PRO, QUOTA_PLANS}


def test_an_assessment_flagged_conflict_is_protected_whatever_its_origin() -> None:
    exceptions, _ = expand([QUOTA_PLANS], "Pro quota ceiling contract", pool=[QUOTA_PLANS, QUOTA_NOTES])
    seeds = seed_items([BY_ID[QUOTA_PLANS], BY_ID[FILLER_A]])
    ctx = context(seeds + exceptions, max_chunks=2, assessment=make_assessment(conflicting_chunk_ids=[QUOTA_NOTES]))
    assert QUOTA_NOTES in ctx.protected_ids and QUOTA_NOTES in [i.chunk.chunk_id for i in ctx.items]
