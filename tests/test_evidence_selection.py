"""Offline tests for topic-specific authority, temporal awareness, expansion and context budgets."""

import pytest
from adaptive_corpus import (
    LIMITS_DEFAULTS,
    LIMITS_GROWTH,
    LIMITS_INTRO,
    LIMITS_NOTES,
    OLD_RELEASE,
    PRICING_AUDIT,
    REFUNDS,
    RETENTION_AUDIT,
    RETENTION_OVERRIDES,
    SLACK,
    SSO,
    build_catalog,
    build_chunks,
    loaded,
)
from helpers import make_assessment, make_chunk, make_manifest, make_meta

from atlasflow.retrieval.bm25 import Bm25Index
from atlasflow.retrieval.evidence import (
    SourceCatalog,
    assemble_context,
    authority_applies,
    chunks_by_document,
    detect_temporal_intent,
    plan_expansions,
    seed_items,
)
from atlasflow.schemas import RelatedDocument

CHUNKS = build_chunks()
BY_ID = {c.chunk_id: c for c in CHUNKS}
DOCS = chunks_by_document(loaded(CHUNKS))
INDEX = Bm25Index(CHUNKS)
CATALOG = build_catalog()


def expand(seed_ids: list[str], query: str, *, pool: list[str] | None = None, **kwargs):
    seeds = [BY_ID[i] for i in seed_ids]
    pool_rank = {chunk_id: rank for rank, chunk_id in enumerate(pool or seed_ids, start=1)}
    options = {"temporal_intent": "unspecified", "max_expansions": 4}
    options.update(kwargs)
    return plan_expansions(
        seeds, catalog=CATALOG, docs=DOCS, index=INDEX, query=query, pool_rank=pool_rank,
        lexical=INDEX.scores(query), **options,
    )


# --- catalog: only manifest-recorded precedence counts ---


def test_governing_documents_come_only_from_manifest_precedence_relations() -> None:
    assert [g.doc_id for g in CATALOG.governing("doc-01")] == ["doc-02"]  # superseded_by + authoritative_over
    assert [g.doc_id for g in CATALOG.governing("doc-03")] == ["doc-04"]  # defers_to; see_also ignored
    assert CATALOG.governing("doc-02") == [] and CATALOG.governing("doc-05") == []
    assert CATALOG.governing("unknown-doc") == []
    description = CATALOG.governing("doc-01")[0].description
    assert "doc-02" in description and ("explicit" in description or "inferred" in description)


def test_see_also_is_never_precedence_and_unknown_targets_are_ignored() -> None:
    catalog = SourceCatalog(
        make_manifest(
            [
                make_meta("doc-01", "A", related=[RelatedDocument(doc_id="doc-02", relation="see_also", basis="inferred")]),
                make_meta("doc-02", "B"),
                make_meta("doc-03", "C", related=[RelatedDocument(doc_id="doc-99", relation="defers_to", basis="inferred")]),
            ]
        )
    )
    assert catalog.governing("doc-01") == [] and catalog.governing("doc-03") == []
    assert not catalog.precedence_between("doc-01", "doc-02")
    assert CATALOG.precedence_between("doc-01", "doc-02") and CATALOG.precedence_between("doc-02", "doc-01")


# --- temporal intent ---


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("What is the current Growth rate limit?", "current"),
        ("What is the latest limit today?", "current"),
        ("What was the Growth limit in October 2025?", "historical"),
        ("What did the legacy quickstart say originally?", "historical"),
        ("Which limit applied previously?", "historical"),
        ("What is the Growth rate limit?", "unspecified"),
        ("How long is audit history kept?", "unspecified"),  # 'history' alone is not a historical cue
        ("What should I do before enabling SSO?", "unspecified"),  # 'before' alone is not a cue
        ("What is the current limit and what was it previously?", "unspecified"),  # asks about both
    ],
)
def test_temporal_intent_heuristic_needs_an_explicit_cue(question: str, intent: str) -> None:
    assert detect_temporal_intent(question) == intent


# --- topic-specific authority ---


def test_authority_applies_only_to_the_topics_a_document_is_authoritative_for() -> None:
    limits = BY_ID[LIMITS_DEFAULTS]
    retention = BY_ID[RETENTION_AUDIT]
    assert authority_applies(limits, "What is the Growth API rate limit?", INDEX)
    assert authority_applies(retention, "How long are audit logs retained?", INDEX)
    # Authoritative for rate limits does not make the limits page authoritative for retention.
    assert not authority_applies(limits, "How long are audit logs retained?", INDEX)
    assert not authority_applies(retention, "What is the Growth API rate limit?", INDEX)


def test_generic_terms_and_qualifiers_do_not_create_authority() -> None:
    limits = BY_ID[LIMITS_DEFAULTS]
    assert not authority_applies(limits, "What is the current default plan?", INDEX)  # qualifiers / generic terms
    assert not authority_applies(limits, "Can Slack notifications reach a channel?", INDEX)


def test_non_authoritative_documents_never_apply() -> None:
    assert not authority_applies(BY_ID[PRICING_AUDIT], "audit history retention periods", INDEX)
    assert not authority_applies(BY_ID[OLD_RELEASE], "Growth API rate limit", INDEX)


# --- expansion ---


def test_a_governing_source_is_added_for_a_historical_document_on_a_current_question() -> None:
    items, decisions = expand([OLD_RELEASE], "current Growth API rate limit", pool=[OLD_RELEASE, LIMITS_DEFAULTS, LIMITS_GROWTH])
    governing = [i for i in items if i.kind == "governing_source"]
    assert [i.chunk.chunk_id for i in governing] == [LIMITS_DEFAULTS]  # best-ranked relevant chunk, not the whole doc
    assert "doc-01 superseded_by doc-02" in governing[0].reasons[0] or "doc-02 authoritative_over doc-01" in governing[0].reasons[0]
    assert all(i.origin == "expansion" for i in items)
    assert any(d.admitted and d.chunk_id == LIMITS_DEFAULTS for d in decisions)


def test_historical_documents_are_kept_and_no_governing_source_is_added_for_a_historical_question() -> None:
    items, decisions = expand([OLD_RELEASE], "Growth limit in October 2025", temporal_intent="historical")
    assert [i for i in items if i.kind == "governing_source"] == []
    assert not any(d.kind == "governing_source" for d in decisions)


def test_a_summary_page_gets_its_governing_policy_section() -> None:
    items, _ = expand([PRICING_AUDIT], "audit history retention", pool=[PRICING_AUDIT, RETENTION_AUDIT])
    assert RETENTION_AUDIT in [i.chunk.chunk_id for i in items if i.kind == "governing_source"]


def test_a_governing_source_already_among_the_seeds_is_not_added_again() -> None:
    items, _ = expand([OLD_RELEASE, LIMITS_DEFAULTS], "current Growth API rate limit")
    assert [i for i in items if i.kind == "governing_source"] == []


def test_irrelevant_governing_documents_are_not_pulled_in() -> None:
    # The governing document exists, but nothing in it is relevant to this query.
    items, decisions = expand([PRICING_AUDIT], "single sign-on providers", pool=[PRICING_AUDIT])
    assert [i for i in items if i.kind == "governing_source"] == []
    skipped = [d for d in decisions if d.kind == "governing_source"]
    assert skipped and not skipped[0].admitted and skipped[0].chunk_id is None


def test_exception_and_override_sections_of_the_same_document_are_added_when_relevant() -> None:
    items, _ = expand([LIMITS_DEFAULTS], "Growth API rate limit contract override", pool=[LIMITS_DEFAULTS, LIMITS_NOTES])
    kinds = {i.chunk.chunk_id: i.kind for i in items}
    assert kinds.get(LIMITS_NOTES) == "exception_or_condition"
    assert RETENTION_OVERRIDES not in kinds  # other documents' overrides are unrelated


def test_exception_sections_that_are_not_relevant_are_not_added() -> None:
    items, _ = expand([RETENTION_AUDIT], "slack channel", pool=[RETENTION_AUDIT])
    assert RETENTION_OVERRIDES not in [i.chunk.chunk_id for i in items]


def test_parent_context_is_added_for_a_nested_section_when_it_is_specific_to_the_question() -> None:
    items, _ = expand([LIMITS_GROWTH], "default rate limit by plan", pool=[LIMITS_GROWTH])
    parents = [i for i in items if i.kind == "parent_context"]
    assert [p.chunk.chunk_id for p in parents] == [LIMITS_DEFAULTS]
    shallow, _ = expand([LIMITS_DEFAULTS], "limits", pool=[LIMITS_DEFAULTS])
    assert all(i.kind != "parent_context" for i in shallow)  # only nested (H3) sections get a parent


def test_a_parent_section_that_shares_nothing_with_the_question_is_not_added() -> None:
    items, decisions = expand([LIMITS_GROWTH], "burst allowance", pool=[LIMITS_GROWTH])
    assert [i for i in items if i.kind == "parent_context"] == []
    (skipped,) = [d for d in decisions if d.kind == "parent_context"]
    assert skipped.chunk_id == LIMITS_DEFAULTS and not skipped.admitted and "not specific" in skipped.detail


def test_expansion_is_bounded_deduplicated_and_never_repeats_a_seed() -> None:
    query = "current Growth API rate limit contract override audit retention"
    pool = [OLD_RELEASE, RETENTION_AUDIT, LIMITS_DEFAULTS, LIMITS_NOTES, RETENTION_OVERRIDES]
    seeds = [OLD_RELEASE, RETENTION_AUDIT]
    items, decisions = expand(seeds, query, pool=pool, max_expansions=1)
    assert len(items) == 1 and items[0].kind == "governing_source"  # highest-priority kind wins the budget
    refused = [d for d in decisions if not d.admitted and d.chunk_id]
    assert refused and all("expansion budget" in d.detail for d in refused)
    everything, _ = expand(seeds, query, pool=pool, max_expansions=10)
    ids = [i.chunk.chunk_id for i in everything]
    assert len(ids) == len(set(ids)) and not set(seeds) & set(ids)
    assert {LIMITS_DEFAULTS, LIMITS_NOTES, RETENTION_OVERRIDES} <= set(ids)
    assert expand(seeds, query, pool=pool, max_expansions=0)[0] == []


def test_retry_expansions_are_labelled_as_retry_evidence() -> None:
    items, _ = expand([OLD_RELEASE], "current Growth API rate limit", pool=[OLD_RELEASE, LIMITS_DEFAULTS], retry=True)
    assert items and all(i.origin == "retry_expansion" for i in items)


# --- context assembly: budgets, ordering, protection ---


def assemble(items, **kwargs):
    options = {
        "catalog": CATALOG, "max_chunks": 10, "token_budget": 10_000, "temporal_intent": "unspecified",
    }
    options.update(kwargs)
    return assemble_context(items, **options)


def ids(context) -> list[str]:
    return [item.chunk.chunk_id for item in context.items]


def test_duplicates_are_merged_and_reasons_are_kept() -> None:
    seeds = seed_items([BY_ID[SLACK]])
    again = seed_items([BY_ID[SLACK]], retry=True)
    context = assemble(seeds + again)
    assert ids(context) == [SLACK]
    assert len(context.items[0].reasons) == 2 and context.items[0].origin == "seed"


def test_current_questions_present_authoritative_evidence_before_historical_without_dropping_any() -> None:
    seeds = seed_items([BY_ID[OLD_RELEASE], BY_ID[SLACK], BY_ID[LIMITS_DEFAULTS]])
    context = assemble(seeds, temporal_intent="current", authoritative_ids=frozenset({LIMITS_DEFAULTS}))
    assert ids(context) == [LIMITS_DEFAULTS, SLACK, OLD_RELEASE]  # authoritative, other current, historical
    assert context.dropped == []


def test_historical_questions_keep_the_relevance_order() -> None:
    seeds = seed_items([BY_ID[OLD_RELEASE], BY_ID[SLACK], BY_ID[LIMITS_DEFAULTS]])
    context = assemble(seeds, temporal_intent="historical", authoritative_ids=frozenset({LIMITS_DEFAULTS}))
    assert ids(context) == [OLD_RELEASE, SLACK, LIMITS_DEFAULTS]


def test_both_sides_of_a_manifest_precedence_pair_survive_truncation() -> None:
    seeds = seed_items([BY_ID[SLACK], BY_ID[SSO], BY_ID[REFUNDS], BY_ID[OLD_RELEASE], BY_ID[LIMITS_DEFAULTS]])
    context = assemble(seeds, max_chunks=2)
    assert set(ids(context)) == {OLD_RELEASE, LIMITS_DEFAULTS}  # the conflict pair, not the first two seeds
    assert {chunk_id for chunk_id, _ in context.dropped} == {SLACK, SSO, REFUNDS}
    assert context.protected_ids == {OLD_RELEASE, LIMITS_DEFAULTS} and not context.protected_dropped


def test_governing_source_expansions_are_protected_and_other_expansions_go_first() -> None:
    seeds = seed_items([BY_ID[PRICING_AUDIT], BY_ID[SLACK]])
    items, _ = expand([PRICING_AUDIT], "audit history retention overrides", pool=[PRICING_AUDIT, RETENTION_AUDIT, RETENTION_OVERRIDES])
    context = assemble(seeds + items, max_chunks=3)
    assert RETENTION_AUDIT in ids(context)
    dropped = dict(context.dropped)
    assert all(reason == "evidence size limit" for reason in dropped.values())


def test_assessment_flags_conflicting_chunks_as_protected_and_relevant_chunks_as_preferred() -> None:
    seeds = seed_items([BY_ID[SLACK], BY_ID[SSO], BY_ID[REFUNDS]])
    assessment = make_assessment(relevant_chunk_ids=[REFUNDS], conflicting_chunk_ids=[SSO])
    context = assemble(seeds, max_chunks=2, assessment=assessment)
    assert set(ids(context)) == {SSO, REFUNDS} and SSO in context.protected_ids


def test_chunks_found_by_a_retry_are_preferred_over_original_seeds_under_pressure() -> None:
    original = seed_items([BY_ID[SLACK], BY_ID[SSO]])
    retried = seed_items([BY_ID[REFUNDS]], retry=True)
    context = assemble(original + retried, max_chunks=2)
    assert REFUNDS in ids(context) and SSO not in ids(context)


def test_token_budget_limits_unprotected_evidence_but_always_keeps_one_chunk() -> None:
    big = [make_chunk(40 + i, 0, text="word " * 100, title=f"Big {i}") for i in range(3)]
    context = assemble(seed_items(big), token_budget=150)
    assert len(context.items) == 1 and {r for _, r in context.dropped} == {"evidence token budget"}
    tiny_budget = assemble(seed_items(big), token_budget=1)
    assert len(tiny_budget.items) == 1  # never an empty context because of the budget


def test_protected_evidence_is_not_cut_by_the_token_budget_only_by_the_hard_size_cap() -> None:
    pair = seed_items([BY_ID[OLD_RELEASE], BY_ID[LIMITS_DEFAULTS], BY_ID[LIMITS_NOTES]])
    context = assemble(pair, token_budget=1)
    assert set(ids(context)) >= {OLD_RELEASE, LIMITS_DEFAULTS}
    overflow = assemble(pair, max_chunks=1)
    assert overflow.protected_dropped  # reported, never silent
    assert len(overflow.items) == 1 and any(reason == "evidence size limit" for _, reason in overflow.dropped)


def test_empty_input_gives_an_empty_context() -> None:
    context = assemble([])
    assert context.items == [] and context.dropped == [] and not context.protected_dropped


def test_retention_pair_is_protected_the_same_way() -> None:
    seeds = seed_items([BY_ID[SLACK], BY_ID[PRICING_AUDIT], BY_ID[RETENTION_AUDIT]])
    context = assemble(seeds, max_chunks=2)
    assert set(ids(context)) == {PRICING_AUDIT, RETENTION_AUDIT}
