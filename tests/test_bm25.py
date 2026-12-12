"""Offline tests for BM25 tokenization, retrieval and caching."""

import pytest
from helpers import make_chunk, write_artifacts

from atlasflow.chunk_store import load_validated_chunks
from atlasflow.errors import KnowledgeBaseDataError
from atlasflow.retrieval import bm25
from atlasflow.retrieval.bm25 import Bm25Index, get_bm25_index, retrieve_bm25, tokenize


def corpus() -> list:
    texts = [
        "Audit logs are retained for 365 days on Enterprise plans.",
        "The API allows 600 requests per minute for each workspace.",
        "Single sign-on supports SAML and OpenID Connect providers.",
        "Billing Admin role can manage invoices. Released 2026-01-15.",
        "Webhooks are retried up to five times with exponential backoff.",
    ]
    return [make_chunk(i + 1, 0, text=t, title=f"Doc {i + 1}") for i, t in enumerate(texts)]


def test_tokenization_keeps_identifiers_dates_numbers_and_policy_words() -> None:
    tokens = tokenize("Billing-Admin role on 2026-01-15: 99.9% uptime, 1,000 seats; NOT allowed unless approved")
    assert "billing-admin" in tokens and "billing" in tokens and "admin" in tokens
    assert "2026-01-15" in tokens and {"2026", "01", "15"} <= set(tokens)
    assert "99.9" in tokens and "1000" in tokens  # thousands separator removed
    assert {"not", "unless", "allowed"} <= set(tokens)  # negations and conditions are not stopwords


def test_tokenization_drops_function_words_and_folds_plurals_consistently() -> None:
    assert tokenize("What is the limit?") == ["limit"]
    assert tokenize("Rate limits") == tokenize("rate limit")
    assert tokenize("policies") == ["policy"] and tokenize("status") == ["status"]


def test_tokenization_is_deterministic_and_handles_empty_input() -> None:
    assert tokenize("") == [] and tokenize("   ?!  ") == []
    assert tokenize("API-key") == tokenize("api-key")


def test_search_returns_ranked_chunk_ids_with_scores() -> None:
    index = Bm25Index(corpus())
    hits = index.search("How long are audit logs retained?", 3)
    assert hits[0].chunk_id == "doc-01:c000" and hits[0].rank == 1 and hits[0].score > 0
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_exact_identifiers_and_numbers_match() -> None:
    index = Bm25Index(corpus())
    assert index.search("2026-01-15", 1)[0].chunk_id == "doc-04:c000"
    assert index.search("600 requests", 1)[0].chunk_id == "doc-02:c000"
    assert index.search("billing-admin", 1)[0].chunk_id == "doc-04:c000"


def test_no_lexical_overlap_returns_nothing_not_arbitrary_zero_score_matches() -> None:
    index = Bm25Index(corpus())
    assert index.search("xyzzy plugh", 5) == []
    assert index.search("the of and", 5) == []  # only stopwords
    assert index.scores("xyzzy") == {}


def test_top_k_limits_results_and_only_overlapping_chunks_are_returned() -> None:
    index = Bm25Index(corpus())
    assert len(index.search("days", 1)) == 1
    only_overlap = index.search("webhooks", 5)
    assert [h.chunk_id for h in only_overlap] == ["doc-05:c000"]


def test_ties_break_by_corpus_order() -> None:
    twins = [make_chunk(i, 0, text="alpha beta", title="Same") for i in (3, 1)]
    others = [make_chunk(i, 0, text=f"unrelated gamma{i}", title=f"Other {i}") for i in (4, 5, 6, 7)]
    index = Bm25Index([*twins, *others])
    hits = index.search("alpha", 5)
    # identical text and title -> identical positive scores; corpus order decides, not chunk ID
    assert [h.chunk_id for h in hits] == ["doc-03:c000", "doc-01:c000"]
    assert hits[0].score == hits[1].score > 0


def test_document_frequency_and_size() -> None:
    index = Bm25Index(corpus())
    assert index.size == 5
    assert index.document_frequency("audit") == 1 and index.document_frequency("nonexistent") == 0


def test_corpus_without_indexable_text_is_rejected() -> None:
    with pytest.raises(KnowledgeBaseDataError):
        Bm25Index([make_chunk(1, 0, text="??? ---", title="!!!", section_path=["!!!"])])


def test_index_is_cached_per_corpus_and_rebuilt_when_it_changes(tmp_path, monkeypatch) -> None:
    write_artifacts(tmp_path, corpus())
    loaded = load_validated_chunks(tmp_path)
    builds: list[int] = []
    real = bm25.Bm25Index

    class Counting(real):  # type: ignore[misc, valid-type]
        def __init__(self, chunks):  # noqa: ANN001
            builds.append(len(chunks))
            super().__init__(chunks)

    monkeypatch.setattr(bm25, "Bm25Index", Counting)
    first, second = get_bm25_index(loaded), get_bm25_index(loaded)
    assert first is second and builds == [5]
    write_artifacts(tmp_path, corpus()[:3])
    assert get_bm25_index(load_validated_chunks(tmp_path)) is not first and builds == [5, 3]


def test_retrieve_bm25_uses_configured_top_k_and_rejects_blank_queries(settings_factory, tmp_path) -> None:
    settings = settings_factory(bm25_top_k=2)
    write_artifacts(settings.artifacts_dir, corpus())
    hits = retrieve_bm25("audit logs retained days requests workspace", settings)
    assert len(hits) == 2
    with pytest.raises(ValueError):
        retrieve_bm25("   ", settings)
