"""Offline tests for Pinecone managed reranking: response mapping, validation and RRF fallback."""

import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fakes import FakePineconeInference, rerank_result
from helpers import FAKE_PINECONE_KEY, RAG_SETTINGS, make_chunk
from pinecone import Pinecone
from pinecone.core.openapi.inference.model.ranked_document import RankedDocument
from pinecone.core.openapi.inference.model.rerank_result import RerankResult as OpenAPIRerankResult
from pinecone.core.openapi.inference.model.rerank_result_usage import RerankResultUsage
from pinecone.exceptions import PineconeApiException, ServiceException

from atlasflow.config import ConfigError, Settings
from atlasflow.retrieval.rerank import (
    RerankError,
    RerankResponse,
    pinecone_reranker,
    rerank_with_fallback,
    validate_response,
)
from atlasflow.schemas import FusedCandidate

SettingsFactory = Callable[..., Settings]


@pytest.fixture
def settings(settings_factory: SettingsFactory) -> Settings:
    return settings_factory(**RAG_SETTINGS, api_max_retries=1, rerank_timeout_s=0.5)


def candidates(count: int = 4) -> tuple[list[FusedCandidate], dict]:
    chunks = [make_chunk(i + 1, 0, text=f"Evidence {i + 1}", title=f"Title {i + 1}") for i in range(count)]
    fused = [FusedCandidate(chunk_id=c.chunk_id, rrf_rank=i + 1, rrf_score=1 / (61 + i)) for i, c in enumerate(chunks)]
    return fused, {c.chunk_id: c for c in chunks}


def ids(n: int) -> list[str]:
    return [f"doc-{i + 1:02d}:c000" for i in range(n)]


def test_response_indexes_are_mapped_back_to_the_original_candidates(settings: Settings) -> None:
    fused, by_id = candidates(4)
    client = FakePineconeInference(rerank_result([(2, 0.9), (0, 0.5), (3, 0.2), (1, 0.1)], units=1))
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert outcome.ordered_ids == [ids(4)[2], ids(4)[0], ids(4)[3], ids(4)[1]]
    diag = outcome.diagnostics
    assert diag.used and not diag.fallback and diag.failure_category is None and diag.rerank_units == 1
    assert [(r.chunk_id, r.rank, r.score) for r in diag.results][:2] == [(ids(4)[2], 1, 0.9), (ids(4)[0], 2, 0.5)]


def test_scores_are_sorted_best_first_even_if_the_service_order_differs(settings: Settings) -> None:
    fused, by_id = candidates(3)
    client = FakePineconeInference(rerank_result([(0, 0.1), (1, 0.8), (2, 0.8)]))
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert outcome.ordered_ids == [ids(3)[1], ids(3)[2], ids(3)[0]]  # equal scores keep RRF order


def test_request_uses_the_configured_model_heading_aware_text_and_original_ids(settings: Settings) -> None:
    fused, by_id = candidates(2)
    client = FakePineconeInference(rerank_result([(0, 0.9), (1, 0.1)]))
    rerank_with_fallback("the search query", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    (call,) = client.calls
    assert call["model"] == "bge-reranker-v2-m3" and call["query"] == "the search query"
    assert call["rank_fields"] == ["text"] and call["return_documents"] is False
    assert call["documents"][0] == {"id": ids(2)[0], "text": by_id[ids(2)[0]].embedding_text}
    assert "Title 1" in call["documents"][0]["text"]  # heading-aware text, not just the body


def test_at_most_the_fused_candidates_are_sent_and_extra_scored_candidates_keep_rrf_order(settings: Settings) -> None:
    fused, by_id = candidates(5)
    client = FakePineconeInference(rerank_result([(4, 0.9), (3, 0.8), (2, 0.7), (1, 0.6), (0, 0.5), ]))
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert len(client.calls[0]["documents"]) == 5 and len(outcome.ordered_ids) == 5


@pytest.mark.parametrize(
    ("pairs", "category"),
    [
        ([(0, 0.9), (0, 0.8), (1, 0.7), (2, 0.6)], "duplicate_index"),
        ([(0, 0.9), (7, 0.8), (1, 0.7), (2, 0.6)], "invalid_index"),
        ([(-1, 0.9), (0, 0.8), (1, 0.7), (2, 0.6)], "invalid_index"),
        ([("1", 0.9), (0, 0.8), (2, 0.7), (3, 0.6)], "invalid_index"),
        ([(True, 0.9), (0, 0.8), (2, 0.7), (3, 0.6)], "invalid_index"),
        ([(0, float("nan")), (1, 0.8), (2, 0.7), (3, 0.6)], "invalid_score"),
        ([(0, None), (1, 0.8), (2, 0.7), (3, 0.6)], "invalid_score"),
        ([(0, "high"), (1, 0.8), (2, 0.7), (3, 0.6)], "invalid_score"),
        ([(0, 0.9)], "incomplete_response"),
        ([], "incomplete_response"),
    ],
)
def test_malformed_responses_fall_back_to_rrf_without_inventing_scores(
    settings: Settings, pairs: list, category: str
) -> None:
    fused, by_id = candidates(4)
    client = FakePineconeInference(rerank_result(pairs))
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert outcome.ordered_ids == ids(4)  # exactly the RRF order
    diag = outcome.diagnostics
    assert diag.fallback and not diag.used and diag.failure_category == category
    assert diag.results == [] and diag.rerank_units is None  # nothing fabricated


def test_response_without_a_data_list_falls_back(settings: Settings) -> None:
    fused, by_id = candidates(3)
    client = FakePineconeInference(SimpleNamespace(data=None, usage=None))
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert outcome.diagnostics.fallback and outcome.diagnostics.failure_category == "invalid_response"


@pytest.mark.parametrize(
    ("error", "category", "calls"),
    [
        (PineconeApiException(status=429), "rate_limit", 2),  # one bounded retry, then fallback
        (ServiceException(status=503), "service", 2),
        (PineconeApiException(status=401), "authentication", 1),  # not transient: no retry
        (PineconeApiException(status=404), "not_found", 1),
        (RuntimeError("boom"), "unknown", 1),
    ],
)
def test_service_failures_fall_back_to_rrf_with_a_sanitized_category_and_bounded_retries(
    settings: Settings, error: Exception, category: str, calls: int
) -> None:
    fused, by_id = candidates(4)
    client = FakePineconeInference(error=error)
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert outcome.ordered_ids == ids(4)
    assert outcome.diagnostics.fallback and outcome.diagnostics.failure_category == category
    assert len(client.calls) == calls


def test_a_slow_call_times_out_and_falls_back(settings_factory: SettingsFactory) -> None:
    settings = settings_factory(**RAG_SETTINGS, api_max_retries=0, rerank_timeout_s=0.05)
    fused, by_id = candidates(3)
    client = FakePineconeInference(rerank_result([(0, 0.9), (1, 0.8), (2, 0.7)]), delay_s=0.5)
    started = time.perf_counter()
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert time.perf_counter() - started < 0.4  # did not wait for the slow call
    assert outcome.diagnostics.fallback and outcome.diagnostics.failure_category == "timeout"


def test_failure_details_never_leak_provider_text_or_credentials(settings: Settings) -> None:
    fused, by_id = candidates(3)
    client = FakePineconeInference(error=RuntimeError(f"bad key {FAKE_PINECONE_KEY} for index test-index"))
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=client))
    assert FAKE_PINECONE_KEY not in outcome.diagnostics.model_dump_json()


def test_missing_pinecone_configuration_falls_back_instead_of_crashing(settings: Settings) -> None:
    def broken(query: str, chunks: list) -> RerankResponse:
        raise ConfigError("Missing required settings: PINECONE_API_KEY")

    fused, by_id = candidates(3)
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=broken)
    assert outcome.diagnostics.fallback and outcome.diagnostics.failure_category == "configuration"


def test_no_candidates_means_no_reranker_call(settings: Settings) -> None:
    called: list[int] = []
    outcome = rerank_with_fallback("q", [], {}, settings, reranker=lambda q, c: called.append(1) or RerankResponse([]))
    assert outcome.ordered_ids == [] and not outcome.diagnostics.attempted and not called


def test_replacement_reranker_gets_the_same_validation_and_fallback(settings: Settings) -> None:
    fused, by_id = candidates(3)
    good = rerank_with_fallback("q", fused, by_id, settings, reranker=lambda q, c: RerankResponse([(2, 3.0), (1, 2.0), (0, 1.0)]))
    assert good.ordered_ids == [ids(3)[2], ids(3)[1], ids(3)[0]] and good.diagnostics.used
    bad = rerank_with_fallback("q", fused, by_id, settings, reranker=lambda q, c: RerankResponse([(5, 1.0), (1, 1.0), (0, 1.0)]))
    assert bad.ordered_ids == ids(3) and bad.diagnostics.fallback


def test_validate_response_requires_the_minimum_number_of_scored_candidates() -> None:
    with pytest.raises(RerankError) as raised:
        validate_response(RerankResponse([(0, 1.0)]), candidate_count=4, minimum=2)
    assert raised.value.category == "incomplete_response"
    assert validate_response(RerankResponse([(1, 0.2), (0, 0.9)]), candidate_count=4, minimum=2) == [(0, 0.9), (1, 0.2)]


# --- compatibility with the INSTALLED Pinecone SDK (HTTP layer stubbed; no network) ---


def test_real_sdk_inference_object_accepts_our_call_and_returns_readable_models(settings: Settings) -> None:
    pc = Pinecone(api_key=FAKE_PINECONE_KEY)
    inference = pc.inference
    if not hasattr(inference, "_Inference__inference_api"):
        pytest.skip("Pinecone SDK internals changed; update this compatibility test")
    api = MagicMock()
    api.rerank.return_value = OpenAPIRerankResult(
        model="bge-reranker-v2-m3",
        data=[RankedDocument(index=1, score=0.75), RankedDocument(index=0, score=0.25)],
        usage=RerankResultUsage(rerank_units=1),
    )
    inference._Inference__inference_api = api

    fused, by_id = candidates(2)
    outcome = rerank_with_fallback("q", fused, by_id, settings, reranker=pinecone_reranker(settings, client=pc))

    request = api.rerank.call_args.kwargs["rerank_request"]
    assert request.model == "bge-reranker-v2-m3" and request.query == "q"
    assert request.rank_fields == ["text"] and request.return_documents is False
    assert [d.id for d in request.documents] == ids(2)
    assert not outcome.diagnostics.fallback and outcome.ordered_ids == [ids(2)[1], ids(2)[0]]
    assert outcome.diagnostics.rerank_units == 1
