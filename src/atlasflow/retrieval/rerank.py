"""Reranking of fused candidates with Pinecone's standalone Inference API, with explicit fallback.

``rerank_with_fallback`` is the only entry point the pipeline uses. It takes a *reranker*: a small
function ``(query, candidate_chunks) -> RerankResponse`` that returns candidate indexes with
scores, best first. ``pinecone_reranker`` is the managed implementation (``bge-reranker-v2-m3``,
no integrated-embedding index involved). A local cross-encoder can replace it later by providing
another function with the same signature; response validation and fallback are shared.

If reranking is unavailable, rate limited, times out or returns an invalid response, the RRF order
is used instead. The fallback is recorded (``RerankDiagnostics.fallback`` and a sanitized failure
category), logged, and no reranker score is ever invented.

Calls are bounded: ``RERANK_TIMEOUT_S`` per call (enforced by a worker thread, because the SDK's
public ``rerank`` method does not accept a request timeout) and at most one retry of a transient
failure.
"""

import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from atlasflow.clients import get_pinecone_client
from atlasflow.config import ConfigError, Settings
from atlasflow.errors import (
    AtlasFlowError,
    ExternalServiceError,
    call_with_retries,
    classify_exception,
    describe_exception,
)
from atlasflow.schemas import Chunk, FusedCandidate, RerankDiagnostics, RerankedChunk
from atlasflow.vectorstore import get_field

logger = logging.getLogger(__name__)

# Reranking is optional, so a transient failure is retried at most once before falling back.
_MAX_RERANK_RETRIES = 1


class RerankError(AtlasFlowError):
    """The reranker's response was unusable. ``category`` is a sanitized, stable label."""

    def __init__(self, category: str = "invalid_response") -> None:
        self.category = category
        super().__init__(f"Reranking failed ({category}).")


@dataclass(frozen=True)
class RerankResponse:
    """Candidate indexes with the reranker's own scores, best first."""

    scores: list[tuple[int, float]]
    units: int | None = None  # billing/usage units reported by the service, when reported


Reranker = Callable[[str, Sequence[Chunk]], RerankResponse]


@dataclass(frozen=True)
class RerankOutcome:
    ordered_ids: list[str]  # candidate chunk IDs, best first (reranked, or RRF order on fallback)
    diagnostics: RerankDiagnostics


def _call_with_deadline(func: Callable[[], Any], timeout_s: float) -> Any:
    """Run ``func`` in a daemon thread and give up after ``timeout_s`` seconds.

    A call that outlives the deadline is abandoned (its thread ends when the socket does); it can
    never block the request or the interpreter's exit.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = func()
        except BaseException as exc:  # noqa: BLE001 - handed to the calling thread
            box["error"] = exc

    worker = threading.Thread(target=run, name="rerank-call", daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise ExternalServiceError("Pinecone", "rerank", "timeout", "deadline exceeded")
    if "error" in box:
        raise box["error"]
    return box["value"]


def pinecone_reranker(settings: Settings, *, client: Any | None = None) -> Reranker:
    """Managed reranking through ``Pinecone.inference.rerank`` (standalone Inference API).

    Candidates are sent as ``{"id": chunk_id, "text": embedding_text}``; the heading-aware text
    gives the model the document title and section path. Responses are mapped back by ``index``.
    """

    def rerank(query: str, candidates: Sequence[Chunk]) -> RerankResponse:
        pinecone = client if client is not None else get_pinecone_client(settings)
        documents = [{"id": chunk.chunk_id, "text": chunk.embedding_text} for chunk in candidates]

        def call() -> Any:
            return _call_with_deadline(
                lambda: pinecone.inference.rerank(
                    model=settings.reranker_model,
                    query=query,
                    documents=documents,
                    rank_fields=["text"],
                    return_documents=False,
                ),
                settings.rerank_timeout_s,
            )

        result = call_with_retries(
            "Pinecone",
            "rerank",
            call,
            max_retries=min(settings.api_max_retries, _MAX_RERANK_RETRIES),
        )
        items = get_field(result, "data")
        if not isinstance(items, Sequence) or isinstance(items, str | bytes):
            raise RerankError("invalid_response")
        scores = [(get_field(item, "index"), get_field(item, "score")) for item in items]
        units = get_field(get_field(result, "usage"), "rerank_units")
        return RerankResponse(scores=scores, units=units if isinstance(units, int) else None)

    return rerank


def validate_response(response: RerankResponse, candidate_count: int, minimum: int) -> list[tuple[int, float]]:
    """Return the ``(index, score)`` pairs sorted best first, or raise ``RerankError``.

    Rejects non-integer or out-of-range indexes, duplicate indexes, non-finite scores and a
    response that scores fewer than ``minimum`` candidates. Equal scores keep RRF order.
    """
    seen: set[int] = set()
    pairs: list[tuple[int, float]] = []
    for index, score in response.scores:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < candidate_count:
            raise RerankError("invalid_index")
        if index in seen:
            raise RerankError("duplicate_index")
        if isinstance(score, bool) or not isinstance(score, int | float) or not math.isfinite(score):
            raise RerankError("invalid_score")
        seen.add(index)
        pairs.append((index, float(score)))
    if len(pairs) < minimum:
        raise RerankError("incomplete_response")
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))


def rerank_with_fallback(
    query: str,
    fused: Sequence[FusedCandidate],
    chunks_by_id: Mapping[str, Chunk],
    settings: Settings,
    *,
    reranker: Reranker | None = None,
    minimum_results: int | None = None,
) -> RerankOutcome:
    """Order ``fused`` candidates by reranker score, or by RRF rank if reranking fails.

    ``minimum_results`` is how many candidates the response must score to be accepted
    (default ``FINAL_CONTEXT_K``, capped by the number of candidates).
    """
    rrf_order = [candidate.chunk_id for candidate in fused]
    base = {"model": settings.reranker_model, "candidate_count": len(fused)}
    if not fused:
        return RerankOutcome(rrf_order, RerankDiagnostics(attempted=False, used=False, fallback=False, **base))

    needed = min(len(fused), minimum_results or settings.final_context_k)
    candidates = [chunks_by_id[chunk_id] for chunk_id in rrf_order]
    try:
        function = reranker if reranker is not None else pinecone_reranker(settings)
        response = function(query, candidates)
        pairs = validate_response(response, len(candidates), needed)
    except Exception as exc:  # noqa: BLE001 - reranking is optional; every failure falls back to RRF
        category = _failure_category(exc)
        logger.warning(
            "Reranking failed (%s: %s); falling back to the RRF ranking.", category, describe_exception(exc)
        )
        return RerankOutcome(
            rrf_order,
            RerankDiagnostics(
                attempted=True, used=False, fallback=True, failure_category=category, **base
            ),
        )

    ordered = [rrf_order[index] for index, _ in pairs]
    ordered += [chunk_id for chunk_id in rrf_order if chunk_id not in set(ordered)]  # unscored: RRF order
    results = [
        RerankedChunk(chunk_id=rrf_order[index], rank=rank, score=score)
        for rank, (index, score) in enumerate(pairs, start=1)
    ]
    return RerankOutcome(
        ordered,
        RerankDiagnostics(
            attempted=True, used=True, fallback=False, rerank_units=response.units, results=results, **base
        ),
    )


def _failure_category(exc: Exception) -> str:
    """A sanitized label for a reranking failure: never provider message text."""
    if isinstance(exc, RerankError):
        return exc.category
    if isinstance(exc, ConfigError):
        return "configuration"
    return classify_exception("Pinecone", "rerank", exc).kind
