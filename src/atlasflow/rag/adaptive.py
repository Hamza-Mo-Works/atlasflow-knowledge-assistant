"""Adaptive RAG orchestration (plain Python functions, no agent framework).

    1. validate the question
    2. dense retrieval + BM25 retrieval
    3. Reciprocal Rank Fusion
    4. Pinecone managed reranking (explicit RRF fallback on any failure)
    5. bounded source-authority / related-source expansion and context assembly
    6. evidence assessment (one structured LLM call; may also propose ONE rewritten search query)
    7. optional retry search, enforced in Python (``MAX_RETRIEVAL_RETRIES``), then ONE reassessment
    8. grounded generation from the ORIGINAL question and the final evidence
    9. deterministic citation validation against exactly the evidence given to the model

Generation-related LLM calls: assessment + answer = 2; with a retry that finds new evidence,
assessment + reassessment + answer = 3. Embedding and reranking calls are not LLM calls.

Failure policy: expected failures never raise; they return ``AnswerResult(error=...)`` with
``status=None`` so a technical failure cannot be mistaken for an abstention. A reranking failure
falls back to the RRF order. An assessment failure is NOT reported as insufficient evidence: when
usable evidence exists, the answer is generated without the assessment (a documented degraded
path, recorded in diagnostics and warnings). A failed retry search keeps the first evidence.

The rewritten query is used only for retrieval. It is never evidence and never replaces the
original question in the final prompt.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from atlasflow.chunk_store import LoadedChunks, get_canonical_chunks
from atlasflow.clients import get_pinecone_index
from atlasflow.config import ConfigError, Settings
from atlasflow.errors import (
    EmbeddingError,
    ExternalServiceError,
    IndexMismatchError,
    KnowledgeBaseDataError,
)
from atlasflow.rag.assessment import (
    AssessmentError,
    RetryDecision,
    assess_evidence,
    consistent_conflict_resolved,
    plan_retry,
)
from atlasflow.rag.citations import validate_citations
from atlasflow.rag.generation import GenerationError, generate_answer
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.rag.pipeline import NO_EVIDENCE_ANSWER, failure_result
from atlasflow.rag.prompts import build_adaptive_messages
from atlasflow.retrieval.bm25 import Bm25Index, get_bm25_index
from atlasflow.retrieval.dense import retrieve_dense
from atlasflow.retrieval.evidence import (
    AssembledContext,
    EvidenceItem,
    SourceCatalog,
    assemble_context,
    authority_applies,
    chunks_by_document,
    detect_temporal_intent,
    get_source_catalog,
    plan_expansions,
    seed_items,
)
from atlasflow.retrieval.fusion import reciprocal_rank_fusion
from atlasflow.retrieval.rerank import Reranker, rerank_with_fallback
from atlasflow.schemas import (
    AdaptiveDiagnostics,
    AnswerResult,
    AssessmentRecord,
    Chunk,
    ContextEntry,
    EvidenceAssessment,
    FusedCandidate,
    RagMode,
    RankedHit,
    RerankDiagnostics,
    RetrievalAttempt,
    RetrievedChunk,
    TemporalIntent,
    TokenUsage,
)
from atlasflow.vectorstore import NamespaceStore

logger = logging.getLogger(__name__)

MODE: RagMode = "adaptive"
_MAX_DETAILS = 5
# Errors that make retrieval impossible. A failed search for the first attempt is returned as an
# error result; a failed retry search just keeps the evidence already found.
_RETRIEVAL_ERRORS = (ConfigError, KnowledgeBaseDataError, IndexMismatchError, ExternalServiceError, EmbeddingError)
_ASSESSMENT_ERRORS = (ConfigError, ExternalServiceError, GenerationError, AssessmentError)


@dataclass(frozen=True)
class AdaptiveServices:
    """Everything one request needs, built once (injectable for tests and evaluation)."""

    settings: Settings
    chunks: LoadedChunks
    bm25: Bm25Index
    catalog: SourceCatalog
    store: NamespaceStore
    docs: dict[str, list[Chunk]]
    embeddings: Any | None
    reranker: Reranker | None


def build_services(
    settings: Settings,
    *,
    embeddings: Any | None = None,
    index: Any | None = None,
    chunks: LoadedChunks | None = None,
    reranker: Reranker | None = None,
    catalog: SourceCatalog | None = None,
) -> AdaptiveServices:
    """Load the canonical chunks, the local BM25 index and the source catalog (all cached)."""
    loaded = chunks if chunks is not None else get_canonical_chunks(settings.artifacts_dir)
    store = NamespaceStore.from_settings(settings, index if index is not None else get_pinecone_index(settings))
    return AdaptiveServices(
        settings=settings,
        chunks=loaded,
        bm25=get_bm25_index(loaded),
        catalog=catalog if catalog is not None else get_source_catalog(settings),
        store=store,
        docs=chunks_by_document(loaded),
        embeddings=embeddings,
        reranker=reranker,
    )


# --- One retrieval attempt: dense + BM25 -> RRF -> rerank -> selection ---


@dataclass(frozen=True)
class SearchResult:
    attempt: RetrievalAttempt
    items: list[EvidenceItem]  # seeds followed by expansions, before final assembly
    fused_hits: list[RetrievedChunk]  # fused candidates (RRF rank and score) for AnswerResult.retrieved
    stale_chunk_ids: list[str]
    authoritative_ids: frozenset[str]  # chunks whose document's authority matches this query's topic
    rerank: RerankDiagnostics


def _timed(timings: dict[str, float], key: str, since: float) -> None:
    timings[key] = round(timings.get(key, 0.0) + (time.perf_counter() - since) * 1000, 1)


def run_search(
    query: str,
    services: AdaptiveServices,
    *,
    kind: str,
    temporal_intent: TemporalIntent,
    timings: dict[str, float],
) -> SearchResult:
    """One full retrieval attempt for ``query``. Raises the retrieval errors in ``_RETRIEVAL_ERRORS``."""
    settings, by_id = services.settings, services.chunks.by_id
    prefix = "retry_" if kind == "retry" else ""

    stage = time.perf_counter()
    dense = retrieve_dense(
        query, settings, embeddings=services.embeddings, store=services.store, chunks=services.chunks
    )
    _timed(timings, f"{prefix}dense_retrieval", stage)

    stage = time.perf_counter()
    lexical = services.bm25.scores(query)
    bm25_hits = services.bm25.search(query, settings.bm25_top_k, scores=lexical)
    _timed(timings, f"{prefix}bm25_retrieval", stage)

    stage = time.perf_counter()
    fused = reciprocal_rank_fusion(
        dense.hits, bm25_hits, rrf_k=settings.rrf_k, limit=settings.rerank_candidates
    )
    _timed(timings, f"{prefix}rank_fusion", stage)

    stage = time.perf_counter()
    reranked = rerank_with_fallback(query, fused, by_id, settings, reranker=services.reranker)
    _timed(timings, f"{prefix}reranking", stage)

    stage = time.perf_counter()
    seeds = [by_id[chunk_id] for chunk_id in reranked.ordered_ids[: settings.final_context_k]]
    expansions, decisions = plan_expansions(
        seeds,
        catalog=services.catalog,
        docs=services.docs,
        index=services.bm25,
        query=query,
        pool_rank={candidate.chunk_id: candidate.rrf_rank for candidate in fused},
        lexical=lexical,
        temporal_intent=temporal_intent,
        max_expansions=settings.adaptive_max_expansion_chunks,
        retry=kind == "retry",
    )
    items = seed_items(seeds, retry=kind == "retry") + expansions
    authoritative = frozenset(
        item.chunk.chunk_id for item in items if authority_applies(item.chunk, query, services.bm25)
    )
    _timed(timings, f"{prefix}evidence_selection", stage)

    attempt = RetrievalAttempt(
        query=query,
        kind="retry" if kind == "retry" else "original",
        dense=[RankedHit(chunk_id=h.chunk_id, rank=h.rank, score=h.score) for h in dense.hits],
        bm25=[RankedHit(chunk_id=h.chunk_id, rank=h.rank, score=h.score) for h in bm25_hits],
        fused=fused,
        rerank=reranked.diagnostics,
        seed_chunk_ids=[chunk.chunk_id for chunk in seeds],
        expansion_decisions=decisions,
        temporal_intent=temporal_intent,
    )
    fused_hits = [
        RetrievedChunk(rank=c.rrf_rank, score=c.rrf_score, chunk=by_id[c.chunk_id]) for c in fused
    ]
    return SearchResult(attempt, items, fused_hits, dense.stale_chunk_ids, authoritative, reranked.diagnostics)


# --- Context helpers ---


def _context_hits(assembled: AssembledContext) -> list[RetrievedChunk]:
    """The evidence handed to the prompt and to citation validation.

    Only the chunk is used downstream; ``score`` is a placeholder here. Real scores are kept
    per chunk in the diagnostics (``ContextEntry``) and never mixed with selection reasons.
    """
    return [
        RetrievedChunk(rank=position, score=0.0, chunk=item.chunk)
        for position, item in enumerate(assembled.items, start=1)
    ]


def _context_entries(assembled: AssembledContext, searches: Sequence[SearchResult]) -> list[ContextEntry]:
    entries = []
    for item in assembled.items:
        chunk_id = item.chunk.chunk_id
        fused: FusedCandidate | None = None
        rerank_rank = rerank_score = None
        for search in searches:
            fused = fused or next((c for c in search.attempt.fused if c.chunk_id == chunk_id), None)
            if rerank_rank is None:
                found = next((r for r in search.rerank.results if r.chunk_id == chunk_id), None)
                if found is not None:
                    rerank_rank, rerank_score = found.rank, found.score
        entries.append(
            ContextEntry(
                chunk_id=chunk_id,
                origin=item.origin,
                reasons=list(item.reasons),
                protected=chunk_id in assembled.protected_ids,
                authoritative_for_question=any(chunk_id in s.authoritative_ids for s in searches),
                rrf_rank=fused.rrf_rank if fused else None,
                rrf_score=fused.rrf_score if fused else None,
                rerank_rank=rerank_rank,
                rerank_score=rerank_score,
            )
        )
    return entries


def _assemble(
    items: Sequence[EvidenceItem],
    services: AdaptiveServices,
    searches: Sequence[SearchResult],
    temporal_intent: TemporalIntent,
    assessment: EvidenceAssessment | None = None,
) -> AssembledContext:
    settings = services.settings
    return assemble_context(
        items,
        catalog=services.catalog,
        max_chunks=settings.adaptive_max_context_chunks,
        token_budget=settings.adaptive_evidence_token_budget,
        temporal_intent=temporal_intent,
        authoritative_ids=frozenset().union(*(s.authoritative_ids for s in searches)),
        assessment=assessment,
    )


# --- Retrieval-only inspection (used by ``cli retrieve --mode adaptive``) ---


@dataclass(frozen=True)
class AdaptiveRetrieval:
    """Stages 2-5 only: no assessment, no query rewriting, no retry, no generation."""

    question: str
    diagnostics: AdaptiveDiagnostics
    context: list[RetrievedChunk]
    fused_hits: list[RetrievedChunk]
    warnings: list[str]
    timings_ms: dict[str, float]


def retrieve_adaptive(
    question: str,
    settings: Settings,
    *,
    embeddings: Any | None = None,
    index: Any | None = None,
    chunks: LoadedChunks | None = None,
    reranker: Reranker | None = None,
    catalog: SourceCatalog | None = None,
) -> AdaptiveRetrieval:
    """Run the Adaptive retrieval stages only. Raises the usual retrieval errors."""
    text = validate_question(question, settings.max_query_chars)
    started = time.perf_counter()
    timings: dict[str, float] = {}
    services = build_services(
        settings, embeddings=embeddings, index=index, chunks=chunks, reranker=reranker, catalog=catalog
    )
    temporal = detect_temporal_intent(text)
    search = run_search(text, services, kind="original", temporal_intent=temporal, timings=timings)
    assembled = _assemble(search.items, services, [search], temporal)
    _timed(timings, "total", started)
    diagnostics = AdaptiveDiagnostics(
        attempts=[search.attempt],
        context=_context_entries(assembled, [search]),
        dropped_chunk_ids=[chunk_id for chunk_id, _ in assembled.dropped],
    )
    warnings = _search_warnings(search)
    return AdaptiveRetrieval(
        text, diagnostics, _context_hits(assembled), search.fused_hits, warnings, timings
    )


def _search_warnings(search: SearchResult) -> list[str]:
    warnings = []
    if search.stale_chunk_ids:
        warnings.append(
            f"{len(search.stale_chunk_ids)} retrieved vector(s) did not match the current "
            "knowledge base and were excluded."
        )
    if search.rerank.fallback:
        warnings.append(
            "Reranking was unavailable; results are ordered by Reciprocal Rank Fusion "
            f"({search.rerank.failure_category})."
        )
    if not search.attempt.dense and search.attempt.bm25:
        warnings.append("Dense retrieval returned nothing; evidence is from keyword search only.")
    return warnings


# --- Full Adaptive answer ---


def _retrieval_failure(exc: Exception, text: str, **extra: Any) -> AnswerResult:
    if isinstance(exc, ConfigError):
        logger.error("Configuration error during retrieval: %s", exc)
        return failure_result(text, MODE, "configuration", "The assistant is not configured correctly.", **extra)
    if isinstance(exc, KnowledgeBaseDataError):
        logger.error("Knowledge base data error: %s", exc)
        return failure_result(
            text, MODE, "knowledge_base_unavailable", "The knowledge base data is unavailable.", **extra
        )
    if isinstance(exc, IndexMismatchError):
        logger.error("Index mismatch: %s", exc)
        return failure_result(
            text, MODE, "index_out_of_date", "The search index is out of date and needs to be rebuilt.", **extra
        )
    return failure_result(text, MODE, "retrieval_failed", f"Evidence retrieval failed. {exc}", **extra)


def _failure_label(exc: Exception) -> str:
    """A short, sanitized label for an assessment failure (never provider text)."""
    if isinstance(exc, ConfigError):
        return "configuration"
    return str(getattr(exc, "kind", "unknown"))


def _sum_usage(usages: dict[str, TokenUsage]) -> TokenUsage | None:
    if not usages:
        return None
    return TokenUsage(
        input_tokens=sum(u.input_tokens for u in usages.values()),
        output_tokens=sum(u.output_tokens for u in usages.values()),
        total_tokens=sum(u.total_tokens for u in usages.values()),
    )


def answer_adaptive(
    question: str,
    settings: Settings,
    *,
    embeddings: Any | None = None,
    index: Any | None = None,
    chat_model: Any | None = None,
    chunks: LoadedChunks | None = None,
    reranker: Reranker | None = None,
    catalog: SourceCatalog | None = None,
) -> AnswerResult:
    """Answer ``question`` with the Adaptive RAG configuration (never raises for expected failures)."""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def elapsed() -> float:
        return round((time.perf_counter() - started) * 1000, 1)

    try:
        text = validate_question(question, settings.max_query_chars)
    except InputValidationError as exc:
        return failure_result(str(question)[:200], MODE, "invalid_input", str(exc))

    # State accumulated for the result and its diagnostics.
    searches: list[SearchResult] = []
    records: list[AssessmentRecord] = []
    usages: dict[str, TokenUsage] = {}
    model_calls = 0
    degraded: list[str] = []
    warnings: list[str] = []
    retries = 0
    rewritten: str | None = None
    assembled = AssembledContext([], frozenset(), [], False)
    assessment: EvidenceAssessment | None = None

    def retrieved_hits() -> list[RetrievedChunk]:
        seen: set[str] = set()
        return [h for s in searches for h in s.fused_hits if not (h.chunk_id in seen or seen.add(h.chunk_id))]

    def diagnostics() -> AdaptiveDiagnostics:
        return AdaptiveDiagnostics(
            attempts=[s.attempt for s in searches],
            context=_context_entries(assembled, searches),
            dropped_chunk_ids=[chunk_id for chunk_id, _ in assembled.dropped],
            assessments=list(records),
            retry_count=retries,
            rewritten_query=rewritten,
            degraded=list(degraded),
            token_usage_by_stage=dict(usages),
            token_usage_complete=len(usages) == model_calls,
        )

    def extras() -> dict[str, Any]:
        """Debug data attached to every result after retrieval, including failures."""
        return {
            "retrieved": retrieved_hits(),
            "context_chunk_ids": [item.chunk.chunk_id for item in assembled.items],
            "warnings": list(warnings),
            "timings_ms": {**timings, "total": elapsed()},
            "token_usage": _sum_usage(usages),
            "diagnostics": diagnostics(),
        }

    # --- Stages 2-5: first retrieval attempt ---
    heuristic_intent = detect_temporal_intent(text)
    try:
        services = build_services(
            settings, embeddings=embeddings, index=index, chunks=chunks, reranker=reranker, catalog=catalog
        )
        first = run_search(text, services, kind="original", temporal_intent=heuristic_intent, timings=timings)
    except _RETRIEVAL_ERRORS as exc:
        return _retrieval_failure(exc, text, timings_ms={**timings, "total": elapsed()})
    searches.append(first)
    warnings.extend(_search_warnings(first))
    items = list(first.items)
    stage = time.perf_counter()
    assembled = _assemble(items, services, searches, heuristic_intent)
    _timed(timings, "context_assembly", stage)
    logger.info(
        "Adaptive retrieval: %d fused candidates, %d in context (reranker fallback: %s)",
        len(first.attempt.fused),
        len(assembled.items),
        first.rerank.fallback,
    )

    # --- No evidence at all: abstain without calling any model ---
    if not assembled.items:
        return AnswerResult(
            question=text,
            mode=MODE,
            status="insufficient",
            answer=NO_EVIDENCE_ANSWER,
            limitations=["No relevant evidence was retrieved from the knowledge base."],
            **extras(),
        )

    # --- Stage 6: evidence assessment (and possible rewrite) ---
    def assess(stage_name: str, retry_available: bool) -> tuple[EvidenceAssessment | None, AssessmentRecord]:
        """One assessment call. ``stage_name`` is the timing / token-usage key."""
        nonlocal model_calls
        label = "initial" if stage_name == "assessment" else "reassessment"
        auth = frozenset().union(*(s.authoritative_ids for s in searches))
        started_at = time.perf_counter()
        model_calls += 1
        try:
            result = assess_evidence(
                text,
                _context_hits(assembled),
                services.catalog,
                settings,
                authoritative_ids=auth,
                retry_available=retry_available,
                chat_model=chat_model,
            )
        except _ASSESSMENT_ERRORS as exc:
            failure = _failure_label(exc)
            logger.warning("Evidence assessment failed (%s); continuing without it.", failure)
            _timed(timings, stage_name, started_at)
            return None, AssessmentRecord(stage=label, failure=failure)
        _timed(timings, stage_name, started_at)
        if result.usage is not None:
            usages[stage_name] = result.usage
        return result.assessment, AssessmentRecord(stage=label, assessment=result.assessment, usage=result.usage)

    assessment, record = assess("assessment", retry_available=settings.max_retrieval_retries > 0)
    if assessment is None:
        degraded.append(f"assessment_unavailable:{record.failure}")
    decision = (
        plan_retry(assessment, retries_done=0, max_retries=settings.max_retrieval_retries, previous_queries=[text])
        if assessment is not None
        else RetryDecision(False, None, "no valid assessment")
    )
    records.append(record)
    intent: TemporalIntent = assessment.temporal_intent if assessment is not None else heuristic_intent

    # --- Stage 7: at most one retry search, then one reassessment ---
    retry_outcome = decision.reason
    if decision.execute and decision.query is not None:
        rewritten = decision.query
        retries = 1
        try:
            second = run_search(rewritten, services, kind="retry", temporal_intent=intent, timings=timings)
        except _RETRIEVAL_ERRORS as exc:
            failure = _failure_label(exc)
            retry_outcome = f"executed; the retry search failed ({failure}); first evidence kept"
            warnings.append("An additional evidence search failed; the answer uses the first search only.")
            logger.warning("Retry search failed (%s); keeping the first evidence.", failure)
        else:
            searches.append(second)
            warnings.extend(w for w in _search_warnings(second) if w not in warnings)
            merged = _assemble(items + second.items, services, searches, intent, assessment)
            before = {item.chunk.chunk_id for item in assembled.items}
            if {item.chunk.chunk_id for item in merged.items} - before:
                retry_outcome = "executed; new evidence found"
                assembled = merged
                items = items + second.items
                assessment, record = assess("reassessment", retry_available=False)
                records.append(record)
                if assessment is None:
                    degraded.append(f"reassessment_unavailable:{record.failure}")
            else:
                retry_outcome = "executed; no new evidence found, so the first assessment was kept"
    records[0] = records[0].model_copy(update={"retry_decision": retry_outcome})
    if assembled.protected_dropped:
        warnings.append("Some evidence used to compare sources did not fit the evidence size limit.")
    if any(d.startswith(("assessment_unavailable", "reassessment_unavailable")) for d in degraded):
        warnings.append("The evidence assessment was unavailable; the answer was generated without it.")

    # --- Stage 8: grounded generation from the ORIGINAL question ---
    context = _context_hits(assembled)
    auth = frozenset().union(*(s.authoritative_ids for s in searches))
    stage = time.perf_counter()
    model_calls += 1
    try:
        generation = generate_answer(
            text,
            context,
            settings,
            chat_model=chat_model,
            messages=build_adaptive_messages(text, context, services.catalog, auth, assessment),
        )
    except ConfigError as exc:
        logger.error("Configuration error during generation: %s", exc)
        return failure_result(
            text, MODE, "configuration", "The assistant is not configured correctly.", **extras()
        )
    except (ExternalServiceError, GenerationError) as exc:
        return failure_result(text, MODE, "generation_failed", f"Answer generation failed. {exc}", **extras())
    _timed(timings, "generation", stage)
    if generation.usage is not None:
        usages["generation"] = generation.usage

    # --- Stage 9: citation validation against exactly the evidence the model saw ---
    stage = time.perf_counter()
    validation = validate_citations(generation.answer, context)
    _timed(timings, "citation_validation", stage)
    if not validation.ok:
        logger.warning("Citation validation failed: %s", "; ".join(validation.problems[:_MAX_DETAILS]))
        return failure_result(
            text,
            MODE,
            "citation_validation_failed",
            "The generated answer could not be verified against its sources and was withheld. "
            "Please try rephrasing your question.",
            validation.problems,
            **extras(),
        )

    answer = generation.answer
    return AnswerResult(
        question=text,
        mode=MODE,
        status=answer.status,
        answer=answer.answer.strip(),
        claims=validation.claims,
        sources=validation.sources,
        limitations=[item.strip() for item in answer.limitations if item.strip()],
        conflict_resolved=consistent_conflict_resolved(answer.status, answer.conflict_resolved, None),
        **extras(),
    )
