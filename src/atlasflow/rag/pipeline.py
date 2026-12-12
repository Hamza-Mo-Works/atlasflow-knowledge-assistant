"""RAG entry point. Baseline: validate -> dense retrieval -> context -> generate -> verify.

``answer_question(question, mode="adaptive")`` dispatches to ``rag.adaptive`` (BM25 + RRF +
reranking + evidence assessment); Baseline mode never touches any of that code.

``answer_question`` never raises for expected runtime failures. Instead it returns an
``AnswerResult`` whose ``error`` is set (and ``status`` is None), so a failure can never
be mistaken for an answer or for a deliberate abstention (``status="insufficient"``).
The pieces are plain functions so the Adaptive configuration can reuse them.
"""

import logging
import time
from collections.abc import Sequence
from typing import Any

from atlasflow.chunk_store import LoadedChunks
from atlasflow.clients import get_pinecone_index
from atlasflow.config import ConfigError, Settings, get_settings
from atlasflow.errors import (
    EmbeddingError,
    ExternalServiceError,
    IndexMismatchError,
    KnowledgeBaseDataError,
)
from atlasflow.rag.citations import validate_citations
from atlasflow.rag.generation import GenerationError, generate_answer
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.retrieval.dense import retrieve_dense
from atlasflow.schemas import AnswerResult, PipelineError, RagMode, RetrievedChunk
from atlasflow.vectorstore import NamespaceStore

logger = logging.getLogger(__name__)

NO_EVIDENCE_ANSWER = "The knowledge base does not provide enough information to answer this question."
_MAX_DETAILS = 5


def select_context(hits: Sequence[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
    """Choose the evidence given to the model: the top ``limit`` hits by similarity rank.

    Dense-only selection cannot recognize exceptions, conditions or conflicting evidence;
    that refinement belongs to the Adaptive configuration.
    """
    return list(hits[:limit])


def failure_result(
    question: str, mode: RagMode, kind: str, message: str, details: list[str] | None = None, **extra: Any
) -> AnswerResult:
    error = PipelineError(kind=kind, message=message, details=(details or [])[:_MAX_DETAILS])
    return AnswerResult(question=question, mode=mode, status=None, answer="", error=error, **extra)


def answer_question(
    question: str,
    mode: RagMode = "baseline",
    *,
    settings: Settings | None = None,
    embeddings: Any | None = None,
    index: Any | None = None,
    chat_model: Any | None = None,
    chunks: LoadedChunks | None = None,
    reranker: Any | None = None,
    catalog: Any | None = None,
) -> AnswerResult:
    """Answer ``question`` from the knowledge base using the selected RAG configuration.

    ``mode="baseline"`` (the default) is dense retrieval + grounded generation; ``mode="adaptive"``
    adds BM25, RRF, reranking, source authority and evidence assessment (see ``rag.adaptive``).
    The keyword arguments let tests (and the evaluation harness) inject clients and
    preloaded chunks; by default everything is built lazily from the configured settings.
    ``reranker`` and ``catalog`` apply to Adaptive mode only.
    """
    if mode not in ("baseline", "adaptive"):
        raise ValueError(f"Unknown mode: {mode!r}")
    settings = settings if settings is not None else get_settings()
    if mode == "adaptive":
        from atlasflow.rag.adaptive import answer_adaptive  # lazy: Baseline never imports it

        return answer_adaptive(
            question,
            settings,
            embeddings=embeddings,
            index=index,
            chat_model=chat_model,
            chunks=chunks,
            reranker=reranker,
            catalog=catalog,
        )

    started = time.perf_counter()
    timings: dict[str, float] = {}

    def elapsed_ms(since: float) -> float:
        return round((time.perf_counter() - since) * 1000, 1)

    try:
        text = validate_question(question, settings.max_query_chars)
    except InputValidationError as exc:
        return failure_result(str(question)[:200], mode, "invalid_input", str(exc))

    # --- Dense retrieval ---
    stage = time.perf_counter()
    try:
        store = NamespaceStore.from_settings(
            settings, index if index is not None else get_pinecone_index(settings)
        )
        retrieval = retrieve_dense(
            text, settings, embeddings=embeddings, store=store, chunks=chunks
        )
    except ConfigError as exc:
        logger.error("Configuration error during retrieval: %s", exc)
        return failure_result(text, mode, "configuration", "The assistant is not configured correctly.")
    except KnowledgeBaseDataError as exc:
        logger.error("Knowledge base data error: %s", exc)
        return failure_result(text, mode, "knowledge_base_unavailable", "The knowledge base data is unavailable.")
    except IndexMismatchError as exc:
        logger.error("Index mismatch: %s", exc)
        return failure_result(
            text, mode, "index_out_of_date", "The search index is out of date and needs to be rebuilt."
        )
    except (ExternalServiceError, EmbeddingError) as exc:
        return failure_result(text, mode, "retrieval_failed", f"Evidence retrieval failed. {exc}")
    timings["retrieval"] = elapsed_ms(stage)

    warnings: list[str] = []
    if retrieval.stale_chunk_ids:
        warnings.append(
            f"{len(retrieval.stale_chunk_ids)} retrieved vector(s) did not match the current "
            "knowledge base and were excluded."
        )
    context = select_context(retrieval.hits, settings.final_context_k)
    context_ids = [hit.chunk_id for hit in context]
    base = {
        "retrieved": retrieval.hits,
        "context_chunk_ids": context_ids,
        "warnings": warnings,
    }
    logger.info(
        "Retrieved %d chunks (%d stale excluded); %d in context",
        len(retrieval.hits),
        len(retrieval.stale_chunk_ids),
        len(context),
    )

    # --- No evidence: abstain without calling the generation model ---
    if not context:
        timings["total"] = elapsed_ms(started)
        return AnswerResult(
            question=text,
            mode=mode,
            status="insufficient",
            answer=NO_EVIDENCE_ANSWER,
            limitations=["No relevant evidence was retrieved from the knowledge base."],
            timings_ms=timings,
            **base,
        )

    # --- Grounded generation ---
    stage = time.perf_counter()
    try:
        generation = generate_answer(text, context, settings, chat_model=chat_model)
    except ConfigError as exc:
        logger.error("Configuration error during generation: %s", exc)
        return failure_result(text, mode, "configuration", "The assistant is not configured correctly.", **base)
    except (ExternalServiceError, GenerationError) as exc:
        return failure_result(text, mode, "generation_failed", f"Answer generation failed. {exc}", **base)
    timings["generation"] = elapsed_ms(stage)

    # --- Citation validation ---
    stage = time.perf_counter()
    validation = validate_citations(generation.answer, context)
    timings["citation_validation"] = elapsed_ms(stage)
    if not validation.ok:
        logger.warning("Citation validation failed: %s", "; ".join(validation.problems[:_MAX_DETAILS]))
        return failure_result(
            text,
            mode,
            "citation_validation_failed",
            "The generated answer could not be verified against its sources and was withheld. "
            "Please try rephrasing your question.",
            validation.problems,
            token_usage=generation.usage,
            timings_ms=timings,
            **base,
        )

    timings["total"] = elapsed_ms(started)
    answer = generation.answer
    return AnswerResult(
        question=text,
        mode=mode,
        status=answer.status,
        answer=answer.answer.strip(),
        claims=validation.claims,
        sources=validation.sources,
        limitations=[item.strip() for item in answer.limitations if item.strip()],
        conflict_resolved=answer.conflict_resolved,
        token_usage=generation.usage,
        timings_ms=timings,
        **base,
    )

