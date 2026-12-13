"""Application service for one chat turn. No UI code: ``app.py`` is a thin Streamlit layer over this.

One turn = validate -> resolve the question against recent history (``conversation``) -> the existing
``answer_question`` for the selected RAG mode -> a ``ChatTurn``. Everything runs inside one root LangSmith
run when tracing is enabled (``tracing``). Baseline and Adaptive share the same resolution step because it
happens before ``answer_question``; the RAG implementations are not duplicated or changed here.

Expected failures never raise: the turn carries a safe, user-displayable ``PipelineError``. A follow-up that
cannot be resolved produces a clarification request (or a failure) and NO retrieval or answer, so nothing
is guessed.
"""

import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from atlasflow.chunk_store import LoadedChunks, get_canonical_chunks
from atlasflow.config import Settings, get_settings
from atlasflow.conversation import resolve_question
from atlasflow.errors import AtlasFlowError
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.rag.pipeline import answer_question
from atlasflow.schemas import (
    AnswerResult,
    ChatTurn,
    ConversationTurn,
    PipelineError,
    RagMode,
    ResolutionRecord,
    TokenUsage,
    TurnKind,
)
from atlasflow.tracing import RequestTrace, request_trace, send_feedback

logger = logging.getLogger(__name__)

FEEDBACK_COMMENT_MAX_CHARS = 300
CONVERSATION_FAILED_MESSAGE = (
    "I could not work out what that follow-up question refers to. Please ask it again as a complete question."
)
UNEXPECTED_ERROR_MESSAGE = "Something went wrong while answering. Please try again."


def completed_history(turns: Sequence[ChatTurn]) -> list[ConversationTurn]:
    """Exchanges that produced an assistant message (an answer or a clarification), oldest first.

    Failed turns are skipped. The user side is what the user typed; the assistant side is only
    conversational context for resolving references, never evidence.
    """
    return [
        ConversationTurn(user=turn.original_question, assistant=text)
        for turn in turns
        if (text := turn.assistant_text)
    ]


def corpus_fingerprint(chunks: LoadedChunks | None) -> str | None:
    """The knowledge-base version recorded with each request: the source corpus hash, else the chunk file hash."""
    return None if chunks is None else chunks.source_corpus_sha256 or chunks.file_sha256


def load_corpus(settings: Settings) -> LoadedChunks | None:
    """The cached canonical chunks, or None when they are unavailable (the RAG call reports that itself)."""
    try:
        return get_canonical_chunks(settings.artifacts_dir)
    except AtlasFlowError:
        return None


def _usage(
    resolution: ResolutionRecord, result: AnswerResult | None
) -> tuple[TokenUsage | None, bool]:
    """Total actually-reported usage and whether every model call reported it (missing is not zero)."""
    parts: list[TokenUsage] = []
    complete = True
    if resolution.model_called:
        if resolution.usage is None:
            complete = False
        else:
            parts.append(resolution.usage)
    if result is not None:
        if result.token_usage is not None:
            parts.append(result.token_usage)
        if result.diagnostics is not None:
            complete = complete and result.diagnostics.token_usage_complete
        elif "generation" in result.timings_ms and result.token_usage is None:
            complete = False
    if not parts:
        return None, complete
    return (
        TokenUsage(
            input_tokens=sum(p.input_tokens for p in parts),
            output_tokens=sum(p.output_tokens for p in parts),
            total_tokens=sum(p.total_tokens for p in parts),
        ),
        complete,
    )


def answer_turn(
    question: str,
    history: Sequence[ConversationTurn],
    mode: RagMode,
    *,
    settings: Settings | None = None,
    chat_model: Any | None = None,
    **rag_services: Any,
) -> ChatTurn:
    """Handle one user message. ``rag_services`` (embeddings, index, chunks, reranker, catalog) are
    passed to ``answer_question`` unchanged; they exist so tests and evaluation can inject fakes."""
    settings = settings if settings is not None else get_settings()
    started = time.perf_counter()
    turn_id = uuid.uuid4().hex
    original = question if isinstance(question, str) else ""
    corpus = rag_services.get("chunks") or load_corpus(settings)
    fingerprint = corpus_fingerprint(corpus)

    inputs = {"question": original[: settings.max_query_chars], "mode": mode}
    metadata = {"rag_mode": mode, "corpus_sha256": fingerprint, "app": "atlasflow-streamlit"}
    with request_trace(settings, inputs=inputs, metadata=metadata) as trace:
        turn = _run_turn(
            turn_id, question, history, mode, settings, chat_model, rag_services, trace, fingerprint, started
        )
        trace.finish(turn)
    return turn


def _run_turn(
    turn_id: str,
    question: str,
    history: Sequence[ConversationTurn],
    mode: RagMode,
    settings: Settings,
    chat_model: Any | None,
    rag_services: dict[str, Any],
    trace: RequestTrace,
    fingerprint: str | None,
    started: float,
) -> ChatTurn:
    def build(kind: TurnKind, resolution: ResolutionRecord, **fields: Any) -> ChatTurn:
        result: AnswerResult | None = fields.get("result")
        usage, complete = _usage(resolution, result)
        return ChatTurn(
            turn_id=turn_id,
            kind=kind,
            mode=mode,
            original_question=resolution.original_question,
            standalone_question=resolution.standalone_question,
            resolution=resolution,
            trace=trace.info(),
            corpus_sha256=fingerprint,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            token_usage=usage,
            token_usage_complete=complete,
            **fields,
        )

    try:
        text = validate_question(question, settings.max_query_chars)
    except InputValidationError as exc:
        shown = (question if isinstance(question, str) else "")[:200]
        resolution = ResolutionRecord(outcome="failed", original_question=shown, standalone_question=None)
        return build("error", resolution, error=PipelineError(kind="invalid_input", message=str(exc)))

    try:
        resolution = resolve_question(text, history, settings, chat_model=chat_model)
        if resolution.outcome == "failed":
            return build(
                "error",
                resolution,
                error=PipelineError(kind="conversation_failed", message=CONVERSATION_FAILED_MESSAGE),
            )
        if resolution.outcome == "clarification":
            return build("clarification", resolution, clarification_question=resolution.clarification_question)
        assert resolution.standalone_question is not None
        result = answer_question(
            resolution.standalone_question, mode=mode, settings=settings, chat_model=chat_model, **rag_services
        )
        return build("error" if result.error else "answer", resolution, result=result, error=result.error)
    except Exception as exc:  # noqa: BLE001 - the UI must always receive a safe, displayable outcome
        logger.error("Unexpected error while handling a chat turn (%s).", type(exc).__name__)
        logger.debug("Details of the unexpected error:", exc_info=True)
        resolution = ResolutionRecord(outcome="failed", original_question=text, standalone_question=None)
        return build("error", resolution, error=PipelineError(kind="unexpected_error", message=UNEXPECTED_ERROR_MESSAGE))


# --- Feedback ---

FeedbackDestination = Literal["langsmith", "session_only", "langsmith_failed"]


class FeedbackRecord(BaseModel):
    """One piece of user feedback, kept for the current session only (and sent to LangSmith when possible)."""

    model_config = ConfigDict(frozen=True)

    turn_id: str
    rating: Literal["up", "down"]
    comment: str | None = None
    destination: FeedbackDestination


def clean_comment(comment: str | None) -> str | None:
    if not comment:
        return None
    cleaned = " ".join("".join(ch if ch.isprintable() else " " for ch in comment).split())
    return cleaned[:FEEDBACK_COMMENT_MAX_CHARS] or None


def submit_feedback(
    settings: Settings,
    turn: ChatTurn,
    rating: Literal["up", "down"],
    comment: str | None,
    recorded: Mapping[str, FeedbackRecord],
) -> FeedbackRecord | None:
    """Record feedback for ``turn``; ``None`` when this turn already has feedback (duplicate submissions).

    The record says where the feedback really went: ``langsmith`` only when LangSmith accepted it.
    Feedback never changes the answer, the knowledge base, prompts or model behaviour.
    """
    if turn.turn_id in recorded:
        return None
    cleaned = clean_comment(comment)
    run_id = turn.trace.run_id if turn.trace.status == "enabled" else None
    destination: FeedbackDestination = "session_only"
    if run_id is not None and settings.langsmith_enabled:
        sent = send_feedback(settings, run_id, 1 if rating == "up" else 0, cleaned)
        destination = "langsmith" if sent else "langsmith_failed"
    return FeedbackRecord(turn_id=turn.turn_id, rating=rating, comment=cleaned, destination=destination)

