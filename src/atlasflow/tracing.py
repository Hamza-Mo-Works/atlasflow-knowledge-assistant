"""Optional LangSmith tracing and feedback. Everything here is best-effort and off by default.

When tracing is enabled (``LANGSMITH_TRACING=true`` AND ``LANGSMITH_API_KEY`` set):

* each application request gets ONE root run (``atlasflow_request``); its ID is the run ID that
  user feedback is attached to;
* the three model calls (conversation resolution, evidence assessment, grounded generation) are traced
  live by LangChain as children of the root, with the rendered prompts, structured outputs and token usage;
* the non-model stages (dense retrieval, BM25, rank fusion, reranking, evidence selection, context
  assembly, retrieval retry, citation validation) are REPLAYED from the diagnostics the pipeline already
  produces, so no instrumentation is spread through the retrieval code. Their durations are the measured
  ones; their start offsets are reconstructed by laying the measured stages end to end.

When tracing is disabled the request still runs inside ``tracing_context(enabled=False)``, which
overrides any ambient ``LANGSMITH_TRACING`` / ``LANGCHAIN_TRACING_V2`` environment variable, so no
LangSmith client is created and no LangSmith network call is made.

A tracing failure never breaks answer generation and never changes the answer: every LangSmith interaction
is wrapped, logged by exception class only, and degraded to "untraced". Configured secret values are
redacted from run inputs and outputs, and runtime/platform information is not attached to runs. What
is sent when tracing is on (questions, conversation history, evidence text, answers) is documented in
the README: it is application content, so enable tracing only for data you are allowed to share.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from atlasflow.config import Settings
from atlasflow.schemas import ChatTurn, RetrievedChunk, TraceInfo

logger = logging.getLogger(__name__)

ROOT_RUN_NAME = "atlasflow_request"
FEEDBACK_KEY = "user_rating"  # score 1 = thumbs up, 0 = thumbs down
REDACTED = "[REDACTED]"
_MIN_SECRET_CHARS = 8

# Measured stage timings (``AnswerResult.timings_ms`` keys) in pipeline order. The model calls are traced
# live by LangChain, so only the other stages are replayed.
_STAGE_ORDER = (
    "retrieval",
    "dense_retrieval",
    "bm25_retrieval",
    "rank_fusion",
    "reranking",
    "evidence_selection",
    "context_assembly",
    "assessment",
    "retry_dense_retrieval",
    "retry_bm25_retrieval",
    "retry_rank_fusion",
    "retry_reranking",
    "retry_evidence_selection",
    "reassessment",
    "generation",
    "citation_validation",
)
_LIVE_MODEL_STAGES = frozenset({"assessment", "reassessment", "generation"})

TracingState = Literal["disabled", "enabled", "misconfigured"]
_warned: set[str] = set()


def tracing_state(settings: Settings) -> TracingState:
    """``enabled`` needs the flag AND a key; the flag without a key is ``misconfigured`` (tracing stays off)."""
    if settings.langsmith_enabled:
        return "enabled"
    return "misconfigured" if settings.langsmith_tracing else "disabled"


# --- Redaction ---


def make_redactor(secrets: Sequence[str]) -> Callable[[Any], Any]:
    """A function that replaces every configured secret value in any string inside ``value``."""
    values = [secret for secret in secrets if len(secret) >= _MIN_SECRET_CHARS]

    def redact(value: Any) -> Any:
        if isinstance(value, str):
            for secret in values:
                value = value.replace(secret, REDACTED)
            return value
        if isinstance(value, dict):
            return {key: redact(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [redact(item) for item in value]
        return value

    return redact


def _configured_secrets(settings: Settings) -> list[str]:
    keys = (settings.openai_api_key, settings.pinecone_api_key, settings.langsmith_api_key)
    return [key.get_secret_value() for key in keys if key is not None]


# --- Client ---

_clients: dict[int, tuple[Settings, Any]] = {}


def _build_client(settings: Settings) -> Any:
    from langsmith import Client  # lazy: nothing from LangSmith is touched while tracing is disabled

    assert settings.langsmith_api_key is not None
    timeout_ms = int(settings.request_timeout_s * 1000)
    return Client(
        api_key=settings.langsmith_api_key.get_secret_value(),
        api_url=settings.langsmith_endpoint,  # explicit: a .env-only LANGSMITH_ENDPOINT is invisible to the SDK
        anonymizer=make_redactor(_configured_secrets(settings)),  # configured secrets never leave the process
        omit_traced_runtime_info=True,  # no platform / runtime details attached to runs
        timeout_ms=(timeout_ms, timeout_ms),
    )


def get_client(settings: Settings) -> Any:
    """The LangSmith client for ``settings`` (built once). Only called when tracing is enabled."""
    key = id(settings)
    if key not in _clients:
        _clients[key] = (settings, _build_client(settings))  # keeps the settings alive so the id is never reused
    return _clients[key][1]


def reset_clients() -> None:
    """Forget cached clients (used by tests)."""
    _clients.clear()
    _warned.clear()


# --- One traced application request ---


class RequestTrace:
    """Handle for one request. A disabled, failed or misconfigured trace is a harmless no-op."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.status: Literal["disabled", "enabled", "unavailable"] = "disabled"
        self._root: Any = None
        self._redact = make_redactor(_configured_secrets(settings))

    @property
    def run_id(self) -> str | None:
        """The real root run ID, or None when nothing is being traced (never an invented ID)."""
        return str(self._root.id) if self.status == "enabled" and self._root is not None else None

    def info(self) -> TraceInfo:
        project = self.settings.langsmith_project if self.status == "enabled" else None
        return TraceInfo(status=self.status, run_id=self.run_id, project=project)

    def finish(self, turn: ChatTurn) -> None:
        """Attach the outcome, the metadata and the replayed stages to the root run. Never raises."""
        if self.run_id is None:
            return
        try:
            root = self._root
            root.add_metadata(self._redact(turn_metadata(turn, self.settings)))
            _replay_stages(root, turn, self._redact, self.settings.rrf_k)
            root.end(outputs=self._redact(turn_outputs(turn)))
        except Exception as exc:  # noqa: BLE001 - tracing must never affect the answer
            logger.warning("LangSmith trace could not be completed (%s).", type(exc).__name__)

    def _fail(self, exc: BaseException) -> None:
        if self.run_id is None:
            return
        try:
            self._root.end(error=type(exc).__name__)
        except Exception:  # noqa: BLE001
            logger.warning("LangSmith trace could not record a failure.")


@contextmanager
def request_trace(
    settings: Settings, *, inputs: dict[str, Any], metadata: dict[str, Any]
) -> Iterator[RequestTrace]:
    """Run the enclosed request inside a root LangSmith run (when enabled) or inside a hard "off" context."""
    from langsmith import tracing_context  # tracing_context(enabled=False) is also how "off" is enforced

    handle = RequestTrace(settings)
    state = tracing_state(settings)
    if state == "misconfigured" and "misconfigured" not in _warned:
        _warned.add("misconfigured")
        logger.warning("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set; tracing stays off.")

    stack = ExitStack()
    started = False
    if state == "enabled":
        try:
            from langsmith import trace

            client = get_client(settings)
            stack.enter_context(
                tracing_context(enabled=True, client=client, project_name=settings.langsmith_project)
            )
            root = stack.enter_context(
                trace(
                    ROOT_RUN_NAME,
                    run_type="chain",
                    inputs=handle._redact(inputs),
                    metadata=handle._redact(metadata),
                    client=client,
                    project_name=settings.langsmith_project,
                )
            )
            handle._root, handle.status, started = root, "enabled", True
        except Exception as exc:  # noqa: BLE001 - never let tracing setup break the request
            logger.warning("LangSmith tracing could not start (%s); continuing untraced.", type(exc).__name__)
            handle.status = "unavailable"
            handle._root = None
    if not started:
        stack.close()  # undo any partial setup, then force tracing off for this request
        stack = ExitStack()
        stack.enter_context(tracing_context(enabled=False))
    try:
        yield handle
    except BaseException as exc:
        handle._fail(exc)
        raise
    finally:
        try:
            stack.close()
        except Exception as close_exc:  # noqa: BLE001
            logger.warning("LangSmith trace could not be closed (%s).", type(close_exc).__name__)


# --- What the root run records ---


def _hits(hits: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    return [{"chunk_id": hit.chunk_id, "rank": hit.rank, "score": round(hit.score, 6)} for hit in hits]


def turn_metadata(turn: ChatTurn, settings: Settings) -> dict[str, Any]:
    """Searchable run metadata. Contains no credentials and no environment contents."""
    result = turn.result
    diagnostics = result.diagnostics if result is not None else None
    rerank_fallback: bool | None = None
    if diagnostics is not None and diagnostics.attempts:
        rerank_fallback = any(a.rerank is not None and a.rerank.fallback for a in diagnostics.attempts)
    usage = turn.token_usage
    failure = turn.error.kind if turn.error is not None else turn.resolution.failure
    metadata: dict[str, Any] = {
        "rag_mode": turn.mode,
        "turn_kind": turn.kind,
        "original_question": turn.original_question,
        "resolved_question": turn.standalone_question,
        "resolution_outcome": turn.resolution.outcome,
        "corpus_sha256": turn.corpus_sha256,
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model if turn.mode == "adaptive" else None,
        "response_status": result.status if result is not None else None,
        "retrieved_chunk_ids": [h.chunk_id for h in result.retrieved] if result is not None else [],
        "selected_chunk_ids": list(result.context_chunk_ids) if result is not None else [],
        "retry_count": diagnostics.retry_count if diagnostics is not None else 0,
        "rerank_fallback": rerank_fallback,
        "latency_ms": turn.latency_ms,
        "failure_category": failure,
        # Usage the provider actually reported; "unavailable" is NOT zero.
        "input_tokens": usage.input_tokens if usage else "unavailable",
        "output_tokens": usage.output_tokens if usage else "unavailable",
        "total_tokens": usage.total_tokens if usage else "unavailable",
        "token_usage_complete": turn.token_usage_complete,
    }
    return metadata


def turn_outputs(turn: ChatTurn) -> dict[str, Any]:
    result = turn.result
    outputs: dict[str, Any] = {"kind": turn.kind, "mode": turn.mode, "resolved_question": turn.standalone_question}
    if turn.kind == "clarification":
        outputs["clarification_question"] = turn.clarification_question
    if result is not None:
        outputs.update(
            status=result.status,
            answer=result.answer,
            limitations=result.limitations,
            source_chunk_ids=[source.chunk_id for source in result.sources],
        )
    if turn.error is not None:
        outputs["error"] = {"kind": turn.error.kind, "message": turn.error.message}
    return outputs


# --- Replaying non-model stages from the existing diagnostics ---


_Payload = tuple[str, dict[str, Any], dict[str, Any], list[str], str | None]


def _stage_payloads(name: str, turn: ChatTurn, rrf_k: int) -> _Payload | None:
    """``(run_type, inputs, outputs, tags, error)`` for one measured stage, or None when it has no content."""
    result = turn.result
    if result is None:
        return None
    diagnostics = result.diagnostics
    retry = name.startswith("retry_")
    base = name.removeprefix("retry_")
    attempt = None
    if diagnostics is not None:
        wanted = "retry" if retry else "original"
        attempt = next((a for a in diagnostics.attempts if a.kind == wanted), None)

    if name == "retrieval":  # Baseline: dense retrieval, then the top K is the context
        return (
            "retriever",
            {"query": result.question},
            {"hits": _hits(result.retrieved), "context_chunk_ids": list(result.context_chunk_ids)},
            [],
            None,
        )
    if name == "citation_validation":
        failed = result.error is not None and result.error.kind == "citation_validation_failed"
        outputs: dict[str, Any] = {
            "valid": not failed,
            "claim_count": len(result.claims),
            "source_chunk_ids": [s.chunk_id for s in result.sources],
        }
        if failed and result.error is not None:
            outputs["problems"] = list(result.error.details)
        return (
            "tool",
            {"evidence_chunk_ids": list(result.context_chunk_ids)},
            outputs,
            [],
            "citation validation failed" if failed else None,
        )
    if name == "context_assembly" and diagnostics is not None:
        return (
            "chain",
            {"search_attempts": len(diagnostics.attempts)},
            {
                "context": [
                    {"chunk_id": e.chunk_id, "origin": e.origin, "protected": e.protected, "reasons": e.reasons}
                    for e in diagnostics.context
                ],
                "dropped_chunk_ids": list(diagnostics.dropped_chunk_ids),
            },
            [],
            None,
        )
    if attempt is None:
        return None
    if base == "dense_retrieval":
        return "retriever", {"query": attempt.query}, {"hits": [h.model_dump() for h in attempt.dense]}, [], None
    if base == "bm25_retrieval":
        return "retriever", {"query": attempt.query}, {"hits": [h.model_dump() for h in attempt.bm25]}, [], None
    if base == "rank_fusion":
        return (
            "chain",
            {"dense_hits": len(attempt.dense), "bm25_hits": len(attempt.bm25), "rrf_k": rrf_k},
            {"candidates": [c.model_dump(exclude_none=True) for c in attempt.fused]},
            [],
            None,
        )
    if base == "reranking" and attempt.rerank is not None:
        rerank = attempt.rerank
        return (
            "chain",
            {"model": rerank.model, "candidate_count": rerank.candidate_count},
            {
                "used": rerank.used,
                "fallback": rerank.fallback,
                "failure_category": rerank.failure_category,
                "ranking": [r.model_dump() for r in rerank.results],
            },
            ["rerank_fallback"] if rerank.fallback else [],
            None,
        )
    if base == "evidence_selection":
        return (
            "chain",
            {"query": attempt.query, "temporal_intent": attempt.temporal_intent},
            {
                "seed_chunk_ids": list(attempt.seed_chunk_ids),
                "expansion_decisions": [d.model_dump() for d in attempt.expansion_decisions],
            },
            [],
            None,
        )
    return None


def _replay_stages(root: Any, turn: ChatTurn, redact: Callable[[Any], Any], rrf_k: int) -> None:
    """Create completed child runs for the measured non-model stages, laid end to end after resolution."""
    origin: datetime = root.start_time if root.start_time.tzinfo else root.start_time.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)

    def add(
        name: str,
        run_type: str,
        begin_ms: float,
        duration_ms: float,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        tags: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        start = min(origin + timedelta(milliseconds=begin_ms), now)
        end = min(origin + timedelta(milliseconds=begin_ms + duration_ms), now)
        child = root.create_child(
            name=name,
            run_type=run_type,
            inputs=redact(inputs),
            outputs=redact(outputs),
            start_time=start,
            end_time=max(start, end),
            tags=tags or None,
            error=error,
        )
        child.post()

    resolution = turn.resolution
    if not resolution.model_called:  # a model-backed resolution is already traced live
        add(
            "conversation_resolution",
            "chain",
            0.0,
            resolution.duration_ms,
            {"question": turn.original_question},
            {"outcome": resolution.outcome, "resolved_question": resolution.standalone_question},
        )

    result = turn.result
    if result is None:
        return
    diagnostics = result.diagnostics
    cursor = resolution.duration_ms
    retry_marked = False
    for name in _STAGE_ORDER:
        duration = result.timings_ms.get(name)
        if duration is None:
            continue
        if name.startswith("retry_") and not retry_marked and diagnostics is not None and diagnostics.retry_count:
            retry_marked = True
            decision = next((r.retry_decision for r in diagnostics.assessments if r.retry_decision), None)
            add(
                "retrieval_retry",
                "chain",
                cursor,
                0.0,
                {"rewritten_query": diagnostics.rewritten_query},
                {"decision": decision, "retry_count": diagnostics.retry_count},
            )
        if name not in _LIVE_MODEL_STAGES:
            payload = _stage_payloads(name, turn, rrf_k)
            if payload is not None:
                run_type, inputs, outputs, tags, error = payload
                add(name, run_type, cursor, duration, inputs, outputs, tags, error)
        cursor += duration


# --- Feedback ---

_project_ids: dict[tuple[int, str], str] = {}


def _project_id(client: Any, name: str) -> str | None:
    """The project's ID (LangSmith deployments may require it to locate a run for feedback)."""
    key = (id(client), name)
    if key not in _project_ids:
        try:
            _project_ids[key] = str(client.read_project(project_name=name).id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LangSmith project could not be looked up for feedback (%s).", type(exc).__name__)
            return None
    return _project_ids[key]


def send_feedback(settings: Settings, run_id: str, score: int, comment: str | None) -> bool:
    """Attach ``user_rating`` feedback to the root run. True only if LangSmith accepted it; never raises."""
    if tracing_state(settings) != "enabled":
        return False
    try:
        client = get_client(settings)
        client.create_feedback(
            run_id=run_id,
            key=FEEDBACK_KEY,
            score=score,
            comment=make_redactor(_configured_secrets(settings))(comment) if comment else None,
            session_id=_project_id(client, settings.langsmith_project),
            stop_after_attempt=2,
        )
    except Exception as exc:  # noqa: BLE001 - feedback must never affect the answer
        logger.warning("LangSmith feedback could not be submitted (%s).", type(exc).__name__)
        return False
    return True
