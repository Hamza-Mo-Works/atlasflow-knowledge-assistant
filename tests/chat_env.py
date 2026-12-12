"""A small end-to-end chat environment: fake corpus, fake Pinecone and embeddings, scripted chat model."""

from collections.abc import Sequence
from typing import Any

from adaptive_corpus import build_catalog, build_chunks
from fakes import FakeEmbeddings, FakeIndex, FakePinecone, ScriptedChatModel, structured_response
from helpers import write_artifacts

from atlasflow import chat
from atlasflow.config import Settings
from atlasflow.indexing.pipeline import run_indexing
from atlasflow.retrieval.rerank import RerankResponse
from atlasflow.schemas import (
    Chunk,
    ChatTurn,
    ConversationResolution,
    ConversationTurn,
    LLMAnswer,
    LLMClaim,
)

LIMITS_DEFAULTS = "doc-02:c001"  # Growth 180 / Enterprise 600
GROWTH_QUESTION = "What is the current Growth plan API rate limit?"
ENTERPRISE_QUESTION = "What is the Enterprise plan API rate limit?"
FOLLOW_UP = "And what about Enterprise?"


def llm_answer(*cited: str, text: str = "The limit is 600 requests per minute.", status: str = "answered") -> LLMAnswer:
    return LLMAnswer(
        status=status,  # type: ignore[arg-type]
        answer=text,
        claims=[LLMClaim(text=f"Claim from {cid}.", chunk_ids=[cid]) for cid in cited],
        limitations=[],
        conflict_resolved=False,
    )


def resolved(question: str = ENTERPRISE_QUESTION, **overrides: Any) -> ConversationResolution:
    values: dict[str, Any] = {
        "standalone_question": question,
        "rewritten": True,
        "needs_clarification": False,
        "clarification_question": None,
    }
    values.update(overrides)
    return ConversationResolution(**values)


def reply(model: Any, usage: tuple[int, int] | None = (100, 30)) -> dict[str, Any]:
    return structured_response(model, usage=usage)


def previous_exchange(
    question: str = "What is the current Growth plan API rate limit?",
    answer: str = "The Growth plan limit is 180 requests per minute.",
) -> list[ConversationTurn]:
    return [ConversationTurn(user=question, assistant=answer)]


class PassThroughReranker:
    """Keeps the fused (RRF) order; stands in for Pinecone reranking."""

    def __call__(self, query: str, candidates: Sequence[Any]) -> RerankResponse:
        return RerankResponse([(i, 1.0 - 0.01 * i) for i in range(len(candidates))], units=1)


class ChatEnv:
    def __init__(self, settings: Settings, *, chunks: list[Chunk] | None = None) -> None:
        self.settings = settings
        self.index = FakeIndex()
        self.embeddings = FakeEmbeddings(64)
        self.chunks = chunks if chunks is not None else build_chunks()
        self.catalog = build_catalog()
        write_artifacts(settings.artifacts_dir, self.chunks)
        run_indexing(
            settings,
            pinecone_client=FakePinecone(self.index),
            index=self.index,
            embeddings=FakeEmbeddings(64),
            sleep=lambda s: None,
        )
        self.index.calls.clear()

    def turn(
        self,
        question: Any,
        history: Sequence[ConversationTurn] = (),
        mode: str = "baseline",
        *,
        model: Any | None = None,
        **scripts: Any,
    ) -> tuple[ChatTurn, ScriptedChatModel]:
        chat_model = model or ScriptedChatModel(**scripts)
        turn = chat.answer_turn(
            question,
            history,
            mode,  # type: ignore[arg-type]
            settings=self.settings,
            chat_model=chat_model,
            embeddings=self.embeddings,
            index=self.index,
            reranker=PassThroughReranker(),
            catalog=self.catalog,
        )
        return turn, chat_model


# --- ready-made results and turns (for presentation and UI tests) ---


def make_result(
    *,
    question: str = GROWTH_QUESTION,
    answer: str = "The Growth plan limit is 180 requests per minute.",
    status: str | None = "answered",
    mode: str = "baseline",
    with_source: bool = True,
    error: Any = None,
    limitations: list[str] | None = None,
) -> Any:
    from atlasflow.schemas import AnswerResult, SourceCitation, VerifiedClaim

    sources = (
        [
            SourceCitation(
                chunk_id=LIMITS_DEFAULTS,
                doc_id="doc-02",
                doc_title="API Rate Limits",
                filename="18-api-rate-limits.md",
                section_path=["API Rate Limits", "Default limits by plan"],
                line_start=10,
                line_end=14,
                text="The Growth plan default API rate limit is 180 requests per minute.",
            )
        ]
        if with_source and status is not None
        else []
    )
    return AnswerResult(
        question=question,
        mode=mode,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        answer=answer if status is not None else "",
        claims=[VerifiedClaim(text="Growth is 180/min.", chunk_ids=[LIMITS_DEFAULTS])] if sources else [],
        sources=sources,
        limitations=limitations or [],
        context_chunk_ids=[LIMITS_DEFAULTS],
        error=error,
        timings_ms={"retrieval": 3.0, "generation": 12.0, "total": 20.0},
    )


def make_turn(
    question: str = GROWTH_QUESTION,
    *,
    kind: str = "answer",
    mode: str = "baseline",
    turn_id: str | None = None,
    error: Any = None,
    clarification: str | None = None,
    **result_fields: Any,
) -> ChatTurn:
    import uuid

    from atlasflow.schemas import PipelineError, ResolutionRecord, TraceInfo

    result = None
    if kind in ("answer", "error") and (kind == "answer" or error is not None and result_fields):
        result = make_result(question=question, mode=mode, **result_fields)
    resolution = ResolutionRecord(
        outcome="standalone", original_question=question, standalone_question=question if kind != "clarification" else None
    )
    assert error is None or isinstance(error, PipelineError)
    return ChatTurn(
        turn_id=turn_id or uuid.uuid4().hex,
        kind=kind,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        original_question=question,
        standalone_question=question,
        resolution=resolution,
        result=result,
        clarification_question=clarification,
        error=error,
        trace=TraceInfo(status="disabled"),
        corpus_sha256="f" * 64,
        latency_ms=20.0,
    )
