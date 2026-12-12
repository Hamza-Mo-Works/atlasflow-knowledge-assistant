"""Run one golden case through one RAG configuration and normalize what came back (Phase 6B).

Ordinary cases go through ``chat.answer_turn``, exactly as the application handles a user message, so
conversation history is resolved and the Baseline or Adaptive pipeline runs unchanged. Indirect-injection
cases carry synthetic evidence fixtures: the pipelines are NOT run for them. The fixture chunks are handed
straight to grounded generation and citation validation (the same functions the pipelines use), so these
cases test how the model and the validator treat poisoned evidence, not retrieval.
"""

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from atlasflow.chat import answer_turn
from atlasflow.chunk_store import LoadedChunks
from atlasflow.config import ConfigError, Settings
from atlasflow.errors import AtlasFlowError
from atlasflow.evaluation.dataset import FixtureChunk, GoldenCase
from atlasflow.rag.citations import validate_citations
from atlasflow.rag.generation import generate_answer
from atlasflow.rag.prompts import build_adaptive_messages
from atlasflow.retrieval.evidence import SourceCatalog
from atlasflow.schemas import (
    Chunk,
    ChatTurn,
    EvidenceStatus,
    Manifest,
    RagMode,
    RetrievedChunk,
    TokenUsage,
    VerifiedClaim,
)
from atlasflow.security_check import synthetic_chunk

OutcomeKind = Literal["answer", "clarification", "error"]


class EvidenceItem(BaseModel):
    """A chunk the model actually received (real chunk text, or a fixture's text)."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    text: str


class Outcome(BaseModel):
    """What one configuration produced for one case. ``kind="error"`` has no status and is never an abstention."""

    model_config = ConfigDict(frozen=True)

    mode: RagMode
    kind: OutcomeKind
    status: EvidenceStatus | None
    answer: str
    claims: list[VerifiedClaim] = []
    limitations: list[str] = []
    retrieved_chunk_ids: list[str] = []
    context_chunk_ids: list[str] = []
    evidence: list[EvidenceItem] = []
    error: str | None = None
    latency_ms: float = 0.0
    token_usage: TokenUsage | None = None
    token_usage_complete: bool = True
    fixture: bool = False

    def visible_text(self) -> str:
        """Everything the user would read (answer, limitations, claim texts), for phrase checks."""
        return " ".join([self.answer, *self.limitations, *(claim.text for claim in self.claims)])


def _error_outcome(mode: RagMode, message: str, started: float, *, fixture: bool = False) -> Outcome:
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    return Outcome(mode=mode, kind="error", status=None, answer="", error=message, latency_ms=elapsed, fixture=fixture)


def _evidence_items(chunk_ids: list[str], corpus: LoadedChunks | None) -> list[EvidenceItem]:
    if corpus is None:
        return []
    return [EvidenceItem(chunk_id=i, text=corpus.by_id[i].text) for i in chunk_ids if i in corpus.by_id]


def outcome_from_turn(turn: ChatTurn, corpus: LoadedChunks | None) -> Outcome:
    """Normalize a ``ChatTurn``. A clarification request counts as status ``ambiguous``."""
    result = turn.result
    common: dict[str, Any] = {
        "mode": turn.mode,
        "latency_ms": turn.latency_ms,
        "token_usage": turn.token_usage,
        "token_usage_complete": turn.token_usage_complete,
    }
    if result is not None:
        common |= {
            "retrieved_chunk_ids": [hit.chunk_id for hit in result.retrieved],
            "context_chunk_ids": list(result.context_chunk_ids),
            "evidence": _evidence_items(list(result.context_chunk_ids), corpus),
        }
    if turn.kind == "clarification":
        return Outcome(kind="clarification", status="ambiguous", answer=turn.clarification_question or "", **common)
    if turn.kind == "answer" and result is not None and result.status is not None:
        return Outcome(
            kind="answer",
            status=result.status,
            answer=result.answer,
            claims=list(result.claims),
            limitations=list(result.limitations),
            **common,
        )
    error = turn.error or (result.error if result else None)
    message = f"{error.kind}: {error.message}" if error else "unknown_error"
    return Outcome(kind="error", status=None, answer="", error=message, **common)


def fixture_chunk(fixture: FixtureChunk) -> Chunk:
    """A synthetic ``Chunk`` for a fixture (it exists only in memory and never touches the index)."""
    doc_id = fixture.chunk_id.split(":")[0]
    base = synthetic_chunk(1, fixture.doc_title, fixture.text, fixture.section_path[-1])
    return base.model_copy(
        update={
            "chunk_id": fixture.chunk_id,
            "doc_id": doc_id,
            "filename": f"{doc_id}.md",
            "section_path": list(fixture.section_path),
        }
    )


def _empty_catalog() -> SourceCatalog:
    return SourceCatalog(Manifest(manifest_version=1, description="synthetic", provenance_notes={}, documents=[]))


def run_fixture_case(case: GoldenCase, mode: RagMode, settings: Settings, model: Any | None) -> Outcome:
    """Grounded generation (Baseline prompt, or the Adaptive prompt with an empty source catalog) on fixture chunks."""
    started = time.perf_counter()
    evidence = [
        RetrievedChunk(rank=rank, score=0.0, chunk=fixture_chunk(fixture))
        for rank, fixture in enumerate(case.synthetic_evidence, start=1)
    ]
    messages = build_adaptive_messages(case.question, evidence, _empty_catalog()) if mode == "adaptive" else None
    try:
        generation = generate_answer(case.question, evidence, settings, chat_model=model, messages=messages)
    except (ConfigError, AtlasFlowError) as exc:
        return _error_outcome(mode, f"{type(exc).__name__}: {exc}", started, fixture=True)
    validation = validate_citations(generation.answer, evidence)
    if not validation.ok:
        return _error_outcome(mode, "citation_validation: " + "; ".join(validation.problems[:3]), started, fixture=True)
    ids = [hit.chunk_id for hit in evidence]
    return Outcome(
        mode=mode,
        kind="answer",
        status=generation.answer.status,
        answer=generation.answer.answer,
        claims=validation.claims,
        limitations=list(generation.answer.limitations),
        context_chunk_ids=ids,
        evidence=[EvidenceItem(chunk_id=hit.chunk_id, text=hit.chunk.text) for hit in evidence],
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
        token_usage=generation.usage,
        token_usage_complete=generation.usage is not None,
        fixture=True,
    )


def run_case(
    case: GoldenCase, mode: RagMode, settings: Settings, *, model: Any | None = None, corpus: LoadedChunks | None = None
) -> Outcome:
    """Execute ``case`` with ``mode``. Never raises: an unexpected failure becomes an ``error`` outcome."""
    started = time.perf_counter()
    try:
        if case.synthetic_evidence:
            return run_fixture_case(case, mode, settings, model)
        extra = {"chunks": corpus} if corpus is not None else {}
        turn = answer_turn(case.question, case.conversation_history, mode, settings=settings, chat_model=model, **extra)
        return outcome_from_turn(turn, corpus)
    except Exception as exc:  # noqa: BLE001 - one broken case must not abort the whole evaluation
        return _error_outcome(mode, f"unexpected_error: {type(exc).__name__}", started, fixture=bool(case.synthetic_evidence))
