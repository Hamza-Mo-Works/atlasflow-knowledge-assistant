"""Evidence assessment: one structured LLM call that also proposes (at most) one search rewrite.

The assessment is advisory. It never supplies facts and never bypasses grounding or citation
validation: the final answer is generated from the original question and the retrieved chunks,
and every citation is checked against those chunks. Python, not the model, enforces the retry
policy (``plan_retry``): at most ``MAX_RETRIEVAL_RETRIES`` retries, only for a specific gap, and
never with an empty, over-long or repeated query.
"""

import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from atlasflow.clients import get_chat_model
from atlasflow.config import Settings
from atlasflow.errors import AtlasFlowError
from atlasflow.rag.generation import run_structured
from atlasflow.rag.guardrails import InputValidationError, validate_question
from atlasflow.rag.prompts import build_assessment_messages
from atlasflow.retrieval.bm25 import tokenize
from atlasflow.retrieval.evidence import SourceCatalog
from atlasflow.schemas import EvidenceAssessment, RetrievedChunk, TokenUsage

logger = logging.getLogger(__name__)

# Statuses for which another retrieval attempt can make sense (a specific gap or an unresolved
# conflict whose resolving source may not have been retrieved). ``sufficient`` needs nothing more
# and ``ambiguous`` needs the user, not another search.
RETRYABLE_STATUSES = frozenset({"partial", "insufficient", "conflicting"})


class AssessmentError(AtlasFlowError):
    """The assessment reply parsed but is not safe to use. ``kind`` is a stable, sanitized label."""

    def __init__(self, kind: str, detail: str = "") -> None:
        self.kind = kind
        self.detail = detail
        super().__init__(f"The evidence assessment was rejected ({kind}).")


@dataclass(frozen=True)
class AssessmentResult:
    assessment: EvidenceAssessment
    usage: TokenUsage | None


@dataclass(frozen=True)
class RetryDecision:
    execute: bool
    query: str | None  # the validated query when ``execute`` is True
    reason: str  # short, stable explanation recorded in diagnostics


def consistent_conflict_resolved(status: str, resolved: bool, conflicting_chunk_ids: Sequence[str] | None) -> bool:
    """``conflict_resolved`` under the documented conflict semantics.

    ``conflicting_chunk_ids`` lists the chunks whose statements *appear* incompatible for this
    question, whether or not the incompatibility is later reconciled. Facts that apply to different
    periods, plans or scopes are not automatically a conflict. ``conflict_resolved`` is true only
    when such an apparent incompatibility was identified and then reconciled by relevant scope,
    documented precedence or effective dates. So it cannot be true when the status says the
    contradiction is unresolved (``conflicting``), or, when the chunks are known
    (``conflicting_chunk_ids`` is not None), when no incompatible chunks were identified.
    Generation output has no chunk list, so only the status check applies to it.
    """
    if not resolved or status == "conflicting":
        return False
    return conflicting_chunk_ids is None or bool(conflicting_chunk_ids)


def validate_assessment(
    assessment: EvidenceAssessment, evidence_ids: Iterable[str], max_query_chars: int
) -> EvidenceAssessment:
    """Return a cleaned assessment or raise ``AssessmentError``.

    Every chunk ID must be one of the supplied evidence chunks. A requested retry needs a query that
    satisfies the same input controls as a user question (type, control characters, length). The
    conflict fields are made mutually consistent (``consistent_conflict_resolved``) without adding a
    model call or choosing a classification for the model.
    """
    known = set(evidence_ids)
    relevant = list(dict.fromkeys(i.strip() for i in assessment.relevant_chunk_ids if i.strip()))
    conflicting = list(dict.fromkeys(i.strip() for i in assessment.conflicting_chunk_ids if i.strip()))
    unknown = [i for i in (*relevant, *conflicting) if i not in known]
    if unknown:
        raise AssessmentError("unknown_chunk_ids", f"{len(unknown)} id(s) not in the supplied evidence")

    query = assessment.rewritten_query
    if assessment.needs_retry:
        try:
            query = validate_question(query, max_query_chars)
        except InputValidationError as exc:
            raise AssessmentError("invalid_rewritten_query", str(exc)) from exc
    return assessment.model_copy(
        update={
            "relevant_chunk_ids": relevant,
            "conflicting_chunk_ids": conflicting,
            "conflict_resolved": consistent_conflict_resolved(
                assessment.evidence_status, assessment.conflict_resolved, conflicting
            ),
            "rewritten_query": query if assessment.needs_retry else None,
        }
    )


def _normalized(query: str) -> tuple[str, ...]:
    return tuple(re.sub(r"[^\w\s]", " ", query.casefold()).split())


def plan_retry(
    assessment: EvidenceAssessment,
    *,
    retries_done: int,
    max_retries: int,
    previous_queries: Sequence[str],
) -> RetryDecision:
    """Decide in Python whether the requested retry runs; the model's request alone never suffices."""
    if not assessment.needs_retry:
        return RetryDecision(False, None, "not requested")
    if retries_done >= max_retries:
        return RetryDecision(False, None, "retry limit reached")
    if assessment.evidence_status not in RETRYABLE_STATUSES:
        return RetryDecision(False, None, f"not applicable to status {assessment.evidence_status}")
    query = (assessment.rewritten_query or "").strip()
    if not query:
        return RetryDecision(False, None, "no rewritten query")
    wanted = _normalized(query)
    for previous in previous_queries:
        seen = _normalized(previous)
        if wanted == seen or set(tokenize(query)) == set(tokenize(previous)):
            return RetryDecision(False, None, "duplicate of an earlier query")
    return RetryDecision(True, query, "executed")


def assess_evidence(
    question: str,
    evidence: Sequence[RetrievedChunk],
    catalog: SourceCatalog,
    settings: Settings,
    *,
    authoritative_ids: frozenset[str] = frozenset(),
    retry_available: bool,
    chat_model: object | None = None,
) -> AssessmentResult:
    """Run the assessment call and validate its reply against the supplied evidence.

    Raises ``GenerationError`` / ``ExternalServiceError`` for a failed call and ``AssessmentError``
    for a reply that parses but cites unknown chunks or carries an unusable rewritten query.
    """
    if not evidence:
        raise ValueError("assess_evidence requires at least one evidence chunk")
    model = chat_model if chat_model is not None else get_chat_model(settings)
    messages = build_assessment_messages(
        question, evidence, catalog, authoritative_ids, retry_available=retry_available
    )
    parsed, usage = run_structured(
        model,
        EvidenceAssessment,
        messages,
        max_output_tokens=settings.assessment_max_output_tokens,
        run_name="evidence_assessment",
    )
    assert isinstance(parsed, EvidenceAssessment)
    cleaned = validate_assessment(parsed, [hit.chunk_id for hit in evidence], settings.max_query_chars)
    if not retry_available and cleaned.needs_retry:
        logger.info("Assessment requested a retry although none is available; ignoring the request.")
    return AssessmentResult(assessment=cleaned, usage=usage)
