"""Pydantic schemas shared across the application.

Phase 2 defines the document metadata manifest and chunk schemas. Phase 3 adds
the retrieval, structured-LLM-output and answer schemas. Phase 4 adds the Adaptive RAG
evidence-assessment schema and the per-request diagnostics.

Provenance rule: every classification that is not copied from the source
text must be marked ``basis="inferred"``. ``basis="explicit"`` requires a
``evidence`` quote that appears verbatim in the source document (this is
checked against the knowledge base by ``ingestion.manifest``).
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Basis = Literal["explicit", "inferred"]
AuthorityLevel = Literal["authoritative", "standard", "summary", "supporting", "historical"]
DocStatus = Literal["current", "historical"]
SourceType = Literal[
    "overview",
    "reference",
    "guide",
    "policy",
    "troubleshooting",
    "faq",
    "release_notes",
    "legacy_guide",
]
DateKind = Literal["last_updated", "release_window", "last_reviewed"]
EvidenceStatus = Literal["answered", "partial", "insufficient", "ambiguous", "conflicting"]
RagMode = Literal["baseline", "adaptive"]
RelationType = Literal["see_also", "defers_to", "authoritative_over", "supersedes", "superseded_by"]

DOC_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?$")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _Classified(_Frozen):
    """Base for classifications that carry provenance."""

    basis: Basis
    evidence: str | None = Field(
        default=None,
        description="Verbatim quote from the source document. Required when basis is explicit.",
    )
    note: str | None = Field(default=None, description="Curator rationale (free text).")

    @model_validator(mode="after")
    def _explicit_requires_evidence(self) -> "_Classified":
        if self.basis == "explicit" and not self.evidence:
            raise ValueError("basis='explicit' requires an evidence quote")
        return self


class AuthorityInfo(_Classified):
    """Source authority, which is topic-specific.

    ``authoritative`` means the document is the source of truth ONLY for the
    topics listed in ``authoritative_for``, not for everything it mentions.
    Authority is separate from relevance: lower-authority documents stay
    retrievable and are used when no authoritative source covers the topic.
    """

    level: AuthorityLevel
    authoritative_for: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _scope_matches_level(self) -> "AuthorityInfo":
        if self.level == "authoritative" and not self.authoritative_for:
            raise ValueError("an authoritative document must list authoritative_for topics")
        if self.level != "authoritative" and self.authoritative_for:
            raise ValueError("authoritative_for is only valid for level='authoritative'")
        return self


class StatusInfo(_Classified):
    """Document-level status.

    ``historical`` flags a document whose statements may have been superseded.
    It does NOT mean every fact in it is invalid: a fact is only overridden
    when a current, authoritative source contradicts it. Historical documents
    remain retrievable (they answer historical questions).
    """

    value: DocStatus


class RelatedDocument(_Classified):
    doc_id: str
    relation: RelationType


class DocumentDate(_Frozen):
    """A date stated explicitly in the document text. Never inferred."""

    value: str
    kind: DateKind
    evidence: str = Field(description="The exact date line as it appears in the document.")

    @model_validator(mode="after")
    def _check_value(self) -> "DocumentDate":
        if not DATE_PATTERN.match(self.value):
            raise ValueError("date value must be YYYY-MM or YYYY-MM-DD")
        return self

    @property
    def precision(self) -> Literal["day", "month"]:
        return "day" if len(self.value) == 10 else "month"


class DocumentMeta(_Frozen):
    """Curated metadata for one knowledge-base document."""

    doc_id: str
    filename: str
    title: str
    category: str
    source_type: SourceType
    authority: AuthorityInfo
    status: StatusInfo
    date: DocumentDate | None = None
    topics: list[str]
    related_documents: list[RelatedDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_ids(self) -> "DocumentMeta":
        if not DOC_ID_PATTERN.match(self.doc_id):
            raise ValueError(f"invalid doc_id: {self.doc_id!r}")
        if self.filename != f"{self.doc_id}.md":
            raise ValueError("filename must equal '<doc_id>.md'")
        if not self.topics:
            raise ValueError("at least one topic is required")
        return self


class Manifest(_Frozen):
    """The curated document metadata manifest (``config/document_manifest.json``)."""

    manifest_version: int
    description: str
    provenance_notes: dict[str, str]
    documents: list[DocumentMeta]


class Chunk(_Frozen):
    """One retrievable unit of text, shared by Pinecone and BM25."""

    chunk_id: str
    doc_id: str  # parent document reference
    filename: str
    doc_title: str
    section_path: list[str]  # H1 > H2 > H3 hierarchy
    chunk_index: int  # ordinal within the document, 0-based
    part_index: int  # 0-based part when an oversized section was split
    part_count: int
    line_start: int  # 1-based source line span of the SECTION; split parts inherit it
    line_end: int
    text: str  # original section text (what citations quote)
    embedding_text: str  # heading breadcrumb + text (what is embedded / BM25-indexed)
    token_count: int  # tokens in embedding_text under the recorded tokenizer
    content_hash: str  # sha256 of embedding_text, for change detection
    category: str
    source_type: SourceType
    authority_level: AuthorityLevel
    authoritative_for: list[str]  # topics the document is authoritative for (topic-specific)
    status: DocStatus
    doc_date: str | None
    doc_date_kind: DateKind | None  # last_updated / release_window / last_reviewed
    topics: list[str]
    related_doc_ids: list[str]


# --- Retrieval ---


class RetrievedChunk(_Frozen):
    """One retrieval hit, hydrated from the canonical local chunk record.

    ``score`` is the raw similarity reported by the retriever. It is NOT a
    calibrated probability or confidence and must not be compared across retrievers.
    """

    rank: int  # 1-based position in the retriever's ordering
    score: float
    chunk: Chunk

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


# --- Structured LLM output (what the model is asked to return) ---


class LLMClaim(_Frozen):
    """One factual statement and the evidence chunks that support it."""

    text: str = Field(description="One factual statement taken from the supplied evidence.")
    chunk_ids: list[str] = Field(
        description="IDs of the supplied evidence chunks that support this statement. "
        "Use only IDs that appear in the evidence."
    )


class LLMAnswer(_Frozen):
    """The structured response requested from the generation model."""

    status: EvidenceStatus = Field(
        description="answered: the evidence fully supports the answer. "
        "partial: only part of the question is supported. "
        "insufficient: the evidence does not support an answer. "
        "ambiguous: the question needs clarification. "
        "conflicting: sources disagree and the evidence does not resolve it."
    )
    answer: str = Field(description="Concise user-facing answer.")
    claims: list[LLMClaim] = Field(
        description="Every factual claim made in the answer, each with its supporting chunk IDs. "
        "May be empty only when the answer makes no factual claim."
    )
    limitations: list[str] = Field(
        description="Relevant evidence limitations: missing information, caveats, unresolved conflicts."
    )
    conflict_resolved: bool = Field(
        description="True only if sources disagreed and the evidence establishes which statement "
        "applies; otherwise false."
    )


class TokenUsage(_Frozen):
    input_tokens: int
    output_tokens: int
    total_tokens: int


# --- Adaptive RAG: evidence assessment (structured LLM output) ---

TemporalIntent = Literal["current", "historical", "unspecified"]
AssessmentStatus = Literal["sufficient", "partial", "insufficient", "ambiguous", "conflicting"]


class EvidenceAssessment(_Frozen):
    """The evidence-assessment reply: advisory only, never a source of facts.

    Every field is required (the optional ones are nullable) so the schema works with
    OpenAI strict structured output. Chunk IDs are checked against the supplied evidence
    by ``rag.assessment.validate_assessment``.
    """

    temporal_intent: TemporalIntent = Field(
        description="current, historical, or unspecified: the time frame the question asks about."
    )
    evidence_status: AssessmentStatus = Field(
        description="sufficient: the evidence covers every essential part. partial: a material part "
        "is missing. insufficient: the evidence cannot support an answer. ambiguous: clarification "
        "from the user is needed. conflicting: relevant contradictions remain unresolved."
    )
    relevant_chunk_ids: list[str] = Field(
        description="IDs of supplied evidence chunks that are relevant to the question."
    )
    missing_information: list[str] = Field(
        description="Specific facts, conditions or exceptions the question needs but the evidence lacks."
    )
    # Conflict semantics (shared with LLMAnswer.conflict_resolved; enforced by
    # rag.assessment.consistent_conflict_resolved). These are comments, not docstrings, so the
    # approved wire schema sent to the model is unchanged.
    #   conflicting_chunk_ids: chunks whose statements APPEAR incompatible for this question,
    #     whether or not the incompatibility is later reconciled. Facts that apply to different
    #     periods, plans or scopes are not automatically a conflict.
    #   conflict_resolved: true only if such an incompatibility was identified AND reconciled by
    #     relevant scope, documented precedence or effective dates. False when nothing was
    #     identified, and always false when evidence_status is "conflicting" (unresolved).
    conflicting_chunk_ids: list[str] = Field(
        description="IDs of supplied evidence chunks whose statements contradict each other."
    )
    conflict_resolved: bool = Field(
        description="True only if conflicting statements are resolved by scope, date, precedence or "
        "contractual conditions shown in the evidence."
    )
    needs_retry: bool = Field(
        description="True only when one more retrieval attempt could address a specific evidence gap."
    )
    rewritten_query: str | None = Field(
        description="One concise search query targeting the missing evidence; required when "
        "needs_retry is true, otherwise null."
    )
    clarification_question: str | None = Field(
        description="What the user must clarify, when clarification is necessary; otherwise null."
    )
    rationale: str = Field(description="Concise, evidence-based rationale (no extended reasoning).")

    @model_validator(mode="after")
    def _retry_needs_a_query(self) -> "EvidenceAssessment":
        if self.needs_retry and not (self.rewritten_query or "").strip():
            raise ValueError("needs_retry requires a non-empty rewritten_query")
        return self


# --- Adaptive RAG: per-request diagnostics (observability; LangSmith integration comes later) ---

SelectionOrigin = Literal["seed", "retry_seed", "expansion", "retry_expansion"]
ExpansionKind = Literal["governing_source", "exception_or_condition", "parent_context"]


class RankedHit(_Frozen):
    """One hit from a single retriever (dense or BM25): its own rank and raw score."""

    chunk_id: str
    rank: int
    score: float


class FusedCandidate(_Frozen):
    """One candidate after Reciprocal Rank Fusion, with each retriever's own rank and score kept."""

    chunk_id: str
    rrf_rank: int
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None  # raw cosine similarity
    bm25_rank: int | None = None
    bm25_score: float | None = None  # raw BM25 score; not comparable with the dense score


class RerankedChunk(_Frozen):
    chunk_id: str
    rank: int
    score: float  # the reranker's own score, exactly as returned


class RerankDiagnostics(_Frozen):
    """What reranking did. ``fallback`` means the RRF order was used instead (never silent)."""

    model: str
    attempted: bool
    used: bool  # True when the reranker's order was applied
    fallback: bool
    failure_category: str | None = None  # sanitized category, never a provider message
    candidate_count: int = 0
    rerank_units: int | None = None  # as reported by Pinecone, when reported
    results: list[RerankedChunk] = Field(default_factory=list)  # empty on fallback: no invented scores


class ExpansionDecision(_Frozen):
    doc_id: str
    chunk_id: str | None  # None when no relevant chunk was found in the document
    kind: ExpansionKind
    admitted: bool
    detail: str  # why it was proposed, or why it was not admitted


class ContextEntry(_Frozen):
    """A chunk in the final evidence, with why it is there. Scores are kept separate from reasons."""

    chunk_id: str
    origin: SelectionOrigin
    reasons: list[str]
    protected: bool = False  # evidence needed to resolve a conflict is never silently truncated
    authoritative_for_question: bool = False
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None


class RetrievalAttempt(_Frozen):
    query: str
    kind: Literal["original", "retry"]
    dense: list[RankedHit] = Field(default_factory=list)  # raw cosine similarity
    bm25: list[RankedHit] = Field(default_factory=list)  # raw BM25 score; not comparable with dense
    fused: list[FusedCandidate] = Field(default_factory=list)
    rerank: RerankDiagnostics | None = None
    seed_chunk_ids: list[str] = Field(default_factory=list)
    expansion_decisions: list[ExpansionDecision] = Field(default_factory=list)
    temporal_intent: TemporalIntent = "unspecified"  # heuristic used for this attempt's selection


class AssessmentRecord(_Frozen):
    stage: Literal["initial", "reassessment"]
    assessment: EvidenceAssessment | None = None
    failure: str | None = None  # sanitized failure category when no valid assessment was obtained
    retry_decision: str | None = None  # why a requested retry was or was not executed
    usage: TokenUsage | None = None


class AdaptiveDiagnostics(_Frozen):
    """Everything needed to inspect (and later trace or evaluate) one Adaptive request."""

    mode: Literal["adaptive"] = "adaptive"
    attempts: list[RetrievalAttempt] = Field(default_factory=list)
    context: list[ContextEntry] = Field(default_factory=list)
    dropped_chunk_ids: list[str] = Field(default_factory=list)
    assessments: list[AssessmentRecord] = Field(default_factory=list)
    retry_count: int = 0
    rewritten_query: str | None = None
    degraded: list[str] = Field(default_factory=list)  # documented degraded paths taken
    token_usage_by_stage: dict[str, TokenUsage] = Field(default_factory=dict)
    token_usage_complete: bool = True  # False when a model call reported no usage
    # Embedding token usage is not reported by the embeddings client, so it is not tracked.
    embedding_usage_tracked: bool = False


# --- Application answer (LLM output enriched with canonical source metadata) ---


class SourceCitation(_Frozen):
    """A verified source, built from canonical chunk metadata (never from LLM text)."""

    chunk_id: str
    doc_id: str
    doc_title: str
    filename: str
    section_path: list[str]
    line_start: int
    line_end: int
    text: str


class VerifiedClaim(_Frozen):
    """A claim whose citations were all found in the evidence supplied to the model."""

    text: str
    chunk_ids: list[str]


class PipelineError(_Frozen):
    """A safe, user-displayable failure. ``kind`` is a stable machine-readable label."""

    kind: str
    message: str
    details: list[str] = Field(default_factory=list)


class AnswerResult(_Frozen):
    """Final application response. ``status`` is None when no valid answer was produced
    (see ``error``); a deliberate abstention has status ``insufficient`` and no error."""

    question: str
    mode: RagMode
    status: EvidenceStatus | None
    answer: str
    claims: list[VerifiedClaim] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conflict_resolved: bool = False
    retrieved: list[RetrievedChunk] = Field(default_factory=list)  # all retrieval hits
    context_chunk_ids: list[str] = Field(default_factory=list)  # evidence given to the model
    warnings: list[str] = Field(default_factory=list)
    error: PipelineError | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: TokenUsage | None = None
    diagnostics: AdaptiveDiagnostics | None = None  # Adaptive mode only; Baseline leaves it None



# --- Phase 5: conversation resolution and one application turn ---


class ConversationResolution(_Frozen):
    """The conversational reformulation reply (strict structured output).

    Every field is required (the optional one is nullable) so the schema works with OpenAI strict
    structured output. ``conversation.resolve_question`` validates the reply in Python before use.
    """

    standalone_question: str = Field(
        description="The current question rewritten as a standalone knowledge base question. "
        "Identical to the current question when it is already standalone. Empty when clarification is needed."
    )
    rewritten: bool = Field(
        description="True only if standalone_question differs from the current question because "
        "references were resolved using the conversation history."
    )
    needs_clarification: bool = Field(
        description="True only if the reference cannot be resolved reliably from the conversation history."
    )
    clarification_question: str | None = Field(
        description="A focused question asking the user what they mean, when needs_clarification is true; "
        "otherwise null."
    )

    @model_validator(mode="after")
    def _consistent(self) -> "ConversationResolution":
        if self.needs_clarification:
            if not (self.clarification_question or "").strip():
                raise ValueError("needs_clarification requires a clarification_question")
        elif not self.standalone_question.strip():
            raise ValueError("a standalone_question is required unless clarification is needed")
        return self


class ConversationTurn(_Frozen):
    """One completed exchange kept as conversational context (never as evidence)."""

    user: str
    assistant: str


ResolutionOutcome = Literal["standalone", "unchanged", "resolved", "clarification", "failed"]


class ResolutionRecord(_Frozen):
    """What conversation resolution did for one question (for the UI, diagnostics and traces).

    ``standalone``: no history or no follow-up cue, so no model call. ``unchanged``: the model was
    asked and the question was already standalone. ``resolved``: the model rewrote it.
    ``clarification``: the reference could not be resolved, so the user is asked. ``failed``: the
    reformulation call failed or was unusable, so no answer is attempted.
    """

    outcome: ResolutionOutcome
    original_question: str
    standalone_question: str | None  # None for ``clarification`` and ``failed``
    clarification_question: str | None = None
    history_turns_used: int = 0
    history_chars: int = 0
    model_called: bool = False
    failure: str | None = None  # sanitized category, never provider text
    usage: TokenUsage | None = None
    duration_ms: float = 0.0


class TraceInfo(_Frozen):
    """Whether this request was traced. ``run_id`` exists only when a root run was really created."""

    status: Literal["disabled", "enabled", "unavailable"]
    run_id: str | None = None
    project: str | None = None


TurnKind = Literal["answer", "clarification", "error"]


class ChatTurn(_Frozen):
    """The complete outcome of one user message: what to show, what to remember, how it was traced."""

    turn_id: str
    kind: TurnKind
    mode: RagMode
    original_question: str
    standalone_question: str | None
    resolution: ResolutionRecord
    result: AnswerResult | None = None  # the RAG result (also set for a RAG-level error)
    clarification_question: str | None = None
    error: PipelineError | None = None
    trace: TraceInfo
    corpus_sha256: str | None = None
    latency_ms: float = 0.0
    token_usage: TokenUsage | None = None  # resolution + RAG; None when no model call reported usage
    token_usage_complete: bool = True  # False when a model call reported no usage

    @property
    def assistant_text(self) -> str | None:
        """The assistant message to remember as context, or None for a failed turn."""
        if self.kind == "clarification":
            return self.clarification_question
        if self.kind == "answer" and self.result is not None:
            return self.result.answer
        return None
