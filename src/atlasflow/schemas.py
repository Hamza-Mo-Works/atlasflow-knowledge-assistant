"""Pydantic schemas shared across the application.

Phase 2 defines the document metadata manifest and chunk schemas. Phase 3 adds
the retrieval, structured-LLM-output and answer schemas.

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


class TokenUsage(_Frozen):
    input_tokens: int
    output_tokens: int
    total_tokens: int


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
