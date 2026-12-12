"""Deterministic citation validation.

Checks, against the exact evidence supplied to the model, that:
- every claim has at least one citation and every cited chunk ID was supplied;
- chunk-ID-like references in the answer prose were also supplied;
- statuses that assert facts come with at least one cited claim.

Passing these checks shows citations are well-formed and traceable. It does NOT show
that a cited chunk semantically supports the claim: faithfulness and citation support
are measured separately during evaluation.

If any check fails nothing is presented as verified: ``claims`` and ``sources`` are
empty and the caller must fail safely.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from atlasflow.schemas import LLMAnswer, RetrievedChunk, SourceCitation, VerifiedClaim

# Matches chunk IDs such as ``02-plans-and-pricing:c004`` appearing in free text.
CHUNK_ID_IN_TEXT = re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)*:c\d{3,}\b")
# Statuses that assert supported facts and therefore need at least one cited claim.
_STATUSES_REQUIRING_CLAIMS = frozenset({"answered", "partial", "conflicting"})
_MAX_ECHO_CHARS = 80


@dataclass(frozen=True)
class CitationValidation:
    ok: bool
    claims: list[VerifiedClaim] = field(default_factory=list)
    sources: list[SourceCitation] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _echo(value: str) -> str:
    """Model-controlled text is truncated before it appears in problem messages."""
    shown = value if len(value) <= _MAX_ECHO_CHARS else value[:_MAX_ECHO_CHARS] + "..."
    return repr(shown)


def validate_citations(answer: LLMAnswer, evidence: Sequence[RetrievedChunk]) -> CitationValidation:
    by_id = {hit.chunk_id: hit.chunk for hit in evidence}
    problems: list[str] = []
    claims: list[VerifiedClaim] = []
    cited_order: list[str] = []

    if answer.status in _STATUSES_REQUIRING_CLAIMS and not answer.claims:
        problems.append(f"status {answer.status!r} requires at least one cited claim")

    for number, claim in enumerate(answer.claims, start=1):
        if not claim.text.strip():
            problems.append(f"claim {number} has no text")
        ids = list(dict.fromkeys(i.strip() for i in claim.chunk_ids))  # dedupe, keep order
        if not ids or ids == [""]:
            problems.append(f"claim {number} has no supporting citation")
            continue
        for chunk_id in ids:
            if chunk_id not in by_id:
                problems.append(
                    f"claim {number} cites {_echo(chunk_id)}, which is not in the supplied evidence"
                )
        claims.append(VerifiedClaim(text=claim.text.strip(), chunk_ids=ids))
        cited_order.extend(i for i in ids if i not in cited_order)

    prose = [answer.answer, *answer.limitations, *(c.text for c in answer.claims)]
    for text in prose:
        for chunk_id in CHUNK_ID_IN_TEXT.findall(text):
            if chunk_id not in by_id:
                problems.append(f"the answer text references {_echo(chunk_id)}, which was not supplied")

    problems = list(dict.fromkeys(problems))
    if problems:
        return CitationValidation(ok=False, problems=problems)

    sources = [
        SourceCitation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            doc_title=chunk.doc_title,
            filename=chunk.filename,
            section_path=list(chunk.section_path),
            line_start=chunk.line_start,
            line_end=chunk.line_end,
            text=chunk.text,
        )
        for chunk in (by_id[i] for i in cited_order)
    ]
    return CitationValidation(ok=True, claims=claims, sources=sources)
